use crate::config::Config;
use crate::provider_factory::create_provider;
use crate::trans_azure::AzureOpenAITranslationService;
use crate::trans_deepseek::DeepSeekTranslationService;
use crate::trans_ollama::OllamaTranslationService;
use crate::trans_openai::OpenAITranslationService;
use anyhow::Result;
use async_trait::async_trait;
use lazy_static::lazy_static;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use whatlang::{Lang, detect};

lazy_static! {
    static ref IN_FLIGHT_REQUESTS: Arc<Mutex<HashMap<String, std::time::Instant>>> =
        Arc::new(Mutex::new(HashMap::new()));
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranslationResult {
    pub detected_language: String,
    pub translated_text: String,
    pub target_language: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlternativeTranslationsResult {
    pub alternatives: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranslationResponse {
    pub original_text: String,
    pub translated_text: String,
    pub detected_language: String,
    pub target_language: String,
}

#[derive(Debug)]
pub enum Error {
    DuplicateRequest,
    ApiError(anyhow::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::DuplicateRequest => write!(f, "Duplicate request"),
            Error::ApiError(e) => write!(f, "API error: {}", e),
        }
    }
}

impl std::error::Error for Error {}

impl From<anyhow::Error> for Error {
    fn from(error: anyhow::Error) -> Self {
        Error::ApiError(error)
    }
}

/// Callback invoked for each streamed translation delta (a fragment of the
/// translated text). Boxed so it can be passed through the async trait.
pub type DeltaCallback = Box<dyn Fn(String) + Send + Sync>;

#[async_trait]
pub trait TranslationProvider {
    async fn translate(&self, text: &str) -> Result<TranslationResult>;

    /// Streaming variant of `translate`. Providers that support server-sent
    /// events override this to emit translated-text fragments via `on_delta`
    /// as they arrive. The default implementation performs a normal
    /// (non-streaming) translation and emits the whole result as a single
    /// delta, so providers without streaming still work transparently.
    async fn translate_streaming(
        &self,
        text: &str,
        on_delta: DeltaCallback,
    ) -> Result<TranslationResult> {
        let result = self.translate(text).await?;
        if !result.translated_text.is_empty() {
            on_delta(result.translated_text.clone());
        }
        Ok(result)
    }
}

/// System prompt for streaming translations. Unlike the regular path, this asks
/// the model for the plain translated text only (no JSON wrapper) so fragments
/// can be displayed to the user as they arrive. Shared by OpenAI/Azure OpenAI.
pub fn streaming_system_prompt(target_language: &str) -> String {
    format!(
        "You are a professional translation engine. Translate the user's text into {}. \
Output ONLY the translated text, with no explanations, labels, quotes, or surrounding formatting. \
Preserve the original line breaks and paragraph structure.",
        target_language
    )
}

/// Parse an OpenAI-compatible chat-completions SSE stream, emitting each
/// `choices[0].delta.content` fragment through `on_delta` and returning the
/// fully accumulated text. Shared by the OpenAI and Azure OpenAI providers
/// since both speak the same wire format.
pub async fn stream_chat_completions(
    request: reqwest::RequestBuilder,
    on_delta: &(dyn Fn(String) + Send + Sync),
) -> Result<String> {
    use futures_util::StreamExt;

    let response = request.send().await?;
    if !response.status().is_success() {
        let status = response.status();
        let error_text = response.text().await.unwrap_or_default();
        return Err(anyhow::anyhow!(
            "Streaming request failed ({}): {}",
            status,
            error_text
        ));
    }

    let mut stream = response.bytes_stream();
    // Buffer raw bytes so multi-byte UTF-8 characters split across network
    // chunks are only decoded once a full SSE line (terminated by '\n') exists.
    let mut buf: Vec<u8> = Vec::new();
    let mut full = String::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        buf.extend_from_slice(&chunk);

        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim();

            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(data)
                && let Some(delta) = json["choices"][0]["delta"]["content"].as_str()
                && !delta.is_empty()
            {
                full.push_str(delta);
                on_delta(delta.to_string());
            }
        }
    }

    Ok(full)
}

pub struct TranslationService {
    provider: Box<dyn TranslationProvider + Send + Sync>,
}

impl TranslationService {
    pub fn new(config: Config) -> Self {
        Self {
            provider: create_provider(config),
        }
    }

    pub async fn detect_and_translate(&self, text: &str) -> Result<TranslationResult> {
        // Create a more unique request key that includes current timestamp to prevent issues
        // with legitimate duplicate requests (e.g., user retrying the same text)
        let request_key = format!(
            "{}-{}",
            text.len(),
            text.chars().take(50).collect::<String>()
        );

        let now = std::time::Instant::now();

        {
            let mut requests = IN_FLIGHT_REQUESTS.lock().unwrap();

            // Clean up old requests (older than 5 seconds)
            requests.retain(|_, &mut timestamp| now.duration_since(timestamp).as_secs() < 5);

            // Check if there's a recent request for the same content
            if let Some(&request_time) = requests.get(&request_key) {
                let time_diff = now.duration_since(request_time);
                // Only consider it a duplicate if it's within 500ms
                if time_diff.as_millis() < 500 {
                    log::info!(
                        "Duplicate translation request detected within 500ms, skipping API call"
                    );
                    return Err(anyhow::anyhow!("Duplicate request detected"));
                }
            }

            requests.insert(request_key.clone(), now);
        }

        let result = self.provider.translate(text).await;

        {
            let mut requests = IN_FLIGHT_REQUESTS.lock().unwrap();
            requests.remove(&request_key);
        }

        result
    }
}

fn map_whatlang_lang_to_name(lang: Lang) -> String {
    use Lang::*;
    let name = match lang {
        Eng => "English",
        Spa => "Spanish",
        Fra => "French",
        Deu => "German",
        Ita => "Italian",
        Por => "Portuguese",
        Rus => "Russian",
        Jpn => "Japanese",
        Kor => "Korean",
        Cmn => "Chinese",
        Ara => "Arabic",
        Hin => "Hindi",
        Nld => "Dutch",
        Swe => "Swedish",
        Nob => "Norwegian",
        Dan => "Danish",
        Fin => "Finnish",
        Pol => "Polish",
        Tur => "Turkish",
        Ces => "Czech",
        Hun => "Hungarian",
        // Languages not explicitly mapped above fall back to debug code
        other => return format!("{:?}", other),
    };
    name.to_string()
}

pub fn clean_text_for_translation(text: &str) -> String {
    // Improve text cleaning to preserve paragraph structure
    // Instead of filtering out empty lines, preserve them as paragraph breaks
    text.lines()
        .map(|line| line.trim())
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn create_smart_prompt(config: &Config, _source_override: Option<&str>) -> String {
    let prompt = format!(
        "{}\n\n# Translation Rules\n- Primary target language: {}\n- Alternative target language: {}\n\n**IMPORTANT**: \n- If the detected source language is the same as the primary target language ({}), then translate to the alternative target language ({}) instead.\n- If the detected source language is different from the primary target language ({}), then translate to the primary target language ({}).\n\nExample:\n- If text is in {} and primary target is {}, translate to {}\n- If text is in any other language and primary target is {}, translate to {}",
        config.custom_prompt,
        config.target_language,
        config.alternative_target_language,
        config.target_language,
        config.alternative_target_language,
        config.target_language,
        config.target_language,
        config.target_language,
        config.target_language,
        config.alternative_target_language,
        config.target_language,
        config.target_language
    );

    log::info!("Generated smart prompt: {}", prompt);
    prompt
}

/// Run whatlang pre-detection and apply the smart language switch, returning
/// the effective target language and the pre-detected source language (if any).
/// Shared by the streaming and non-streaming translation entry points so both
/// resolve the target identically.
fn resolve_effective_target(config: &Config, text: &str) -> (String, Option<String>) {
    let primary = config.target_language.clone();
    let alternative = config.alternative_target_language.clone();
    let mut pre_detected_language: Option<String> = None;

    // Respect explicit user source override: treat it as detected.
    if let Some(user_source) = config.user_source_language.clone() {
        log::info!("User source language override present: {}", user_source);
        pre_detected_language = Some(user_source);
    } else {
        let trimmed = text.trim();
        if trimmed.chars().count() >= 3 {
            // avoid unreliable detection on ultra-short text
            if let Some(info) = detect(trimmed) {
                let lang_name = map_whatlang_lang_to_name(info.lang());
                log::info!(
                    "Pre-detected language via whatlang: {} (confidence {:.2})",
                    lang_name,
                    info.confidence()
                );
                if info.confidence() >= 0.70 {
                    // confidence threshold
                    pre_detected_language = Some(lang_name);
                } else {
                    log::info!(
                        "Detection confidence below threshold ({:.2}), ignoring",
                        info.confidence()
                    );
                }
            } else {
                log::info!("Language detection returned None");
            }
        } else {
            log::info!("Skipping detection: text too short (<3 chars)");
        }
    }

    // Decide effective target
    let effective_target = match pre_detected_language.as_ref() {
        Some(detected) if detected.eq_ignore_ascii_case(&primary) => {
            // Check if primary and alternative languages are the same (misconfiguration)
            if primary.eq_ignore_ascii_case(&alternative) {
                log::warn!(
                    "Configuration issue: primary ('{}') and alternative ('{}') target languages are the same. Using Spanish as fallback.",
                    primary,
                    alternative
                );
                "Spanish".to_string()
            } else {
                log::info!(
                    "Smart switch engaged: detected '{}' == primary '{}'; using alternative '{}'",
                    detected,
                    primary,
                    alternative
                );
                alternative.clone()
            }
        }
        Some(detected) => {
            log::info!(
                "Using primary target '{}'; detected '{}' differs",
                primary,
                detected
            );
            primary.clone()
        }
        None => {
            log::info!(
                "No reliable pre-detect result; defaulting to primary target '{}';",
                primary
            );
            primary.clone()
        }
    };

    log::info!(
        "Summary smart-switch: primary='{}' alternative='{}' pre_detected='{:#?}' effective='{}'",
        primary,
        alternative,
        pre_detected_language,
        effective_target
    );

    (effective_target, pre_detected_language)
}

pub async fn translate_text(
    text: String,
    config: tauri::State<'_, crate::AppState>,
) -> Result<TranslationResponse, Error> {
    log::info!("translate_text called with text: {}", text);

    let config_guard = config.config.lock().await;
    let mut config_clone = config_guard.clone();
    drop(config_guard);

    log::info!(
        "Config loaded - API Provider: {}, Model: {}, Target: {}, Alternative: {}, Custom Prompt: {}",
        config_clone.api_provider,
        config_clone.model,
        config_clone.target_language,
        config_clone.alternative_target_language,
        config_clone.custom_prompt
    );

    let (effective_target, pre_detected_language) =
        resolve_effective_target(&config_clone, &text);

    // Mutate only the local clone's target_language so provider translates directly to chosen language.
    config_clone.target_language = effective_target.clone();

    let service = TranslationService::new(config_clone.clone());
    match service.detect_and_translate(&text).await {
        Ok(result) => {
            log::info!("Translation completed successfully");
            log::info!("Detected language: {}", result.detected_language);
            log::info!(
                "Translated text length: {} characters",
                result.translated_text.len()
            );

            // Prefer provider's detected language unless unknown, then fallback to pre-detected
            let final_detected = if result.detected_language.eq_ignore_ascii_case("unknown") {
                pre_detected_language
                    .clone()
                    .unwrap_or_else(|| "unknown".to_string())
            } else {
                result.detected_language.clone()
            };

            Ok(TranslationResponse {
                original_text: text,
                translated_text: result.translated_text,
                detected_language: final_detected,
                target_language: effective_target,
            })
        }
        Err(e) => {
            log::error!("Translation failed: {}", e);
            if e.to_string().contains("Duplicate request detected") {
                Err(Error::DuplicateRequest)
            } else {
                Err(Error::ApiError(e))
            }
        }
    }
}

/// Streaming counterpart of `translate_text`. Resolves the effective target the
/// same way, then drives the provider's streaming path, forwarding each text
/// fragment through `on_delta` while still returning the final assembled
/// `TranslationResponse` (used for history and the detected/target language
/// metadata the UI shows).
pub async fn translate_text_streaming(
    text: String,
    config: tauri::State<'_, crate::AppState>,
    on_delta: DeltaCallback,
) -> Result<TranslationResponse, Error> {
    log::info!("translate_text_streaming called with text: {}", text);

    let config_guard = config.config.lock().await;
    let mut config_clone = config_guard.clone();
    drop(config_guard);

    let (effective_target, pre_detected_language) =
        resolve_effective_target(&config_clone, &text);

    config_clone.target_language = effective_target.clone();

    let provider = create_provider(config_clone.clone());
    match provider.translate_streaming(&text, on_delta).await {
        Ok(result) => {
            log::info!("Streaming translation completed successfully");

            // Streaming uses a plain-text prompt, so the provider rarely reports
            // a detected language; fall back to the whatlang pre-detection.
            let final_detected = if result.detected_language.eq_ignore_ascii_case("unknown") {
                pre_detected_language
                    .clone()
                    .unwrap_or_else(|| "unknown".to_string())
            } else {
                result.detected_language.clone()
            };

            Ok(TranslationResponse {
                original_text: text,
                translated_text: result.translated_text,
                detected_language: final_detected,
                target_language: effective_target,
            })
        }
        Err(e) => {
            log::error!("Streaming translation failed: {}", e);
            Err(Error::ApiError(e))
        }
    }
}

/// Generate alternative translations for a given text (debug version with detailed output)
pub async fn get_alternative_translations_debug(
    selected_text: String,
    target_language: String,
    config: tauri::State<'_, crate::AppState>,
) -> Result<serde_json::Value, Error> {
    let mut debug_info = serde_json::Map::new();
    debug_info.insert(
        "selected_text".to_string(),
        serde_json::Value::String(selected_text.clone()),
    );
    debug_info.insert(
        "target_language".to_string(),
        serde_json::Value::String(target_language.clone()),
    );

    let config_guard = config.config.lock().await;
    let config_clone = config_guard.clone();
    drop(config_guard);

    // Create a special prompt for alternative translations
    let alternatives_prompt = format!(
        "Provide up to 5 different word choices or synonyms for the following text when translated into {}. Return ONLY the alternative words/phrases as a JSON array under the key 'alternatives'. Do not include the original word. If no alternatives exist, return an empty array. Do not include any other text or explanation.\n\nText: \"{}\"\n\nRespond in JSON format like this:\n{{\"alternatives\": [\"Alternative 1\", \"Alternative 2\", \"Alternative 3\"]}}",
        target_language, selected_text
    );

    debug_info.insert(
        "prompt".to_string(),
        serde_json::Value::String(alternatives_prompt.clone()),
    );
    debug_info.insert(
        "api_provider".to_string(),
        serde_json::Value::String(config_clone.api_provider.clone()),
    );
    debug_info.insert(
        "model".to_string(),
        serde_json::Value::String(config_clone.model.clone()),
    );

    // Create a service with the alternatives prompt
    let alternatives_service: Box<dyn TranslationProvider + Send + Sync> = if config_clone
        .api_provider
        == "azure_translator"
    {
        // Azure Translator can't generate alternatives, use fallback
        if let Some((provider, model)) = config_clone.parse_alternatives_fallback() {
            log::info!(
                "Using fallback provider '{}' with model '{}' for alternatives",
                provider,
                model
            );
            let mut alt_config = config_clone.clone();
            alt_config.api_provider = provider.clone();
            alt_config.model = model.clone();
            alt_config.custom_prompt = alternatives_prompt;

            // For Azure OpenAI, ensure deployment name matches model name
            if provider == "azure_openai" {
                log::info!("Setting Azure deployment name to: {}", model);
                alt_config.azure_deployment_name = model.clone();
            }
            alt_config.ensure_azure_deployment_consistency();

            debug_info.insert("using_fallback".to_string(), serde_json::Value::Bool(true));
            debug_info.insert(
                "fallback_provider".to_string(),
                serde_json::Value::String(provider.clone()),
            );
            debug_info.insert(
                "fallback_model".to_string(),
                serde_json::Value::String(model.clone()),
            );
            debug_info.insert(
                "azure_deployment_name".to_string(),
                serde_json::Value::String(alt_config.azure_deployment_name.clone()),
            );

            // Ensure Azure deployment consistency before creating service
            alt_config.ensure_azure_deployment_consistency();

            match alt_config.api_provider.as_str() {
                "openai" => Box::new(OpenAITranslationService::new(alt_config)),
                "azure_openai" => Box::new(AzureOpenAITranslationService::new(alt_config)),
                "ollama" => Box::new(OllamaTranslationService::new(alt_config)),
                "deepseek" => Box::new(DeepSeekTranslationService::new(alt_config)),
                _ => {
                    debug_info.insert(
                        "fallback_error".to_string(),
                        serde_json::Value::String(
                            "Unknown provider, defaulting to OpenAI".to_string(),
                        ),
                    );
                    alt_config.api_provider = "openai".to_string();
                    Box::new(OpenAITranslationService::new(alt_config))
                }
            }
        } else {
            debug_info.insert("error".to_string(), serde_json::Value::String("Azure Translator cannot generate alternatives. Please configure a fallback provider in settings.".to_string()));
            return Ok(serde_json::Value::Object(debug_info));
        }
    } else {
        // Use the current provider for alternatives with custom prompt
        debug_info.insert("using_fallback".to_string(), serde_json::Value::Bool(false));
        let mut alt_config = config_clone.clone();
        alt_config.custom_prompt = alternatives_prompt;

        // Ensure Azure deployment consistency before creating service
        alt_config.ensure_azure_deployment_consistency();

        match alt_config.api_provider.as_str() {
            "openai" => Box::new(OpenAITranslationService::new(alt_config)),
            "azure_openai" => Box::new(AzureOpenAITranslationService::new(alt_config)),
            "ollama" => Box::new(OllamaTranslationService::new(alt_config)),
            "deepseek" => Box::new(DeepSeekTranslationService::new(alt_config)),
            _ => {
                debug_info.insert(
                    "provider_error".to_string(),
                    serde_json::Value::String(
                        "Unknown API provider, defaulting to OpenAI".to_string(),
                    ),
                );
                alt_config.api_provider = "openai".to_string();
                Box::new(OpenAITranslationService::new(alt_config))
            }
        }
    };

    // Use the service to get alternatives
    match alternatives_service.translate(&selected_text).await {
        Ok(result) => {
            let response_text = result.translated_text.trim();
            debug_info.insert(
                "raw_response".to_string(),
                serde_json::Value::String(response_text.to_string()),
            );
            debug_info.insert(
                "response_length".to_string(),
                serde_json::Value::Number(serde_json::Number::from(response_text.len())),
            );

            // Try to parse as JSON first
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(response_text) {
                debug_info.insert(
                    "json_parse_success".to_string(),
                    serde_json::Value::Bool(true),
                );
                debug_info.insert("parsed_json".to_string(), parsed.clone());

                if let Some(alternatives_array) =
                    parsed.get("alternatives").and_then(|a| a.as_array())
                {
                    let raw_alternatives: Vec<String> = alternatives_array
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect();
                    debug_info.insert(
                        "raw_alternatives".to_string(),
                        serde_json::Value::Array(
                            raw_alternatives
                                .iter()
                                .map(|s| serde_json::Value::String(s.clone()))
                                .collect(),
                        ),
                    );

                    let alternatives: Vec<String> = raw_alternatives
                        .into_iter()
                        .filter(|alt| {
                            alt.trim().to_lowercase() != selected_text.trim().to_lowercase()
                        })
                        .collect();
                    debug_info.insert(
                        "filtered_alternatives".to_string(),
                        serde_json::Value::Array(
                            alternatives
                                .iter()
                                .map(|s| serde_json::Value::String(s.clone()))
                                .collect(),
                        ),
                    );
                    debug_info.insert(
                        "final_count".to_string(),
                        serde_json::Value::Number(serde_json::Number::from(alternatives.len())),
                    );
                } else {
                    debug_info.insert(
                        "alternatives_array_found".to_string(),
                        serde_json::Value::Bool(false),
                    );
                }
            } else {
                debug_info.insert(
                    "json_parse_success".to_string(),
                    serde_json::Value::Bool(false),
                );
                debug_info.insert(
                    "json_parse_error".to_string(),
                    serde_json::Value::String("Failed to parse as JSON".to_string()),
                );
            }

            Ok(serde_json::Value::Object(debug_info))
        }
        Err(e) => {
            debug_info.insert(
                "service_error".to_string(),
                serde_json::Value::String(e.to_string()),
            );
            Ok(serde_json::Value::Object(debug_info))
        }
    }
}

/// Generate alternative translations for a given text
pub async fn get_alternative_translations(
    selected_text: String,
    target_language: String,
    config: tauri::State<'_, crate::AppState>,
) -> Result<AlternativeTranslationsResult, Error> {
    log::info!(
        "get_alternative_translations called with text: '{}' target: '{}'",
        selected_text,
        target_language
    );

    let config_guard = config.config.lock().await;
    let config_clone = config_guard.clone();
    drop(config_guard);

    // Create a special prompt for alternative translations
    let alternatives_prompt = format!(
        "Provide up to 5 different word choices or synonyms for the following text when translated into {}. Return ONLY the alternative words/phrases as a JSON array under the key 'alternatives'. Do not include the original word. If no alternatives exist, return an empty array. Do not include any other text or explanation.\n\nText: \"{}\"\n\nRespond in JSON format like this:\n{{\"alternatives\": [\"Alternative 1\", \"Alternative 2\", \"Alternative 3\"]}}",
        target_language, selected_text
    );

    // Create a service with the alternatives prompt
    let alternatives_service: Box<dyn TranslationProvider + Send + Sync> = if config_clone
        .api_provider
        == "azure_translator"
    {
        // Azure Translator can't generate alternatives, use fallback
        if let Some((provider, model)) = config_clone.parse_alternatives_fallback() {
            log::info!(
                "Using fallback provider '{}' with model '{}' for alternatives",
                provider,
                model
            );
            let mut alt_config = config_clone.clone();
            alt_config.api_provider = provider.clone();
            alt_config.model = model.clone();
            alt_config.custom_prompt = alternatives_prompt;

            // For Azure OpenAI, ensure deployment name matches model name
            if provider == "azure_openai" {
                log::info!("Setting Azure deployment name to: {}", model);
                alt_config.azure_deployment_name = model.clone();
            }
            alt_config.ensure_azure_deployment_consistency();

            match alt_config.api_provider.as_str() {
                "openai" => Box::new(OpenAITranslationService::new(alt_config)),
                "azure_openai" => Box::new(AzureOpenAITranslationService::new(alt_config)),
                "ollama" => Box::new(OllamaTranslationService::new(alt_config)),
                "deepseek" => Box::new(DeepSeekTranslationService::new(alt_config)),
                _ => {
                    log::warn!(
                        "Unknown alternatives provider '{}', defaulting to OpenAI",
                        provider
                    );
                    alt_config.api_provider = "openai".to_string();
                    Box::new(OpenAITranslationService::new(alt_config))
                }
            }
        } else {
            return Err(Error::ApiError(anyhow::anyhow!(
                "Azure Translator cannot generate alternatives. Please configure a fallback provider in settings."
            )));
        }
    } else {
        // Use the current provider for alternatives with custom prompt
        log::info!(
            "Using current provider '{}' for alternatives",
            config_clone.api_provider
        );
        let mut alt_config = config_clone.clone();
        alt_config.custom_prompt = alternatives_prompt;

        // Ensure Azure deployment consistency before creating service
        alt_config.ensure_azure_deployment_consistency();

        match alt_config.api_provider.as_str() {
            "openai" => Box::new(OpenAITranslationService::new(alt_config)),
            "azure_openai" => Box::new(AzureOpenAITranslationService::new(alt_config)),
            "ollama" => Box::new(OllamaTranslationService::new(alt_config)),
            "deepseek" => Box::new(DeepSeekTranslationService::new(alt_config)),
            _ => {
                log::warn!(
                    "Unknown API provider '{}', defaulting to OpenAI",
                    alt_config.api_provider
                );
                alt_config.api_provider = "openai".to_string();
                Box::new(OpenAITranslationService::new(alt_config))
            }
        }
    };

    // Use the service to get alternatives
    match alternatives_service.translate(&selected_text).await {
        Ok(result) => {
            let response_text = result.translated_text.trim();
            log::info!("Raw AI response for alternatives: '{}'", response_text);

            // Try to parse as JSON first
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(response_text)
                && let Some(alternatives_array) =
                    parsed.get("alternatives").and_then(|a| a.as_array())
            {
                let alternatives: Vec<String> = alternatives_array
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .filter(|alt| alt.trim().to_lowercase() != selected_text.trim().to_lowercase())
                    .collect();

                if !alternatives.is_empty() {
                    log::info!("Successfully parsed {} alternatives", alternatives.len());
                    return Ok(AlternativeTranslationsResult { alternatives });
                }
            }

            // Try to fix and re-parse JSON
            let fixed_json = response_text
                .replace("\\n", "\n")
                .replace("\n", " ")
                .replace("  ", " ")
                .trim()
                .to_string();

            let completed_json = if !fixed_json.ends_with('}') && !fixed_json.ends_with(']') {
                if fixed_json.contains("\"alternatives\": [") && !fixed_json.ends_with(']') {
                    format!("{}]}}", fixed_json.trim_end_matches(','))
                } else {
                    fixed_json
                }
            } else {
                fixed_json
            };

            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&completed_json)
                && let Some(alternatives_array) =
                    parsed.get("alternatives").and_then(|a| a.as_array())
            {
                let alternatives: Vec<String> = alternatives_array
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .filter(|alt| alt.trim().to_lowercase() != selected_text.trim().to_lowercase())
                    .collect();

                if !alternatives.is_empty() {
                    log::info!(
                        "Successfully parsed {} alternatives from fixed JSON",
                        alternatives.len()
                    );
                    return Ok(AlternativeTranslationsResult { alternatives });
                }
            }

            // Fallback: extract lines as alternatives
            let alternatives: Vec<String> = response_text
                .lines()
                .map(|line| line.trim())
                .filter(|line| {
                    !line.is_empty()
                        && !line.starts_with(['#', '-', '{', '}', '[', ']'])
                        && !line.contains("detected_language")
                        && !line.contains("translated_text")
                        && !line.contains("alternatives")
                        && !line.ends_with([':', ','])
                        && *line != "translation failed"
                })
                .map(|line| {
                    line.trim_start_matches(['1', '2', '3', '4', '5', '.', ')', '-', '*'])
                        .trim()
                        .trim_matches(['"', ','])
                        .to_string()
                })
                .filter(|line| {
                    !line.is_empty()
                        && line.len() > 1
                        && !line.chars().all(|c| c.is_ascii_punctuation())
                        && line != "translation failed"
                        && line.trim().to_lowercase() != selected_text.trim().to_lowercase()
                })
                .take(5)
                .collect();

            if !alternatives.is_empty() {
                log::info!(
                    "Extracted {} alternatives from text lines",
                    alternatives.len()
                );
                Ok(AlternativeTranslationsResult { alternatives })
            } else {
                log::warn!("No alternatives found in response");
                Err(Error::ApiError(anyhow::anyhow!(
                    "No alternatives found in response"
                )))
            }
        }
        Err(e) => {
            log::error!("Failed to get alternative translations: {}", e);
            Err(Error::ApiError(e))
        }
    }
}
