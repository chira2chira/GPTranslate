use crate::config::Config;
use crate::translation::{
    DeltaCallback, TranslationProvider, TranslationResult, clean_text_for_translation,
    create_smart_prompt, stream_chat_completions, streaming_system_prompt,
};
use anyhow::Result;
use async_trait::async_trait;
use serde_json::{Value, json};

const DEEPSEEK_CHAT_URL: &str = "https://api.deepseek.com/v1/chat/completions";

pub struct DeepSeekTranslationService {
    client: reqwest::Client,
    config: Config,
}

impl DeepSeekTranslationService {
    pub fn new(config: Config) -> Self {
        log::info!(
            "Creating DeepSeekTranslationService with model: {}",
            config.model
        );
        Self {
            client: reqwest::Client::new(),
            config,
        }
    }

    async fn call_api(&self, request_body: Value) -> Result<Value> {
        log::info!("Making DeepSeek request to: {}", DEEPSEEK_CHAT_URL);
        log::info!(
            "Request body: {}",
            serde_json::to_string_pretty(&request_body).unwrap_or_default()
        );

        let mut attempt_body = request_body.clone();
        for attempt in 1..=2 {
            let response = self
                .client
                .post(DEEPSEEK_CHAT_URL)
                .header(
                    "Authorization",
                    format!("Bearer {}", self.config.deepseek_api_key),
                )
                .header("Content-Type", "application/json")
                .json(&attempt_body)
                .send()
                .await?;

            if response.status().is_success() {
                return Ok(response.json().await?);
            }
            let error_text = response.text().await?;
            log::error!(
                "DeepSeek API request failed (attempt {}): {}",
                attempt,
                error_text
            );
            if error_text.contains("you must provide a model parameter") && attempt == 1 {
                log::warn!("Retrying DeepSeek request with explicit model field reinforcement");
                attempt_body["model"] = json!(self.config.model);
                continue;
            } else {
                return Err(anyhow::anyhow!("DeepSeek API request failed: {}", error_text));
            }
        }
        Err(anyhow::anyhow!("DeepSeek API request failed after retries"))
    }

    fn parse_response_content(&self, content: &str) -> Result<TranslationResult> {
        log::info!("API Response content: {}", content);

        let cleaned_content = content
            .chars()
            .filter(|c| !c.is_control() || matches!(*c, '\n' | '\r' | '\t'))
            .collect::<String>();

        if cleaned_content != content {
            log::warn!("Removed control characters from API response");
            log::info!("Cleaned content: {}", cleaned_content);
        }

        let parsed: Value = match serde_json::from_str(&cleaned_content) {
            Ok(json) => {
                log::info!("Successfully parsed JSON response");
                json
            }
            Err(parse_error) => {
                log::warn!("Failed to parse as JSON: {}", parse_error);

                if let Some(start_idx) = cleaned_content.find('{') {
                    let mut brace_count = 0;
                    let mut end_idx = None;

                    for (i, c) in cleaned_content[start_idx..].char_indices() {
                        if c == '{' {
                            brace_count += 1;
                        } else if c == '}' {
                            brace_count -= 1;
                            if brace_count == 0 {
                                end_idx = Some(start_idx + i + 1);
                                break;
                            }
                        }
                    }

                    if let Some(end_idx) = end_idx {
                        let json_str = &cleaned_content[start_idx..end_idx];
                        log::info!("Attempting to parse extracted JSON: {}", json_str);

                        match serde_json::from_str::<Value>(json_str) {
                            Ok(json) => {
                                log::info!("Successfully parsed extracted JSON");
                                json
                            }
                            Err(e) => {
                                log::warn!("Failed to parse extracted JSON: {}", e);
                                json!({
                                    "detected_language": "unknown",
                                    "translated_text": cleaned_content
                                })
                            }
                        }
                    } else {
                        log::warn!("Could not find matching closing brace");
                        json!({
                            "detected_language": "unknown",
                            "translated_text": cleaned_content
                        })
                    }
                } else {
                    log::warn!("No JSON structure found in response");
                    json!({
                        "detected_language": "unknown",
                        "translated_text": cleaned_content
                    })
                }
            }
        };

        let detected_language = match parsed["detected_language"].as_str() {
            Some(lang) if !lang.is_empty() => lang.to_string(),
            _ => {
                if let Some(lang) = parsed.get("detected_language").and_then(|v| v.as_str()) {
                    lang.to_string()
                } else {
                    "unknown".to_string()
                }
            }
        };
        let translated_text = match parsed["translated_text"].as_str() {
            Some(text) => text
                .replace("\\n", "\n")
                .replace("\\r\\n", "\n")
                .replace("\\r", "\n")
                .replace("\\t", "\t"),
            None => {
                if parsed.is_string() {
                    let text = parsed.as_str().unwrap_or("translation failed");
                    text.replace("\\n", "\n")
                        .replace("\\r\\n", "\n")
                        .replace("\\r", "\n")
                        .replace("\\t", "\t")
                } else {
                    "translation failed".to_string()
                }
            }
        };
        log::info!(
            "Detected language (provider reported): {}",
            detected_language
        );
        log::info!(
            "Configured (effective) target language: {}",
            self.config.target_language
        );

        log::info!(
            "Translated text (first 100 chars): {}",
            if translated_text.len() > 100 {
                format!("{}...", &translated_text[..100])
            } else {
                translated_text.clone()
            }
        );

        Ok(TranslationResult {
            detected_language,
            translated_text,
            target_language: self.config.target_language.clone(),
        })
    }
}

#[async_trait]
impl TranslationProvider for DeepSeekTranslationService {
    async fn translate(&self, text: &str) -> Result<TranslationResult> {
        let cleaned_text = clean_text_for_translation(text);
        log::info!("Cleaned text for translation: {}", cleaned_text);

        if self.config.model.trim().is_empty() {
            log::error!("DeepSeekTranslationService: model is empty; cannot proceed");
            return Err(anyhow::anyhow!("Model not configured for DeepSeek provider"));
        }

        let is_alternatives_request = self.config.custom_prompt.contains("alternatives");

        let (user_prompt, system_prompt) = if is_alternatives_request {
            log::info!("Using alternatives prompt");
            (
                format!("\"{}\"", cleaned_text),
                self.config.custom_prompt.clone(),
            )
        } else {
            let user_prompt = format!(
                "Text to translate into {}: \"{}\"",
                self.config.target_language, cleaned_text
            );
            let smart_prompt = create_smart_prompt(&self.config, None);
            log::info!(
                "Using smart prompt (pre-resolved target '{}')",
                self.config.target_language
            );
            (user_prompt, smart_prompt)
        };

        let system_content = if is_alternatives_request {
            system_prompt
        } else {
            format!(
                "{}\n\nIMPORTANT FORMATTING RULES:\n- Always respond with valid JSON containing 'detected_language' and 'translated_text' fields\n- Preserve line breaks and paragraph structure in the translation\n- Use actual newline characters (\\n) in the JSON string value, not escaped \\\\n\n- Do NOT escape newlines in the JSON response - use literal newlines\n\nExample response format:\n{{\n  \"detected_language\": \"English\",\n  \"translated_text\": \"Line 1\\nLine 2\\n\\nNew paragraph\"\n}}",
                system_prompt
            )
        };

        let mut request_body = json!({
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_content
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
        });

        request_body["max_tokens"] = json!(800);
        request_body["temperature"] = json!(0.3);

        log::info!("Using DeepSeek model: {}", self.config.model);

        let response = self.call_api(request_body).await?;

        let choices = response["choices"].as_array().ok_or_else(|| {
            anyhow::anyhow!(
                "No 'choices' array in response. Full response: {}",
                serde_json::to_string_pretty(&response).unwrap_or_default()
            )
        })?;

        if choices.is_empty() {
            return Err(anyhow::anyhow!(
                "Empty 'choices' array in response. Full response: {}",
                serde_json::to_string_pretty(&response).unwrap_or_default()
            ));
        }

        let message = &choices[0]["message"];
        if message.is_null() {
            return Err(anyhow::anyhow!(
                "No 'message' object in first choice. Full response: {}",
                serde_json::to_string_pretty(&response).unwrap_or_default()
            ));
        }

        let content = message["content"].as_str().ok_or_else(|| {
            anyhow::anyhow!(
                "No 'content' field in message or content is not a string. Message: {}",
                serde_json::to_string_pretty(message).unwrap_or_default()
            )
        })?;

        let is_alternatives_request = self.config.custom_prompt.contains("alternatives");
        if is_alternatives_request {
            log::info!("Returning raw alternatives response");
            Ok(TranslationResult {
                detected_language: "unknown".to_string(),
                translated_text: content.to_string(),
                target_language: "alternatives".to_string(),
            })
        } else {
            self.parse_response_content(content)
        }
    }

    async fn translate_streaming(
        &self,
        text: &str,
        on_delta: DeltaCallback,
    ) -> Result<TranslationResult> {
        let cleaned_text = clean_text_for_translation(text);
        log::info!("Streaming DeepSeek translation for cleaned text: {}", cleaned_text);

        if self.config.model.trim().is_empty() {
            return Err(anyhow::anyhow!("Model not configured for DeepSeek provider"));
        }

        let system_content = streaming_system_prompt(&self.config.target_language);
        let user_prompt = format!(
            "Text to translate into {}:\n{}",
            self.config.target_language, cleaned_text
        );

        let mut request_body = json!({
            "model": self.config.model,
            "messages": [
                { "role": "system", "content": system_content },
                { "role": "user", "content": user_prompt }
            ],
            "stream": true,
        });

        request_body["max_tokens"] = json!(800);
        request_body["temperature"] = json!(0.3);

        log::info!("Streaming DeepSeek request with model: {}", self.config.model);

        let request = self
            .client
            .post(DEEPSEEK_CHAT_URL)
            .header(
                "Authorization",
                format!("Bearer {}", self.config.deepseek_api_key),
            )
            .header("Content-Type", "application/json")
            .json(&request_body);

        let full = stream_chat_completions(request, on_delta.as_ref()).await?;

        if full.trim().is_empty() {
            return Err(anyhow::anyhow!("Empty streaming response from DeepSeek"));
        }

        Ok(TranslationResult {
            detected_language: "unknown".to_string(),
            translated_text: full,
            target_language: self.config.target_language.clone(),
        })
    }
}
