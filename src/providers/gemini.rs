use crate::config::{resolve_api_key, ProviderConfig};
use crate::error::{Result, SuiterError};
use crate::providers::{
    build_extra_headers, handle_error_response, map_reqwest_error, sse_chat_stream, ChatStream,
    ProviderAdapter,
};
use crate::types::{
    ChatRequest, ChatResponse, Message, ModelSpec, ResponseFormat, Role, StreamChunk, Telemetry,
    ToolCall, Usage,
};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::time::{Duration, Instant};

const GEMINI_DEFAULT_BASE: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Native adapter for the Google Gemini `generateContent` / `streamGenerateContent` API.
/// Preserves `thoughtSignature` across multi-turn tool calls.
#[derive(Debug, Clone, Copy, Default)]
pub struct GeminiAdapter;

impl GeminiAdapter {
    fn resolve_endpoint(spec: &ModelSpec, cfg: Option<&ProviderConfig>, stream: bool) -> String {
        let base = cfg
            .and_then(|c| c.base_url.as_deref())
            .unwrap_or(GEMINI_DEFAULT_BASE)
            .trim_end_matches('/');
        let action = if stream {
            "streamGenerateContent?alt=sse"
        } else {
            "generateContent"
        };
        format!("{base}/models/{}:{action}", spec.model)
    }

    fn build_payload(req: &ChatRequest) -> Value {
        let mut system_parts = Vec::new();
        let mut contents = Vec::new();

        for m in &req.messages {
            match m.role {
                Role::System => {
                    if !m.content.is_empty() {
                        system_parts.push(json!({ "text": m.content }));
                    }
                }
                Role::User => {
                    contents.push(json!({
                        "role": "user",
                        "parts": [{ "text": m.content }],
                    }));
                }
                Role::Assistant => {
                    let mut parts = Vec::new();
                    if !m.content.is_empty() {
                        parts.push(json!({ "text": m.content }));
                    }
                    for tc in &m.tool_calls {
                        let mut part = serde_json::Map::new();
                        part.insert(
                            "functionCall".to_string(),
                            json!({
                                "name": tc.name,
                                "args": tc.arguments,
                            }),
                        );
                        if let Some(ref sig) = tc.thought_signature {
                            part.insert("thoughtSignature".to_string(), json!(sig));
                        }
                        parts.push(Value::Object(part));
                    }
                    contents.push(json!({
                        "role": "model",
                        "parts": parts,
                    }));
                }
                Role::Tool => {
                    let name = m.name.clone().unwrap_or_else(|| "tool".to_string());
                    let response_val: Value = serde_json::from_str(&m.content)
                        .unwrap_or_else(|_| json!({ "result": m.content }));
                    let response_obj = if response_val.is_object() {
                        response_val
                    } else {
                        json!({ "result": response_val })
                    };
                    let part = json!({
                        "functionResponse": {
                            "name": name,
                            "response": response_obj,
                        }
                    });
                    // Group consecutive functionResponse parts into one user turn per Gemini spec.
                    if let Some(last) = contents.last_mut() {
                        let is_tool_user = last.get("role").and_then(Value::as_str) == Some("user")
                            && last
                                .get("parts")
                                .and_then(Value::as_array)
                                .and_then(|a| a.first())
                                .and_then(|b| b.get("functionResponse"))
                                .is_some();
                        if is_tool_user {
                            if let Some(arr) = last.get_mut("parts").and_then(Value::as_array_mut) {
                                arr.push(part);
                                continue;
                            }
                        }
                    }
                    contents.push(json!({
                        "role": "user",
                        "parts": [part],
                    }));
                }
            }
        }

        let mut body = serde_json::Map::new();
        body.insert("contents".to_string(), Value::Array(contents));
        if !system_parts.is_empty() {
            body.insert(
                "systemInstruction".to_string(),
                json!({ "parts": system_parts }),
            );
        }

        let mut gen_cfg = serde_json::Map::new();
        if let Some(t) = req.temperature {
            gen_cfg.insert("temperature".to_string(), json!(t));
        }
        if let Some(p) = req.top_p {
            gen_cfg.insert("topP".to_string(), json!(p));
        }
        if let Some(mt) = req.max_tokens {
            gen_cfg.insert("maxOutputTokens".to_string(), json!(mt));
        }
        if !req.stop.is_empty() {
            gen_cfg.insert("stopSequences".to_string(), json!(req.stop));
        }
        if let Some(ref fmt) = req.response_format {
            match fmt {
                ResponseFormat::Text => {}
                ResponseFormat::JsonObject => {
                    gen_cfg.insert("responseMimeType".to_string(), json!("application/json"));
                }
                ResponseFormat::JsonSchema { schema, .. } => {
                    gen_cfg.insert("responseMimeType".to_string(), json!("application/json"));
                    gen_cfg.insert("responseSchema".to_string(), schema.clone());
                }
            }
        }
        if !gen_cfg.is_empty() {
            body.insert("generationConfig".to_string(), Value::Object(gen_cfg));
        }

        if !req.tools.is_empty() {
            let decls: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    })
                })
                .collect();
            body.insert(
                "tools".to_string(),
                json!([{ "functionDeclarations": decls }]),
            );
        }

        Value::Object(body)
    }
}

#[async_trait]
impl ProviderAdapter for GeminiAdapter {
    async fn complete(
        &self,
        http: &reqwest::Client,
        spec: &ModelSpec,
        req: &ChatRequest,
        cfg: Option<&ProviderConfig>,
        timeout: Duration,
    ) -> Result<ChatResponse> {
        let key =
            resolve_api_key(cfg, "GEMINI_API_KEY", Some("GOOGLE_API_KEY")).ok_or_else(|| {
                SuiterError::MissingApiKey {
                    provider: spec.provider.clone(),
                    env_var: "GEMINI_API_KEY".to_string(),
                }
            })?;
        let url = Self::resolve_endpoint(spec, cfg, false);
        let extra_headers = build_extra_headers(cfg)?;
        let payload = Self::build_payload(req);

        let started = Instant::now();
        let resp = http
            .post(&url)
            .header("x-goog-api-key", key)
            .headers(extra_headers)
            .timeout(timeout)
            .json(&payload)
            .send()
            .await
            .map_err(|e| map_reqwest_error(&spec.provider, e, timeout))?;

        let ttft_ms = started.elapsed().as_millis() as u64;
        if !resp.status().is_success() {
            return Err(handle_error_response(&spec.provider, resp).await);
        }

        let raw: Value = resp.json().await.map_err(|e| SuiterError::Parse {
            provider: spec.provider.clone(),
            message: e.to_string(),
        })?;
        let total_ms = started.elapsed().as_millis() as u64;

        parse_gemini_response(&spec.provider, &spec.model, &raw, ttft_ms, total_ms)
    }

    async fn stream(
        &self,
        http: &reqwest::Client,
        spec: &ModelSpec,
        req: &ChatRequest,
        cfg: Option<&ProviderConfig>,
        timeout: Duration,
    ) -> Result<ChatStream> {
        let key =
            resolve_api_key(cfg, "GEMINI_API_KEY", Some("GOOGLE_API_KEY")).ok_or_else(|| {
                SuiterError::MissingApiKey {
                    provider: spec.provider.clone(),
                    env_var: "GEMINI_API_KEY".to_string(),
                }
            })?;
        let url = Self::resolve_endpoint(spec, cfg, true);
        let extra_headers = build_extra_headers(cfg)?;
        let payload = Self::build_payload(req);

        let started = Instant::now();
        let resp = http
            .post(&url)
            .header("x-goog-api-key", key)
            .headers(extra_headers)
            .timeout(timeout)
            .json(&payload)
            .send()
            .await
            .map_err(|e| map_reqwest_error(&spec.provider, e, timeout))?;

        if !resp.status().is_success() {
            return Err(handle_error_response(&spec.provider, resp).await);
        }

        let provider = spec.provider.clone();
        let model = spec.model.clone();
        Ok(sse_chat_stream(
            spec.provider.clone(),
            resp.bytes_stream(),
            started,
            true,
            move |_ev_name, data, elapsed_ms| {
                parse_gemini_sse_chunk(&provider, &model, data, elapsed_ms)
            },
        ))
    }
}

fn parse_gemini_usage(raw: &Value) -> Option<Usage> {
    let u = raw.get("usageMetadata")?;
    let prompt = u.get("promptTokenCount")?.as_u64()? as u32;
    let completion = u
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0) as u32;
    let total = u
        .get("totalTokenCount")
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .unwrap_or_else(|| prompt.saturating_add(completion));
    Some(Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: total,
    })
}

fn parse_gemini_response(
    provider: &str,
    default_model: &str,
    raw: &Value,
    ttft_ms: u64,
    total_ms: u64,
) -> Result<ChatResponse> {
    let candidate = raw
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| SuiterError::Parse {
            provider: provider.to_string(),
            message: "missing `candidates[0]` in Gemini response".to_string(),
        })?;

    let parts = candidate
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();
    let mut tool_calls = Vec::new();

    for (idx, part) in parts.iter().enumerate() {
        let is_thought = part
            .get("thought")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if let Some(t) = part.get("text").and_then(Value::as_str) {
            if is_thought {
                thinking_parts.push(t.to_string());
            } else {
                text_parts.push(t.to_string());
            }
        }
        if let Some(fc) = part.get("functionCall") {
            let name = fc
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
            let sig = part
                .get("thoughtSignature")
                .and_then(Value::as_str)
                .map(ToString::to_string);
            tool_calls.push(ToolCall {
                id: format!("gemini_call_{idx}"),
                name,
                arguments: args,
                thought_signature: sig,
            });
        }
    }

    let usage = parse_gemini_usage(raw);
    let model = raw
        .get("modelVersion")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();
    let finish_reason = candidate
        .get("finishReason")
        .and_then(Value::as_str)
        .map(ToString::to_string);

    let telemetry = Telemetry {
        provider: provider.to_string(),
        model: model.clone(),
        ttft_ms,
        total_ms,
        tokens_per_sec: Telemetry::compute_tps(usage.as_ref(), total_ms),
        attempts: 1,
    };

    Ok(ChatResponse {
        id: raw
            .get("responseId")
            .and_then(Value::as_str)
            .map(ToString::to_string),
        provider: provider.to_string(),
        model,
        message: Message {
            role: Role::Assistant,
            content: text_parts.join(""),
            reasoning_content: if thinking_parts.is_empty() {
                None
            } else {
                Some(thinking_parts.join("\n"))
            },
            tool_calls,
            tool_call_id: None,
            name: None,
        },
        finish_reason,
        usage,
        telemetry,
        intermediate_messages: Vec::new(),
    })
}

fn parse_gemini_sse_chunk(
    provider: &str,
    default_model: &str,
    data: &str,
    elapsed_ms: u64,
) -> Result<Option<StreamChunk>> {
    let raw: Value = serde_json::from_str(data).map_err(|e| SuiterError::Parse {
        provider: provider.to_string(),
        message: format!("invalid Gemini SSE JSON: {e}"),
    })?;

    let candidate = raw
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first());

    let mut delta = String::new();
    let mut reasoning_delta = String::new();
    if let Some(parts) = candidate
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
    {
        for part in parts {
            let is_thought = part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if let Some(t) = part.get("text").and_then(Value::as_str) {
                if is_thought {
                    reasoning_delta.push_str(t);
                } else {
                    delta.push_str(t);
                }
            }
        }
    }

    let finish_reason = candidate
        .and_then(|c| c.get("finishReason"))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let usage = parse_gemini_usage(&raw);
    let model = raw
        .get("modelVersion")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();

    if delta.is_empty() && reasoning_delta.is_empty() && finish_reason.is_none() && usage.is_none()
    {
        return Ok(None);
    }

    Ok(Some(StreamChunk {
        delta,
        reasoning_delta: if reasoning_delta.is_empty() {
            None
        } else {
            Some(reasoning_delta)
        },
        finish_reason,
        usage,
        provider: provider.to_string(),
        model,
        elapsed_ms,
    }))
}
