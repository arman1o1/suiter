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

const ANTHROPIC_DEFAULT_BASE: &str = "https://api.anthropic.com/v1";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Native adapter for the Anthropic Messages API (`/v1/messages`).
#[derive(Debug, Clone, Copy, Default)]
pub struct AnthropicAdapter;

impl AnthropicAdapter {
    fn resolve_endpoint(cfg: Option<&ProviderConfig>) -> String {
        let base = cfg
            .and_then(|c| c.base_url.as_deref())
            .unwrap_or(ANTHROPIC_DEFAULT_BASE)
            .trim_end_matches('/');
        format!("{base}/messages")
    }

    fn build_payload(spec: &ModelSpec, req: &ChatRequest, stream: bool) -> Value {
        let mut system_parts = Vec::new();
        let mut messages = Vec::new();

        for m in &req.messages {
            match m.role {
                Role::System => {
                    if !m.content.is_empty() {
                        system_parts.push(m.content.clone());
                    }
                }
                Role::User => {
                    messages.push(json!({
                        "role": "user",
                        "content": m.content,
                    }));
                }
                Role::Assistant => {
                    if m.tool_calls.is_empty() {
                        messages.push(json!({
                            "role": "assistant",
                            "content": m.content,
                        }));
                    } else {
                        let mut blocks = Vec::new();
                        if !m.content.is_empty() {
                            blocks.push(json!({ "type": "text", "text": m.content }));
                        }
                        for tc in &m.tool_calls {
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": tc.arguments,
                            }));
                        }
                        messages.push(json!({
                            "role": "assistant",
                            "content": blocks,
                        }));
                    }
                }
                Role::Tool => {
                    let tool_use_id = m
                        .tool_call_id
                        .clone()
                        .unwrap_or_else(|| "tool_0".to_string());
                    let block = json!({
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": m.content,
                    });
                    // Group consecutive tool_result blocks into one user turn per Anthropic spec.
                    if let Some(last) = messages.last_mut() {
                        let is_tool_user = last.get("role").and_then(Value::as_str) == Some("user")
                            && last
                                .get("content")
                                .and_then(Value::as_array)
                                .and_then(|a| a.first())
                                .and_then(|b| b.get("type"))
                                .and_then(Value::as_str)
                                == Some("tool_result");
                        if is_tool_user {
                            if let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
                            {
                                arr.push(block);
                                continue;
                            }
                        }
                    }
                    messages.push(json!({
                        "role": "user",
                        "content": [block],
                    }));
                }
            }
        }

        if let Some(ref fmt) = req.response_format {
            match fmt {
                ResponseFormat::Text => {}
                ResponseFormat::JsonObject => {
                    system_parts.push(
                        "Respond strictly with a valid JSON object and no surrounding prose."
                            .to_string(),
                    );
                }
                ResponseFormat::JsonSchema { name, schema, .. } => {
                    system_parts.push(format!(
                        "Respond strictly with valid JSON conforming to schema `{name}`: {schema}"
                    ));
                }
            }
        }

        let mut body = serde_json::Map::new();
        body.insert("model".to_string(), json!(spec.model));
        body.insert(
            "max_tokens".to_string(),
            json!(req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
        );
        body.insert("messages".to_string(), Value::Array(messages));
        body.insert("stream".to_string(), json!(stream));
        if !system_parts.is_empty() {
            body.insert("system".to_string(), json!(system_parts.join("\n\n")));
        }
        if let Some(t) = req.temperature {
            body.insert("temperature".to_string(), json!(t));
        }
        if let Some(p) = req.top_p {
            body.insert("top_p".to_string(), json!(p));
        }
        if !req.stop.is_empty() {
            body.insert("stop_sequences".to_string(), json!(req.stop));
        }
        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.parameters,
                    })
                })
                .collect();
            body.insert("tools".to_string(), Value::Array(tools));
        }
        Value::Object(body)
    }
}

#[async_trait]
impl ProviderAdapter for AnthropicAdapter {
    async fn complete(
        &self,
        http: &reqwest::Client,
        spec: &ModelSpec,
        req: &ChatRequest,
        cfg: Option<&ProviderConfig>,
        timeout: Duration,
    ) -> Result<ChatResponse> {
        let key = resolve_api_key(cfg, "ANTHROPIC_API_KEY", None).ok_or_else(|| {
            SuiterError::MissingApiKey {
                provider: spec.provider.clone(),
                env_var: "ANTHROPIC_API_KEY".to_string(),
            }
        })?;
        let url = Self::resolve_endpoint(cfg);
        let extra_headers = build_extra_headers(cfg)?;
        let payload = Self::build_payload(spec, req, false);

        let started = Instant::now();
        let resp = http
            .post(&url)
            .header("x-api-key", key)
            .header("anthropic-version", ANTHROPIC_VERSION)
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

        parse_anthropic_response(&spec.provider, &spec.model, &raw, ttft_ms, total_ms)
    }

    async fn stream(
        &self,
        http: &reqwest::Client,
        spec: &ModelSpec,
        req: &ChatRequest,
        cfg: Option<&ProviderConfig>,
        timeout: Duration,
    ) -> Result<ChatStream> {
        let key = resolve_api_key(cfg, "ANTHROPIC_API_KEY", None).ok_or_else(|| {
            SuiterError::MissingApiKey {
                provider: spec.provider.clone(),
                env_var: "ANTHROPIC_API_KEY".to_string(),
            }
        })?;
        let url = Self::resolve_endpoint(cfg);
        let extra_headers = build_extra_headers(cfg)?;
        let payload = Self::build_payload(spec, req, true);

        let started = Instant::now();
        let resp = http
            .post(&url)
            .header("x-api-key", key)
            .header("anthropic-version", ANTHROPIC_VERSION)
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
            false,
            move |ev_name, data, elapsed_ms| {
                parse_anthropic_sse_event(&provider, &model, ev_name, data, elapsed_ms)
            },
        ))
    }
}

fn parse_anthropic_response(
    provider: &str,
    default_model: &str,
    raw: &Value,
    ttft_ms: u64,
    total_ms: u64,
) -> Result<ChatResponse> {
    let blocks = raw
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| SuiterError::Parse {
            provider: provider.to_string(),
            message: "missing `content` array in Anthropic response".to_string(),
        })?;

    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();
    let mut tool_calls = Vec::new();

    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    text_parts.push(t.to_string());
                }
            }
            Some("thinking") => {
                if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                    thinking_parts.push(t.to_string());
                }
            }
            Some("tool_use") => {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("tool_0")
                    .to_string();
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let arguments = block.get("input").cloned().unwrap_or_else(|| json!({}));
                tool_calls.push(ToolCall {
                    id,
                    name,
                    arguments,
                    thought_signature: None,
                });
            }
            _ => {}
        }
    }

    let usage = raw.get("usage").and_then(|u| {
        let input = u.get("input_tokens")?.as_u64()? as u32;
        let output = u.get("output_tokens")?.as_u64()? as u32;
        Some(Usage {
            prompt_tokens: input,
            completion_tokens: output,
            total_tokens: input.saturating_add(output),
        })
    });

    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();
    let id = raw
        .get("id")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let finish_reason = raw
        .get("stop_reason")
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
        id,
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

fn parse_anthropic_sse_event(
    provider: &str,
    model: &str,
    event_name: Option<&str>,
    data: &str,
    elapsed_ms: u64,
) -> Result<Option<StreamChunk>> {
    let raw: Value = serde_json::from_str(data).map_err(|e| SuiterError::Parse {
        provider: provider.to_string(),
        message: format!("invalid Anthropic SSE JSON: {e}"),
    })?;

    let ev_type = event_name.or_else(|| raw.get("type").and_then(Value::as_str));
    match ev_type {
        Some("content_block_delta") => {
            let delta_obj = raw.get("delta").unwrap_or(&Value::Null);
            match delta_obj.get("type").and_then(Value::as_str) {
                Some("text_delta") => {
                    let text = delta_obj
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    if text.is_empty() {
                        return Ok(None);
                    }
                    Ok(Some(StreamChunk {
                        delta: text,
                        reasoning_delta: None,
                        finish_reason: None,
                        usage: None,
                        provider: provider.to_string(),
                        model: model.to_string(),
                        elapsed_ms,
                    }))
                }
                Some("thinking_delta") => {
                    let thinking = delta_obj
                        .get("thinking")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    if thinking.is_empty() {
                        return Ok(None);
                    }
                    Ok(Some(StreamChunk {
                        delta: String::new(),
                        reasoning_delta: Some(thinking),
                        finish_reason: None,
                        usage: None,
                        provider: provider.to_string(),
                        model: model.to_string(),
                        elapsed_ms,
                    }))
                }
                _ => Ok(None),
            }
        }
        Some("message_delta") => {
            let finish_reason = raw
                .get("delta")
                .and_then(|d| d.get("stop_reason"))
                .and_then(Value::as_str)
                .map(ToString::to_string);
            let usage = raw.get("usage").and_then(|u| {
                let output = u.get("output_tokens")?.as_u64()? as u32;
                let input = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0) as u32;
                Some(Usage {
                    prompt_tokens: input,
                    completion_tokens: output,
                    total_tokens: input.saturating_add(output),
                })
            });
            if finish_reason.is_none() && usage.is_none() {
                return Ok(None);
            }
            Ok(Some(StreamChunk {
                delta: String::new(),
                reasoning_delta: None,
                finish_reason,
                usage,
                provider: provider.to_string(),
                model: model.to_string(),
                elapsed_ms,
            }))
        }
        _ => Ok(None),
    }
}
