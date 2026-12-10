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

/// Adapter for OpenAI and OpenAI-compatible wire protocols (`openai`, `groq`, `ollama`, `openai-compat`).
#[derive(Debug, Clone, Copy)]
pub struct OpenAiCompatAdapter {
    pub default_base_url: &'static str,
    pub env_var: Option<&'static str>,
    pub require_api_key: bool,
    pub send_stream_usage_option: bool,
}

impl OpenAiCompatAdapter {
    pub const OPENAI: Self = Self {
        default_base_url: "https://api.openai.com/v1",
        env_var: Some("OPENAI_API_KEY"),
        require_api_key: true,
        send_stream_usage_option: true,
    };

    pub const GROQ: Self = Self {
        default_base_url: "https://api.groq.com/openai/v1",
        env_var: Some("GROQ_API_KEY"),
        require_api_key: true,
        send_stream_usage_option: false,
    };

    pub const OLLAMA: Self = Self {
        default_base_url: "http://127.0.0.1:11434/v1",
        env_var: Some("OLLAMA_API_KEY"),
        require_api_key: false,
        send_stream_usage_option: false,
    };

    pub const OPENAI_COMPAT: Self = Self {
        default_base_url: "http://127.0.0.1:8000/v1",
        env_var: Some("OPENAI_COMPAT_API_KEY"),
        require_api_key: false,
        send_stream_usage_option: false,
    };

    fn resolve_endpoint(&self, cfg: Option<&ProviderConfig>) -> String {
        let base = cfg
            .and_then(|c| c.base_url.as_deref())
            .unwrap_or(self.default_base_url)
            .trim_end_matches('/');
        format!("{base}/chat/completions")
    }

    fn resolve_key(&self, provider: &str, cfg: Option<&ProviderConfig>) -> Result<Option<String>> {
        let env_name = self.env_var.unwrap_or("OPENAI_API_KEY");
        let key = resolve_api_key(cfg, env_name, None);
        if self.require_api_key && key.is_none() {
            return Err(SuiterError::MissingApiKey {
                provider: provider.to_string(),
                env_var: env_name.to_string(),
            });
        }
        Ok(key)
    }

    fn build_payload(&self, spec: &ModelSpec, req: &ChatRequest, stream: bool) -> Value {
        let messages: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                let mut obj = serde_json::Map::new();
                let role_str = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                obj.insert("role".to_string(), json!(role_str));
                obj.insert("content".to_string(), json!(m.content));
                if let Some(ref rc) = m.reasoning_content {
                    obj.insert("reasoning_content".to_string(), json!(rc));
                }
                if !m.tool_calls.is_empty() {
                    let tcs: Vec<Value> = m
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            let args_str = if tc.arguments.is_string() {
                                tc.arguments.as_str().unwrap_or("{}").to_string()
                            } else {
                                tc.arguments.to_string()
                            };
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": args_str,
                                }
                            })
                        })
                        .collect();
                    obj.insert("tool_calls".to_string(), Value::Array(tcs));
                }
                if let Some(ref id) = m.tool_call_id {
                    obj.insert("tool_call_id".to_string(), json!(id));
                }
                if let Some(ref name) = m.name {
                    obj.insert("name".to_string(), json!(name));
                }
                Value::Object(obj)
            })
            .collect();

        let mut body = serde_json::Map::new();
        body.insert("model".to_string(), json!(spec.model));
        body.insert("messages".to_string(), Value::Array(messages));
        body.insert("stream".to_string(), json!(stream));
        if stream && self.send_stream_usage_option {
            body.insert(
                "stream_options".to_string(),
                json!({ "include_usage": true }),
            );
        }
        if let Some(t) = req.temperature {
            body.insert("temperature".to_string(), json!(t));
        }
        if let Some(p) = req.top_p {
            body.insert("top_p".to_string(), json!(p));
        }
        if let Some(mt) = req.max_tokens {
            body.insert("max_tokens".to_string(), json!(mt));
        }
        if !req.stop.is_empty() {
            body.insert("stop".to_string(), json!(req.stop));
        }
        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                    })
                })
                .collect();
            body.insert("tools".to_string(), Value::Array(tools));
        }
        if let Some(ref fmt) = req.response_format {
            match fmt {
                ResponseFormat::Text => {}
                ResponseFormat::JsonObject => {
                    body.insert(
                        "response_format".to_string(),
                        json!({ "type": "json_object" }),
                    );
                }
                ResponseFormat::JsonSchema {
                    name,
                    schema,
                    strict,
                } => {
                    body.insert(
                        "response_format".to_string(),
                        json!({
                            "type": "json_schema",
                            "json_schema": {
                                "name": name,
                                "strict": strict,
                                "schema": schema,
                            }
                        }),
                    );
                }
            }
        }
        Value::Object(body)
    }
}

#[async_trait]
impl ProviderAdapter for OpenAiCompatAdapter {
    async fn complete(
        &self,
        http: &reqwest::Client,
        spec: &ModelSpec,
        req: &ChatRequest,
        cfg: Option<&ProviderConfig>,
        timeout: Duration,
    ) -> Result<ChatResponse> {
        let key = self.resolve_key(&spec.provider, cfg)?;
        let url = self.resolve_endpoint(cfg);
        let extra_headers = build_extra_headers(cfg)?;
        let payload = self.build_payload(spec, req, false);

        let started = Instant::now();
        let mut builder = http.post(&url).headers(extra_headers).timeout(timeout);
        if let Some(k) = key {
            builder = builder.bearer_auth(k);
        }
        let resp = builder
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

        parse_openai_response(&spec.provider, &spec.model, &raw, ttft_ms, total_ms)
    }

    async fn stream(
        &self,
        http: &reqwest::Client,
        spec: &ModelSpec,
        req: &ChatRequest,
        cfg: Option<&ProviderConfig>,
        timeout: Duration,
    ) -> Result<ChatStream> {
        let key = self.resolve_key(&spec.provider, cfg)?;
        let url = self.resolve_endpoint(cfg);
        let extra_headers = build_extra_headers(cfg)?;
        let payload = self.build_payload(spec, req, true);

        let started = Instant::now();
        let mut builder = http.post(&url).headers(extra_headers).timeout(timeout);
        if let Some(k) = key {
            builder = builder.bearer_auth(k);
        }
        let resp = builder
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
                parse_openai_sse_chunk(&provider, &model, data, elapsed_ms)
            },
        ))
    }
}

fn parse_openai_response(
    provider: &str,
    default_model: &str,
    raw: &Value,
    ttft_ms: u64,
    total_ms: u64,
) -> Result<ChatResponse> {
    let choice = raw
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or_else(|| SuiterError::Parse {
            provider: provider.to_string(),
            message: "missing `choices[0]` in response".to_string(),
        })?;

    let msg_obj = choice.get("message").ok_or_else(|| SuiterError::Parse {
        provider: provider.to_string(),
        message: "missing `choices[0].message` in response".to_string(),
    })?;

    let content = msg_obj
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();

    let reasoning_content = msg_obj
        .get("reasoning_content")
        .or_else(|| msg_obj.get("reasoning"))
        .and_then(Value::as_str)
        .map(ToString::to_string);

    let mut tool_calls = Vec::new();
    if let Some(arr) = msg_obj.get("tool_calls").and_then(Value::as_array) {
        for (idx, tc) in arr.iter().enumerate() {
            let id = tc
                .get("id")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("call_{idx}"));
            let func = tc.get("function").unwrap_or(&Value::Null);
            let name = func
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let args_val = match func.get("arguments") {
                Some(Value::String(s)) => {
                    serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
                }
                Some(v) => v.clone(),
                None => json!({}),
            };
            tool_calls.push(ToolCall {
                id,
                name,
                arguments: args_val,
                thought_signature: None,
            });
        }
    }

    let usage = raw.get("usage").and_then(parse_usage);
    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();
    let id = raw
        .get("id")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let finish_reason = choice
        .get("finish_reason")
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
            content,
            reasoning_content,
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

fn parse_usage(u: &Value) -> Option<Usage> {
    let prompt = u.get("prompt_tokens")?.as_u64()? as u32;
    let completion = u.get("completion_tokens")?.as_u64()? as u32;
    let total = u
        .get("total_tokens")
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .unwrap_or_else(|| prompt.saturating_add(completion));
    Some(Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: total,
    })
}

fn parse_openai_sse_chunk(
    provider: &str,
    default_model: &str,
    data: &str,
    elapsed_ms: u64,
) -> Result<Option<StreamChunk>> {
    let raw: Value = serde_json::from_str(data).map_err(|e| SuiterError::Parse {
        provider: provider.to_string(),
        message: format!("invalid SSE JSON: {e}"),
    })?;

    let model = raw
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();
    let usage = raw.get("usage").and_then(parse_usage);
    let choice = raw
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first());

    let delta = choice
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("content"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let reasoning_delta = choice
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("reasoning_content").or_else(|| d.get("reasoning")))
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let finish_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str)
        .map(ToString::to_string);

    if delta.is_empty() && reasoning_delta.is_none() && finish_reason.is_none() && usage.is_none() {
        return Ok(None);
    }

    Ok(Some(StreamChunk {
        delta,
        reasoning_delta,
        finish_reason,
        usage,
        provider: provider.to_string(),
        model,
        elapsed_ms,
    }))
}
