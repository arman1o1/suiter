use crate::error::{Result, SuiterError};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::str::FromStr;

/// Parsed `<provider>:<model>` identifier matching `aisuite`'s model syntax.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelSpec {
    pub provider: String,
    pub model: String,
}

impl ModelSpec {
    /// Parse a `<provider>:<model>` string (e.g. `"openai:gpt-6.2-sol"` or `"ollama:qwen4:35b-a3b"`).
    /// Only the first `:` splits provider from model, so Ollama tags like `ollama:qwen4:35b-a3b` work cleanly.
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        let Some((provider, model)) = trimmed.split_once(':') else {
            return Err(SuiterError::InvalidModelSpec(spec.to_string()));
        };
        let provider = provider.trim().to_ascii_lowercase();
        let model = model.trim().to_string();
        if provider.is_empty() || model.is_empty() {
            return Err(SuiterError::InvalidModelSpec(spec.to_string()));
        }
        Ok(Self { provider, model })
    }
}

impl FromStr for ModelSpec {
    type Err = SuiterError;

    fn from_str(s: &str) -> Result<Self> {
        Self::parse(s)
    }
}

impl fmt::Display for ModelSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.provider, self.model)
    }
}

/// Role of a participant in a chat conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// A tool invocation requested by an assistant message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON object arguments for the tool.
    pub arguments: Value,
    /// Optional provider thought signature (e.g. Gemini thinking models) preserved across turns.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

/// A single message in a chat conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Optional reasoning/thinking text returned by reasoning models (preserved across tool turns).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool calls issued by the assistant.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// ID of the tool call this `Role::Tool` message responds to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Name of the tool for `Role::Tool` messages.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
        }
    }
}

/// JSON Schema tool definition passed to providers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    /// Standard JSON Schema object describing the tool parameters.
    pub parameters: Value,
}

impl ToolDefinition {
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

/// Controls structured output formatting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        #[serde(default = "default_true")]
        strict: bool,
    },
}

fn default_true() -> bool {
    true
}

/// Unified chat completion request across all providers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    /// `<provider>:<model>` string (e.g. `"openai:gpt-6.2-sol"`).
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// Per-request timeout override in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self {
            model: model.into(),
            messages,
            temperature: None,
            top_p: None,
            max_tokens: None,
            stop: Vec::new(),
            tools: Vec::new(),
            response_format: None,
            timeout_ms: None,
        }
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = stop;
        self
    }

    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_response_format(mut self, format: ResponseFormat) -> Self {
        self.response_format = Some(format);
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Validates numeric parameters, non-empty messages, and model syntax.
    pub fn validate(&self) -> Result<ModelSpec> {
        let spec = ModelSpec::parse(&self.model)?;
        if self.messages.is_empty() {
            return Err(SuiterError::InvalidRequest(
                "messages must not be empty".to_string(),
            ));
        }
        if let Some(t) = self.temperature {
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(SuiterError::InvalidRequest(format!(
                    "temperature must be finite and within [0.0, 2.0], got {t}"
                )));
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(SuiterError::InvalidRequest(format!(
                    "top_p must be finite and within [0.0, 1.0], got {p}"
                )));
            }
        }
        if let Some(ms) = self.timeout_ms {
            if ms == 0 {
                return Err(SuiterError::InvalidRequest(
                    "timeout_ms must be greater than 0".to_string(),
                ));
            }
        }
        Ok(spec)
    }
}

/// Token usage reported by the provider.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// Real-time latency and throughput telemetry captured by `suiter`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Telemetry {
    pub provider: String,
    pub model: String,
    /// Time from request dispatch to first response headers/token (milliseconds).
    pub ttft_ms: u64,
    /// Total wall-clock request duration (milliseconds).
    pub total_ms: u64,
    /// Output throughput computed from `completion_tokens / (total_ms / 1000.0)` when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    /// Number of attempts executed before succeeding.
    pub attempts: usize,
}

impl Telemetry {
    pub fn compute_tps(usage: Option<&Usage>, total_ms: u64) -> Option<f64> {
        let tokens = usage?.completion_tokens;
        if tokens == 0 || total_ms == 0 {
            return None;
        }
        let tps = (tokens as f64) / ((total_ms as f64) / 1000.0);
        if tps.is_finite() {
            Some((tps * 100.0).round() / 100.0)
        } else {
            None
        }
    }
}

/// Unified chat completion response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: Option<String>,
    pub provider: String,
    pub model: String,
    pub message: Message,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
    pub telemetry: Telemetry,
    /// Full message trace from multi-turn tool execution (populated by `run_with_tools`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intermediate_messages: Vec<Message>,
}

impl ChatResponse {
    /// Convenience accessor for the assistant's text content.
    pub fn text(&self) -> &str {
        &self.message.content
    }

    /// Parses the assistant's response content as typed JSON (stripping optional ```json fences).
    pub fn parse_json<T: DeserializeOwned>(&self) -> Result<T> {
        let cleaned = strip_markdown_json_fence(self.text());
        serde_json::from_str(cleaned)
            .map_err(|e| SuiterError::SchemaValidation(format!("{e}: raw={cleaned}")))
    }
}

/// Strips leading/trailing Markdown code fences (` ```json ... ``` `) if a model wrapped JSON.
pub(crate) fn strip_markdown_json_fence(input: &str) -> &str {
    let trimmed = input.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        let rest = rest.trim_start_matches(['\r', '\n']);
        if let Some(inner) = rest.strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}

/// A single incremental delta emitted by `Client::stream`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamChunk {
    pub delta: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_delta: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    pub provider: String,
    pub model: String,
    /// Milliseconds since stream start when this chunk arrived.
    pub elapsed_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_and_tagged_model_specs() {
        let s1 = ModelSpec::parse("openai:gpt-6.2-sol").unwrap();
        assert_eq!(s1.provider, "openai");
        assert_eq!(s1.model, "gpt-6.2-sol");

        let s2 = ModelSpec::parse("Ollama:qwen4:35b-a3b").unwrap();
        assert_eq!(s2.provider, "ollama");
        assert_eq!(s2.model, "qwen4:35b-a3b");
    }

    #[test]
    fn rejects_invalid_model_specs() {
        assert!(ModelSpec::parse("gpt-6.2-sol").is_err());
        assert!(ModelSpec::parse(":gpt-6.2-sol").is_err());
        assert!(ModelSpec::parse("openai:").is_err());
        assert!(ModelSpec::parse("   ").is_err());
    }

    #[test]
    fn validates_numeric_bounds() {
        let req = ChatRequest::new("openai:gpt-6.2-sol", vec![Message::user("hi")])
            .with_temperature(f32::NAN);
        assert!(req.validate().is_err());

        let req2 =
            ChatRequest::new("openai:gpt-6.2-sol", vec![Message::user("hi")]).with_top_p(1.5);
        assert!(req2.validate().is_err());
    }

    #[test]
    fn strips_json_fences_cleanly() {
        let raw = "```json\n{\"ok\": true}\n```";
        assert_eq!(strip_markdown_json_fence(raw), "{\"ok\": true}");
    }
}
