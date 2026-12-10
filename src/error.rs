use std::time::Duration;
use thiserror::Error;

/// Unified error type returned by all `suiter` operations.
#[derive(Debug, Error)]
pub enum SuiterError {
    /// Invalid `provider:model` specifier (missing colon, empty provider, or empty model).
    #[error("invalid model specifier `{0}`: expected `<provider>:<model>`")]
    InvalidModelSpec(String),

    /// Requested provider name is not registered.
    #[error("unsupported provider `{0}` (supported: openai, anthropic, gemini, groq, ollama, openai-compat)")]
    UnsupportedProvider(String),

    /// Missing required API key or provider configuration.
    #[error("missing API key for provider `{provider}` (set `{env_var}` or configure it on ClientConfig)")]
    MissingApiKey { provider: String, env_var: String },

    /// Invalid request parameter (e.g. non-finite temperature, empty messages, or zero max_turns).
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// HTTP transport or network failure.
    #[error("network error talking to `{provider}`: {source}")]
    Network {
        provider: String,
        #[source]
        source: reqwest::Error,
    },

    /// Provider returned a non-2xx HTTP status code.
    #[error("provider `{provider}` returned HTTP {status}: {message}")]
    ProviderHttp {
        provider: String,
        status: u16,
        message: String,
        retry_after: Option<Duration>,
    },

    /// Provider returned a payload that could not be parsed.
    #[error("failed to parse response from `{provider}`: {message}")]
    Parse { provider: String, message: String },

    /// Structured JSON output failed schema or deserialization validation.
    #[error("structured output validation failed: {0}")]
    SchemaValidation(String),

    /// Tool execution failed or exceeded `max_turns`.
    #[error("tool error: {0}")]
    Tool(String),

    /// All candidates in a race or fallback chain failed.
    #[error("all {attempts} candidate model(s) failed; last error: {last_error}")]
    AllCandidatesFailed {
        attempts: usize,
        last_error: Box<SuiterError>,
    },

    /// Operation exceeded its configured timeout.
    #[error("request to `{provider}` timed out after {timeout_ms}ms")]
    Timeout { provider: String, timeout_ms: u64 },
}

impl SuiterError {
    /// Returns `true` if this error is likely transient and safe to retry or fail over.
    pub fn is_retryable(&self) -> bool {
        match self {
            SuiterError::Network { .. } | SuiterError::Timeout { .. } => true,
            SuiterError::ProviderHttp { status, .. } => {
                matches!(*status, 408 | 409 | 429 | 500 | 502 | 503 | 504 | 529)
            }
            _ => false,
        }
    }

    /// Returns the server-advised retry delay if a `Retry-After` header was present.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            SuiterError::ProviderHttp { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, SuiterError>;
