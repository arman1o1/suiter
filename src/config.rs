use std::collections::HashMap;
use std::fmt;
use std::time::Duration;

/// Per-provider connection settings (API key, custom base URL, extra headers).
#[derive(Clone, Default)]
pub struct ProviderConfig {
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub extra_headers: HashMap<String, String>,
}

impl ProviderConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.insert(name.into(), value.into());
        self
    }
}

/// Mask API keys in Debug output so secrets never leak into logs.
impl fmt::Debug for ProviderConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderConfig")
            .field("api_key", &self.api_key.as_ref().map(|_| "***REDACTED***"))
            .field("base_url", &self.base_url)
            .field("extra_headers_count", &self.extra_headers.len())
            .finish()
    }
}

/// Retry policy for transient network / 429 / 5xx responses.
#[derive(Debug, Clone)]
pub struct RetryConfig {
    /// Maximum number of retries after the initial attempt (0 disables retries).
    pub max_retries: usize,
    /// Initial exponential backoff delay.
    pub initial_backoff: Duration,
    /// Upper bound for backoff delay.
    pub max_backoff: Duration,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 2,
            initial_backoff: Duration::from_millis(150),
            max_backoff: Duration::from_secs(4),
        }
    }
}

/// Global client configuration controlling HTTP/2 pooling, timeouts, retries, and providers.
#[derive(Debug, Clone)]
pub struct ClientConfig {
    pub providers: HashMap<String, ProviderConfig>,
    pub default_timeout: Duration,
    pub connect_timeout: Duration,
    pub pool_max_idle_per_host: usize,
    pub pool_idle_timeout: Duration,
    pub retry: RetryConfig,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            providers: HashMap::new(),
            default_timeout: Duration::from_secs(60),
            connect_timeout: Duration::from_secs(10),
            pool_max_idle_per_host: 16,
            pool_idle_timeout: Duration::from_secs(90),
            retry: RetryConfig::default(),
        }
    }
}

impl ClientConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_provider(mut self, provider: impl Into<String>, config: ProviderConfig) -> Self {
        self.providers
            .insert(provider.into().to_ascii_lowercase(), config);
        self
    }

    pub fn with_default_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    pub fn with_retry(mut self, retry: RetryConfig) -> Self {
        self.retry = retry;
        self
    }

    pub fn provider(&self, name: &str) -> Option<&ProviderConfig> {
        self.providers.get(&name.to_ascii_lowercase())
    }
}

/// Metadata describing a built-in provider's defaults.
#[derive(Debug, Clone, Copy)]
pub struct ProviderInfo {
    pub name: &'static str,
    pub env_var: Option<&'static str>,
    pub fallback_env_var: Option<&'static str>,
    pub key_required: bool,
    pub default_base_url: &'static str,
    pub description: &'static str,
}

pub const SUPPORTED_PROVIDERS: &[ProviderInfo] = &[
    ProviderInfo {
        name: "openai",
        env_var: Some("OPENAI_API_KEY"),
        fallback_env_var: None,
        key_required: true,
        default_base_url: "https://api.openai.com/v1",
        description: "OpenAI Chat Completions API",
    },
    ProviderInfo {
        name: "anthropic",
        env_var: Some("ANTHROPIC_API_KEY"),
        fallback_env_var: None,
        key_required: true,
        default_base_url: "https://api.anthropic.com/v1",
        description: "Anthropic Messages API",
    },
    ProviderInfo {
        name: "gemini",
        env_var: Some("GEMINI_API_KEY"),
        fallback_env_var: Some("GOOGLE_API_KEY"),
        key_required: true,
        default_base_url: "https://generativelanguage.googleapis.com/v1beta",
        description: "Google Gemini generateContent API (with thoughtSignature preservation)",
    },
    ProviderInfo {
        name: "groq",
        env_var: Some("GROQ_API_KEY"),
        fallback_env_var: None,
        key_required: true,
        default_base_url: "https://api.groq.com/openai/v1",
        description: "Groq ultra-low-latency OpenAI-compatible API",
    },
    ProviderInfo {
        name: "ollama",
        env_var: Some("OLLAMA_API_KEY"),
        fallback_env_var: None,
        key_required: false,
        default_base_url: "http://127.0.0.1:11434/v1",
        description: "Local Ollama server (OpenAI-compatible endpoint)",
    },
    ProviderInfo {
        name: "openai-compat",
        env_var: Some("OPENAI_COMPAT_API_KEY"),
        fallback_env_var: None,
        key_required: false,
        default_base_url: "http://127.0.0.1:8000/v1",
        description:
            "Any OpenAI-compatible server (vLLM, DeepSeek, OpenRouter, Together, LM Studio)",
    },
];

/// Resolves an API key from explicit config first, then environment variable.
pub fn resolve_api_key(
    cfg: Option<&ProviderConfig>,
    env_var: &str,
    fallback_env_var: Option<&str>,
) -> Option<String> {
    if let Some(key) = cfg.and_then(|c| c.api_key.as_ref()) {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Ok(val) = std::env::var(env_var) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Some(alt) = fallback_env_var {
        if let Ok(val) = std::env::var(alt) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}
