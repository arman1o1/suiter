use crate::config::ClientConfig;
use crate::error::{Result, SuiterError};
use crate::providers::anthropic::AnthropicAdapter;
use crate::providers::gemini::GeminiAdapter;
use crate::providers::openai::OpenAiCompatAdapter;
use crate::providers::{ChatStream, ProviderAdapter};
use crate::tools::ToolRegistry;
use crate::types::{ChatRequest, ChatResponse, ModelSpec};
use futures_util::stream::FuturesUnordered;
use futures_util::StreamExt;
use std::time::Duration;

/// High-performance, HTTP/2-pooled unified LLM client.
///
/// Build once and clone cheaply (`reqwest::Client` is internally `Arc`-backed)
/// to reuse TLS sessions and HTTP/2 multiplexed connections across requests.
#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    config: ClientConfig,
}

impl Client {
    /// Creates a new `Client` with default HTTP/2 pooling and environment-variable API keys.
    pub fn new() -> Result<Self> {
        Self::with_config(ClientConfig::default())
    }

    /// Creates a new `Client` with explicit `ClientConfig`.
    pub fn with_config(config: ClientConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(config.connect_timeout)
            .pool_max_idle_per_host(config.pool_max_idle_per_host)
            .pool_idle_timeout(config.pool_idle_timeout)
            .tcp_keepalive(Duration::from_secs(30))
            .build()
            .map_err(|e| SuiterError::Network {
                provider: "client".to_string(),
                source: e,
            })?;
        Ok(Self { http, config })
    }

    /// Returns the active client configuration.
    pub fn config(&self) -> &ClientConfig {
        &self.config
    }

    /// Sends a chat completion request to `<provider>:<model>` with automatic retry on transient errors.
    pub async fn complete(&self, req: &ChatRequest) -> Result<ChatResponse> {
        let spec = req.validate()?;
        let timeout = req
            .timeout_ms
            .map(Duration::from_millis)
            .unwrap_or(self.config.default_timeout);
        let max_attempts = self.config.retry.max_retries.saturating_add(1);
        let mut backoff = self.config.retry.initial_backoff;

        let mut last_err = None;
        for attempt in 1..=max_attempts {
            match self.dispatch_complete(&spec, req, timeout).await {
                Ok(mut resp) => {
                    resp.telemetry.attempts = attempt;
                    return Ok(resp);
                }
                Err(err) => {
                    let retryable = err.is_retryable() && attempt < max_attempts;
                    if !retryable {
                        return Err(err);
                    }
                    let sleep_dur = err
                        .retry_after()
                        .unwrap_or(backoff)
                        .min(self.config.retry.max_backoff);
                    last_err = Some(err);
                    tokio::time::sleep(sleep_dur).await;
                    backoff = (backoff * 2).min(self.config.retry.max_backoff);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| {
            SuiterError::InvalidRequest("unexpected retry loop termination".to_string())
        }))
    }

    /// Streams incremental chunks from `<provider>:<model>` over native SSE.
    pub async fn stream(&self, req: &ChatRequest) -> Result<ChatStream> {
        let spec = req.validate()?;
        let timeout = req
            .timeout_ms
            .map(Duration::from_millis)
            .unwrap_or(self.config.default_timeout);
        let cfg = self.config.provider(&spec.provider);
        let adapter = resolve_adapter(&spec.provider)?;
        adapter.stream(&self.http, &spec, req, cfg, timeout).await
    }

    /// Tries the primary model in `req.model`, then sequentially fails over to `fallback_models`
    /// if a candidate errors.
    pub async fn complete_with_fallback(
        &self,
        req: &ChatRequest,
        fallback_models: &[&str],
    ) -> Result<ChatResponse> {
        let mut candidates = Vec::with_capacity(1 + fallback_models.len());
        candidates.push(req.model.clone());
        for m in fallback_models {
            candidates.push((*m).to_string());
        }

        let mut total_attempts = 0usize;
        let mut last_err: Option<SuiterError> = None;

        for model in candidates {
            let mut candidate_req = req.clone();
            candidate_req.model = model;
            total_attempts += 1;
            match self.complete(&candidate_req).await {
                Ok(mut resp) => {
                    resp.telemetry.attempts = total_attempts;
                    return Ok(resp);
                }
                Err(err) => {
                    last_err = Some(err);
                }
            }
        }

        Err(SuiterError::AllCandidatesFailed {
            attempts: total_attempts,
            last_error: Box::new(last_err.unwrap_or_else(|| {
                SuiterError::InvalidRequest("no candidate models provided".to_string())
            })),
        })
    }

    /// Hedged multi-model racing: launches candidate `0` immediately, and if it has not yet
    /// succeeded after `hedge_delay`, launches candidate `1`, `2`, etc. concurrently.
    ///
    /// When `hedge_delay` is `Duration::ZERO`, all candidates race simultaneously.
    /// Returns the first successful response and immediately cancels slower in-flight requests.
    pub async fn race(
        &self,
        base_req: &ChatRequest,
        models: &[&str],
        hedge_delay: Duration,
    ) -> Result<ChatResponse> {
        if models.is_empty() {
            return Err(SuiterError::InvalidRequest(
                "race requires at least one candidate model".to_string(),
            ));
        }

        // Validate all candidate specs and shared request bounds upfront so obvious errors fail immediately.
        for m in models {
            ModelSpec::parse(m)?;
        }
        let mut check_req = base_req.clone();
        check_req.model = models[0].to_string();
        check_req.validate()?;

        let mut in_flight = FuturesUnordered::new();
        let mut next_idx = 0usize;
        let mut last_err: Option<SuiterError> = None;
        let mut completed_failures = 0usize;

        // Launch the first candidate immediately.
        in_flight.push(self.spawn_candidate(base_req.clone(), models[0].to_string()));
        next_idx += 1;

        // If hedge_delay is zero, launch every candidate immediately.
        if hedge_delay.is_zero() {
            while next_idx < models.len() {
                in_flight
                    .push(self.spawn_candidate(base_req.clone(), models[next_idx].to_string()));
                next_idx += 1;
            }
        }

        loop {
            if next_idx < models.len() {
                tokio::select! {
                    maybe_res = in_flight.next() => {
                        match maybe_res {
                            Some(Ok(resp)) => return Ok(resp),
                            Some(Err(e)) => {
                                completed_failures += 1;
                                last_err = Some(e);
                                // Immediate hedge launch on failure without waiting for hedge_delay.
                                in_flight.push(self.spawn_candidate(
                                    base_req.clone(),
                                    models[next_idx].to_string(),
                                ));
                                next_idx += 1;
                            }
                            None => break,
                        }
                    }
                    _ = tokio::time::sleep(hedge_delay) => {
                        in_flight.push(self.spawn_candidate(
                            base_req.clone(),
                            models[next_idx].to_string(),
                        ));
                        next_idx += 1;
                    }
                }
            } else {
                match in_flight.next().await {
                    Some(Ok(resp)) => return Ok(resp),
                    Some(Err(e)) => {
                        completed_failures += 1;
                        last_err = Some(e);
                    }
                    None => break,
                }
            }
        }

        Err(SuiterError::AllCandidatesFailed {
            attempts: completed_failures,
            last_error: Box::new(last_err.unwrap_or_else(|| {
                SuiterError::InvalidRequest("race completed with no results".to_string())
            })),
        })
    }

    /// Executes an automated multi-turn tool-calling loop with **parallel** tool execution
    /// within each turn, preserving `reasoning_content`, `thought_signature`, and full
    /// `intermediate_messages`.
    pub async fn run_with_tools(
        &self,
        req: &ChatRequest,
        registry: &ToolRegistry,
        max_turns: usize,
    ) -> Result<ChatResponse> {
        if max_turns == 0 {
            return Err(SuiterError::InvalidRequest(
                "max_turns must be at least 1".to_string(),
            ));
        }

        let mut working_req = req.clone();
        if working_req.tools.is_empty() && !registry.is_empty() {
            working_req.tools = registry.definitions();
        }

        let mut trace = Vec::new();
        for turn in 0..max_turns {
            let mut resp = self.complete(&working_req).await?;
            if resp.message.tool_calls.is_empty() {
                resp.intermediate_messages = trace;
                return Ok(resp);
            }
            if turn + 1 == max_turns {
                break;
            }

            let tool_results = registry.execute_parallel(&resp.message.tool_calls).await?;
            trace.push(resp.message.clone());
            working_req.messages.push(resp.message);
            for tool_msg in tool_results {
                trace.push(tool_msg.clone());
                working_req.messages.push(tool_msg);
            }
        }

        Err(SuiterError::Tool(format!(
            "exceeded max_turns ({max_turns}) without reaching a final assistant response"
        )))
    }

    async fn dispatch_complete(
        &self,
        spec: &ModelSpec,
        req: &ChatRequest,
        timeout: Duration,
    ) -> Result<ChatResponse> {
        let cfg = self.config.provider(&spec.provider);
        let adapter = resolve_adapter(&spec.provider)?;
        adapter.complete(&self.http, spec, req, cfg, timeout).await
    }

    fn spawn_candidate(
        &self,
        mut req: ChatRequest,
        model: String,
    ) -> impl std::future::Future<Output = Result<ChatResponse>> + '_ {
        req.model = model;
        async move { self.complete(&req).await }
    }
}

fn resolve_adapter(provider: &str) -> Result<Box<dyn ProviderAdapter>> {
    match provider {
        "openai" => Ok(Box::new(OpenAiCompatAdapter::OPENAI)),
        "groq" => Ok(Box::new(OpenAiCompatAdapter::GROQ)),
        "ollama" => Ok(Box::new(OpenAiCompatAdapter::OLLAMA)),
        "openai-compat" => Ok(Box::new(OpenAiCompatAdapter::OPENAI_COMPAT)),
        "anthropic" => Ok(Box::new(AnthropicAdapter)),
        "gemini" | "google" => Ok(Box::new(GeminiAdapter)),
        other => Err(SuiterError::UnsupportedProvider(other.to_string())),
    }
}
