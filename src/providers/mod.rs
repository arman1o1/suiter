pub mod anthropic;
pub mod gemini;
pub mod openai;

use crate::config::ProviderConfig;
use crate::error::{Result, SuiterError};
use crate::sse::{SseEvent, SseParser};
use crate::types::{ChatRequest, ChatResponse, ModelSpec, StreamChunk};
use async_trait::async_trait;
use futures_core::Stream;
use futures_util::StreamExt;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, RETRY_AFTER};
use std::collections::VecDeque;
use std::pin::Pin;
use std::time::{Duration, Instant};

/// Boxed async stream of unified `StreamChunk` items.
pub type ChatStream = Pin<Box<dyn Stream<Item = Result<StreamChunk>> + Send>>;

/// Internal trait implemented by each native wire-protocol provider adapter.
#[async_trait]
pub trait ProviderAdapter: Send + Sync {
    async fn complete(
        &self,
        http: &reqwest::Client,
        spec: &ModelSpec,
        req: &ChatRequest,
        cfg: Option<&ProviderConfig>,
        timeout: Duration,
    ) -> Result<ChatResponse>;

    async fn stream(
        &self,
        http: &reqwest::Client,
        spec: &ModelSpec,
        req: &ChatRequest,
        cfg: Option<&ProviderConfig>,
        timeout: Duration,
    ) -> Result<ChatStream>;
}

/// Converts optional provider extra headers into a `reqwest::header::HeaderMap`.
pub(crate) fn build_extra_headers(cfg: Option<&ProviderConfig>) -> Result<HeaderMap> {
    let mut map = HeaderMap::new();
    if let Some(c) = cfg {
        for (k, v) in &c.extra_headers {
            let name = HeaderName::from_bytes(k.as_bytes()).map_err(|e| {
                SuiterError::InvalidRequest(format!("invalid header name `{k}`: {e}"))
            })?;
            let val = HeaderValue::from_str(v).map_err(|e| {
                SuiterError::InvalidRequest(format!("invalid header value for `{k}`: {e}"))
            })?;
            map.insert(name, val);
        }
    }
    Ok(map)
}

/// Extracts a `Retry-After` duration in seconds when present on a 429/503 response.
pub(crate) fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    let val = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(secs) = val.parse::<u64>() {
        return Some(Duration::from_secs(secs.min(60)));
    }
    None
}

/// Maps a non-2xx HTTP response into a structured `SuiterError::ProviderHttp`.
pub(crate) async fn handle_error_response(provider: &str, resp: reqwest::Response) -> SuiterError {
    let status = resp.status().as_u16();
    let retry_after = parse_retry_after(resp.headers());
    let body = resp.text().await.unwrap_or_default();
    let truncated = truncate_error_body(body, 600);
    SuiterError::ProviderHttp {
        provider: provider.to_string(),
        status,
        message: truncated,
        retry_after,
    }
}

/// Drives a byte stream through `SseParser` and yields parsed `StreamChunk` items
/// without dropping valid buffered chunks when a later event fails to parse.
pub(crate) fn sse_chat_stream<S, B, F>(
    provider: String,
    byte_stream: S,
    started: Instant,
    stop_on_done: bool,
    parse_event: F,
) -> ChatStream
where
    S: Stream<Item = std::result::Result<B, reqwest::Error>> + Unpin + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
    F: FnMut(Option<&str>, &str, u64) -> Result<Option<StreamChunk>> + Send + 'static,
{
    let stream = futures_util::stream::unfold(
        (
            byte_stream,
            SseParser::new(),
            VecDeque::<Result<StreamChunk>>::new(),
            false,
            parse_event,
        ),
        move |(mut bytes, mut parser, mut queue, mut done, mut parse_event)| {
            let provider = provider.clone();
            async move {
                loop {
                    if let Some(item) = queue.pop_front() {
                        return Some((item, (bytes, parser, queue, done, parse_event)));
                    }
                    if done {
                        return None;
                    }
                    match bytes.next().await {
                        Some(Ok(chunk)) => {
                            let elapsed_ms = started.elapsed().as_millis() as u64;
                            for ev in parser.push_bytes(chunk.as_ref()) {
                                if push_sse_event(
                                    &ev,
                                    elapsed_ms,
                                    stop_on_done,
                                    &mut parse_event,
                                    &mut queue,
                                ) {
                                    done = true;
                                    break;
                                }
                            }
                        }
                        Some(Err(e)) => {
                            done = true;
                            queue.push_back(Err(SuiterError::Network {
                                provider: provider.clone(),
                                source: e,
                            }));
                        }
                        None => {
                            done = true;
                            if let Some(ev) = parser.finish() {
                                let elapsed_ms = started.elapsed().as_millis() as u64;
                                push_sse_event(
                                    &ev,
                                    elapsed_ms,
                                    stop_on_done,
                                    &mut parse_event,
                                    &mut queue,
                                );
                            }
                        }
                    }
                }
            }
        },
    );

    Box::pin(stream)
}

fn push_sse_event<F>(
    ev: &SseEvent,
    elapsed_ms: u64,
    stop_on_done: bool,
    parse_event: &mut F,
    queue: &mut VecDeque<Result<StreamChunk>>,
) -> bool
where
    F: FnMut(Option<&str>, &str, u64) -> Result<Option<StreamChunk>>,
{
    if stop_on_done && ev.data.trim() == "[DONE]" {
        return true;
    }
    match parse_event(ev.event.as_deref(), &ev.data, elapsed_ms) {
        Ok(Some(sc)) => {
            queue.push_back(Ok(sc));
            false
        }
        Ok(None) => false,
        Err(e) => {
            queue.push_back(Err(e));
            true
        }
    }
}

/// Maps a `reqwest::Error` into `Timeout` or `Network`.
pub(crate) fn map_reqwest_error(
    provider: &str,
    err: reqwest::Error,
    timeout: Duration,
) -> SuiterError {
    if err.is_timeout() {
        SuiterError::Timeout {
            provider: provider.to_string(),
            timeout_ms: timeout.as_millis() as u64,
        }
    } else {
        SuiterError::Network {
            provider: provider.to_string(),
            source: err,
        }
    }
}

fn truncate_error_body(body: String, max_chars: usize) -> String {
    match body.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}…", &body[..idx]),
        None => body,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncates_multibyte_error_body_safely() {
        let body = "é".repeat(700);
        let out = truncate_error_body(body, 600);
        assert_eq!(out.chars().count(), 601);
        assert!(out.ends_with('…'));
    }

    #[test]
    fn push_sse_event_preserves_prior_chunks_before_error() {
        let mut queue = VecDeque::new();
        let mut parse_fn = |_ev: Option<&str>, data: &str, elapsed_ms: u64| {
            if data == "bad" {
                Err(SuiterError::Parse {
                    provider: "test".to_string(),
                    message: "bad chunk".to_string(),
                })
            } else {
                Ok(Some(StreamChunk {
                    delta: data.to_string(),
                    reasoning_delta: None,
                    finish_reason: None,
                    usage: None,
                    provider: "test".to_string(),
                    model: "m".to_string(),
                    elapsed_ms,
                }))
            }
        };

        let ok_ev = SseEvent {
            event: None,
            data: "hello".to_string(),
        };
        let bad_ev = SseEvent {
            event: None,
            data: "bad".to_string(),
        };
        assert!(!push_sse_event(&ok_ev, 1, true, &mut parse_fn, &mut queue));
        assert!(push_sse_event(&bad_ev, 2, true, &mut parse_fn, &mut queue));
        assert_eq!(queue.len(), 2);
        assert_eq!(queue.pop_front().unwrap().unwrap().delta, "hello");
        assert!(matches!(
            queue.pop_front().unwrap(),
            Err(SuiterError::Parse { .. })
        ));
    }
}
