use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use suiter::{
    ChatRequest, Client, ClientConfig, FnTool, Message, ProviderConfig, ResponseFormat,
    RetryConfig, SuiterError, ToolRegistry,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Spawns a minimal local HTTP/1.1 mock server and returns its base URL (`http://127.0.0.1:<port>`).
async fn spawn_mock_server<F, Fut>(handler: F) -> String
where
    F: Fn(String, String) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = (u16, &'static str, String)> + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handler = Arc::new(handler);

    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let h = handler.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_length = 0usize;

                loop {
                    let Ok(n) = socket.read(&mut tmp).await else {
                        return;
                    };
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let headers_str = String::from_utf8_lossy(&buf[..pos]);
                            for line in headers_str.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.eq_ignore_ascii_case("content-length") {
                                        content_length = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(end) = header_end {
                        if buf.len() >= end + content_length {
                            break;
                        }
                    }
                }

                let end = header_end.unwrap_or(buf.len());
                let head = String::from_utf8_lossy(&buf[..end]).to_string();
                let body = String::from_utf8_lossy(&buf[end..]).to_string();
                let (status, content_type, resp_body) = h(head, body).await;
                let reason = match status {
                    200 => "OK",
                    429 => "Too Many Requests",
                    500 => "Internal Server Error",
                    _ => "Status",
                };
                let http_resp = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                let _ = socket.write_all(http_resp.as_bytes()).await;
            });
        }
    });

    format!("http://{addr}")
}

#[tokio::test]
async fn openai_complete_and_structured_json() {
    let base = spawn_mock_server(|head, body| async move {
        let lower_head = head.to_ascii_lowercase();
        assert!(head.starts_with("POST /chat/completions "));
        assert!(lower_head.contains("authorization: bearer test-key"));
        let req_json: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            req_json.get("response_format"),
            Some(&json!({"type": "json_object"}))
        );
        let resp = json!({
            "id": "chatcmpl-123",
            "model": "gpt-6.2-sol",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "```json\n{\"city\":\"Indore\",\"temp_c\":28}\n```"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 18,
                "total_tokens": 30
            }
        })
        .to_string();
        (200, "application/json", resp)
    })
    .await;

    let cfg = ClientConfig::new().with_provider(
        "openai",
        ProviderConfig::new()
            .with_api_key("test-key")
            .with_base_url(base),
    );
    let client = Client::with_config(cfg).unwrap();
    let req = ChatRequest::new("openai:gpt-6.2-sol", vec![Message::user("Weather?")])
        .with_response_format(ResponseFormat::JsonObject);

    let resp = client.complete(&req).await.unwrap();
    assert_eq!(resp.provider, "openai");
    assert_eq!(resp.usage.as_ref().unwrap().total_tokens, 30);

    #[derive(Deserialize)]
    struct Weather {
        city: String,
        temp_c: i32,
    }
    let parsed: Weather = resp.parse_json().unwrap();
    assert_eq!(parsed.city, "Indore");
    assert_eq!(parsed.temp_c, 28);
}

#[tokio::test]
async fn anthropic_complete_and_sse_stream() {
    let base = spawn_mock_server(|head, body| async move {
        let lower_head = head.to_ascii_lowercase();
        assert!(head.starts_with("POST /messages "));
        assert!(lower_head.contains("x-api-key: test-anth-key"));
        assert!(lower_head.contains("anthropic-version: 2023-06-01"));
        let req_json: Value = serde_json::from_str(&body).unwrap_or_default();
        assert_eq!(req_json.get("system").and_then(Value::as_str), Some("Be brief"));
        assert_eq!(req_json.get("max_tokens").and_then(Value::as_u64), Some(4096));
        if req_json.get("stream").and_then(Value::as_bool) == Some(true) {
            let sse = concat!(
                "event: content_block_delta\n",
                "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello \"}}\n\n",
                "event: content_block_delta\n",
                "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Rust!\"}}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n"
            )
            .to_string();
            (200, "text/event-stream", sse)
        } else {
            let resp = json!({
                "id": "msg_01",
                "model": "claude-sonnet-5-5",
                "content": [
                    {"type": "thinking", "thinking": "quick check"},
                    {"type": "text", "text": "Anthropic OK"}
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5}
            })
            .to_string();
            (200, "application/json", resp)
        }
    })
    .await;

    let cfg = ClientConfig::new().with_provider(
        "anthropic",
        ProviderConfig::new()
            .with_api_key("test-anth-key")
            .with_base_url(base),
    );
    let client = Client::with_config(cfg).unwrap();
    let req = ChatRequest::new(
        "anthropic:claude-sonnet-5-5",
        vec![Message::system("Be brief"), Message::user("Hi")],
    );

    let resp = client.complete(&req).await.unwrap();
    assert_eq!(resp.text(), "Anthropic OK");
    assert_eq!(
        resp.message.reasoning_content.as_deref(),
        Some("quick check")
    );

    let mut stream = client.stream(&req).await.unwrap();
    let mut collected = String::new();
    let mut finish = None;
    while let Some(chunk) = stream.next().await {
        let c = chunk.unwrap();
        collected.push_str(&c.delta);
        if c.finish_reason.is_some() {
            finish = c.finish_reason;
        }
    }
    assert_eq!(collected, "Hello Rust!");
    assert_eq!(finish.as_deref(), Some("end_turn"));
}

#[tokio::test]
async fn gemini_preserves_thought_signature_across_tool_turns() {
    let seen_signature = Arc::new(AtomicUsize::new(0));
    let seen_clone = seen_signature.clone();

    let base = spawn_mock_server(move |head, body| {
        let seen = seen_clone.clone();
        async move {
            let lower_head = head.to_ascii_lowercase();
            assert!(head.starts_with("POST /models/gemini-4-neon:generateContent "));
            assert!(lower_head.contains("x-goog-api-key: test-gem-key"));
            let req_json: Value = serde_json::from_str(&body).unwrap();
            let contents = req_json.get("contents").and_then(Value::as_array).unwrap();
            let has_sig = contents.iter().any(|c| {
                c.get("role").and_then(Value::as_str) == Some("model")
                    && c.get("parts")
                        .and_then(Value::as_array)
                        .map(|parts| {
                            parts.iter().any(|p| {
                                p.get("thoughtSignature").and_then(Value::as_str)
                                    == Some("sig_abc_123")
                            })
                        })
                        .unwrap_or(false)
            });
            if has_sig {
                seen.fetch_add(1, Ordering::SeqCst);
                let final_resp = json!({
                    "modelVersion": "gemini-4-neon",
                    "candidates": [{
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Weather in Tokyo is 22C."}]
                        },
                        "finishReason": "STOP"
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 20,
                        "candidatesTokenCount": 8,
                        "totalTokenCount": 28
                    }
                })
                .to_string();
                (200, "application/json", final_resp)
            } else {
                let tool_resp = json!({
                    "modelVersion": "gemini-4-neon",
                    "candidates": [{
                        "content": {
                            "role": "model",
                            "parts": [{
                                "functionCall": {
                                    "name": "get_weather",
                                    "args": {"city": "Tokyo"}
                                },
                                "thoughtSignature": "sig_abc_123"
                            }]
                        },
                        "finishReason": "STOP"
                    }]
                })
                .to_string();
                (200, "application/json", tool_resp)
            }
        }
    })
    .await;

    let cfg = ClientConfig::new().with_provider(
        "gemini",
        ProviderConfig::new()
            .with_api_key("test-gem-key")
            .with_base_url(base),
    );
    let client = Client::with_config(cfg).unwrap();

    let mut registry = ToolRegistry::new();
    registry.register(FnTool::new(
        "get_weather",
        "Get city temperature",
        json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        |args| async move {
            let city = args["city"].as_str().unwrap_or("unknown");
            Ok(json!({"city": city, "temp_c": 22}))
        },
    ));

    let req = ChatRequest::new(
        "gemini:gemini-4-neon",
        vec![Message::user("What is the weather in Tokyo?")],
    );
    let resp = client.run_with_tools(&req, &registry, 3).await.unwrap();
    assert_eq!(resp.text(), "Weather in Tokyo is 22C.");
    assert_eq!(seen_signature.load(Ordering::SeqCst), 1);
    assert_eq!(resp.intermediate_messages.len(), 2);
}

#[tokio::test]
async fn parallel_tool_execution_runs_concurrently() {
    let turn_counter = Arc::new(AtomicUsize::new(0));
    let tc = turn_counter.clone();

    let base = spawn_mock_server(move |_head, _body| {
        let tc = tc.clone();
        async move {
            let turn = tc.fetch_add(1, Ordering::SeqCst);
            if turn == 0 {
                let resp = json!({
                    "id": "cmpl-tool",
                    "model": "gpt-6.2-sol",
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "slow_tool", "arguments": "{\"n\":1}"}},
                                {"id": "c2", "type": "function", "function": {"name": "slow_tool", "arguments": "{\"n\":2}"}},
                                {"id": "c3", "type": "function", "function": {"name": "slow_tool", "arguments": "{\"n\":3}"}}
                            ]
                        },
                        "finish_reason": "tool_calls"
                    }]
                })
                .to_string();
                (200, "application/json", resp)
            } else {
                let resp = json!({
                    "id": "cmpl-done",
                    "model": "gpt-6.2-sol",
                    "choices": [{
                        "message": {"role": "assistant", "content": "All 3 tools done"},
                        "finish_reason": "stop"
                    }]
                })
                .to_string();
                (200, "application/json", resp)
            }
        }
    })
    .await;

    let cfg = ClientConfig::new().with_provider(
        "openai",
        ProviderConfig::new()
            .with_api_key("test-key")
            .with_base_url(base),
    );
    let client = Client::with_config(cfg).unwrap();

    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));
    let in_flight_clone = in_flight.clone();
    let max_concurrent_clone = max_concurrent.clone();

    let mut registry = ToolRegistry::new();
    registry.register(FnTool::new(
        "slow_tool",
        "Sleeps 120ms and returns n*2",
        json!({"type": "object", "properties": {"n": {"type": "integer"}}}),
        move |args| {
            let active = in_flight_clone.clone();
            let peak = max_concurrent_clone.clone();
            async move {
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(120)).await;
                active.fetch_sub(1, Ordering::SeqCst);
                let n = args["n"].as_i64().unwrap_or(0);
                Ok(json!({"doubled": n * 2}))
            }
        },
    ));

    let started = Instant::now();
    let req = ChatRequest::new("openai:gpt-6.2-sol", vec![Message::user("Run 3 tools")]);
    let resp = client.run_with_tools(&req, &registry, 3).await.unwrap();
    let elapsed = started.elapsed();

    assert_eq!(resp.text(), "All 3 tools done");
    assert_eq!(resp.intermediate_messages.len(), 4); // 1 assistant + 3 tool results
    assert_eq!(max_concurrent.load(Ordering::SeqCst), 3);
    // Sequential would take >= 360ms; parallel should finish well under 320ms.
    assert!(
        elapsed < Duration::from_millis(320),
        "expected parallel tool execution (<320ms), got {elapsed:?}"
    );
}

#[tokio::test]
async fn hedged_race_picks_fastest_provider() {
    let slow_base = spawn_mock_server(|_head, _body| async {
        tokio::time::sleep(Duration::from_millis(450)).await;
        let resp = json!({
            "id": "slow",
            "model": "slow-model",
            "choices": [{"message": {"role": "assistant", "content": "from slow"}, "finish_reason": "stop"}]
        })
        .to_string();
        (200, "application/json", resp)
    })
    .await;

    let fast_base = spawn_mock_server(|_head, _body| async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        let resp = json!({
            "id": "fast",
            "model": "fast-model",
            "choices": [{"message": {"role": "assistant", "content": "from fast"}, "finish_reason": "stop"}]
        })
        .to_string();
        (200, "application/json", resp)
    })
    .await;

    let cfg = ClientConfig::new()
        .with_provider(
            "openai",
            ProviderConfig::new()
                .with_api_key("k1")
                .with_base_url(slow_base),
        )
        .with_provider(
            "groq",
            ProviderConfig::new()
                .with_api_key("k2")
                .with_base_url(fast_base),
        );
    let client = Client::with_config(cfg).unwrap();
    let req = ChatRequest::new("openai:slow-model", vec![Message::user("hi")]);

    let winner = client
        .race(
            &req,
            &["openai:slow-model", "groq:fast-model"],
            Duration::from_millis(50),
        )
        .await
        .unwrap();

    assert_eq!(winner.provider, "groq");
    assert_eq!(winner.text(), "from fast");
}

#[tokio::test]
async fn retry_on_500_and_fallback_on_failure() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_clone = attempts.clone();

    let flaky_base = spawn_mock_server(move |_head, _body| {
        let a = attempts_clone.clone();
        async move {
            let n = a.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                (500, "text/plain", "temporary overload".to_string())
            } else {
                let resp = json!({
                    "id": "ok-after-retry",
                    "model": "gpt-6.2-sol",
                    "choices": [{"message": {"role": "assistant", "content": "recovered"}, "finish_reason": "stop"}]
                })
                .to_string();
                (200, "application/json", resp)
            }
        }
    })
    .await;

    let cfg = ClientConfig::new()
        .with_retry(RetryConfig {
            max_retries: 2,
            initial_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(50),
        })
        .with_provider(
            "openai",
            ProviderConfig::new()
                .with_api_key("k1")
                .with_base_url(flaky_base),
        );
    let client = Client::with_config(cfg).unwrap();
    let req = ChatRequest::new("openai:gpt-6.2-sol", vec![Message::user("hi")]);

    let resp = client.complete(&req).await.unwrap();
    assert_eq!(resp.text(), "recovered");
    assert_eq!(resp.telemetry.attempts, 2);

    // Unsupported provider should fail cleanly without retrying.
    let bad_req = ChatRequest::new("unknown:model", vec![Message::user("hi")]);
    let err = client.complete(&bad_req).await.unwrap_err();
    assert!(matches!(err, SuiterError::UnsupportedProvider(_)));
}

#[tokio::test]
async fn openai_sse_streaming_and_fallback_chain() {
    let sse_base = spawn_mock_server(|_head, _body| async {
        let sse = concat!(
            "data: {\"id\":\"1\",\"model\":\"gpt-6.2-sol\",\"choices\":[{\"delta\":{\"content\":\"Fast \"}}]}\n\n",
            "data: {\"id\":\"1\",\"model\":\"gpt-6.2-sol\",\"choices\":[{\"delta\":{\"content\":\"Rust\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        )
        .to_string();
        (200, "text/event-stream", sse)
    })
    .await;

    let fail_base =
        spawn_mock_server(|_head, _body| async { (500, "text/plain", "down".to_string()) }).await;

    let ok_base = spawn_mock_server(|_head, _body| async {
        let resp = json!({
            "id": "ok-fb",
            "model": "llama-3.3-70b-versatile",
            "choices": [{"message": {"role": "assistant", "content": "fallback ok"}, "finish_reason": "stop"}]
        })
        .to_string();
        (200, "application/json", resp)
    })
    .await;

    let cfg = ClientConfig::new()
        .with_retry(RetryConfig {
            max_retries: 0,
            initial_backoff: Duration::from_millis(5),
            max_backoff: Duration::from_millis(10),
        })
        .with_provider(
            "openai",
            ProviderConfig::new()
                .with_api_key("k1")
                .with_base_url(sse_base),
        )
        .with_provider(
            "openai-compat",
            ProviderConfig::new()
                .with_api_key("k2")
                .with_base_url(fail_base),
        )
        .with_provider(
            "groq",
            ProviderConfig::new()
                .with_api_key("k3")
                .with_base_url(ok_base),
        );

    // Ensure Debug output redacts API keys
    let dbg_str = format!("{cfg:?}");
    assert!(!dbg_str.contains("k1"));
    assert!(dbg_str.contains("REDACTED"));

    let client = Client::with_config(cfg).unwrap();

    // OpenAI SSE streaming
    let s_req = ChatRequest::new("openai:gpt-6.2-sol", vec![Message::user("stream")]);
    let mut stream = client.stream(&s_req).await.unwrap();
    let mut out = String::new();
    while let Some(chunk) = stream.next().await {
        out.push_str(&chunk.unwrap().delta);
    }
    assert_eq!(out, "Fast Rust");

    // Sequential fallback: openai-compat fails -> groq succeeds
    let fb_req = ChatRequest::new("openai-compat:primary", vec![Message::user("hi")]);
    let fb_resp = client
        .complete_with_fallback(&fb_req, &["groq:llama-3.3-70b-versatile"])
        .await
        .unwrap();
    assert_eq!(fb_resp.provider, "groq");
    assert_eq!(fb_resp.text(), "fallback ok");
    assert_eq!(fb_resp.telemetry.attempts, 2);
}

#[tokio::test]
async fn run_with_tools_enforces_max_turns() {
    let model_calls = Arc::new(AtomicUsize::new(0));
    let model_calls_clone = model_calls.clone();

    let base = spawn_mock_server(move |_head, _body| {
        let calls = model_calls_clone.clone();
        async move {
            calls.fetch_add(1, Ordering::SeqCst);
            let resp = json!({
                "id": "loop",
                "model": "gpt-6.2-sol",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
                        ]
                    },
                    "finish_reason": "tool_calls"
                }]
            })
            .to_string();
            (200, "application/json", resp)
        }
    })
    .await;

    let cfg = ClientConfig::new().with_provider(
        "openai",
        ProviderConfig::new().with_api_key("k1").with_base_url(base),
    );
    let client = Client::with_config(cfg).unwrap();
    let tool_calls = Arc::new(AtomicUsize::new(0));
    let tool_calls_clone = tool_calls.clone();
    let mut registry = ToolRegistry::new();
    registry.register(FnTool::new(
        "ping",
        "Returns pong",
        json!({"type": "object"}),
        move |_| {
            let calls = tool_calls_clone.clone();
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(json!({"ok": true}))
            }
        },
    ));

    let req = ChatRequest::new("openai:gpt-6.2-sol", vec![Message::user("loop")]);
    let err = client.run_with_tools(&req, &registry, 2).await.unwrap_err();
    assert!(matches!(err, SuiterError::Tool(_)));
    assert_eq!(model_calls.load(Ordering::SeqCst), 2);
    assert_eq!(tool_calls.load(Ordering::SeqCst), 1);
}
