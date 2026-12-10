# suiter

**Blazing-fast, zero-vendor-SDK Rust unified LLM client and CLI** inspired by [`andrewyng/aisuite`](https://github.com/andrewyng/aisuite).

`suiter` keeps `aisuite`'s simple `<provider>:<model>` ergonomics while eliminating Python cold-start overhead, heavy vendor SDK dependencies, synchronous blocking, and sequential tool loops.

## Why `suiter`?

| Bottleneck in Python `aisuite` | How `suiter` fixes it |
| :--- | :--- |
| Heavy vendor SDKs (`openai`, `anthropic`, `mistralai`, etc.) & install conflicts | **Zero vendor SDKs** – native wire adapters over one shared `reqwest` + `rustls` HTTP/2 pool |
| Synchronous sequential requests | **Full `tokio` async** with persistent HTTP/2 multiplexing and TCP keep-alive |
| Slow tail latency on a single provider | **Hedged multi-model racing (`client.race`)** – launches backup models after `hedge_delay` and cancels losers |
| Sequential `max_turns` tool execution | **Parallel tool dispatch** via `futures_util::future::join_all` with `reasoning_content` & Gemini `thoughtSignature` preservation |
| Missing latency & throughput metrics | Built-in **`Telemetry`** (`ttft_ms`, `total_ms`, `tokens_per_sec`, `attempts`, token `Usage`) |

## Supported Providers

| Provider | Model Syntax Example | Auth Env Var |
| :--- | :--- | :--- |
| OpenAI | `openai:gpt-6.2-sol` | `OPENAI_API_KEY` |
| Anthropic | `anthropic:claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| Google Gemini | `gemini:gemini-4-neon` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) |
| Groq | `groq:llama-3.3-70b-versatile` | `GROQ_API_KEY` |
| Ollama | `ollama:qwen4:35b-a3b` | *(optional)* `OLLAMA_API_KEY` |
| OpenAI-compatible (vLLM, DeepSeek, OpenRouter, LM Studio) | `openai-compat:deepseek-flash` | *(optional)* `OPENAI_COMPAT_API_KEY` |

## Installation

### Library

```bash
cargo add suiter
```

To omit the `clap` CLI binary when embedding `suiter` as a library:

```toml
[dependencies]
suiter = { version = "0.1", default-features = false }
```

### CLI

```bash
cargo install --path .
```

## Quickstart (Rust Library)

### 1. Unified `<provider>:<model>` Completion

```rust
use suiter::{ChatRequest, Client, Message};

#[tokio::main]
async fn main() -> suiter::Result<()> {
    let client = Client::new()?;

    for model in ["openai:gpt-6.2-sol", "anthropic:claude-sonnet-5-5", "gemini:gemini-4-neon"] {
        let req = ChatRequest::new(model, vec![
            Message::system("Answer in one sentence."),
            Message::user("Why is HTTP/2 faster than HTTP/1.1?"),
        ]);
        let resp = client.complete(&req).await?;
        println!(
            "[{}:{}] ({}ms TTFT, {}ms total): {}",
            resp.provider, resp.model, resp.telemetry.ttft_ms, resp.telemetry.total_ms, resp.text()
        );
    }
    Ok(())
}
```

### 2. Hedged Multi-Model Racing

Launch a primary model immediately; if it hasn't finished within `150ms`, race a backup model concurrently and return whichever responds first (automatically cancelling the slower in-flight request):

```rust
use std::time::Duration;
use suiter::{ChatRequest, Client, Message};

#[tokio::main]
async fn main() -> suiter::Result<()> {
    let client = Client::new()?;
    let req = ChatRequest::new("openai:gpt-6.2-sol", vec![Message::user("Summarize Rust ownership.")]);

    let winner = client
        .race(
            &req,
            &["openai:gpt-6.2-sol", "groq:llama-3.3-70b-versatile", "anthropic:claude-sonnet-5-5"],
            Duration::from_millis(150),
        )
        .await?;

    println!("Winner: {}:{} ({}ms)", winner.provider, winner.model, winner.telemetry.total_ms);
    println!("{}", winner.text());
    Ok(())
}
```

### 3. Parallel Multi-Turn Tool Calling (`max_turns`)

Multiple tool calls emitted in the same turn execute concurrently, and `reasoning_content` + Gemini `thoughtSignature` tokens are preserved across turns:

```rust
use serde_json::json;
use suiter::{ChatRequest, Client, FnTool, Message, ToolRegistry};

#[tokio::main]
async fn main() -> suiter::Result<()> {
    let client = Client::new()?;
    let mut registry = ToolRegistry::new();

    registry.register(FnTool::new(
        "get_weather",
        "Get current weather for a city",
        json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
        |args| async move {
            let city = args["city"].as_str().unwrap_or("unknown");
            Ok(json!({ "city": city, "temp_c": 24, "condition": "sunny" }))
        },
    ));

    let req = ChatRequest::new(
        "openai:gpt-6.2-sol",
        vec![Message::user("Compare the weather in Tokyo and Paris.")],
    );
    let resp = client.run_with_tools(&req, &registry, 4).await?;
    println!("{}", resp.text());
    Ok(())
}
```

### 4. Streaming SSE

```rust
use futures_util::StreamExt;
use suiter::{ChatRequest, Client, Message};

#[tokio::main]
async fn main() -> suiter::Result<()> {
    let client = Client::new()?;
    let req = ChatRequest::new("anthropic:claude-sonnet-5-5", vec![Message::user("Write a haiku.")]);
    let mut stream = client.stream(&req).await?;

    while let Some(chunk) = stream.next().await {
        print!("{}", chunk?.delta);
    }
    println!();
    Ok(())
}
```

## CLI Usage

```bash
# Check configured providers and env vars (never prints secret values)
suiter providers

# Stream a response with live TTFT/total latency telemetry
suiter chat -m openai:gpt-6.2-sol --stream --stats "Explain zero-copy parsing in 2 sentences."

# Race multiple models with a 150ms hedge delay
suiter race -m openai:gpt-6.2-sol -m groq:llama-3.3-70b-versatile --hedge-ms 150 "Give 3 Rust tips."

# Benchmark models side by side
suiter bench -m openai:gpt-6.2-sol -m anthropic:claude-sonnet-5-5 --runs 2 "Hello!"
```

## Architecture

- `src/client.rs`: Shared `reqwest` HTTP/2 connection pool, exponential-backoff retries with `Retry-After`, sequential failover, hedged `FuturesUnordered` racing, and multi-turn tool loop.
- `src/providers/`: Zero-SDK native adapters for OpenAI/Groq/Ollama/OpenAI-compatible (`openai.rs`), Anthropic Messages (`anthropic.rs`), and Google Gemini (`gemini.rs`).
- `src/sse.rs`: Chunk-boundary-safe incremental SSE parser.
- `src/tools.rs`: `AsyncTool` trait, `FnTool` closure helper, and concurrent `ToolRegistry`.
- `src/types.rs` & `src/error.rs`: Strongly typed `ModelSpec`, `ChatRequest`, `ChatResponse`, `Telemetry`, structured JSON parsing, and retryable `SuiterError`.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-features
```

## License

MIT – see [LICENSE](LICENSE).
