//! # suiter
//!
//! A blazing-fast, zero-vendor-SDK Rust reimagining of `aisuite`:
//!
//! - Unified `<provider>:<model>` routing (`openai`, `anthropic`, `gemini`, `groq`, `ollama`, `openai-compat`)
//! - Persistent HTTP/2 + `rustls` connection pooling
//! - Native async SSE streaming with live TTFT / TPS telemetry
//! - Hedged multi-model racing & automatic failover
//! - Parallel multi-turn tool execution with `reasoning_content` & `thought_signature` preservation

pub mod client;
pub mod config;
pub mod error;
pub mod providers;
pub mod sse;
pub mod tools;
pub mod types;

pub use client::Client;
pub use config::{ClientConfig, ProviderConfig, ProviderInfo, RetryConfig, SUPPORTED_PROVIDERS};
pub use error::{Result, SuiterError};
pub use providers::ChatStream;
pub use tools::{AsyncTool, FnTool, ToolRegistry};
pub use types::{
    ChatRequest, ChatResponse, Message, ModelSpec, ResponseFormat, Role, StreamChunk, Telemetry,
    ToolCall, ToolDefinition, Usage,
};
