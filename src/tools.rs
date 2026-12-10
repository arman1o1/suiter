use crate::error::{Result, SuiterError};
use crate::types::{Message, ToolCall, ToolDefinition};
use async_trait::async_trait;
use futures_util::future::join_all;
use serde_json::Value;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// Trait for async tools that can be executed concurrently during multi-turn tool calling.
#[async_trait]
pub trait AsyncTool: Send + Sync {
    fn definition(&self) -> ToolDefinition;
    async fn call(&self, args: Value) -> Result<Value>;
}

type BoxedToolFn =
    Arc<dyn Fn(Value) -> Pin<Box<dyn Future<Output = Result<Value>> + Send>> + Send + Sync>;

/// Closure-backed `AsyncTool` for ergonomic inline registration.
pub struct FnTool {
    def: ToolDefinition,
    func: BoxedToolFn,
}

impl FnTool {
    pub fn new<F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
        func: F,
    ) -> Self
    where
        F: Fn(Value) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Value>> + Send + 'static,
    {
        Self {
            def: ToolDefinition::new(name, description, parameters),
            func: Arc::new(move |args| Box::pin(func(args))),
        }
    }
}

#[async_trait]
impl AsyncTool for FnTool {
    fn definition(&self) -> ToolDefinition {
        self.def.clone()
    }

    async fn call(&self, args: Value) -> Result<Value> {
        (self.func)(args).await
    }
}

/// Thread-safe registry of tools that can be dispatched in parallel within a single turn.
#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn AsyncTool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<T: AsyncTool + 'static>(&mut self, tool: T) -> &mut Self {
        let name = tool.definition().name;
        self.tools.insert(name, Arc::new(tool));
        self
    }

    pub fn definitions(&self) -> Vec<ToolDefinition> {
        let mut defs: Vec<ToolDefinition> = self.tools.values().map(|t| t.definition()).collect();
        defs.sort_by(|a, b| a.name.cmp(&b.name));
        defs
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Executes all requested tool calls concurrently and returns `Role::Tool` messages
    /// in the exact order requested by the model.
    pub async fn execute_parallel(&self, calls: &[ToolCall]) -> Result<Vec<Message>> {
        let futures = calls.iter().map(|tc| {
            let tool = self.tools.get(&tc.name).cloned();
            let tc = tc.clone();
            async move {
                let Some(tool) = tool else {
                    return Err(SuiterError::Tool(format!(
                        "model requested unknown tool `{}`",
                        tc.name
                    )));
                };
                let output = tool.call(tc.arguments).await?;
                let content = match output {
                    Value::String(s) => s,
                    other => other.to_string(),
                };
                Ok(Message::tool_result(tc.id, tc.name, content))
            }
        });

        let results = join_all(futures).await;
        results.into_iter().collect()
    }
}
