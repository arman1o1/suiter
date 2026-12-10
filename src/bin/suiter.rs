use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use std::io::{self, Write};
use std::time::{Duration, Instant};
use suiter::{
    ChatRequest, Client, ClientConfig, Message, ModelSpec, ProviderConfig, ResponseFormat,
    SUPPORTED_PROVIDERS,
};

#[derive(Parser)]
#[command(
    name = "suiter",
    version,
    about = "Blazing-fast unified LLM CLI with provider:model routing, hedged racing, and telemetry."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Send a chat completion request to a <provider>:<model>
    Chat {
        /// Model specifier in <provider>:<model> format (e.g. openai:gpt-6.2-sol)
        #[arg(short, long)]
        model: String,

        /// Optional system prompt
        #[arg(short, long)]
        system: Option<String>,

        /// Stream tokens as they arrive
        #[arg(long)]
        stream: bool,

        /// Request JSON object output
        #[arg(long)]
        json: bool,

        /// Sampling temperature [0.0, 2.0]
        #[arg(short, long)]
        temperature: Option<f32>,

        /// Maximum output tokens
        #[arg(long)]
        max_tokens: Option<u32>,

        /// Request timeout in milliseconds
        #[arg(long)]
        timeout_ms: Option<u64>,

        /// Override provider base URL
        #[arg(long)]
        base_url: Option<String>,

        /// Print latency and token telemetry to stderr
        #[arg(long)]
        stats: bool,

        /// Prompt text
        prompt: String,
    },

    /// Race multiple models with optional hedge delay and return the fastest response
    Race {
        /// Candidate <provider>:<model> targets (repeat -m for each candidate)
        #[arg(short, long, required = true)]
        model: Vec<String>,

        /// Optional system prompt
        #[arg(short, long)]
        system: Option<String>,

        /// Delay before launching each backup candidate (0 = launch all simultaneously)
        #[arg(long, default_value_t = 0)]
        hedge_ms: u64,

        /// Maximum output tokens
        #[arg(long)]
        max_tokens: Option<u32>,

        /// Request timeout in milliseconds
        #[arg(long)]
        timeout_ms: Option<u64>,

        /// Prompt text
        prompt: String,
    },

    /// Benchmark multiple models and print a latency / TPS comparison table
    Bench {
        /// One or more <provider>:<model> targets
        #[arg(short, long, required = true)]
        model: Vec<String>,

        /// Number of runs per model
        #[arg(long, default_value_t = 1)]
        runs: usize,

        /// Maximum output tokens
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,

        /// Request timeout in milliseconds
        #[arg(long)]
        timeout_ms: Option<u64>,

        /// Prompt text
        prompt: String,
    },

    /// List built-in providers, default endpoints, and whether API keys are set
    Providers,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    if let Err(err) = run(cli).await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> suiter::Result<()> {
    match cli.command {
        Commands::Providers => {
            println!(
                "{:<15} {:<24} {:<10} DEFAULT BASE URL",
                "PROVIDER", "ENV VAR", "KEY SET"
            );
            for p in SUPPORTED_PROVIDERS {
                let env_label = p.env_var.unwrap_or("(none)");
                let is_set = |var: &str| {
                    std::env::var(var)
                        .map(|v| !v.trim().is_empty())
                        .unwrap_or(false)
                };
                let has_key = p.env_var.map(&is_set).unwrap_or(false)
                    || p.fallback_env_var.map(&is_set).unwrap_or(false);
                let key_status = if has_key {
                    "yes"
                } else if p.key_required {
                    "no"
                } else {
                    "optional"
                };
                println!(
                    "{:<15} {:<24} {:<10} {}",
                    p.name, env_label, key_status, p.default_base_url
                );
            }
            Ok(())
        }

        Commands::Chat {
            model,
            system,
            stream,
            json,
            temperature,
            max_tokens,
            timeout_ms,
            base_url,
            stats,
            prompt,
        } => {
            let mut cfg = ClientConfig::new();
            if let Some(url) = base_url {
                let spec = ModelSpec::parse(&model)?;
                cfg = cfg.with_provider(spec.provider, ProviderConfig::new().with_base_url(url));
            }
            let client = Client::with_config(cfg)?;
            let mut messages = Vec::new();
            if let Some(sys) = system {
                messages.push(Message::system(sys));
            }
            messages.push(Message::user(prompt));

            let mut req = ChatRequest::new(model, messages);
            if let Some(t) = temperature {
                req = req.with_temperature(t);
            }
            if let Some(mt) = max_tokens {
                req = req.with_max_tokens(mt);
            }
            if let Some(ms) = timeout_ms {
                req = req.with_timeout_ms(ms);
            }
            if json {
                req = req.with_response_format(ResponseFormat::JsonObject);
            }

            if stream {
                let started = Instant::now();
                let mut ttft: Option<u64> = None;
                let mut s = client.stream(&req).await?;
                let mut stdout = io::stdout().lock();
                while let Some(chunk) = s.next().await {
                    let chunk = chunk?;
                    if ttft.is_none() && !chunk.delta.is_empty() {
                        ttft = Some(chunk.elapsed_ms);
                    }
                    if !chunk.delta.is_empty() {
                        let _ = write!(stdout, "{}", chunk.delta);
                        let _ = stdout.flush();
                    }
                }
                let _ = writeln!(stdout);
                if stats {
                    eprintln!(
                        "[suiter] ttft={}ms total={}ms",
                        ttft.unwrap_or(0),
                        started.elapsed().as_millis()
                    );
                }
            } else {
                let resp = client.complete(&req).await?;
                println!("{}", resp.text());
                if stats {
                    let tps = resp
                        .telemetry
                        .tokens_per_sec
                        .map(|v| format!("{v:.1} tok/s"))
                        .unwrap_or_else(|| "n/a".to_string());
                    eprintln!(
                        "[suiter] winner={}:{} ttft={}ms total={}ms tps={} attempts={}",
                        resp.provider,
                        resp.model,
                        resp.telemetry.ttft_ms,
                        resp.telemetry.total_ms,
                        tps,
                        resp.telemetry.attempts
                    );
                }
            }
            Ok(())
        }

        Commands::Race {
            model,
            system,
            hedge_ms,
            max_tokens,
            timeout_ms,
            prompt,
        } => {
            let client = Client::new()?;
            let mut messages = Vec::new();
            if let Some(sys) = system {
                messages.push(Message::system(sys));
            }
            messages.push(Message::user(prompt));

            let mut req = ChatRequest::new(model[0].clone(), messages);
            if let Some(mt) = max_tokens {
                req = req.with_max_tokens(mt);
            }
            if let Some(ms) = timeout_ms {
                req = req.with_timeout_ms(ms);
            }

            let refs: Vec<&str> = model.iter().map(String::as_str).collect();
            let resp = client
                .race(&req, &refs, Duration::from_millis(hedge_ms))
                .await?;
            println!("{}", resp.text());
            eprintln!(
                "[suiter race] winner={}:{} ttft={}ms total={}ms",
                resp.provider, resp.model, resp.telemetry.ttft_ms, resp.telemetry.total_ms
            );
            Ok(())
        }

        Commands::Bench {
            model,
            runs,
            max_tokens,
            timeout_ms,
            prompt,
        } => {
            let client = Client::new()?;
            let runs = runs.max(1);
            println!(
                "{:<34} {:>8} {:>10} {:>10} {:>10}",
                "MODEL", "STATUS", "TTFT(ms)", "TOTAL(ms)", "TOK/S"
            );
            for target in &model {
                for _ in 0..runs {
                    let mut req =
                        ChatRequest::new(target.clone(), vec![Message::user(prompt.clone())])
                            .with_max_tokens(max_tokens);
                    if let Some(ms) = timeout_ms {
                        req = req.with_timeout_ms(ms);
                    }
                    match client.complete(&req).await {
                        Ok(resp) => {
                            let tps = resp
                                .telemetry
                                .tokens_per_sec
                                .map(|v| format!("{v:.1}"))
                                .unwrap_or_else(|| "-".to_string());
                            println!(
                                "{:<34} {:>8} {:>10} {:>10} {:>10}",
                                target, "OK", resp.telemetry.ttft_ms, resp.telemetry.total_ms, tps
                            );
                        }
                        Err(err) => {
                            println!("{:<34} {:>8} {}", target, "ERR", err);
                        }
                    }
                }
            }
            Ok(())
        }
    }
}
