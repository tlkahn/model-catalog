//! `model-catalog` CLI: query live provider APIs and write a canonical
//! `models.json`. See `model-catalog generate --help` for usage.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context};
use async_trait::async_trait;
use clap::{Parser, Subcommand};
use model_catalog::catalog::generate_catalog;
use model_catalog::provider::{Provider, ProviderError, RawModel};
use model_catalog::providers::{anthropic, google, ollama, openai};
use model_catalog::schema::Catalog;
use tracing::Level;
use tracing_subscriber::EnvFilter;

/// Environment variable that, when set, makes `generate` build fixture-backed
/// providers (reading recorded JSON via each provider's `parse_models`) instead
/// of live HTTP providers. Test-only seam; intentionally undocumented in `--help`.
const FIXTURE_DIR_ENV: &str = "MODEL_CATALOG_FIXTURE_DIR";

/// The full set of provider ids, used as the default (unfiltered) set.
const ALL_PROVIDERS: &[&str] = &["anthropic", "openai", "google", "ollama"];

/// Top-level CLI.
#[derive(Parser)]
#[command(name = "model-catalog", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Query providers and write the canonical catalog JSON.
    Generate(GenerateArgs),
}

#[derive(clap::Args)]
struct GenerateArgs {
    /// Output file path.
    #[arg(short, long, default_value = "models.json")]
    output: PathBuf,

    /// Comma-separated provider filter; `all` (default) queries every provider.
    #[arg(long, value_delimiter = ',', default_value = "all")]
    provider: Vec<String>,

    /// Pricing overlay path.
    #[arg(long, default_value = "./pricing.json")]
    pricing: PathBuf,

    /// Base URL for the Ollama provider.
    #[arg(long, default_value = ollama::DEFAULT_OLLAMA_URL)]
    ollama_url: String,

    /// Enable debug logging.
    #[arg(short, long)]
    verbose: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Generate(args) => generate(args).await,
    }
}

/// Initialize tracing once, writing to stderr so stdout / `models.json` stay clean.
fn init_tracing(verbose: bool) {
    let level = if verbose { Level::DEBUG } else { Level::INFO };
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(level.to_string().to_lowercase()));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}

/// Resolve the `--provider` argument into an optional filter.
///
/// The sentinel `all` (the default) means "no filter" → `None`. Any explicit
/// list (which never contains `all`) is returned as `Some`.
fn resolve_filter(provider_arg: &[String]) -> Option<Vec<String>> {
    if provider_arg.iter().any(|p| p == "all") {
        None
    } else {
        Some(provider_arg.to_vec())
    }
}

/// The effective set of provider ids to construct, given the filter.
fn effective_set(filter: Option<&[String]>) -> Vec<String> {
    match filter {
        Some(list) => list.to_vec(),
        None => ALL_PROVIDERS.iter().map(|s| s.to_string()).collect(),
    }
}

/// A fixture-backed provider: serves recorded bytes through the real
/// `parse_models` for its provider, with no network access.
struct FixtureProvider {
    id: &'static str,
    parse: ParseFn,
    bytes: Vec<u8>,
}

#[async_trait]
impl Provider for FixtureProvider {
    fn id(&self) -> &'static str {
        self.id
    }

    async fn fetch_models(
        &self,
        _client: &reqwest::Client,
    ) -> Result<Vec<RawModel>, ProviderError> {
        (self.parse)(&self.bytes)
    }
}

/// A provider's `parse_models` function signature.
type ParseFn = fn(&[u8]) -> Result<Vec<RawModel>, ProviderError>;

/// Static mapping of provider id → (canonical id, fixture filename, `parse_models`).
fn fixture_spec(id: &str) -> Option<(&'static str, &'static str, ParseFn)> {
    match id {
        "anthropic" => Some((
            "anthropic",
            "anthropic_models.json",
            anthropic::parse_models,
        )),
        "openai" => Some(("openai", "openai_models.json", openai::parse_models)),
        "google" => Some(("google", "google_models.json", google::parse_models)),
        "ollama" => Some(("ollama", "ollama_tags.json", ollama::parse_models)),
        _ => None,
    }
}

/// Build fixture-backed providers for the effective set, reading from `dir`.
/// A provider whose fixture file is missing is simply skipped.
fn build_fixture_providers(dir: &Path, set: &[String]) -> Vec<Box<dyn Provider>> {
    let mut providers: Vec<Box<dyn Provider>> = Vec::new();
    for id in set {
        let Some((static_id, file, parse)) = fixture_spec(id) else {
            tracing::warn!(provider = %id, "unknown provider id; skipping");
            continue;
        };
        let path = dir.join(file);
        match std::fs::read(&path) {
            Ok(bytes) => providers.push(Box::new(FixtureProvider {
                id: static_id,
                parse,
                bytes,
            })),
            Err(e) => {
                tracing::warn!(provider = %id, path = %path.display(), error = %e, "fixture missing; skipping");
            }
        }
    }
    providers
}

/// Try to build a keyed (API-key-bearing) provider.
///
/// Returns `Ok(Some(_))` when the key is present, `Ok(None)` to skip with a
/// warning when the key is absent and the provider was not explicitly named,
/// and `Err` when the key is absent but the provider was explicitly requested.
fn try_build_keyed(
    id: &str,
    env_var: &str,
    explicitly_named: bool,
    ctor: impl FnOnce(String) -> Box<dyn Provider>,
) -> anyhow::Result<Option<Box<dyn Provider>>> {
    match std::env::var(env_var) {
        Ok(key) if !key.is_empty() => Ok(Some(ctor(key))),
        _ => {
            if explicitly_named {
                Err(anyhow!(
                    "missing {env_var} for explicitly requested provider '{id}'"
                ))
            } else {
                tracing::warn!(provider = %id, env = %env_var, "API key missing; skipping provider");
                Ok(None)
            }
        }
    }
}

/// Build live providers from environment API keys for the effective set.
fn build_live_providers(
    args: &GenerateArgs,
    filter: Option<&[String]>,
    set: &[String],
) -> anyhow::Result<Vec<Box<dyn Provider>>> {
    let mut providers: Vec<Box<dyn Provider>> = Vec::new();
    let explicitly = |id: &str| filter.is_some_and(|f| f.iter().any(|p| p == id));

    for id in set {
        match id.as_str() {
            "anthropic" => {
                if let Some(p) = try_build_keyed(
                    "anthropic",
                    "ANTHROPIC_API_KEY",
                    explicitly("anthropic"),
                    |k| Box::new(anthropic::AnthropicProvider::new(k)),
                )? {
                    providers.push(p);
                }
            }
            "openai" => {
                if let Some(p) =
                    try_build_keyed("openai", "OPENAI_API_KEY", explicitly("openai"), |k| {
                        Box::new(openai::OpenAiProvider::new(k))
                    })?
                {
                    providers.push(p);
                }
            }
            "google" => {
                if let Some(p) =
                    try_build_keyed("google", "GOOGLE_API_KEY", explicitly("google"), |k| {
                        Box::new(google::GoogleProvider::new(k))
                    })?
                {
                    providers.push(p);
                }
            }
            "ollama" => {
                // No API key; unreachable Ollama yields an empty (non-fatal) result.
                providers.push(Box::new(ollama::OllamaProvider::new(
                    args.ollama_url.clone(),
                )));
            }
            other => {
                tracing::warn!(provider = %other, "unknown provider id; skipping");
            }
        }
    }
    Ok(providers)
}

/// Build the provider set: fixture-backed when the seam env var is set,
/// otherwise live providers from environment keys.
fn build_providers(
    args: &GenerateArgs,
    filter: Option<&[String]>,
) -> anyhow::Result<Vec<Box<dyn Provider>>> {
    let set = effective_set(filter);
    if let Ok(dir) = std::env::var(FIXTURE_DIR_ENV) {
        Ok(build_fixture_providers(Path::new(&dir), &set))
    } else {
        build_live_providers(args, filter, &set)
    }
}

/// Serialize and write the catalog to `path` (pretty JSON).
fn write_catalog(path: &Path, catalog: &Catalog) -> anyhow::Result<()> {
    let json = serde_json::to_string_pretty(catalog).context("serialize catalog")?;
    std::fs::write(path, json).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

async fn generate(args: GenerateArgs) -> anyhow::Result<()> {
    init_tracing(args.verbose);

    let filter = resolve_filter(&args.provider);

    let overlay = model_catalog::pricing::load_pricing(&args.pricing)
        .with_context(|| format!("load pricing overlay {}", args.pricing.display()))?;

    let providers = build_providers(&args, filter.as_deref())?;

    let client = reqwest::Client::new();
    let now = chrono::Utc::now();

    let catalog = generate_catalog(&providers, &overlay, filter.as_deref(), &client, now)
        .await
        .context("generate catalog")?;

    // Treat a catalog with no models at all as a failure: e.g. a default run
    // where every keyed provider was skipped for a missing key and Ollama was
    // unreachable. A real provider with models keeps this branch from firing.
    if catalog.providers.values().all(|p| p.models.is_empty()) {
        return Err(anyhow!(
            "no providers produced any models (check API keys or --provider selection)"
        ));
    }

    write_catalog(&args.output, &catalog)?;
    tracing::info!(path = %args.output.display(), "wrote catalog");
    Ok(())
}
