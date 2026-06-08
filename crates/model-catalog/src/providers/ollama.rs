//! Ollama (local) provider implementation.

use crate::provider::{Provider, ProviderError, RawModel};
use async_trait::async_trait;

/// Path component appended to the configured base URL for the tags endpoint.
const OLLAMA_TAGS_PATH: &str = "/api/tags";

/// Default base URL for a locally running Ollama daemon. Exposed so the CLI's
/// `--ollama-url` default can reference a single source of truth.
pub const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434";

mod api_types {
    #[derive(serde::Deserialize)]
    pub struct TagsResponse {
        #[serde(default)]
        pub models: Vec<ApiModel>,
    }

    /// Unknown fields (`model`, `size`, `digest`, `details`, …) are dropped by
    /// serde's default unknown-field handling.
    #[derive(serde::Deserialize)]
    pub struct ApiModel {
        pub name: String,
    }
}

/// Parse a raw Ollama `/api/tags` response body into [`RawModel`]s.
///
/// This is the unit-test seam: tests feed fixture bytes here directly, with no
/// HTTP involved. Ollama exposes no display name, context window, output limit,
/// capabilities, or pricing — only model tags — so every field other than the
/// id (and the id-echoing label) is `None`/empty.
pub fn parse_models(bytes: &[u8]) -> Result<Vec<RawModel>, ProviderError> {
    let response: api_types::TagsResponse =
        serde_json::from_slice(bytes).map_err(|source| ProviderError::Deserialize {
            provider: "ollama",
            source,
        })?;

    let models = response
        .models
        .into_iter()
        .map(|m| RawModel {
            id: m.name.clone(),
            label: Some(m.name),
            context_window: None,
            max_output_tokens: None,
            capabilities: vec![],
        })
        .collect();

    Ok(models)
}

/// The live Ollama provider. Unlike the cloud providers it takes a configurable
/// base URL rather than an API key.
pub struct OllamaProvider {
    base_url: String,
}

impl OllamaProvider {
    pub fn new(base_url: String) -> Self {
        Self { base_url }
    }

    /// Build the full tags endpoint URL, tolerating a trailing slash on the
    /// configured base URL.
    fn tags_url(&self) -> String {
        format!(
            "{}{}",
            self.base_url.trim_end_matches('/'),
            OLLAMA_TAGS_PATH
        )
    }
}

#[async_trait]
impl Provider for OllamaProvider {
    fn id(&self) -> &'static str {
        "ollama"
    }

    async fn fetch_models(&self, client: &reqwest::Client) -> Result<Vec<RawModel>, ProviderError> {
        let url = self.tags_url();

        // Transport-level failures (connection refused, DNS, timeout) mean
        // Ollama simply isn't running locally — that is non-fatal per the
        // design: warn and contribute zero models rather than aborting the run.
        let response = match client.get(&url).send().await {
            Ok(resp) => resp,
            Err(err) => {
                tracing::warn!(
                    provider = "ollama",
                    url = %url,
                    error = %err,
                    "Ollama unreachable; skipping (returning empty model list)"
                );
                return Ok(Vec::new());
            }
        };

        let bytes = match response.bytes().await {
            Ok(b) => b,
            Err(err) => {
                tracing::warn!(
                    provider = "ollama",
                    url = %url,
                    error = %err,
                    "failed reading Ollama response body; skipping"
                );
                return Ok(Vec::new());
            }
        };

        // A reachable-but-broken Ollama (malformed JSON) is a real bug and
        // surfaces as ProviderError::Deserialize, distinct from "not running".
        parse_models(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_bytes() -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/ollama_tags.json");
        std::fs::read(path).unwrap()
    }

    #[test]
    fn parses_ollama_fixture_into_rawmodels() {
        let models = parse_models(&fixture_bytes()).unwrap();
        assert_eq!(models.len(), 3);

        let m = models
            .iter()
            .find(|m| m.id == "llama3.2:latest")
            .expect("llama3.2:latest present");
        assert_eq!(m.label, Some("llama3.2:latest".to_string()));
        assert_eq!(m.context_window, None);
        assert_eq!(m.max_output_tokens, None);
        assert_eq!(m.capabilities, Vec::<String>::new());
    }

    #[test]
    fn ollama_ids_use_name_field_verbatim() {
        let models = parse_models(&fixture_bytes()).unwrap();
        let ids: std::collections::BTreeSet<String> = models.iter().map(|m| m.id.clone()).collect();
        let expected: std::collections::BTreeSet<String> = [
            "llama3.2:latest",
            "qwen2.5-coder:7b",
            "nomic-embed-text:latest",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(ids, expected);
    }

    #[test]
    fn ollama_models_have_no_capabilities() {
        let models = parse_models(&fixture_bytes()).unwrap();
        for m in &models {
            assert!(m.capabilities.is_empty(), "{} carried capabilities", m.id);
        }
    }

    #[test]
    fn ollama_rawmodels_carry_no_pricing_signal() {
        // Ollama exposes no commercial/sizing metadata; documenting the
        // "no pricing ever" contract at the provider boundary.
        let models = parse_models(&fixture_bytes()).unwrap();
        for m in &models {
            assert_eq!(m.context_window, None, "{} carried context_window", m.id);
            assert_eq!(
                m.max_output_tokens, None,
                "{} carried max_output_tokens",
                m.id
            );
        }
    }

    #[tokio::test]
    async fn unreachable_ollama_returns_empty_vec_not_error() {
        // Port 1 is non-privileged to dial and reliably has nothing listening,
        // so the connection is refused immediately (no timeout needed).
        let provider = OllamaProvider::new("http://127.0.0.1:1".to_string());
        let client = reqwest::Client::new();
        let result = provider.fetch_models(&client).await;
        assert_eq!(result.unwrap(), Vec::<RawModel>::new());
    }

    /// Live integration test against a real local Ollama daemon. Ignored by
    /// default; run with `--ignored` when Ollama is running locally.
    #[tokio::test]
    #[ignore]
    async fn live_ollama_fetch_models() {
        let provider = OllamaProvider::new(DEFAULT_OLLAMA_URL.to_string());
        let client = reqwest::Client::new();
        // A live host may legitimately have zero models, so only assert Ok.
        let result = provider.fetch_models(&client).await;
        assert!(result.is_ok());
    }
}
