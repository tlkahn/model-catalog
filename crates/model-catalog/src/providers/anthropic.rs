//! Anthropic provider implementation.

use crate::provider::{Provider, ProviderError, RawModel};
use async_trait::async_trait;

const ANTHROPIC_MODELS_URL: &str = "https://api.anthropic.com/v1/models";
const ANTHROPIC_VERSION: &str = "2023-06-01";

mod api_types {
    #[derive(serde::Deserialize)]
    pub struct ModelsResponse {
        pub data: Vec<ApiModel>,
    }

    #[derive(serde::Deserialize)]
    pub struct ApiModel {
        pub id: String,
        #[serde(default)]
        pub display_name: Option<String>,
        #[serde(default)]
        pub max_input_tokens: Option<u64>,
        #[serde(default)]
        pub max_tokens: Option<u64>,
        #[serde(default)]
        pub capabilities: Option<Capabilities>,
    }

    #[derive(serde::Deserialize)]
    pub struct Capabilities {
        #[serde(default)]
        pub image_input: Option<Supported>,
    }

    #[derive(serde::Deserialize)]
    pub struct Supported {
        #[serde(default)]
        pub supported: bool,
    }
}

/// Derive the [`RawModel`] capability list from an Anthropic capabilities object.
fn capabilities_of(caps: &Option<api_types::Capabilities>) -> Vec<String> {
    let mut out = Vec::new();
    let has_vision = caps
        .as_ref()
        .and_then(|c| c.image_input.as_ref())
        .map(|i| i.supported)
        .unwrap_or(false);
    if has_vision {
        out.push("vision".to_string());
    }
    out
}

/// Parse a raw Anthropic `/v1/models` response body into [`RawModel`]s.
///
/// This is the unit-test seam: tests feed fixture bytes here directly, with no
/// HTTP involved.
pub fn parse_models(bytes: &[u8]) -> Result<Vec<RawModel>, ProviderError> {
    let response: api_types::ModelsResponse =
        serde_json::from_slice(bytes).map_err(|source| ProviderError::Deserialize {
            provider: "anthropic",
            source,
        })?;

    let models = response
        .data
        .into_iter()
        .filter_map(|m| {
            // Skip models without a display_name per the Anthropic spec.
            let label = m.display_name?;
            Some(RawModel {
                id: m.id,
                label: Some(label),
                context_window: m.max_input_tokens,
                max_output_tokens: m.max_tokens,
                capabilities: capabilities_of(&m.capabilities),
            })
        })
        .collect();

    Ok(models)
}

/// The live Anthropic provider.
pub struct AnthropicProvider {
    api_key: String,
}

impl AnthropicProvider {
    pub fn new(api_key: String) -> Self {
        Self { api_key }
    }
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn id(&self) -> &'static str {
        "anthropic"
    }

    async fn fetch_models(&self, client: &reqwest::Client) -> Result<Vec<RawModel>, ProviderError> {
        let bytes = client
            .get(ANTHROPIC_MODELS_URL)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .send()
            .await
            .map_err(|source| ProviderError::Http {
                provider: "anthropic",
                source,
            })?
            .bytes()
            .await
            .map_err(|source| ProviderError::Http {
                provider: "anthropic",
                source,
            })?;

        parse_models(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_bytes() -> Vec<u8> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/anthropic_models.json");
        std::fs::read(path).unwrap()
    }

    #[test]
    fn parses_anthropic_fixture_into_rawmodels() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        let opus = models
            .iter()
            .find(|m| m.id == "claude-opus-4-1-20250805")
            .expect("opus model present");
        assert_eq!(opus.label, Some("Claude Opus 4.1".to_string()));
        assert_eq!(opus.context_window, Some(200_000));
        assert_eq!(opus.max_output_tokens, Some(32_000));
    }

    #[test]
    fn maps_image_input_capability_to_vision() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        let opus = models
            .iter()
            .find(|m| m.id == "claude-opus-4-1-20250805")
            .expect("opus model present");
        assert_eq!(opus.capabilities, vec!["vision".to_string()]);

        let haiku = models
            .iter()
            .find(|m| m.id == "claude-haiku-4-20250514")
            .expect("haiku model present");
        assert!(!haiku.capabilities.contains(&"vision".to_string()));
    }

    #[test]
    fn skips_models_without_display_name() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        assert_eq!(models.len(), 2);
        assert!(models
            .iter()
            .all(|m| m.id != "claude-internal-preview-20240101"));
    }

    /// Live integration test against the real Anthropic API. Ignored by default;
    /// requires `ANTHROPIC_API_KEY` to be set. Run with `--ignored`.
    #[tokio::test]
    #[ignore]
    async fn live_anthropic_fetch_models() {
        let api_key = std::env::var("ANTHROPIC_API_KEY")
            .expect("ANTHROPIC_API_KEY must be set for the live test");
        let provider = AnthropicProvider::new(api_key);
        let client = reqwest::Client::new();
        let models = provider.fetch_models(&client).await.unwrap();
        assert!(!models.is_empty());
    }
}
