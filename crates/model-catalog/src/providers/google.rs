//! Google (Generative Language API) provider implementation.

use crate::provider::{Provider, ProviderError, RawModel};
use async_trait::async_trait;

const GOOGLE_MODELS_URL: &str = "https://generativelanguage.googleapis.com/v1beta/models";

mod api_types {
    #[derive(serde::Deserialize)]
    pub struct ModelsResponse {
        #[serde(default)]
        pub models: Vec<ApiModel>,
    }

    /// Unknown fields (e.g. `description`) are dropped by serde's default
    /// unknown-field handling.
    #[derive(serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    pub struct ApiModel {
        pub name: String,
        #[serde(default)]
        pub display_name: Option<String>,
        #[serde(default)]
        pub input_token_limit: Option<u64>,
        #[serde(default)]
        pub output_token_limit: Option<u64>,
        #[serde(default)]
        pub supported_generation_methods: Vec<String>,
    }
}

/// Derive the [`RawModel`] capability list from a Google model's
/// `supportedGenerationMethods`. A model that supports `generateContent` is a
/// chat model.
fn capabilities_of(methods: &[String]) -> Vec<String> {
    if methods.iter().any(|s| s == "generateContent") {
        vec!["chat".to_string()]
    } else {
        vec![]
    }
}

/// Parse a raw Google models response body into [`RawModel`]s.
///
/// This is the unit-test seam: tests feed fixture bytes here directly, with no
/// HTTP involved.
pub fn parse_models(bytes: &[u8]) -> Result<Vec<RawModel>, ProviderError> {
    let response: api_types::ModelsResponse =
        serde_json::from_slice(bytes).map_err(|source| ProviderError::Deserialize {
            provider: "google",
            source,
        })?;

    let models = response
        .models
        .into_iter()
        .map(|m| {
            // Google ids are namespaced as `models/<id>`; strip the prefix.
            let id = m
                .name
                .strip_prefix("models/")
                .unwrap_or(&m.name)
                .to_string();
            RawModel {
                id,
                label: m.display_name,
                context_window: m.input_token_limit,
                max_output_tokens: m.output_token_limit,
                capabilities: capabilities_of(&m.supported_generation_methods),
            }
        })
        .collect();

    Ok(models)
}

/// The live Google provider.
pub struct GoogleProvider {
    api_key: String,
}

impl GoogleProvider {
    pub fn new(api_key: String) -> Self {
        Self { api_key }
    }
}

#[async_trait]
impl Provider for GoogleProvider {
    fn id(&self) -> &'static str {
        "google"
    }

    async fn fetch_models(&self, client: &reqwest::Client) -> Result<Vec<RawModel>, ProviderError> {
        let bytes = client
            .get(GOOGLE_MODELS_URL)
            .query(&[("key", &self.api_key)])
            .send()
            .await
            .map_err(|source| ProviderError::Http {
                provider: "google",
                source,
            })?
            .bytes()
            .await
            .map_err(|source| ProviderError::Http {
                provider: "google",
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
            .join("../../tests/fixtures/google_models.json");
        std::fs::read(path).unwrap()
    }

    #[test]
    fn parses_google_fixture_into_rawmodels() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        assert_eq!(models.len(), 3);

        let pro = models
            .iter()
            .find(|m| m.id == "gemini-2.5-pro")
            .expect("gemini-2.5-pro present");
        assert_eq!(pro.label, Some("Gemini 2.5 Pro".to_string()));
        assert_eq!(pro.context_window, Some(1_048_576));
        assert_eq!(pro.max_output_tokens, Some(65_536));
    }

    #[test]
    fn maps_generate_content_to_chat() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        let pro = models
            .iter()
            .find(|m| m.id == "gemini-2.5-pro")
            .expect("gemini-2.5-pro present");
        assert_eq!(pro.capabilities, vec!["chat".to_string()]);

        let embedding = models
            .iter()
            .find(|m| m.id == "embedding-001")
            .expect("embedding-001 present");
        assert!(!embedding.capabilities.contains(&"chat".to_string()));
    }

    #[test]
    fn strips_models_prefix_from_id() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        assert!(models.iter().any(|m| m.id == "gemini-2.5-pro"));
        assert!(models.iter().all(|m| !m.id.starts_with("models/")));
    }

    /// Live integration test against the real Google API. Ignored by default;
    /// requires `GOOGLE_API_KEY` to be set. Run with `--ignored`.
    #[tokio::test]
    #[ignore]
    async fn live_google_fetch_models() {
        let api_key =
            std::env::var("GOOGLE_API_KEY").expect("GOOGLE_API_KEY must be set for the live test");
        let provider = GoogleProvider::new(api_key);
        let client = reqwest::Client::new();
        let models = provider.fetch_models(&client).await.unwrap();
        assert!(!models.is_empty());
    }
}
