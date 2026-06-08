//! OpenAI provider implementation.

use crate::provider::{Provider, ProviderError, RawModel};
use async_trait::async_trait;

const OPENAI_MODELS_URL: &str = "https://api.openai.com/v1/models";

mod api_types {
    #[derive(serde::Deserialize)]
    pub struct ModelsResponse {
        pub data: Vec<ApiModel>,
    }

    /// Only `id` is required; OpenAI's other fields (`object`, `created`,
    /// `owned_by`) are dropped by serde's default unknown-field handling.
    #[derive(serde::Deserialize)]
    pub struct ApiModel {
        pub id: String,
    }
}

/// Best-effort, static lookup of context-window sizes for well-known OpenAI
/// models. OpenAI's `/v1/models` endpoint does not report context windows, so
/// these values are hardcoded; they may be overridden by later layers. A
/// `&[(&str, u64)]` slice is used over a `HashMap` because it is
/// const-evaluable, has zero init cost, needs no extra dependency, and the list
/// is tiny.
const KNOWN_OPENAI_MODELS: &[(&str, u64)] = &[
    ("gpt-4o", 128_000),
    ("gpt-4o-mini", 128_000),
    ("gpt-4-turbo", 128_000),
    ("gpt-4", 8_192),
    ("gpt-3.5-turbo", 16_385),
    ("o1", 200_000),
    ("o1-mini", 128_000),
];

/// Look up a known context window for an OpenAI model id, or `None` if the model
/// is not in [`KNOWN_OPENAI_MODELS`].
fn known_context_window(id: &str) -> Option<u64> {
    KNOWN_OPENAI_MODELS
        .iter()
        .find(|(name, _)| *name == id)
        .map(|(_, ctx)| *ctx)
}

/// Parse a raw OpenAI `/v1/models` response body into [`RawModel`]s.
///
/// This is the unit-test seam: tests feed fixture bytes here directly, with no
/// HTTP involved.
///
/// OpenAI's `/v1/models` endpoint returns neither a display name nor context
/// window nor capability metadata. So:
/// - `label` echoes the model `id` (the API has no display name, and the final
///   schema requires a usable label).
/// - `context_window` is filled best-effort from [`KNOWN_OPENAI_MODELS`];
///   unknown ids get `None`.
/// - `max_output_tokens` and `capabilities` are always `None`/empty here.
pub fn parse_models(bytes: &[u8]) -> Result<Vec<RawModel>, ProviderError> {
    let response: api_types::ModelsResponse =
        serde_json::from_slice(bytes).map_err(|source| ProviderError::Deserialize {
            provider: "openai",
            source,
        })?;

    let models = response
        .data
        .into_iter()
        .map(|m| RawModel {
            context_window: known_context_window(&m.id),
            id: m.id.clone(),
            label: Some(m.id),
            max_output_tokens: None,
            capabilities: vec![],
        })
        .collect();

    Ok(models)
}

/// The live OpenAI provider.
pub struct OpenAiProvider {
    api_key: String,
}

impl OpenAiProvider {
    pub fn new(api_key: String) -> Self {
        Self { api_key }
    }
}

#[async_trait]
impl Provider for OpenAiProvider {
    fn id(&self) -> &'static str {
        "openai"
    }

    async fn fetch_models(&self, client: &reqwest::Client) -> Result<Vec<RawModel>, ProviderError> {
        let bytes = client
            .get(OPENAI_MODELS_URL)
            .bearer_auth(&self.api_key)
            .send()
            .await
            .map_err(|source| ProviderError::Http {
                provider: "openai",
                source,
            })?
            .bytes()
            .await
            .map_err(|source| ProviderError::Http {
                provider: "openai",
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
            .join("../../tests/fixtures/openai_models.json");
        std::fs::read(path).unwrap()
    }

    #[test]
    fn parses_openai_fixture_into_rawmodels() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        // OpenAI does NOT skip any models — every entry maps 1:1.
        assert_eq!(models.len(), 3);

        let m = models
            .iter()
            .find(|m| m.id == "gpt-4o")
            .expect("gpt-4o present");
        assert_eq!(m.id, "gpt-4o");
        // OpenAI exposes no display name, so label echoes the id.
        assert_eq!(m.label, Some("gpt-4o".to_string()));
        assert_eq!(m.max_output_tokens, None);
        assert_eq!(m.capabilities, Vec::<String>::new());
    }

    #[test]
    fn known_model_gets_context_window() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        let m = models
            .iter()
            .find(|m| m.id == "gpt-4o")
            .expect("gpt-4o present");
        assert_eq!(m.context_window, Some(128_000));

        let mini = models
            .iter()
            .find(|m| m.id == "gpt-4o-mini")
            .expect("gpt-4o-mini present");
        assert_eq!(mini.context_window, Some(128_000));
    }

    #[test]
    fn unknown_model_gets_none_context_window() {
        let bytes = fixture_bytes();
        let models = parse_models(&bytes).unwrap();

        let m = models
            .iter()
            .find(|m| m.id == "some-future-unknown-model")
            .expect("unknown model present");
        assert_eq!(m.context_window, None);
    }

    /// Live integration test against the real OpenAI API. Ignored by default;
    /// requires `OPENAI_API_KEY` to be set. Run with `--ignored`.
    #[tokio::test]
    #[ignore]
    async fn live_openai_fetch_models() {
        let api_key =
            std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY must be set for the live test");
        let provider = OpenAiProvider::new(api_key);
        let client = reqwest::Client::new();
        let models = provider.fetch_models(&client).await.unwrap();
        assert!(!models.is_empty());
    }
}
