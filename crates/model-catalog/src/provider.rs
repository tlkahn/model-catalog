//! The [`Provider`] trait and its shared normalized output type.

use async_trait::async_trait;

/// Normalized intermediate representation of a model as returned by a provider,
/// before pricing overlay and final-schema conversion are applied.
#[derive(Debug, Clone, PartialEq)]
pub struct RawModel {
    pub id: String,
    pub label: Option<String>,
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub capabilities: Vec<String>,
}

/// Errors a [`Provider`] may produce while fetching or parsing models.
///
/// Not `Clone`: wraps `reqwest::Error` and `serde_json::Error`, neither of
/// which is `Clone`.
#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("HTTP request to {provider} failed: {source}")]
    Http {
        provider: &'static str,
        source: reqwest::Error,
    },
    #[error("failed to deserialize {provider} response: {source}")]
    Deserialize {
        provider: &'static str,
        source: serde_json::Error,
    },
    #[error("missing API key for provider {provider}")]
    MissingApiKey { provider: &'static str },
}

/// A live provider that can fetch its catalog of models.
#[async_trait]
pub trait Provider: Send + Sync {
    /// Stable identifier for this provider (e.g. `"anthropic"`).
    fn id(&self) -> &'static str;

    /// Fetch and parse the provider's models using the given HTTP client.
    async fn fetch_models(&self, client: &reqwest::Client) -> Result<Vec<RawModel>, ProviderError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;

    struct MockProvider;

    #[async_trait]
    impl Provider for MockProvider {
        fn id(&self) -> &'static str {
            "mock"
        }

        async fn fetch_models(
            &self,
            _client: &reqwest::Client,
        ) -> Result<Vec<RawModel>, ProviderError> {
            Ok(vec![
                RawModel {
                    id: "alpha".to_string(),
                    label: Some("Alpha".to_string()),
                    context_window: Some(100_000),
                    max_output_tokens: Some(4_096),
                    capabilities: vec!["vision".to_string()],
                },
                RawModel {
                    id: "beta".to_string(),
                    label: None,
                    context_window: None,
                    max_output_tokens: None,
                    capabilities: vec![],
                },
            ])
        }
    }

    #[tokio::test]
    async fn mock_provider_returns_parsed_rawmodels() {
        let client = reqwest::Client::new();
        let provider = MockProvider;
        assert_eq!(provider.id(), "mock");

        let models = provider.fetch_models(&client).await.unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "alpha");
        assert_eq!(models[0].label, Some("Alpha".to_string()));
        assert_eq!(models[0].context_window, Some(100_000));
        assert_eq!(models[0].max_output_tokens, Some(4_096));
        assert_eq!(models[0].capabilities, vec!["vision".to_string()]);
    }

    #[test]
    fn provider_error_variants_display() {
        let err = ProviderError::MissingApiKey {
            provider: "anthropic",
        };
        assert!(err.to_string().contains("anthropic"));
    }
}
