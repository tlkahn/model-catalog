//! Catalog orchestrator: query providers, map their `RawModel`s to schema
//! `ModelEntry`s, apply the pricing overlay, and assemble the final [`Catalog`].

use crate::pricing::PricingOverlay;
use crate::provider::{Provider, RawModel};
use crate::schema::{Catalog, ModelEntry, ProviderCatalog};
use chrono::{DateTime, SecondsFormat, Utc};
use std::collections::BTreeMap;

/// Errors produced by the orchestrator itself (as opposed to per-provider
/// failures, which are non-fatal and merely logged).
#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    /// No provider produced results: every provider either failed or was
    /// filtered out, leaving an empty catalog.
    #[error("no providers produced any results")]
    AllProvidersFailed,
}

/// Convert a single [`RawModel`] into a schema [`ModelEntry`], resolving the
/// `RawModel`'s optionals against the non-optional schema fields and attaching
/// pricing from the overlay.
///
/// Optional-resolution policy:
/// - `label` falls back to the model `id` when absent.
/// - `context_window` defaults to `0` when unknown. `0` is the sentinel for
///   "unknown" (e.g. OpenAI models absent from the known-context map, or Ollama
///   models which never report a context window).
/// - `max_output_tokens` is passed through (`Option<u64>` in both types).
/// - `pricing` is looked up by `(provider_id, raw.id)`; no match yields `None`.
/// - `capabilities` are passed through unchanged.
fn raw_to_entry(provider_id: &str, raw: RawModel, overlay: &PricingOverlay) -> ModelEntry {
    let pricing = overlay.lookup(provider_id, &raw.id);
    let label = raw.label.unwrap_or_else(|| raw.id.clone());
    ModelEntry {
        id: raw.id,
        label,
        context_window: raw.context_window.unwrap_or(0),
        max_output_tokens: raw.max_output_tokens,
        pricing,
        capabilities: raw.capabilities,
    }
}

/// Query the given providers and assemble a [`Catalog`].
///
/// Contract / boundaries:
/// - `filter`: `None` queries every provider; `Some(list)` queries only those
///   whose [`Provider::id`] appears in `list`. Filtered-out providers are never
///   fetched.
/// - Per-provider failure (an `Err` from `fetch_models`) is **non-fatal**: it is
///   logged at WARN and the provider is skipped. A provider returning
///   `Ok(empty)` is recorded as a present-but-empty provider entry.
/// - If, after filtering and fetching, no provider succeeded (all errored or all
///   filtered out), this returns [`CatalogError::AllProvidersFailed`].
/// - `now` is an injected clock; production passes `Utc::now()`. The timestamp is
///   formatted as ISO 8601 via `to_rfc3339_opts(SecondsFormat::Secs, true)`.
///
/// Note: the "explicitly-named provider with a missing API key is an error" rule
/// from the design lives at the CLI layer (Phase 8), which decides which
/// providers to construct and hand to this function. The orchestrator simply
/// fetches what it is given (after `filter`) and treats any per-provider `Err`
/// as non-fatal.
pub async fn generate_catalog(
    providers: &[Box<dyn Provider>],
    overlay: &PricingOverlay,
    filter: Option<&[String]>,
    client: &reqwest::Client,
    now: DateTime<Utc>,
) -> Result<Catalog, CatalogError> {
    let mut map: BTreeMap<String, ProviderCatalog> = BTreeMap::new();

    for provider in providers {
        let pid = provider.id();

        if let Some(f) = filter {
            if !f.iter().any(|p| p == pid) {
                continue;
            }
        }

        match provider.fetch_models(client).await {
            Ok(raws) => {
                let models = raws
                    .into_iter()
                    .map(|raw| raw_to_entry(pid, raw, overlay))
                    .collect();
                map.insert(pid.to_string(), ProviderCatalog { models });
            }
            Err(e) => {
                tracing::warn!(provider = pid, error = %e, "provider failed; skipping");
                continue;
            }
        }
    }

    if map.is_empty() {
        return Err(CatalogError::AllProvidersFailed);
    }

    Ok(Catalog {
        generated_at: now.to_rfc3339_opts(SecondsFormat::Secs, true),
        providers: map,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::ProviderError;
    use crate::schema::Pricing;
    use async_trait::async_trait;
    use chrono::TimeZone;

    /// Configurable mock provider. `ProviderError` is not `Clone`, so failures
    /// are expressed as a `Behavior::Fail` variant that constructs a fresh error
    /// inside `fetch_models` rather than storing one.
    struct MockProvider {
        id: &'static str,
        behavior: Behavior,
    }

    enum Behavior {
        Ok(Vec<RawModel>),
        Fail,
    }

    #[async_trait]
    impl Provider for MockProvider {
        fn id(&self) -> &'static str {
            self.id
        }

        async fn fetch_models(
            &self,
            _client: &reqwest::Client,
        ) -> Result<Vec<RawModel>, ProviderError> {
            match &self.behavior {
                Behavior::Ok(v) => Ok(v.clone()),
                Behavior::Fail => Err(ProviderError::MissingApiKey { provider: self.id }),
            }
        }
    }

    /// Build a `RawModel` with minimal boilerplate.
    fn raw(
        id: &str,
        label: Option<&str>,
        cw: Option<u64>,
        mot: Option<u64>,
        caps: Vec<&str>,
    ) -> RawModel {
        RawModel {
            id: id.to_string(),
            label: label.map(|s| s.to_string()),
            context_window: cw,
            max_output_tokens: mot,
            capabilities: caps.into_iter().map(|s| s.to_string()).collect(),
        }
    }

    fn fixed_now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 6, 8, 0, 0, 0).unwrap()
    }

    #[tokio::test]
    async fn single_provider_produces_catalog_with_mapped_entries() {
        let mock = MockProvider {
            id: "mock",
            behavior: Behavior::Ok(vec![
                raw(
                    "alpha",
                    Some("Alpha"),
                    Some(100_000),
                    Some(4096),
                    vec!["vision"],
                ),
                raw("beta", None, None, None, vec![]),
            ]),
        };
        let client = reqwest::Client::new();
        let catalog = generate_catalog(
            &[Box::new(mock)],
            &PricingOverlay::default(),
            None,
            &client,
            fixed_now(),
        )
        .await
        .unwrap();

        assert_eq!(catalog.providers.len(), 1);
        let pc = catalog
            .providers
            .get("mock")
            .expect("mock provider present");
        assert_eq!(pc.models.len(), 2);

        let alpha = &pc.models[0];
        assert_eq!(alpha.id, "alpha");
        assert_eq!(alpha.label, "Alpha");
        assert_eq!(alpha.context_window, 100_000);
        assert_eq!(alpha.max_output_tokens, Some(4096));
        assert_eq!(alpha.capabilities, vec!["vision".to_string()]);
        assert_eq!(alpha.pricing, None);

        let beta = &pc.models[1];
        assert_eq!(beta.id, "beta");
        assert_eq!(beta.label, "beta"); // id fallback
        assert_eq!(beta.context_window, 0); // None -> 0
        assert_eq!(beta.max_output_tokens, None);
        assert_eq!(beta.pricing, None);
        assert!(beta.capabilities.is_empty());
    }

    #[tokio::test]
    async fn pricing_overlay_attaches_matching_pricing() {
        let overlay = PricingOverlay::parse(
            r#"{ "anthropic": { "claude-sonnet-4-*": { "input_per_mtok": 3.0, "output_per_mtok": 15.0 } } }"#,
        )
        .unwrap();
        let mock = MockProvider {
            id: "anthropic",
            behavior: Behavior::Ok(vec![
                raw(
                    "claude-sonnet-4-6-20250514",
                    Some("Claude Sonnet 4.6"),
                    Some(200_000),
                    Some(64_000),
                    vec![],
                ),
                raw("claude-unknown-x", Some("X"), Some(1000), None, vec![]),
            ]),
        };
        let client = reqwest::Client::new();
        let catalog = generate_catalog(&[Box::new(mock)], &overlay, None, &client, fixed_now())
            .await
            .unwrap();

        let models = &catalog.providers.get("anthropic").unwrap().models;
        assert_eq!(
            models[0].pricing,
            Some(Pricing {
                input_per_mtok: 3.0,
                output_per_mtok: 15.0,
            })
        );
        assert_eq!(models[1].pricing, None);
    }

    #[tokio::test]
    async fn provider_filter_limits_to_requested_providers() {
        let anthropic = MockProvider {
            id: "anthropic",
            behavior: Behavior::Ok(vec![raw("a", Some("A"), Some(1), None, vec![])]),
        };
        // openai is set to Fail: if the filter works, it is never fetched, so the
        // run still succeeds — proving filtered-out providers are skipped.
        let openai = MockProvider {
            id: "openai",
            behavior: Behavior::Fail,
        };
        let providers: Vec<Box<dyn Provider>> = vec![Box::new(anthropic), Box::new(openai)];
        let client = reqwest::Client::new();
        let filter = vec!["anthropic".to_string()];
        let catalog = generate_catalog(
            &providers,
            &PricingOverlay::default(),
            Some(&filter),
            &client,
            fixed_now(),
        )
        .await
        .unwrap();

        assert_eq!(catalog.providers.len(), 1);
        assert!(catalog.providers.contains_key("anthropic"));
        assert!(!catalog.providers.contains_key("openai"));
    }

    #[tokio::test]
    async fn filter_none_includes_all() {
        let anthropic = MockProvider {
            id: "anthropic",
            behavior: Behavior::Ok(vec![raw("a", Some("A"), Some(1), None, vec![])]),
        };
        let openai = MockProvider {
            id: "openai",
            behavior: Behavior::Ok(vec![raw("o", Some("O"), Some(1), None, vec![])]),
        };
        let providers: Vec<Box<dyn Provider>> = vec![Box::new(anthropic), Box::new(openai)];
        let client = reqwest::Client::new();
        let catalog = generate_catalog(
            &providers,
            &PricingOverlay::default(),
            None,
            &client,
            fixed_now(),
        )
        .await
        .unwrap();

        assert_eq!(catalog.providers.len(), 2);
        assert!(catalog.providers.contains_key("anthropic"));
        assert!(catalog.providers.contains_key("openai"));
    }

    #[tokio::test]
    async fn failing_provider_is_skipped_others_remain() {
        let anthropic = MockProvider {
            id: "anthropic",
            behavior: Behavior::Fail,
        };
        let google = MockProvider {
            id: "google",
            behavior: Behavior::Ok(vec![raw(
                "gemini-2.5-pro",
                Some("Gemini 2.5 Pro"),
                Some(1_048_576),
                Some(65_536),
                vec!["chat"],
            )]),
        };
        let providers: Vec<Box<dyn Provider>> = vec![Box::new(anthropic), Box::new(google)];
        let client = reqwest::Client::new();
        let catalog = generate_catalog(
            &providers,
            &PricingOverlay::default(),
            None,
            &client,
            fixed_now(),
        )
        .await
        .unwrap();

        assert_eq!(catalog.providers.len(), 1);
        assert!(catalog.providers.contains_key("google"));
        assert!(!catalog.providers.contains_key("anthropic"));
    }

    #[tokio::test]
    async fn all_providers_failing_returns_error() {
        let a = MockProvider {
            id: "anthropic",
            behavior: Behavior::Fail,
        };
        let b = MockProvider {
            id: "openai",
            behavior: Behavior::Fail,
        };
        let providers: Vec<Box<dyn Provider>> = vec![Box::new(a), Box::new(b)];
        let client = reqwest::Client::new();
        let err = generate_catalog(
            &providers,
            &PricingOverlay::default(),
            None,
            &client,
            fixed_now(),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, CatalogError::AllProvidersFailed));
    }

    #[tokio::test]
    async fn empty_provider_list_returns_error() {
        let client = reqwest::Client::new();
        let err = generate_catalog(&[], &PricingOverlay::default(), None, &client, fixed_now())
            .await
            .unwrap_err();
        assert!(matches!(err, CatalogError::AllProvidersFailed));
    }

    #[tokio::test]
    async fn filter_matching_nothing_returns_error() {
        let mock = MockProvider {
            id: "anthropic",
            behavior: Behavior::Ok(vec![raw("a", Some("A"), Some(1), None, vec![])]),
        };
        let providers: Vec<Box<dyn Provider>> = vec![Box::new(mock)];
        let client = reqwest::Client::new();
        let filter = vec!["nonexistent".to_string()];
        let err = generate_catalog(
            &providers,
            &PricingOverlay::default(),
            Some(&filter),
            &client,
            fixed_now(),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, CatalogError::AllProvidersFailed));
    }

    #[tokio::test]
    async fn generated_at_is_iso8601_from_injected_clock() {
        let now = Utc.with_ymd_and_hms(2026, 6, 8, 12, 34, 56).unwrap();
        let mock = MockProvider {
            id: "mock",
            behavior: Behavior::Ok(vec![raw("a", Some("A"), Some(1), None, vec![])]),
        };
        let client = reqwest::Client::new();
        let catalog = generate_catalog(
            &[Box::new(mock)],
            &PricingOverlay::default(),
            None,
            &client,
            now,
        )
        .await
        .unwrap();

        assert_eq!(catalog.generated_at, "2026-06-08T12:34:56Z");
        assert!(DateTime::parse_from_rfc3339(&catalog.generated_at).is_ok());
    }
}
