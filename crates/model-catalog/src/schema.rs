use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pricing {
    pub input_per_mtok: f64,
    pub output_per_mtok: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub label: String,
    pub context_window: u64,
    pub max_output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pricing: Option<Pricing>,
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderCatalog {
    pub models: Vec<ModelEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub generated_at: String,
    pub providers: BTreeMap<String, ProviderCatalog>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn model_entry_serializes_to_expected_shape() {
        let entry = ModelEntry {
            id: "claude-opus-4".to_string(),
            label: "Claude Opus 4".to_string(),
            context_window: 200_000,
            max_output_tokens: Some(32_000),
            pricing: Some(Pricing {
                input_per_mtok: 15.0,
                output_per_mtok: 75.0,
            }),
            capabilities: vec!["vision".to_string(), "chat".to_string()],
        };
        let expected = json!({
            "id": "claude-opus-4",
            "label": "Claude Opus 4",
            "context_window": 200000,
            "max_output_tokens": 32000,
            "pricing": { "input_per_mtok": 15.0, "output_per_mtok": 75.0 },
            "capabilities": ["vision", "chat"]
        });
        assert_eq!(serde_json::to_value(&entry).unwrap(), expected);
    }

    #[test]
    fn catalog_providers_serialize_in_sorted_key_order() {
        let mut providers = BTreeMap::new();
        providers.insert("openai".to_string(), ProviderCatalog { models: vec![] });
        providers.insert("anthropic".to_string(), ProviderCatalog { models: vec![] });
        providers.insert("google".to_string(), ProviderCatalog { models: vec![] });
        let catalog = Catalog {
            generated_at: "2026-06-08T00:00:00Z".to_string(),
            providers,
        };

        let s = serde_json::to_string(&catalog).unwrap();
        let a = s.find("\"anthropic\"").unwrap();
        let g = s.find("\"google\"").unwrap();
        let o = s.find("\"openai\"").unwrap();
        assert!(a < g && g < o, "providers not sorted: {s}");
    }

    #[test]
    fn pricing_none_omits_pricing_key() {
        let entry = ModelEntry {
            id: "gpt-4o".to_string(),
            label: "GPT-4o".to_string(),
            context_window: 128_000,
            max_output_tokens: None,
            pricing: None,
            capabilities: vec![],
        };
        let v = serde_json::to_value(&entry).unwrap();
        let obj = v.as_object().unwrap();
        assert!(
            !obj.contains_key("pricing"),
            "pricing key should be omitted when None"
        );
        // max_output_tokens with None still serializes as a present null key
        assert!(obj.contains_key("max_output_tokens"));
        assert_eq!(obj["max_output_tokens"], serde_json::Value::Null);
    }

    #[test]
    fn pricing_some_includes_pricing_key() {
        let entry = ModelEntry {
            id: "claude-opus-4".to_string(),
            label: "Claude Opus 4".to_string(),
            context_window: 200_000,
            max_output_tokens: Some(32_000),
            pricing: Some(Pricing {
                input_per_mtok: 15.0,
                output_per_mtok: 75.0,
            }),
            capabilities: vec![],
        };
        let v = serde_json::to_value(&entry).unwrap();
        assert!(v.as_object().unwrap().contains_key("pricing"));
    }

    #[test]
    fn catalog_round_trips_through_json() {
        let priced = ModelEntry {
            id: "claude-opus-4".to_string(),
            label: "Claude Opus 4".to_string(),
            context_window: 200_000,
            max_output_tokens: Some(32_000),
            pricing: Some(Pricing {
                input_per_mtok: 15.0,
                output_per_mtok: 75.0,
            }),
            capabilities: vec!["vision".to_string()],
        };
        let unpriced = ModelEntry {
            id: "gpt-4o".to_string(),
            label: "GPT-4o".to_string(),
            context_window: 128_000,
            max_output_tokens: None,
            pricing: None,
            capabilities: vec![],
        };
        let mut providers = BTreeMap::new();
        providers.insert(
            "anthropic".to_string(),
            ProviderCatalog {
                models: vec![priced, unpriced],
            },
        );
        let catalog = Catalog {
            generated_at: "2026-06-08T00:00:00Z".to_string(),
            providers,
        };

        let s = serde_json::to_string(&catalog).unwrap();
        let parsed: Catalog = serde_json::from_str(&s).unwrap();
        assert_eq!(catalog, parsed);
    }
}
