//! Pricing overlay: load a JSON overlay file and merge per-model pricing.
//!
//! The overlay maps `provider -> { pattern -> Pricing }`. Pattern keys support
//! a single `*` glob (trailing or embedded). For each model, the FIRST matching
//! pattern (in declaration order) supplies pricing; no match yields `None`.

use crate::schema::Pricing;
use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

/// Errors that can occur while loading a pricing overlay from disk.
///
/// A missing file is NOT an error: [`load_pricing`] returns an empty overlay in
/// that case. These variants cover genuine read/parse failures.
#[derive(Debug, thiserror::Error)]
pub enum PricingError {
    /// The pricing JSON was present but could not be parsed.
    #[error("failed to parse pricing JSON: {0}")]
    Parse(#[from] serde_json::Error),
    /// The pricing file existed but could not be read.
    #[error("failed to read pricing file: {0}")]
    Io(std::io::Error),
}

/// Load a pricing overlay from `path`.
///
/// - A missing file (`NotFound`) yields an empty overlay, not an error.
/// - Empty or whitespace-only content yields an empty overlay.
/// - Other I/O errors and parse errors are returned as [`PricingError`].
pub fn load_pricing(path: impl AsRef<Path>) -> Result<PricingOverlay, PricingError> {
    match std::fs::read_to_string(path.as_ref()) {
        Ok(s) => parse_or_empty(&s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(PricingOverlay::default()),
        Err(e) => Err(PricingError::Io(e)),
    }
}

/// Parse overlay contents, treating empty/whitespace-only input as an empty
/// overlay (rather than a JSON parse error).
fn parse_or_empty(s: &str) -> Result<PricingOverlay, PricingError> {
    if s.trim().is_empty() {
        return Ok(PricingOverlay::default());
    }
    Ok(PricingOverlay::parse(s)?)
}

/// A loaded pricing overlay.
///
/// Internally each provider maps to an ORDERED list of `(pattern, Pricing)`
/// rules. Declaration order is preserved so that the first matching pattern
/// wins during lookup.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PricingOverlay {
    rules: HashMap<String, Vec<(String, Pricing)>>,
}

impl PricingOverlay {
    /// Parse a pricing overlay from a JSON string. Declaration order of the
    /// per-provider pattern rules is preserved.
    pub fn parse(s: &str) -> Result<Self, serde_json::Error> {
        let outer: OuterRules = serde_json::from_str(s)?;
        Ok(PricingOverlay { rules: outer.0 })
    }

    /// Look up pricing for a model within a provider. Returns the `Pricing` of
    /// the first declared pattern that matches `model_id`, or `None`.
    pub fn lookup(&self, provider: &str, model_id: &str) -> Option<Pricing> {
        let rules = self.rules.get(provider)?;
        rules
            .iter()
            .find(|(pattern, _)| pattern_matches(pattern, model_id))
            .map(|(_, pricing)| pricing.clone())
    }

    #[cfg(test)]
    pub(crate) fn rules_for(&self, provider: &str) -> Option<&[(String, Pricing)]> {
        self.rules.get(provider).map(|v| v.as_slice())
    }
}

/// Returns true if `pattern` matches `model_id`.
///
/// Patterns support a single `*` (trailing or embedded). With no `*` the match
/// is exact.
fn pattern_matches(pattern: &str, model_id: &str) -> bool {
    match pattern.split_once('*') {
        None => pattern == model_id,
        Some((prefix, suffix)) => {
            model_id.len() >= prefix.len() + suffix.len()
                && model_id.starts_with(prefix)
                && model_id.ends_with(suffix)
        }
    }
}

/// Deserialize target for the top-level provider map. Uses a map visitor so the
/// per-provider rule lists preserve declaration order (serde's `MapAccess`
/// yields entries in document order). The provider keys themselves go into a
/// `HashMap`; only the inner rule order is load-bearing.
struct OuterRules(HashMap<String, Vec<(String, Pricing)>>);

impl<'de> Deserialize<'de> for OuterRules {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OuterVisitor;

        impl<'de> Visitor<'de> for OuterVisitor {
            type Value = OuterRules;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a map of provider -> pricing rules")
            }

            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut out = HashMap::new();
                while let Some((provider, rules)) = map.next_entry::<String, OrderedRules>()? {
                    out.insert(provider, rules.0);
                }
                Ok(OuterRules(out))
            }
        }

        deserializer.deserialize_map(OuterVisitor)
    }
}

/// Deserialize target for a single provider's rules. Collects entries into a
/// `Vec` in document order.
struct OrderedRules(Vec<(String, Pricing)>);

impl<'de> Deserialize<'de> for OrderedRules {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct RulesVisitor;

        impl<'de> Visitor<'de> for RulesVisitor {
            type Value = OrderedRules;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a map of pattern -> pricing")
            }

            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut out = Vec::new();
                while let Some((pattern, pricing)) = map.next_entry::<String, Pricing>()? {
                    out.push((pattern, pricing));
                }
                Ok(OrderedRules(out))
            }
        }

        deserializer.deserialize_map(RulesVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JSON_2_1: &str = r#"
    {
      "anthropic": {
        "claude-opus-4-*": { "input_per_mtok": 15.0, "output_per_mtok": 75.0 },
        "claude-sonnet-4-*": { "input_per_mtok": 3.0, "output_per_mtok": 15.0 }
      }
    }
    "#;

    #[test]
    fn parses_minimal_overlay_preserving_provider_and_rule_order() {
        let overlay = PricingOverlay::parse(JSON_2_1).unwrap();
        let rules = overlay.rules_for("anthropic").expect("anthropic rules");
        let patterns: Vec<&str> = rules.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(patterns, vec!["claude-opus-4-*", "claude-sonnet-4-*"]);
    }

    const JSON_2_2: &str = r#"
    { "openai": { "gpt-4o": { "input_per_mtok": 2.5, "output_per_mtok": 10.0 } } }
    "#;

    #[test]
    fn exact_model_id_match_returns_pricing() {
        let overlay = PricingOverlay::parse(JSON_2_2).unwrap();
        assert_eq!(
            overlay.lookup("openai", "gpt-4o"),
            Some(Pricing {
                input_per_mtok: 2.5,
                output_per_mtok: 10.0,
            })
        );
    }

    #[test]
    fn trailing_glob_matches_by_prefix() {
        let overlay = PricingOverlay::parse(JSON_2_1).unwrap();
        assert_eq!(
            overlay.lookup("anthropic", "claude-sonnet-4-6-20250514"),
            Some(Pricing {
                input_per_mtok: 3.0,
                output_per_mtok: 15.0,
            })
        );
        // Per-rule prefix matching: a different prefix selects the opus rule.
        assert_eq!(
            overlay.lookup("anthropic", "claude-opus-4-1"),
            Some(Pricing {
                input_per_mtok: 15.0,
                output_per_mtok: 75.0,
            })
        );
    }

    const JSON_2_4: &str = r#"
    {
      "anthropic": {
        "claude-*": { "input_per_mtok": 1.0, "output_per_mtok": 2.0 },
        "claude-opus-4-*": { "input_per_mtok": 15.0, "output_per_mtok": 75.0 }
      }
    }
    "#;

    #[test]
    fn first_matching_pattern_wins() {
        let overlay = PricingOverlay::parse(JSON_2_4).unwrap();
        // Both patterns match; the FIRST declared (broad) rule supplies pricing.
        assert_eq!(
            overlay.lookup("anthropic", "claude-opus-4-1"),
            Some(Pricing {
                input_per_mtok: 1.0,
                output_per_mtok: 2.0,
            })
        );
    }

    #[test]
    fn unmatched_model_returns_none() {
        let overlay = PricingOverlay::parse(JSON_2_1).unwrap();
        // Known provider, no matching pattern.
        assert_eq!(overlay.lookup("anthropic", "gpt-4o"), None);
        // Unknown provider entirely.
        assert_eq!(overlay.lookup("nonesuch-provider", "whatever"), None);
    }

    #[test]
    fn missing_file_returns_empty_overlay() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("definitely-missing-pricing-xyz.json");
        let overlay = load_pricing(&path).expect("missing file should yield empty overlay");
        assert_eq!(overlay, PricingOverlay::default());
        assert_eq!(overlay.lookup("anthropic", "claude-opus-4-1"), None);
    }

    #[test]
    fn empty_content_returns_empty_overlay() {
        assert_eq!(parse_or_empty("").unwrap(), PricingOverlay::default());
        assert_eq!(
            parse_or_empty("   \n\t ").unwrap(),
            PricingOverlay::default()
        );
    }
}
