//! `model-catalog`: query provider APIs and generate a canonical model catalog JSON.
//!
//! Modules are added phase-by-phase following the implementation plan:
//! - `schema`    — output types (serde structs)
//! - `pricing`   — pricing overlay loading + merge logic
//! - `provider`  — the `Provider` trait + `RawModel`
//! - `providers` — per-provider implementations
//! - `catalog`   — orchestrator: query providers → merge pricing → output

pub mod catalog;
pub mod pricing;
pub mod provider;
pub mod providers;
pub mod schema;
