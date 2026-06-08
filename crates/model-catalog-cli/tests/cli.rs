//! Integration tests for the `model-catalog` CLI binary.
//!
//! These drive the built binary via `CARGO_BIN_EXE_model-catalog` and run
//! fully offline: provider HTTP is bypassed through the `MODEL_CATALOG_FIXTURE_DIR`
//! seam, which makes `generate` load recorded fixture JSON instead of hitting the
//! network. No API keys are required.

use std::path::{Path, PathBuf};
use std::process::Command;

/// A fresh `Command` for the binary under test.
fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_model-catalog"))
}

/// Workspace `tests/fixtures` directory, resolved from this crate's manifest dir.
fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .canonicalize()
        .expect("fixtures dir exists")
}

/// A unique temp output path for a test, namespaced by test name + pid.
fn unique_out(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "model-catalog-test-{}-{}.json",
        name,
        std::process::id()
    ))
}

#[test]
fn help_exits_zero_and_lists_generate() {
    let output = bin().arg("--help").output().expect("run --help");
    assert!(output.status.success(), "--help should exit zero");
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert!(stdout.contains("generate"), "help should list `generate`");
    assert!(stdout.contains("Usage"), "help should show usage");
}

#[test]
fn generate_help_lists_options() {
    let output = bin()
        .args(["generate", "--help"])
        .output()
        .expect("run generate --help");
    assert!(output.status.success(), "generate --help should exit zero");
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    for flag in [
        "--output",
        "--provider",
        "--pricing",
        "--ollama-url",
        "--verbose",
    ] {
        assert!(stdout.contains(flag), "generate help should list `{flag}`");
    }
}

#[test]
fn generate_with_fixtures_writes_valid_catalog() {
    let out = unique_out("8_2");
    let _ = std::fs::remove_file(&out);

    let output = bin()
        .arg("generate")
        .arg("--output")
        .arg(&out)
        .env("MODEL_CATALOG_FIXTURE_DIR", fixtures_dir())
        .output()
        .expect("run generate with fixtures");

    assert!(
        output.status.success(),
        "generate should succeed; stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let contents = std::fs::read_to_string(&out).expect("output file written");
    let catalog: model_catalog::schema::Catalog =
        serde_json::from_str(&contents).expect("output parses as Catalog");

    assert!(!catalog.generated_at.is_empty(), "generated_at populated");
    assert!(!catalog.providers.is_empty(), "providers populated");
    assert!(
        catalog.providers.contains_key("anthropic"),
        "anthropic provider present"
    );

    let _ = std::fs::remove_file(&out);
}

#[test]
fn provider_filter_limits_output() {
    let out = unique_out("8_3");
    let _ = std::fs::remove_file(&out);

    let output = bin()
        .arg("generate")
        .arg("--provider")
        .arg("anthropic,openai")
        .arg("--output")
        .arg(&out)
        .env("MODEL_CATALOG_FIXTURE_DIR", fixtures_dir())
        .output()
        .expect("run generate with provider filter");

    assert!(
        output.status.success(),
        "generate should succeed; stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let contents = std::fs::read_to_string(&out).expect("output file written");
    let catalog: model_catalog::schema::Catalog =
        serde_json::from_str(&contents).expect("output parses as Catalog");

    assert!(catalog.providers.contains_key("anthropic"));
    assert!(catalog.providers.contains_key("openai"));
    assert!(!catalog.providers.contains_key("google"));
    assert!(!catalog.providers.contains_key("ollama"));

    let _ = std::fs::remove_file(&out);
}

#[test]
fn all_keys_missing_no_fixtures_exits_nonzero() {
    let out = unique_out("8_4");
    let _ = std::fs::remove_file(&out);

    let output = bin()
        .arg("generate")
        .arg("--output")
        .arg(&out)
        .arg("--ollama-url")
        .arg("http://127.0.0.1:1")
        .env_remove("MODEL_CATALOG_FIXTURE_DIR")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env_remove("GOOGLE_API_KEY")
        .output()
        .expect("run generate with no keys");

    assert!(
        !output.status.success(),
        "generate should fail when no provider can produce models"
    );

    let stderr = String::from_utf8_lossy(&output.stderr).to_lowercase();
    assert!(
        stderr.contains("no providers")
            || stderr.contains("failed")
            || stderr.contains("api key")
            || stderr.contains("no models")
            || stderr.contains("produced any models"),
        "stderr should explain the failure; got: {stderr}"
    );

    assert!(
        !out.exists(),
        "output file should not be written on failure"
    );

    let _ = std::fs::remove_file(&out);
}

#[test]
fn explicitly_named_provider_missing_key_is_error() {
    let out = unique_out("8_4_named");
    let _ = std::fs::remove_file(&out);

    let output = bin()
        .arg("generate")
        .arg("--provider")
        .arg("anthropic")
        .arg("--output")
        .arg(&out)
        .env_remove("MODEL_CATALOG_FIXTURE_DIR")
        .env_remove("ANTHROPIC_API_KEY")
        .output()
        .expect("run generate with named provider, missing key");

    assert!(
        !output.status.success(),
        "explicitly named provider with missing key should error"
    );

    let stderr = String::from_utf8_lossy(&output.stderr).to_lowercase();
    assert!(
        stderr.contains("anthropic"),
        "stderr should mention the named provider; got: {stderr}"
    );
    assert!(
        stderr.contains("api key")
            || stderr.contains("anthropic_api_key")
            || stderr.contains("key"),
        "stderr should mention the missing key; got: {stderr}"
    );

    assert!(!out.exists(), "output file should not be written on error");

    let _ = std::fs::remove_file(&out);
}
