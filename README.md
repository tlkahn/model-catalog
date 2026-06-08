# model-catalog

A standalone Rust crate and CLI that queries live provider APIs (Anthropic, OpenAI, Google, Ollama) and generates a canonical `models.json` describing available models, their context windows, capabilities, and pricing.

![CI](https://github.com/tlkahn/model-catalog/actions/workflows/ci.yml/badge.svg)

## Install / build

```sh
cargo build --release
```

The binary is produced at `target/release/model-catalog`.

## Usage

```sh
# Generate a catalog from all providers into models.json
model-catalog generate -o models.json

# Restrict to specific providers
model-catalog generate --provider anthropic,openai

# Query only a remote Ollama daemon
model-catalog generate --provider ollama --ollama-url http://host:11434

# Use an explicit pricing overlay with verbose (debug) logging
model-catalog generate --pricing ./pricing.json -v

# Run without installing, via cargo
cargo run -p model-catalog-cli -- generate -o models.json
```

### CLI options

| Option | Description | Default |
|---|---|---|
| `-o, --output <PATH>` | output file path | `models.json` |
| `--provider <LIST>` | comma-separated provider filter | `all` |
| `--pricing <PATH>` | pricing overlay path | `./pricing.json` |
| `--ollama-url <URL>` | Ollama base URL | `http://localhost:11434` |
| `-v, --verbose` | enable debug logging | off |

## Environment variables

| Variable | Provider | Required |
|---|---|---|
| `ANTHROPIC_API_KEY` | Anthropic | yes (to include Anthropic) |
| `OPENAI_API_KEY` | OpenAI | yes (to include OpenAI) |
| `GOOGLE_API_KEY` | Google | yes (to include Google) |
| (none) | Ollama | no — uses the local or `--ollama-url` daemon |

A provider whose API key is missing is **skipped with a warning**, **unless** it was explicitly named in `--provider`, in which case the run is a hard error. Individual provider failures are otherwise non-fatal: they are logged and skipped. If **all** selected providers are skipped or fail (so no models are produced at all), the run exits non-zero. Ollama is special-cased: an unreachable daemon yields an empty, non-fatal result rather than an error.

## Output schema

The catalog is a `Catalog` with an ISO 8601 `generated_at` timestamp and a `providers` map keyed by provider id. The map serializes in **sorted key order**. Each provider holds a list of model entries:

- `id` — provider-native model id
- `label` — human-readable display name
- `context_window` — input context window in tokens
- `max_output_tokens` — optional max output tokens (`null` when unknown)
- `pricing` — optional `{ input_per_mtok, output_per_mtok }`; **omitted entirely** when absent
- `capabilities` — list of capability tags such as `chat` or `vision`

```json
{
  "generated_at": "2026-06-08T00:00:00Z",
  "providers": {
    "anthropic": {
      "models": [
        {
          "id": "claude-opus-4",
          "label": "Claude Opus 4",
          "context_window": 200000,
          "max_output_tokens": 32000,
          "pricing": { "input_per_mtok": 15.0, "output_per_mtok": 75.0 },
          "capabilities": ["vision", "chat"]
        }
      ]
    },
    "openai": {
      "models": [
        {
          "id": "gpt-4o",
          "label": "GPT-4o",
          "context_window": 128000,
          "max_output_tokens": null,
          "capabilities": []
        }
      ]
    }
  }
}
```

Note how the unpriced `gpt-4o` entry has no `pricing` key at all, while `max_output_tokens` remains present as `null` when unknown.

## Pricing overlay (`pricing.json`)

Pricing is supplied by a checked-in overlay file rather than fetched from providers. Its shape is:

```json
{
  "<provider>": {
    "<model-id-or-glob>": { "input_per_mtok": 15.0, "output_per_mtok": 75.0 }
  }
}
```

Pattern keys support a single `*` glob (split on `*`, prefix/suffix match). For each model, within its provider the **first matching pattern in declaration order** wins; if nothing matches, the model has no pricing. A missing or empty overlay file is **not** an error — it simply contributes no pricing.

## Updating fixtures

Offline tests are deterministic and run against recorded API responses in `tests/fixtures/`. Refreshing those fixtures requires real API keys and is a **manual maintainer step** — it is never performed in CI or in any automated environment. To re-record:

```sh
curl https://api.anthropic.com/v1/models \
  -H "x-api-key: $ANTHROPIC_API_KEY" \
  -H "anthropic-version: 2023-06-01" > tests/fixtures/anthropic_models.json

curl https://api.openai.com/v1/models \
  -H "Authorization: Bearer $OPENAI_API_KEY" > tests/fixtures/openai_models.json

curl "https://generativelanguage.googleapis.com/v1beta/models?key=$GOOGLE_API_KEY" > tests/fixtures/google_models.json

curl http://localhost:11434/api/tags > tests/fixtures/ollama_tags.json
```

The `#[ignore]`d `live_*` tests can validate live parsing once keys are set:

```sh
cargo test -- --ignored
```

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
