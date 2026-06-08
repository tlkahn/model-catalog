# model-catalog

A standalone Rust crate and CLI that queries live provider APIs (Anthropic, OpenAI, Google, Ollama) and generates a canonical `models.json` describing available models, their context windows, capabilities, and pricing.

> Status: under active development. See the implementation plan / issue [#374](https://github.com/tlkahn/lit/issues/374). README is finalized in Phase 9.

## Quick start

```sh
ANTHROPIC_API_KEY=... OPENAI_API_KEY=... cargo run -p model-catalog-cli -- generate -o models.json
```

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
