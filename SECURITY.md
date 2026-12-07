# Security Policy

## Local-First Privacy Guarantees

- All Stage-2 AI detection (`SmolLM2-135M`), paraphrasing (`AuthorMist-3B` / local GGUF), and quality scoring (`DeBERTa-v3`, `MiniLM`, `Style-Embedding`, `RoBERTa-CoLA`) run locally on your machine with `local_files_only=True`.
- Personal voice profiles (`user_profiles/personal_voice_*`) and `.env` files are excluded via `.gitignore`. Never commit private writing corpora, credentials, or API keys in pull requests.

## Reporting a Vulnerability

If you discover a security issue (such as unsafe subprocess handling, path traversal in profile storage, or dependency vulnerabilities), please report it privately via GitHub Security Advisories or open a minimal issue requesting private contact without posting exploit payloads publicly.
