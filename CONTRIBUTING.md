# Contributing to Kaboo.ai (`writing_intelligence`)

Thank you for helping improve `Kaboo.ai`.

## Development Setup

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

## Smoke Verification

Verify package imports, OpenAPI generation, and MCP tool registration:

```bash
python -c "import json; from writing_intelligence.mcp_server import handle_jsonrpc_message; from writing_intelligence.mcp_http_server import build_openapi_spec; assert len(handle_jsonrpc_message(json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}))['result']['tools']) == 6; assert '/tools/humanize_flagged_spans' in build_openapi_spec()['paths']; print('OK')"
```

## Code & Pull Request Guidelines

- Keep stage components single-purpose (`voice_brief`, `hygiene_auditor`, `stages`, `entropy_rewriter`, `quality_metrics_v2`).
- Never commit model binaries (`*.gguf`, `*.bin`, `*.safetensors`), `.runtime/`, `.env` files, or private/personal `user_profiles/`.
- Add targeted unit tests in `tests/` for every new `FactLockVerifier` rule, hygiene tell, or pipeline stage method.
