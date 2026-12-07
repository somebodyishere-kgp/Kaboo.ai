# Kaboo.ai (`writing_intelligence`)

Local-first **voice-conditioned text synthesis**, **modular 6-stage distributional humanization**, and **multi-encoder quality verification** exposed over both **MCP (stdio + HTTP)** and **OpenAPI 3.1.0 (ChatGPT Actions / REST)**.

Instead of asking a frontier LLM to both impersonate an author and dodge AI detectors in a single pass, `Kaboo.ai` separates ideation/voice framing from token-curvature rewriting, deterministic symbolic fact-locking, and independent pretrained NLI/STS/CISR/CoLA verification — while letting users plug in **any generator backend** (local GGUF / `AuthorMist-3B` / `Qwen3.5-9B`, Ollama, OpenAI / ChatGPT / Groq / vLLM / LM Studio, or local HuggingFace models) and connect from **Claude Desktop, Cursor, ChatGPT, or custom agents**.

---

## Architecture (6 Explicit Stages)

1. **Stage 1 — Voice Conditioning (`VoiceBriefBuilder`, `VoiceStore`, `ExemplarRetriever`)**
   Extracts empirical stylometric habits (sentence mean/std, contractions per 100w, POV densities, punctuation, layout rules), an exponentially half-life decayed active lexicon ($T_{1/2} = 30\text{ days}$), and position-diverse verbatim exemplars into a non-dogmatic writing brief.
2. **Stage 2 — Craft Hygiene & Hybrid AI Audit (`HygieneAuditor`, `AIDetector`)**
   Runs deterministic craft audits alongside a `SmolLM2-135M-Instruct` sliding-window Fast-DetectGPT + GLTR detector calibrated via LOAO cross-validation (`loao_roc_auc = 0.8172`).
3. **Stage 3 — Structural Preparation (`StructuralPreparer`)**
   Splits monolithic $\ge 36$-word colon clauses (`split_long_colon_sentences`), protects headers/markdown, and routes low-density vs. stat-heavy prose (`>= 6` numeric tokens) between full-document and paragraph/chunk strategies.
4. **Stage 4 — Pluggable Candidate Generation (`CandidateGenerator`)**
   Supports multiple interchangeable generators:
   - **`authormist` / `gguf`**: Local `AuthorMist-3B GRPO` or any user-supplied `.gguf` (e.g., `Qwen3.5-9B-Q4_K_M.gguf` via `DOBBO_GGUF_PATH`) running over `llama-completion`
   - **`ollama`**: Local or remote Ollama server (`OLLAMA_HOST`, `DOBBO_OLLAMA_MODEL`)
   - **`openai` / `openai_compatible` / `chatgpt`**: Any `/v1/chat/completions` endpoint (OpenAI, ChatGPT API, LM Studio, vLLM, Groq, OpenRouter)
   - **`qwen`**: Local HuggingFace `Qwen2.5-0.5B-Instruct` decode-time `AntiCurvatureLogitsProcessor`
5. **Stage 5 — Symbolic Fact & Safety Gate (`FactLockVerifier`)**
   Deterministically rejects candidates with dropped numbers/word-numbers, missing proper entities, altered sentence-level number–entity bindings, flipped polarity/causality, markdown or `[bracket]` placeholder leaks, syntax glitches, or unexpected script corruption.
6. **Stage 6 — Multi-Objective Selection, Refinement & Auto-Escalation (`CandidateSelector`, `QualityEvaluatorV2`)**
   Ranks valid candidates across document/paragraph AI probability and distributional cadence (`top100`, `tail1k`, `sent_cv`), runs Pass-2 in-document heatmap refinement, auto-escalates `balanced` $\rightarrow$ `strong` when needed (`doc_ai > 42%` or `max_para > 50%`), and scores fidelity via:
   - **Fact Fidelity:** `cross-encoder/nli-deberta-v3-small` + deterministic FactLock
   - **Semantic Closeness:** `sentence-transformers/all-MiniLM-L6-v2`
   - **Voice Closeness:** `AnnaWegmann/Style-Embedding` (CISR contrastive author margin) + 1D Wasserstein cadence $W_1$
   - **Fluency:** `textattack/roberta-base-CoLA`

---

## Quick Start

### 1. Install Package

```bash
git clone https://github.com/somebodyishere-kgp/Kaboo.ai.git
cd Kaboo.ai
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 2. Connect to Any AI Client (Claude, Cursor, ChatGPT, or Custom Agents)

#### Option A — Claude Desktop & Cursor (Stdio MCP)

Run `kaboo-mcp` (or `python -m writing_intelligence.mcp_server`) directly, or copy a ready-made config from [examples/configs/](examples/configs/):

- Claude Desktop: [examples/configs/claude_desktop_config.json](examples/configs/claude_desktop_config.json)
- Cursor IDE: [examples/configs/cursor_mcp.json](examples/configs/cursor_mcp.json)

```json
{
  "mcpServers": {
    "kaboo-writing": {
      "command": "python",
      "args": ["-m", "writing_intelligence.mcp_server"],
      "cwd": "/path/to/Kaboo.ai"
    }
  }
}
```

#### Option B — ChatGPT Custom GPT Actions & Streamable HTTP MCP

Start the zero-dependency HTTP + OpenAPI 3.1.0 + JSON-RPC `/mcp` bridge:

```bash
kaboo-http --host 127.0.0.1 --port 8765
# or:
python -m writing_intelligence.mcp_http_server --host 127.0.0.1 --port 8765
```

Endpoints exposed:
- `GET /health` — Server status & tool list
- `GET /openapi.json` — OpenAPI 3.1.0 schema (**import directly into ChatGPT Custom GPT Actions** after exposing via `cloudflared tunnel --url http://127.0.0.1:8765` or `ngrok http 8765`)
- `POST /mcp` — Standard MCP JSON-RPC 2.0 endpoint for HTTP MCP clients
- `GET /tools/list_voice_profiles` & `POST /tools/<tool_name>` — Direct REST calls (`save_voice_profile`, `prepare_voice_brief`, `check_draft_hygiene`, `humanize_flagged_spans`, `learn_from_edits`)

Optional security: set `KABOO_API_TOKEN=your-secret` before starting `kaboo-http` to enforce `Authorization: Bearer <token>` on `/mcp` and `/tools/*`.

---

## Bring Your Own Model (BYO Stage-4 Generator)

Pass `backend`, `model_name`, and optional `base_url` straight into `humanize_flagged_spans` (or configure environment defaults using [examples/configs/byo_models.env.example](examples/configs/byo_models.env.example)):

| Backend | Configuration / Arguments | Example Model |
| :--- | :--- | :--- |
| `auto` | Checks local GGUF $\rightarrow$ OpenAI env $\rightarrow$ Ollama env $\rightarrow$ local HF Qwen2.5-0.5B | `AuthorMist-3B` / `Qwen3.5-9B` |
| `gguf` / `authormist` | `DOBBO_GGUF_PATH` or `model_name="/path/to/model.gguf"` + `llama-completion` | `authormist-originality.Q4_K_M.gguf`, `Qwen3.5-9B-Q4_K_M.gguf` |
| `ollama` | `OLLAMA_HOST` (`http://127.0.0.1:11434`), `DOBBO_OLLAMA_MODEL` / `model_name` | `qwen3.5:9b`, `llama3.1:8b`, `mistral` |
| `openai` / `chatgpt` / `openai_compatible` | `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `DOBBO_OPENAI_MODEL` / `model_name` | `gpt-4o-mini`, `gpt-4.1-mini`, vLLM, LM Studio, Groq |
| `qwen` | Local HuggingFace PyTorch decode-time entropy control | `Qwen/Qwen2.5-0.5B-Instruct` |

Stage 2 detection and `v2` quality evaluation use cached local HuggingFace snapshots (`SmolLM2-135M-Instruct`, `nli-deberta-v3-small`, `all-MiniLM-L6-v2`, `AnnaWegmann/Style-Embedding`, `roberta-base-CoLA`).

---

## Repository Layout

- `writing_intelligence/voice_engine/`: Core 6-stage modules (`voice_store.py`, `exemplar_retriever.py`, `voice_brief.py`, `hygiene_auditor.py`, `ai_detector.py`, `stages.py`, `entropy_rewriter.py`, `quality_metrics.py`, `quality_metrics_v2.py`)
- `writing_intelligence/mcp_server.py`: Stdio JSON-RPC 2.0 MCP server (6 tools, 2 prompts)
- `writing_intelligence/mcp_http_server.py`: HTTP + OpenAPI 3.1.0 + JSON-RPC `/mcp` bridge
- `examples/configs/`: Copy-paste templates for Claude Desktop, Cursor, and BYO model `.env` setup
- `user_profiles/`: Runtime directory seeded with [example_voice.json](user_profiles/example_voice.json)

---

## Smoke Verification

```bash
python -c "import json; from writing_intelligence.mcp_server import handle_jsonrpc_message; from writing_intelligence.mcp_http_server import build_openapi_spec; print(len(handle_jsonrpc_message(json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'}))['result']['tools']), 'tools OK')"
```

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
