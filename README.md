<div align="center">

```text
 _  __     _                            _ 
| |/ /__ _| |__   ___   ___       __ _ (_)
| ' // _` | '_ \ / _ \ / _ \     / _` || |
| . \ (_| | |_) | (_) | (_) | _ | (_| || |
|_|\_\__,_|_.__/ \___/ \___/ (_)\__,_||_| 
```

**Local-first voice conditioning, 6-stage distributional humanization, and multi-encoder verification.**  
Connect from **Claude Desktop**, **Cursor**, **ChatGPT Custom Actions**, or any agent — and plug in your own local or cloud models.

[![CI](https://github.com/somebodyishere-kgp/Kaboo.ai/actions/workflows/ci.yml/badge.svg)](https://github.com/somebodyishere-kgp/Kaboo.ai/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Protocols: MCP + OpenAPI 3.1](https://img.shields.io/badge/Protocol-MCP_%7C_OpenAPI_3.1-purple.svg)](#connect-any-client)

[Quick Start](#quick-start) • [Architecture](#architecture-6-stages) • [Connect Any Client](#connect-any-client) • [Bring Your Own Model](#bring-your-own-model) • [MCP Tools](#mcp-tools-reference)

</div>

---

## Why Kaboo.ai?

Asking one LLM to write well, match a personal style, keep numbers straight, and skip AI tells in a single pass usually goes sideways. Even detailed prompts slide toward steady sentence lengths, safe word choices, and stiff transitions.

Kaboo.ai breaks the job apart rather than cramming everything into one prompt. You index how an author actually writes upfront. A separate Stage 4 model handles word-level rewrites while FactLock blocks dropped stats or names, and NLI plus style embeddings check the final draft. Need a different model? Swap Stage 4 between local GGUF weights, Ollama, or any OpenAI-compatible API without touching the pipeline.

---

## Architecture (6 Stages)

```text
  +--------------------+     +--------------------+     +-----------------------+
  |   Claude / Cursor  |     |  ChatGPT Actions   |     |  REST / HTTP Agents   |
  |   (stdio JSON-RPC) |     |  (/openapi.json)   |     |  (/mcp & /tools/*)    |
  +---------+----------+     +---------+----------+     +-----------+-----------+
            |                          |                            |
            +--------------------------+----------------------------+
                                       |
                                       v
+===================================================================================+
|                          KABOO.AI 6-STAGE PIPELINE                                |
+===================================================================================+
|                                                                                   |
|  [Stage 1] Voice Conditioning     --> Empirical cadence, half-life lexicon,       |
|            (VoiceStore & Brief)       and verbatim exemplars from real samples    |
|                 |                                                                 |
|                 v                                                                 |
|  [Stage 2] Craft & AI Audit       --> Contrastive hygiene checks + SmolLM2-135M   |
|            (Hygiene + AIDetector)     windowed curvature & GLTR (LOAO AUC 0.817)  |
|                 |                                                                 |
|                 v                                                                 |
|  [Stage 3] Structural Prep        --> Colon-clause splitting (>=36w), markdown    |
|            (StructuralPreparer)       guards, numeric-density chunk routing       |
|                 |                                                                 |
|                 v                                                                 |
|  [Stage 4] BYO Generation         --> GGUF (AuthorMist-3B / Qwen3.5-9B), Ollama,  |
|            (CandidateGenerator)       OpenAI / ChatGPT API, or local Qwen entropy |
|                 |                                                                 |
|                 v                                                                 |
|  [Stage 5] Symbolic FactLock      --> Zero tolerance for dropped stats, swapped   |
|            (FactLockVerifier)         number-entity bindings, or polarity flips   |
|                 |                                                                 |
|                 v                                                                 |
|  [Stage 6] Select & Verify        --> Pass-2 heatmap polish, auto-escalation,     |
|            (DeBERTa/MiniLM/CoLA)      NLI + STS + CISR author style + CoLA check  |
+===================================================================================+
```

### What Each Stage Owns

| Stage | Module | Role |
| :--- | :--- | :--- |
| **1. Voice Conditioning** | `voice_store.py`, `exemplar_retriever.py`, `voice_brief.py` | Extracts sentence cadence, contractions per 100w, POV mix, layout habits, a 30-day half-life decayed lexicon, and diverse sample excerpts. |
| **2. Craft & AI Audit** | `hygiene_auditor.py`, `ai_detector.py` | Flags canned phrases, symmetrical antitheses, and phantom attributions alongside sliding-window `SmolLM2-135M-Instruct` curvature + GLTR scoring. |
| **3. Structural Prep** | `stages.py` (`StructuralPreparer`) | Splits dense `>=36`-word colon sentences, locks headings/code blocks, and chooses whole-document vs. chunked synthesis based on numeric density. |
| **4. BYO Generation** | `stages.py` (`CandidateGenerator`) | Generates candidates via local `.gguf` (`llama-completion`), Ollama, OpenAI-compatible APIs, or local PyTorch `AntiCurvatureLogitsProcessor`. |
| **5. Symbolic Fact Gate** | `entropy_rewriter.py` (`FactLockVerifier`) | Rejects candidates that drop digits/word-numbers, drop proper names, break sentence-level number-entity links, invert polarity, or leak placeholders. |
| **6. Multi-Encoder Audit** | `stages.py` (`CandidateSelector`), `quality_metrics_v2.py` | Scores candidates on AI%, distributional tail, and Wasserstein cadence, runs Pass-2 heatmap refinement, escalates `balanced` $\rightarrow$ `strong` if needed, and checks `cross-encoder/nli-deberta-v3-small`, `all-MiniLM-L6-v2`, `AnnaWegmann/Style-Embedding`, and `textattack/roberta-base-CoLA`. |

---

## Quick Start

```bash
git clone https://github.com/somebodyishere-kgp/Kaboo.ai.git
cd Kaboo.ai
python -m venv .venv
source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -e .
```

Run a quick smoke test against the included example profile ([example_voice.json](user_profiles/example_voice.json)):

```bash
python -c "import json; from writing_intelligence.mcp_server import handle_jsonrpc_message; from writing_intelligence.voice_engine import VoiceStore; print('Example status:', VoiceStore().load('example').quality_status); print('MCP tools:', len(handle_jsonrpc_message(json.dumps({'jsonrpc':'2.0','id':1,'method':'tools/list'}))['result']['tools']))"
```

---

## Connect Any Client

### Claude Desktop & Cursor (Stdio MCP)

Launch the stdio server via `kaboo-mcp` or `python -m writing_intelligence.mcp_server`. Ready-made configs live in [examples/configs/](examples/configs/):

- Claude Desktop: [claude_desktop_config.json](examples/configs/claude_desktop_config.json)
- Cursor IDE: [cursor_mcp.json](examples/configs/cursor_mcp.json)

```json
{
  "mcpServers": {
    "kaboo-writing": {
      "command": "python",
      "args": ["-m", "writing_intelligence.mcp_server"],
      "cwd": "/ABSOLUTE/PATH/TO/Kaboo.ai"
    }
  }
}
```

### ChatGPT Custom GPT Actions & Remote HTTP Agents

Start the zero-dependency HTTP + OpenAPI 3.1.0 + JSON-RPC `/mcp` bridge:

```bash
kaboo-http --host 127.0.0.1 --port 8765
# or: python -m writing_intelligence.mcp_http_server --host 127.0.0.1 --port 8765
```

1. **Expose over HTTPS** (`cloudflared tunnel --url http://127.0.0.1:8765` or `ngrok http 8765`).
2. **Import into ChatGPT Custom GPT Actions:** paste `<your-https-url>/openapi.json`.
3. **Optional Bearer Auth:** export `KABOO_API_TOKEN="your-secret"` before launching `kaboo-http` to require `Authorization: Bearer <token>` on `/mcp` and `/tools/*`.

| Endpoint | Protocol | Use Case |
| :--- | :--- | :--- |
| `GET /health` | REST | Liveness check & registered tool names |
| `GET /openapi.json` | OpenAPI 3.1.0 | Direct import for **ChatGPT Custom GPT Actions** |
| `POST /mcp` | MCP JSON-RPC 2.0 | Remote/streamable MCP clients |
| `GET /tools/list_voice_profiles` | REST | List saved author voice profiles |
| `POST /tools/<tool_name>` | REST | Direct invocation for scripts & automations |

---

## Bring Your Own Model

Pass `backend`, `model_name`, and optional `base_url` straight into `humanize_flagged_spans` (or set env defaults using [byo_models.env.example](examples/configs/byo_models.env.example)):

```text
backend="auto"
   |--> Local GGUF (.runtime / HF cache / DOBBO_GGUF_PATH)
   |--> OpenAI / ChatGPT / vLLM / LM Studio / Groq (OPENAI_API_KEY or OPENAI_BASE_URL)
   |--> Ollama (OLLAMA_HOST or DOBBO_OLLAMA_MODEL)
   +--> Local PyTorch Qwen2.5-0.5B-Instruct (offline fallback)
```

| `backend` | Key Env Vars / Args | Example Models |
| :--- | :--- | :--- |
| `gguf` / `authormist` | `DOBBO_LLAMA_CPP_EXE`, `DOBBO_GGUF_PATH`, or `model_name="/path/to/model.gguf"` | `authormist-originality.Q4_K_M.gguf`, `Qwen3.5-9B-Q4_K_M.gguf` |
| `ollama` | `OLLAMA_HOST` (`http://127.0.0.1:11434`), `DOBBO_OLLAMA_MODEL` / `model_name` | `qwen3.5:9b`, `llama3.1:8b`, `mistral` |
| `openai` / `chatgpt` / `openai_compatible` | `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `DOBBO_OPENAI_MODEL` / `model_name` | `gpt-4o-mini`, `gpt-4.1-mini`, Groq, vLLM, LM Studio |
| `qwen` | Local HuggingFace cache (`Qwen/Qwen2.5-0.5B-Instruct`) | Decode-time `AntiCurvatureLogitsProcessor` |

Local HuggingFace snapshots (`SmolLM2-135M-Instruct` for Stage 2 and `nli-deberta-v3-small`, `all-MiniLM-L6-v2`, `AnnaWegmann/Style-Embedding`, `textattack/roberta-base-CoLA` for Stage 6 `v2` scoring) load with `local_files_only=True` when cached.

---

## MCP Tools Reference

| Tool | Purpose | Key Inputs |
| :--- | :--- | :--- |
| `save_voice_profile` | Ingest real writing samples & anchors | `author_id`, `samples`, `context`, `personal_anchors` |
| `list_voice_profiles` | List stored profiles & readiness status | *(none)* |
| `prepare_voice_brief` | Build Stage-1 stylometric brief & exemplars | `author_id`, `topic`, `context` |
| `check_draft_hygiene` | Run Stage-2 craft & neural AI detection audit | `draft_text`, `author_id`, `allow_neural` |
| `humanize_flagged_spans` | Run Stages 3–6 rewriting & verification | `draft_text`, `strength`, `backend`, `model_name`, `base_url`, `metrics_version` |
| `learn_from_edits` | Update half-life active lexicon from user edits | `author_id`, `original_draft`, `user_edited_draft` |

Built-in MCP prompts: `write-in-my-voice`, `edit-draft-hygiene`.

---

## Repository Structure

```text
Kaboo.ai/
├── writing_intelligence/
│   ├── voice_engine/        # Stages 1–6 (store, hygiene, detector, stages, rewriter, v2 metrics)
│   ├── encoder/             # Stylometric feature extractor
│   ├── ingestion/           # Non-destructive segmentation & document primitives
│   ├── models/              # Local PyTorch decode-time anti-curvature generator
│   ├── mcp_server.py        # Stdio JSON-RPC 2.0 MCP server
│   └── mcp_http_server.py   # HTTP + OpenAPI 3.1.0 + /mcp bridge
├── examples/configs/        # Claude Desktop, Cursor, and BYO model .env templates
├── user_profiles/           # Runtime voice profile directory (seeded with example_voice.json)
├── pyproject.toml           # PEP 621 metadata & entry points (kaboo-mcp, kaboo-http)
└── README.md
```

---

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).  
Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
