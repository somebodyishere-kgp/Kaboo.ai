"""
Writing Intelligence MCP Server (Industry-Standard Clean Surface).

Exposes 6 focused tools and 2 prompts over stdio JSON-RPC 2.0:
  Tools:
    - save_voice_profile
    - list_voice_profiles
    - prepare_voice_brief
    - check_draft_hygiene
    - learn_from_edits
    - humanize_flagged_spans
  Prompts:
    - write-in-my-voice
    - edit-draft-hygiene
"""

import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

_WORKSPACE_ROOT = str(Path(__file__).resolve().parent.parent)
if _WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, _WORKSPACE_ROOT)

from writing_intelligence.voice_engine import (
    EntropyRewriter,
    HygieneAuditor,
    PersonalAnchors,
    QualityEvaluatorV2,
    VoiceBriefBuilder,
    VoiceStore,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stderr)
logger = logging.getLogger("WritingIntelligenceMCP")

SERVER_NAME = "writing-intelligence-mcp"
SERVER_VERSION = "3.1.0"

STORE = VoiceStore()


class InvalidParamsError(ValueError):
    """Raised when an MCP tool or prompt receives invalid arguments (-32602)."""


_CONTEXT_SCHEMA = {
    "type": "string",
    "enum": ["general", "longform", "shortform"],
    "default": "general",
    "description": "Writing surface partition ('general', 'longform' essays/newsletters, or 'shortform' messages/posts).",
}


TOOLS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "save_voice_profile",
        "description": (
            "Save or update a writer's authentic voice samples and verified personal anchors "
            "(lived experiences, strong opinions, verified background facts) to disk."
        ),
        "annotations": {
            "readOnlyHint": False,
            "idempotentHint": True,
            "destructiveHint": False,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "author_id": {"type": "string", "description": "Unique identifier (e.g., 'alex', 'morgan_housel')."},
                "samples": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Authentic writing sample(s); multiple essays may be delimited by '---' or passed as a list.",
                },
                "display_name": {"type": "string", "description": "Optional readable author name."},
                "lived_experiences": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Real observations or anecdotes owned by the writer.",
                },
                "strong_opinions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Genuine contrarian or personal beliefs held by the writer.",
                },
                "verified_facts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Verified background facts safe to reference.",
                },
                "phrases_to_avoid": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Words or phrases the writer dislikes.",
                },
                "append": {
                    "type": "boolean",
                    "description": "Append to existing samples/anchors instead of replacing.",
                    "default": False,
                },
                "context": _CONTEXT_SCHEMA,
            },
            "required": ["author_id", "samples"],
        },
    },
    {
        "name": "list_voice_profiles",
        "description": "List saved writer voice profiles, corpus readiness ('ready' >= 500 words), context partitions, and sentence cadence stats.",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        },
    },
    {
        "name": "prepare_voice_brief",
        "description": (
            "Retrieve 3-4 diverse verbatim exemplars, empirical voice metrics, learned edit rules, "
            "and verified fact anchors so the LLM writes naturally in the user's real voice."
        ),
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "author_id": {"type": "string", "description": "Target saved author_id."},
                "topic": {"type": "string", "description": "Subject, thesis, or writing prompt."},
                "facts_or_notes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional verified facts, quotes, or sources the draft may cite.",
                },
                "target_words": {
                    "type": "integer",
                    "minimum": 80,
                    "maximum": 6000,
                    "default": 800,
                },
                "format_hint": {
                    "type": "string",
                    "description": "Optional format (e.g., 'newsletter', 'personal essay', 'memo').",
                },
                "context": _CONTEXT_SCHEMA,
            },
            "required": ["author_id", "topic"],
        },
    },
    {
        "name": "check_draft_hygiene",
        "description": (
            "Run non-circular hygiene checks + local neural Fast-DetectGPT/GLTR/Discourse AI detector on a draft, "
            "returning structural issues, overall AI probability, per-paragraph heatmap, and flagged spans."
        ),
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "draft_text": {"type": "string", "description": "Completed draft text to verify."},
                "author_id": {"type": "string", "description": "Optional author_id for vocabulary whitelisting & copying checks."},
                "facts_or_notes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Verified facts/sources supplied for the draft.",
                },
                "run_neural_detector": {
                    "type": "boolean",
                    "default": True,
                    "description": "Run local SmolLM2-135M neural probability curvature scorer (default True).",
                },
                "metrics_version": {
                    "type": "string",
                    "enum": ["v1", "v2"],
                    "default": "v1",
                    "description": "Quality evaluator version ('v1' lightweight; 'v2' uses NLI, MiniLM STS, CISR style & CoLA encoders).",
                },
                "original_text": {
                    "type": "string",
                    "description": "Optional source text when checking a rewrite under metrics_version='v2'.",
                },
            },
            "required": ["draft_text"],
        },
    },
    {
        "name": "learn_from_edits",
        "description": (
            "Capture real user edits from generated_draft -> user_final_draft, learning deleted phrases, "
            "recency-weighted personal lexicon words, and cadence shifts into the writer's profile."
        ),
        "annotations": {
            "readOnlyHint": False,
            "idempotentHint": False,
            "destructiveHint": False,
        },
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "author_id": {"type": "string", "description": "Saved writer author_id."},
                "generated_draft": {"type": "string", "description": "Original generated draft text before edits."},
                "user_final_draft": {"type": "string", "description": "Final revised draft accepted/edited by the user."},
                "context": _CONTEXT_SCHEMA,
            },
            "required": ["author_id", "generated_draft", "user_final_draft"],
        },
    },
    {
        "name": "humanize_flagged_spans",
        "description": (
            "Rewrite high-curvature flagged text using AuthorMist-3B GRPO (when cached) or Qwen2.5-0.5B "
            "entropy control with strict Fact Lock verification and SmolLM2-135M Best-of-K reranking."
        ),
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "draft_text": {"type": "string", "description": "Draft text whose flagged spans should be refined."},
                "author_id": {"type": "string", "description": "Optional saved writer profile ID for sentence length & contraction cues."},
                "strength": {
                    "type": "string",
                    "enum": ["light", "balanced", "strong"],
                    "default": "balanced",
                    "description": "Rewrite strength controlling target entropy and semantic freedom.",
                },
                "max_edits": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "default": 4,
                    "description": "Maximum number of flagged sentences to refine (Qwen fallback mode).",
                },
                "num_candidates": {
                    "type": "integer",
                    "minimum": 2,
                    "maximum": 8,
                    "default": 3,
                    "description": "Candidate rewrites sampled per pass.",
                },
                "backend": {
                    "type": "string",
                    "enum": [
                        "auto",
                        "authormist",
                        "gguf",
                        "ollama",
                        "openai",
                        "openai_compatible",
                        "chatgpt",
                        "qwen",
                    ],
                    "default": "auto",
                    "description": (
                        "Stage-4 generator backend ('auto' checks local GGUF/AuthorMist, OpenAI/compatible API, "
                        "Ollama, then HuggingFace Qwen2.5-0.5B)."
                    ),
                },
                "model_name": {
                    "type": "string",
                    "description": (
                        "Optional user-supplied model override: GGUF file path (gguf/authormist), "
                        "Ollama model tag (e.g. 'qwen3.5:9b'), or OpenAI-compatible model ID (e.g. 'gpt-4o-mini')."
                    ),
                },
                "base_url": {
                    "type": "string",
                    "description": "Optional custom base URL for Ollama or OpenAI-compatible endpoints.",
                },
                "metrics_version": {
                    "type": "string",
                    "enum": ["v1", "v2"],
                    "default": "v1",
                    "description": "Quality evaluator version ('v1' heuristic; 'v2' pretrained NLI + MiniLM + CISR + CoLA).",
                },
            },
            "required": ["draft_text"],
        },
    },
]

PROMPTS_SPEC: List[Dict[str, Any]] = [
    {
        "name": "write-in-my-voice",
        "description": "Prepare a verbatim voice brief and draft naturally in the writer's real voice, then run hygiene verification.",
        "arguments": [
            {"name": "author_id", "description": "Saved voice profile ID.", "required": True},
            {"name": "topic", "description": "Topic, prompt, or thesis to write about.", "required": True},
            {"name": "facts_or_notes", "description": "Comma- or newline-separated verified notes/sources.", "required": False},
        ],
    },
    {
        "name": "edit-draft-hygiene",
        "description": "Audit a draft for robotic AI clichés, forged self-history, unsourced claims, and mechanical phrasing.",
        "arguments": [
            {"name": "draft_text", "description": "Draft text to review and tighten.", "required": True},
            {"name": "author_id", "description": "Optional saved voice profile ID.", "required": False},
        ],
    },
]


def _require_str(args: Dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise InvalidParamsError(f"Missing or invalid required string argument: '{key}'.")
    return val.strip()


def _optional_str_list(args: Dict[str, Any], key: str) -> List[str]:
    val = args.get(key)
    if val is None:
        return []
    if isinstance(val, str):
        return [s.strip() for s in re_split_lines(val) if s.strip()]
    if isinstance(val, list) and all(isinstance(x, str) for x in val):
        return [x.strip() for x in val if x.strip()]
    raise InvalidParamsError(f"Argument '{key}' must be a string or list of strings.")


def re_split_lines(text: str) -> List[str]:
    return [line.strip() for line in text.replace("\r\n", "\n").split("\n") if line.strip()]


def handle_list_tools() -> Dict[str, Any]:
    return {"tools": TOOLS_SPEC}


def handle_list_prompts() -> Dict[str, Any]:
    return {"prompts": PROMPTS_SPEC}


def handle_get_prompt(name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    args = arguments or {}
    if name == "write-in-my-voice":
        author_id = _require_str(args, "author_id")
        topic = _require_str(args, "topic")
        notes = args.get("facts_or_notes", "")
        notes_note = f"\nUse these verified notes: {notes}" if notes else ""
        return {
            "description": f"Draft in {author_id}'s voice using MCP Stage-1 brief, then run hygiene and local AuthorMist humanization.",
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": (
                            f"1. [Stage 1 — MCP Voice Conditioning] Call `prepare_voice_brief` with author_id='{author_id}', topic='{topic}'."
                            f"{notes_note}\n"
                            "2. Study the verbatim exemplars and empirical rhythm carefully, then draft organically "
                            "around verified facts only (no invented history, people, or generic section headers).\n"
                            "3. [Audit] Call `check_draft_hygiene` with author_id and supplied facts_or_notes on your draft.\n"
                            "4. [Stage 2 — Local De-AI & Fact/Voice Guard] If `ai_probability >= 50` or any paragraph in "
                            "`paragraph_heatmap` is >= 55, call `humanize_flagged_spans` (author_id, strength='balanced' or 'strong', "
                            "backend='auto'), verify `quality_metrics` (`fact_fidelity_score == 100`, `voice_closeness_score`), "
                            "and resolve any remaining phrasing/hygiene issues before presenting the final text."
                        ),
                    },
                }
            ],
        }

    if name == "edit-draft-hygiene":
        draft_text = _require_str(args, "draft_text")
        author_id = args.get("author_id", "")
        author_clause = f" with author_id='{author_id}'" if author_id else ""
        return {
            "description": "Inspect draft with check_draft_hygiene and tighten flagged lines.",
            "messages": [
                {
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": (
                            f"Call `check_draft_hygiene`{author_clause} on the draft below, fix only the genuine "
                            "hygiene/factual/tic issues reported without sanitizing real voice texture, and return the edited draft:\n\n"
                            f"{draft_text}"
                        ),
                    },
                }
            ],
        }

    raise InvalidParamsError(f"Unknown prompt: '{name}'")


def handle_call_tool(name: str, arguments: Optional[Dict[str, Any]] = None, store: Optional[VoiceStore] = None) -> Dict[str, Any]:
    args = arguments if isinstance(arguments, dict) else {}
    active_store = store or STORE

    if name == "save_voice_profile":
        author_id = _require_str(args, "author_id")
        raw_samples = args.get("samples")
        if isinstance(raw_samples, str) and raw_samples.strip():
            samples = [raw_samples]
        elif isinstance(raw_samples, list) and raw_samples and all(isinstance(s, str) for s in raw_samples):
            samples = raw_samples
        else:
            raise InvalidParamsError("Argument 'samples' must be a non-empty string or list of strings.")

        anchors = PersonalAnchors(
            lived_experiences=_optional_str_list(args, "lived_experiences"),
            strong_opinions=_optional_str_list(args, "strong_opinions"),
            verified_facts=_optional_str_list(args, "verified_facts"),
            phrases_to_avoid=_optional_str_list(args, "phrases_to_avoid"),
        )
        try:
            record = active_store.save(
                author_id=author_id,
                samples=samples,
                display_name=args.get("display_name"),
                personal_anchors=anchors,
                append=bool(args.get("append", False)),
                context=str(args.get("context", "general") or "general"),
            )
        except ValueError as exc:
            raise InvalidParamsError(str(exc)) from exc
        payload = {
            "status": "saved",
            "author_id": record.author_id,
            "display_name": record.display_name,
            "word_count": record.word_count,
            "sample_count": record.sample_count,
            "quality_status": record.quality_status,
            "contexts": sorted(record.context_samples.keys()) or ["general"],
            "style_metrics": record.style_metrics,
        }
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

    if name == "list_voice_profiles":
        try:
            profiles = active_store.list_profiles()
        except (ValueError, OSError) as exc:
            return {"isError": True, "content": [{"type": "text", "text": f"[{type(exc).__name__}] {exc}"}]}
        return {"content": [{"type": "text", "text": json.dumps({"profiles": profiles}, indent=2)}]}

    if name == "prepare_voice_brief":
        author_id = _require_str(args, "author_id")
        topic = _require_str(args, "topic")
        try:
            voice = active_store.load(author_id)
        except ValueError as exc:
            return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        if voice is None:
            return {
                "isError": True,
                "content": [{
                    "type": "text",
                    "text": f"Voice profile '{author_id}' not found. Call save_voice_profile first with authentic writing samples.",
                }],
            }
        facts = _optional_str_list(args, "facts_or_notes")
        target_words = int(args.get("target_words", 800))
        format_hint = args.get("format_hint")
        try:
            brief = VoiceBriefBuilder.build(
                voice=voice,
                topic=topic,
                facts_or_notes=facts,
                target_words=target_words,
                format_hint=format_hint,
                context=str(args.get("context", "general") or "general"),
            )
        except ValueError as exc:
            raise InvalidParamsError(str(exc)) from exc
        return {"content": [{"type": "text", "text": brief["brief_markdown"]}]}

    if name == "check_draft_hygiene":
        draft_text = _require_str(args, "draft_text")
        author_id = args.get("author_id")
        try:
            voice = active_store.load(author_id) if isinstance(author_id, str) and author_id.strip() else None
        except ValueError as exc:
            return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        facts = _optional_str_list(args, "facts_or_notes")
        run_neural = bool(args.get("run_neural_detector", True))
        metrics_ver = str(args.get("metrics_version", "v1") or "v1").strip().lower()
        if metrics_ver not in ("v1", "v2"):
            raise InvalidParamsError("Argument 'metrics_version' must be 'v1' or 'v2'.")
        try:
            report = HygieneAuditor.audit(
                draft_text=draft_text,
                voice=voice,
                facts_or_notes=facts,
                run_neural_detector=run_neural,
            )
            payload = report.to_dict()
            if metrics_ver == "v2":
                orig_ref = args.get("original_text")
                orig_str = orig_ref.strip() if isinstance(orig_ref, str) and orig_ref.strip() else draft_text
                payload["quality_metrics_v2"] = QualityEvaluatorV2.evaluate(
                    original_text=orig_str,
                    revised_text=draft_text,
                    voice=voice,
                    run_neural_detector=run_neural,
                    facts_or_notes=facts,
                ).to_dict()
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            return {"isError": True, "content": [{"type": "text", "text": f"[{type(exc).__name__}] {exc}"}]}
        return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}

    if name == "learn_from_edits":
        author_id = _require_str(args, "author_id")
        generated_draft = _require_str(args, "generated_draft")
        user_final_draft = _require_str(args, "user_final_draft")
        try:
            summary = active_store.learn_from_edits(
                author_id=author_id,
                generated_draft=generated_draft,
                user_final_draft=user_final_draft,
                context=str(args.get("context", "general") or "general"),
            )
        except KeyError as exc:
            return {
                "isError": True,
                "content": [{"type": "text", "text": str(exc)}],
            }
        except ValueError as exc:
            raise InvalidParamsError(str(exc)) from exc
        return {"content": [{"type": "text", "text": json.dumps(summary, indent=2)}]}

    if name == "humanize_flagged_spans":
        draft_text = _require_str(args, "draft_text")
        author_id = args.get("author_id")
        try:
            voice = active_store.load(author_id) if isinstance(author_id, str) and author_id.strip() else None
        except ValueError as exc:
            return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        strength = str(args.get("strength", "balanced") or "balanced")
        max_edits = int(args.get("max_edits", 4))
        num_candidates = int(args.get("num_candidates", 3))
        backend = str(args.get("backend", "auto") or "auto")
        model_name = args.get("model_name")
        base_url = args.get("base_url")
        metrics_ver = str(args.get("metrics_version", "v1") or "v1")
        try:
            report = EntropyRewriter.rewrite(
                text=draft_text,
                voice=voice,
                strength=strength,
                max_edits=max_edits,
                num_candidates=num_candidates,
                backend=backend,
                metrics_version=metrics_ver,
                model_name=str(model_name).strip() if isinstance(model_name, str) and model_name.strip() else None,
                base_url=str(base_url).strip() if isinstance(base_url, str) and base_url.strip() else None,
            )
        except ValueError as exc:
            raise InvalidParamsError(str(exc)) from exc
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"[{type(exc).__name__}] {exc}"}],
            }
        return {"content": [{"type": "text", "text": json.dumps(report.to_dict(), indent=2)}]}

    return {"isError": True, "content": [{"type": "text", "text": f"Unknown tool: '{name}'"}]}


def _write_jsonrpc(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_jsonrpc_message(raw_line: str, store: Optional[VoiceStore] = None) -> Optional[Dict[str, Any]]:
    """Process a single JSON-RPC 2.0 request line; return response dict or None for notifications."""
    try:
        req = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}

    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or "method" not in req:
        return {"jsonrpc": "2.0", "id": req.get("id") if isinstance(req, dict) else None,
                "error": {"code": -32600, "message": "Invalid Request"}}

    req_id = req.get("id")
    method = req["method"]
    params = req.get("params") or {}

    # JSON-RPC Notification (id omitted or None)
    if req_id is None:
        logger.debug("MCP notification received: %s", method)
        return None

    try:
        if method == "initialize":
            protocol = params.get("protocolVersion", "2024-11-05")
            result = {
                "protocolVersion": protocol,
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "capabilities": {"tools": {}, "prompts": {}},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = handle_list_tools()
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments")
            result = handle_call_tool(tool_name, tool_args, store=store)
        elif method == "prompts/list":
            result = handle_list_prompts()
        elif method == "prompts/get":
            prompt_name = params.get("name", "")
            prompt_args = params.get("arguments")
            result = handle_get_prompt(prompt_name, prompt_args)
        elif method == "resources/list":
            result = {"resources": []}
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except InvalidParamsError as exc:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
    except Exception as exc:
        logger.exception("Unhandled error handling MCP method '%s'", method)
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(exc)}}


def run_mcp_server() -> None:
    """Stdio JSON-RPC 2.0 event loop."""
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    logger.info("%s v%s listening on stdio", SERVER_NAME, SERVER_VERSION)
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        response = handle_jsonrpc_message(stripped)
        if response is not None:
            _write_jsonrpc(response)


if __name__ == "__main__":
    run_mcp_server()
