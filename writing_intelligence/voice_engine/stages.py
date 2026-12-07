"""
Modular Multi-Stage Writing & Humanization Pipeline Components.

Breaks Stage-2 rewriting into explicit, single-responsibility stages:
- Stage 3 (StructuralPreparer): long colon-clause splitting, paragraph segmentation,
  numeric-density routing, and chunking.
- Stage 4 (CandidateGenerator): cross-platform local AuthorMist-3B runtime discovery,
  output sanitization, entity-anchored prefill generation, and CLI execution.
- Stage 6 (CandidateSelector): distributional anti-AI penalty, MiniLM STS / DeBERTa NLI
  filtering, multi-objective scoring, target gating, and escalation triggers.
"""

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from writing_intelligence.ingestion.preprocessor import NonDestructivePreprocessor
from writing_intelligence.voice_engine.ai_detector import AIDetector
from writing_intelligence.voice_engine.quality_metrics import (
    QualityEvaluator,
    check_fluency_syntax,
    extract_numeric_tokens,
)
from writing_intelligence.voice_engine.quality_metrics_v2 import QualityEvaluatorV2
from writing_intelligence.voice_engine.voice_store import VoiceRecord


MODE_TARGETS: Dict[str, Dict[str, float]] = {
    "light": {"temp_base": 0.62, "target_doc_ai": 42.0, "target_para_ai": 48.0, "voice_weight": 0.35},
    "balanced": {"temp_base": 0.72, "target_doc_ai": 34.0, "target_para_ai": 40.0, "voice_weight": 0.15},
    "strong": {"temp_base": 0.75, "target_doc_ai": 28.0, "target_para_ai": 35.0, "voice_weight": 0.08},
}


@dataclass
class StagePlan:
    """Output of Stage 3 structural planning."""

    mode: str
    paragraphs: List[str]
    dense_num_count: int
    use_full_doc: bool
    paragraph_num_counts: List[int] = field(default_factory=list)


class StructuralPreparer:
    """Stage 3: Structural decomposition, cadence pre-splitting, and numeric-density routing."""

    @staticmethod
    def segment_paragraphs(text: str) -> List[str]:
        return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]

    @staticmethod
    def is_protected_paragraph(paragraph: str) -> bool:
        return len(paragraph.split()) < 12 or paragraph.startswith("#") or paragraph == "---"

    @staticmethod
    def split_long_colon_sentences(text: str) -> str:
        """Break monolithic 36+ word colon-chained clauses into crisp sentences to prevent flat cadence."""
        sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(text) if s.strip()]
        out: List[str] = []
        for s in sents:
            if len(s.split()) >= 36 and ": " in s:
                left, right = s.split(": ", 1)
                if len(left.split()) >= 6 and len(right.split()) >= 6:
                    right_cap = right[0].upper() + right[1:] if right else right
                    out.append(left.rstrip(".:;") + ".")
                    out.append(right_cap)
                    continue
            out.append(s)
        return " ".join(out)

    @classmethod
    def chunk_paragraph(cls, paragraph: str, num_count: int) -> Tuple[int, List[str]]:
        """Segment paragraph into 1-sentence (dense stats) or 2-sentence chunks."""
        sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(paragraph) if s.strip()]
        if len(sents) < 2:
            return 1, [paragraph]
        step = 1 if num_count >= 6 else 2
        chunks = [" ".join(sents[i : i + step]) for i in range(0, len(sents), step)]
        return step, chunks

    @classmethod
    def plan_strategy(cls, text: str, mode: str) -> StagePlan:
        """Route low-density docs (<6 numeric tokens) to full-doc trials and dense docs to paragraph/chunk mode."""
        paras = cls.segment_paragraphs(text)
        dense_nums = len(extract_numeric_tokens(text))
        para_nums = [len(extract_numeric_tokens(p)) for p in paras]
        return StagePlan(
            mode=mode,
            paragraphs=paras,
            dense_num_count=dense_nums,
            use_full_doc=(mode != "light" and dense_nums < 6),
            paragraph_num_counts=para_nums,
        )

    @staticmethod
    def protect_urls(text: str) -> Tuple[str, Dict[str, str]]:
        """Replace URLs with plain alphabetic tokens during Stage-4 paraphrasing so models don't corrupt links."""
        mapping: Dict[str, str] = {}
        tags = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta")

        def _repl(match: re.Match) -> str:
            raw = match.group(0)
            trail = ""
            while raw and raw[-1] in ".,;:!?)":
                trail = raw[-1] + trail
                raw = raw[:-1]
            idx = len(mapping)
            token = f"ProjectLink{tags[idx] if idx < len(tags) else idx}"
            mapping[token] = raw
            return token + trail

        return re.sub(r"https?://\S+", _repl, text), mapping

    @staticmethod
    def restore_urls(text: str, mapping: Dict[str, str]) -> str:
        """Restore protected URL tokens verbatim after Stage-4 generation."""
        out = text
        for token, url in mapping.items():
            out = re.sub(re.escape(token), lambda _: url, out, flags=re.IGNORECASE)
        return out


class CandidateGenerator:
    """Stage 4: Pluggable candidate generation (AuthorMist/GGUF, Ollama, OpenAI-compatible APIs)."""

    AUTHORMIST_MODEL_ID = "authormist/authormist-originality (Qwen2.5-3B-GRPO Q4_K_M)"

    @staticmethod
    def resolve_llama_cli() -> Optional[Path]:
        """Locate llama-completion binary across Windows, POSIX, env overrides, and PATH."""
        exe_env = os.environ.get("DOBBO_LLAMA_CPP_EXE", "").strip()
        repo_root = Path(__file__).resolve().parents[2]
        runtime_dir = repo_root / ".runtime" / "llama_cpp"
        candidates = [Path(exe_env)] if exe_env else [
            runtime_dir / "llama-completion.exe",
            runtime_dir / "llama-completion",
        ]
        exe_path = next((p for p in candidates if p and p.exists()), None)
        if exe_path is None:
            which_bin = shutil.which("llama-completion") or shutil.which("llama-completion.exe")
            exe_path = Path(which_bin) if which_bin else None
        return exe_path if (exe_path is not None and exe_path.exists()) else None

    @classmethod
    def resolve_authormist_paths(cls) -> Optional[Tuple[str, str]]:
        """Locate llama-completion binary and cached AuthorMist 3B (or explicit DOBBO_GGUF_PATH) checkpoint."""
        exe_path = cls.resolve_llama_cli()
        if exe_path is None:
            return None

        gguf_env = os.environ.get("DOBBO_AUTHORMIST_GGUF", "").strip() or os.environ.get("DOBBO_GGUF_PATH", "").strip()
        if gguf_env:
            g_path = Path(gguf_env)
            return (str(exe_path), str(g_path)) if g_path.exists() else None

        for hub_name in ("models--mradermacher--authormist-originality-GGUF", "models--unsloth--Qwen3.5-9B-GGUF"):
            hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / hub_name / "snapshots"
            if not hub_dir.exists():
                continue
            ggufs = sorted(hub_dir.glob("*/*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True)
            if ggufs:
                return str(exe_path), str(ggufs[0])
        return None

    @staticmethod
    def _build_paraphrase_prompt(block_text: str) -> str:
        return (
            "Please paraphrase the following text to make it more human-like while preserving the original meaning"
            f" and keeping every exact number, percentage, date, and name:\n\n{block_text}"
        )

    @staticmethod
    def _post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """POST JSON payload and return parsed JSON object with clear provider error messages."""
        req_headers = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise RuntimeError(f"Provider HTTP {exc.code} from {url}: {err_body or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Failed connecting to provider endpoint {url}: {exc}") from exc
        try:
            return json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Provider {url} returned invalid JSON: {exc}") from exc

    @classmethod
    def run_ollama_chat(
        cls,
        block_text: str,
        model_name: Optional[str] = None,
        temp: float = 0.72,
        seed: int = 42,
        base_url: Optional[str] = None,
        prefill: str = "",
    ) -> str:
        """Generate a human-like paraphrase candidate via local/remote Ollama /api/chat."""
        host = (base_url or os.environ.get("OLLAMA_HOST", "") or "http://127.0.0.1:11434").rstrip("/")
        model = model_name or os.environ.get("DOBBO_OLLAMA_MODEL", "").strip() or "qwen3.5:9b"
        messages = [
            {"role": "system", "content": "Output only the paraphrased prose with no preamble or markdown wrappers."},
            {"role": "user", "content": cls._build_paraphrase_prompt(block_text)},
        ]
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
        data = cls._post_json(
            f"{host}/api/chat",
            {
                "model": model,
                "stream": False,
                "messages": messages,
                "options": {"temperature": round(temp, 2), "seed": int(seed), "repeat_penalty": 1.09, "min_p": 0.03},
            },
        )
        content = ((data.get("message") or {}).get("content") or "").strip()
        raw = re.sub(r"\s{2,}", " ", (prefill + content).strip()) if prefill else content
        return cls.clean_authormist_output(raw, block_text)

    @classmethod
    def run_openai_compatible_chat(
        cls,
        block_text: str,
        model_name: Optional[str] = None,
        temp: float = 0.72,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        prefill: str = "",
    ) -> str:
        """Generate a paraphrase candidate via any OpenAI-compatible /v1/chat/completions endpoint (OpenAI, LM Studio, vLLM, Groq)."""
        url_root = (
            base_url
            or os.environ.get("DOBBO_OPENAI_BASE_URL", "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
            or "https://api.openai.com/v1"
        ).rstrip("/")
        key = api_key or os.environ.get("DOBBO_OPENAI_API_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        model = model_name or os.environ.get("DOBBO_OPENAI_MODEL", "").strip() or "gpt-4o-mini"
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        user_msg = cls._build_paraphrase_prompt(block_text)
        if prefill:
            user_msg += f"\n\nStart your response cleanly with: {prefill.strip()}"
        data = cls._post_json(
            f"{url_root}/chat/completions",
            {
                "model": model,
                "temperature": round(temp, 2),
                "messages": [
                    {"role": "system", "content": "Output only the paraphrased prose preserving every number, percentage, date, and name. Never add markdown or explanations."},
                    {"role": "user", "content": user_msg},
                ],
            },
            headers=headers,
        )
        choices = data.get("choices") or []
        content = (((choices[0] if choices else {}).get("message") or {}).get("content") or "").strip()
        return cls.clean_authormist_output(content, block_text)

    @staticmethod
    def clean_authormist_output(raw: str, source_text: str) -> str:
        """Strip chat wrappers, stray decimal whitespace, compound echoes, and restore mixed-case brands."""
        text = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
        if text.endswith("[end of text]"):
            text = text[: -len("[end of text]")].strip()

        lines = [
            ln for ln in text.splitlines()
            if not (ln.strip() and len(ln.strip().split()) <= 3 and not re.search(r"[.!?:]", ln))
        ]
        while lines and re.match(
            r"^(?:here(?:'s| is)\b.*?:|sure[,!.]?|paraphrased(?:\s+text)?:)\s*$",
            lines[0].strip(),
            re.I,
        ):
            lines.pop(0)
        while lines and re.match(
            r"^(?:is this clearer\b|would you like\b|let me know\b|hope this helps\b|feel free to\b|"
            r"so basically what we have\b|i have (?:edited|paraphrased|rewritten|updated|revised)\b|"
            r"note:\s|here(?:'s| is) the (?:revised|paraphrased)\b)",
            lines[-1].strip(),
            re.I,
        ):
            lines.pop()
        text = "\n".join(lines).strip()
        text = re.sub(r"\n{3,}", "\n\n", text)

        text = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", text)
        text = re.sub(
            r"\b(?:KNOWN|ORIGINAL|PARAPHRASED|REVISED)\s+(?:TEXT|NAME|INFO|AUTHOR)\s*:\s*(?:(?:user|assistant|system)\b)?\s*",
            "",
            text,
            flags=re.I,
        )
        text = re.sub(r"(?:^|\n)\s*(?:Message|User|Assistant|System)\s*:\s*", "\n", text, flags=re.I)
        text = re.sub(r"\n{3,}", "\n\n", text)

        text = re.sub(r"\b([a-z]{3,})\s+((?:[a-z]+-)+\1(?:-[a-z]+)*|\1-[a-z-]+)\b", r"\2", text, flags=re.I)

        for tok in set(re.findall(r"\b[A-Za-z]+[A-Z][A-Za-z0-9]*\b", source_text)):
            parts = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z]|$)", tok)
            if len(parts) >= 2:
                split_pat = r"\b" + r"\s*".join(re.escape(p) for p in parts) + r"\b"
                text = re.sub(split_pat, tok, text, flags=re.I)

        return text.strip()

    @staticmethod
    def entity_prefill_for(orig: str, missing_ents: List[str]) -> str:
        """Build a short generic prefix up through a dropped leading proper entity for chunk retry."""
        if not missing_ents:
            return ""
        words = orig.split()
        miss_set = {m.lower() for m in missing_ents}
        for idx, w in enumerate(words[:8]):
            clean_w = re.sub(r"[^a-z0-9]", "", w.lower())
            if clean_w in miss_set:
                return " ".join(words[: idx + 1]) + " "
        return ""

    @classmethod
    def run_authormist_cli(
        cls,
        exe_path: str,
        gguf_path: str,
        block_text: str,
        temp: float = 0.70,
        top_p: float = 0.95,
        min_p: float = 0.03,
        rep_penalty: float = 1.09,
        seed: int = 42,
        prefill: str = "",
    ) -> str:
        """Execute AuthorMist-3B via llama-completion subprocess using canonical paraphrase conditioning."""
        if not Path(exe_path).exists():
            raise FileNotFoundError(f"llama-completion binary not found at '{exe_path}'.")
        if not Path(gguf_path).exists():
            raise FileNotFoundError(f"GGUF checkpoint not found at '{gguf_path}'.")

        QualityEvaluatorV2.release_cached_models()
        prompt_user = cls._build_paraphrase_prompt(block_text)
        chatml = (
            "<|im_start|>user\n"
            f"{prompt_user}<|im_end|>\n"
            f"<|im_start|>assistant\n{prefill}"
        )
        word_budget = max(120, min(900, int(len(block_text.split()) * 2.2) + 80))
        ctx_len = max(512, min(2048, int(len(chatml.split()) * 1.8) + word_budget + 192))
        threads = str(max(2, min(8, (os.cpu_count() or 4) - 1)))

        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
            tf.write(chatml)
            prompt_file = tf.name

        try:
            def _invoke(ctx: int) -> subprocess.CompletedProcess:
                cmd = [
                    exe_path,
                    "-m", gguf_path,
                    "-f", prompt_file,
                    "-no-cnv",
                    "--no-display-prompt",
                    "--no-warmup",
                    "-c", str(ctx),
                    "-n", str(word_budget),
                    "-t", threads,
                    "-s", str(seed),
                    "--temp", f"{temp:.2f}",
                    "--top-p", f"{top_p:.2f}",
                    "--min-p", f"{min_p:.2f}",
                    "--repeat-penalty", f"{rep_penalty:.2f}",
                    "-r", "<|im_end|>",
                ]
                return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)

            try:
                proc = _invoke(ctx_len)
                if proc.returncode != 0 and ctx_len > 512 and "unable to create context" in (proc.stderr or "").lower():
                    logging.getLogger("kaboo.stages").warning(
                        "llama-completion context %d failed (low RAM/pagefile); retrying with -c 512.", ctx_len
                    )
                    proc = _invoke(512)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"llama-completion timed out after {exc.timeout}s for '{Path(gguf_path).name}'.") from exc
            except OSError as exc:
                raise RuntimeError(f"Failed to execute llama-completion ('{exe_path}'): {exc}") from exc

            if proc.returncode != 0:
                stderr_tail = (proc.stderr or "").strip()[-400:]
                raise RuntimeError(
                    f"llama-completion failed (exit {proc.returncode}) using '{Path(gguf_path).name}': {stderr_tail or 'no stderr output'}"
                )
            raw = proc.stdout or ""
            if prefill:
                raw = re.sub(r"\s{2,}", " ", (prefill + raw).strip())
            return cls.clean_authormist_output(raw, block_text)
        finally:
            Path(prompt_file).unlink(missing_ok=True)

    @classmethod
    def make_generator(
        cls,
        backend: str = "auto",
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Optional[Tuple[str, Callable[[str, float, int, str], str]]]:
        """Resolve a pluggable Stage-4 candidate generator `(model_id, fn(block_text, temp, seed, prefill))`."""
        b = (backend or "auto").strip().lower()

        def _gguf_entry(exe_path: str, gguf_path: str) -> Tuple[str, Callable[[str, float, int, str], str]]:
            model_id = (
                cls.AUTHORMIST_MODEL_ID
                if "authormist" in Path(gguf_path).name.lower()
                else f"gguf:{Path(gguf_path).stem}"
            )
            return model_id, (
                lambda txt, temp=0.70, seed=42, prefill="": cls.run_authormist_cli(
                    exe_path, gguf_path, txt, temp=temp, seed=seed, prefill=prefill
                )
            )

        if b in ("authormist", "gguf"):
            if model_name and Path(model_name).is_file():
                exe = cls.resolve_llama_cli()
                if exe is not None:
                    return _gguf_entry(str(exe), str(Path(model_name)))
            am_paths = cls.resolve_authormist_paths()
            if not am_paths:
                raise FileNotFoundError(
                    "AuthorMist/GGUF runtime unavailable: ensure .runtime/llama_cpp/llama-completion "
                    "and cached authormist-originality.Q4_K_M.gguf or DOBBO_GGUF_PATH exist."
                )
            return _gguf_entry(am_paths[0], am_paths[1])

        if b == "ollama":
            resolved = model_name or os.environ.get("DOBBO_OLLAMA_MODEL", "").strip() or "qwen3.5:9b"
            return f"ollama:{resolved}", (
                lambda txt, temp=0.72, seed=42, prefill="": cls.run_ollama_chat(
                    txt, model_name=resolved, temp=temp, seed=seed, base_url=base_url, prefill=prefill
                )
            )

        if b in ("openai", "openai_compatible", "chatgpt"):
            resolved = model_name or os.environ.get("DOBBO_OPENAI_MODEL", "").strip() or "gpt-4o-mini"
            return f"openai:{resolved}", (
                lambda txt, temp=0.72, seed=42, prefill="": cls.run_openai_compatible_chat(
                    txt, model_name=resolved, temp=temp, base_url=base_url, api_key=api_key, prefill=prefill
                )
            )

        if b == "auto":
            am_paths = cls.resolve_authormist_paths()
            if am_paths:
                return _gguf_entry(am_paths[0], am_paths[1])
            if (
                os.environ.get("DOBBO_OPENAI_API_KEY", "").strip()
                or os.environ.get("OPENAI_API_KEY", "").strip()
                or os.environ.get("DOBBO_OPENAI_BASE_URL", "").strip()
                or os.environ.get("OPENAI_BASE_URL", "").strip()
            ):
                resolved = model_name or os.environ.get("DOBBO_OPENAI_MODEL", "").strip() or "gpt-4o-mini"
                return f"openai:{resolved}", (
                    lambda txt, temp=0.72, seed=42, prefill="": cls.run_openai_compatible_chat(
                        txt, model_name=resolved, temp=temp, base_url=base_url, api_key=api_key, prefill=prefill
                    )
                )
            if os.environ.get("DOBBO_OLLAMA_MODEL", "").strip() or os.environ.get("OLLAMA_HOST", "").strip():
                resolved = model_name or os.environ.get("DOBBO_OLLAMA_MODEL", "").strip() or "qwen3.5:9b"
                return f"ollama:{resolved}", (
                    lambda txt, temp=0.72, seed=42, prefill="": cls.run_ollama_chat(
                        txt, model_name=resolved, temp=temp, seed=seed, base_url=base_url, prefill=prefill
                    )
                )
        return None


class CandidateSelector:
    """Stage 6: Multi-objective ranking across AI probability, distributional cadence, STS, NLI, and voice."""

    @staticmethod
    def safe_sts_cosine(orig: str, rev: str) -> float:
        """Return MiniLM STS document cosine when cached locally, else 1.0."""
        try:
            from transformers import AutoModel
            import torch

            def _run(tok: Any, mod: Any) -> float:
                embs = QualityEvaluatorV2._mean_pool_embeddings(tok, mod, [orig, rev])
                return float(torch.sum(embs[0] * embs[1]).item())

            return float(QualityEvaluatorV2._with_model(QualityEvaluatorV2.STS_REPO, AutoModel, False, _run))
        except FileNotFoundError:
            return 1.0
        except Exception as exc:
            logging.getLogger("kaboo.stages").warning("MiniLM STS scoring skipped: %s", exc)
            return 1.0

    @staticmethod
    def safe_nli_max_contradiction(orig: str, rev: str) -> float:
        """Return max un-entailed forward NLI contradiction score when DeBERTa NLI is cached locally."""
        try:
            _, _, max_contra, flagged = QualityEvaluatorV2._score_nli(orig, rev, keep_cached=False)
            unentailed = [
                float(f["contradiction"])
                for f in flagged
                if f.get("direction") == "forward" and float(f.get("entailment", 0.0)) < 0.75
            ]
            return max(unentailed) if unentailed else (float(max_contra) if not flagged else 0.0)
        except FileNotFoundError:
            return 0.0
        except Exception as exc:
            logging.getLogger("kaboo.stages").warning("DeBERTa NLI scoring skipped: %s", exc)
            return 0.0

    @staticmethod
    def distributional_ai_penalty(rep: Any, cand_text: str, orig_text: Optional[str] = None) -> float:
        """Penalize deep token curvature, top-100 predictability, uniform cadence, and untouched LLM lines."""
        sig = getattr(rep, "signals", None) or {}
        top100 = float(sig.get("win_top100_mean", 0.75))
        tail1k = float(sig.get("win_tail1k_mean", 0.10))
        sent_cv = float(sig.get("sent_cv", 0.45))
        z_mean = float(sig.get("win_z_mean", 0.0))
        z_min = float(sig.get("win_z_min", 0.0))
        sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(cand_text) if s.strip()]
        pen = max(0.0, top100 - 0.75) * 110.0 + max(0.0, 0.10 - tail1k) * 90.0
        if z_mean < -4.2:
            pen += (-4.2 - z_mean) * 6.0
        if z_min < -5.5:
            pen += (-5.5 - z_min) * 5.0
        if len(sents) >= 3:
            pen += max(0.0, 0.42 - sent_cv) * 18.0
        if orig_text:
            leaked = sum(1 for s in sents if len(s.split()) >= 15 and s in orig_text)
            pen += 8.0 * leaked
        return pen

    @classmethod
    def score_segment(cls, orig_seg: str, cand_seg: str) -> Optional[Tuple[float, Any, float]]:
        """Score a segment rewrite; returns None if MiniLM STS falls below semantic preservation floor."""
        if cls.safe_sts_cosine(orig_seg, cand_seg) < 0.78:
            return None
        _, syn = check_fluency_syntax(cand_seg)
        s_rep = AIDetector.analyze(cand_seg, allow_neural=True)
        nli_contra = cls.safe_nli_max_contradiction(orig_seg, cand_seg)
        nli_pen = 25.0 if nli_contra >= 0.85 else 0.0
        dist_pen = cls.distributional_ai_penalty(s_rep, cand_seg, orig_seg)
        s_obj = s_rep.ai_probability + 0.65 * dist_pen + 15.0 * len(syn) + nli_pen
        return s_obj, s_rep, nli_contra

    @classmethod
    def score_document(
        cls,
        orig_doc: str,
        cand_doc: str,
        mode: str,
        voice: Optional[VoiceRecord] = None,
        before_vclose: Optional[float] = None,
    ) -> Optional[Tuple[float, Any, float]]:
        """Score a full-document candidate across AI heatmap, distributional surprise, NLI, syntax, and voice."""
        if cls.safe_sts_cosine(orig_doc, cand_doc) < 0.80:
            return None
        targets = MODE_TARGETS[mode]
        cand_rep = AIDetector.analyze(cand_doc, allow_neural=True)
        cand_mean_para = (
            statistics.mean(h["ai_probability"] for h in cand_rep.paragraph_heatmap)
            if cand_rep.paragraph_heatmap
            else cand_rep.ai_probability
        )
        cand_max_para = (
            max(h["ai_probability"] for h in cand_rep.paragraph_heatmap)
            if cand_rep.paragraph_heatmap
            else cand_rep.ai_probability
        )
        max_para_penalty = 0.35 * max(0.0, cand_max_para - targets["target_para_ai"])
        dist_penalty = 0.65 * cls.distributional_ai_penalty(cand_rep, cand_doc, orig_doc)
        _, syntax_issues = check_fluency_syntax(cand_doc)
        syntax_penalty = 15.0 * len(syntax_issues)
        nli_contra = cls.safe_nli_max_contradiction(orig_doc, cand_doc)
        nli_penalty = 25.0 if nli_contra >= 0.85 else 8.0 * max(0.0, nli_contra - 0.55)
        voice_penalty = 0.0
        if before_vclose is not None:
            cand_vclose, _, _, _, _ = QualityEvaluator._voice_closeness(cand_doc, voice)
            if cand_vclose is not None:
                voice_penalty = targets["voice_weight"] * max(0.0, before_vclose - cand_vclose)
        cand_obj = (
            0.45 * cand_rep.ai_probability
            + 0.55 * cand_mean_para
            + max_para_penalty
            + dist_penalty
            + syntax_penalty
            + nli_penalty
            + voice_penalty
        )
        return cand_obj, cand_rep, cand_max_para

    @classmethod
    def meets_ai_targets(
        cls,
        doc_ai: float,
        max_para_ai: float,
        mode: str,
        dist_pen: float = 0.0,
        nli_contra: float = 0.0,
        win_z_mean: float = 0.0,
        win_z_min: float = 0.0,
    ) -> bool:
        targets = MODE_TARGETS[mode]
        return (
            doc_ai <= targets["target_doc_ai"]
            and max_para_ai <= targets["target_para_ai"]
            and dist_pen <= 4.0
            and nli_contra < 0.85
            and win_z_mean >= -4.5
            and win_z_min >= -5.8
        )

    @staticmethod
    def needs_escalation(
        after_doc_ai: float,
        after_max_para: float,
        mode: str,
        win_z_mean: float = 0.0,
        win_z_min: float = 0.0,
    ) -> bool:
        return mode == "balanced" and (
            after_doc_ai > 42.0 or after_max_para > 50.0 or win_z_mean < -4.5 or win_z_min < -5.8
        )
