"""
Model-Level Anti-Curvature & Fact-Locked Sentence Rewriter.

Combines Ink-style Fact Lock, strength presets ('light', 'balanced', 'strong'), and
Changes View transparency with local Qwen2.5-0.5B decode-time entropy control
(Mirostat target surprise + Top-1 peak dampening + min_p pruning) and SmolLM2-135M
dual-model Best-of-K reranking for semantic fidelity, fluency, and neutral curvature.
"""

from dataclasses import asdict, dataclass, field
import math
import re
import statistics
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from writing_intelligence.ingestion.preprocessor import NonDestructivePreprocessor
from writing_intelligence.models.transformer_generator import LocalTransformerGenerator
from writing_intelligence.voice_engine.ai_detector import AIDetector
from writing_intelligence.voice_engine.quality_metrics import (
    QualityEvaluator,
    check_fact_binding,
    check_fluency_syntax,
    check_polarity_and_causality,
    extract_entities,
    extract_numeric_tokens,
)
from writing_intelligence.voice_engine.quality_metrics_v2 import QualityEvaluatorV2
from writing_intelligence.voice_engine.stages import (
    MODE_TARGETS,
    CandidateGenerator,
    CandidateSelector,
    StructuralPreparer,
)
from writing_intelligence.voice_engine.voice_store import VoiceRecord


VALID_STRENGTHS = ("light", "balanced", "strong")

_STRENGTH_CONFIG: Dict[str, Dict[str, Any]] = {
    "light": {
        "target_entropy": 2.6,
        "top1_cap": 0.72,
        "min_p": 0.06,
        "base_temp": 0.85,
        "rep_penalty": 1.08,
        "min_sem_sim": 0.84,
        "max_ppl": 55.0,
        "std_res_trigger": -0.55,
    },
    "balanced": {
        "target_entropy": 3.2,
        "top1_cap": 0.58,
        "min_p": 0.04,
        "base_temp": 1.0,
        "rep_penalty": 1.12,
        "min_sem_sim": 0.78,
        "max_ppl": 65.0,
        "std_res_trigger": -0.35,
    },
    "strong": {
        "target_entropy": 3.7,
        "top1_cap": 0.48,
        "min_p": 0.03,
        "base_temp": 1.15,
        "rep_penalty": 1.15,
        "min_sem_sim": 0.72,
        "max_ppl": 75.0,
        "std_res_trigger": -0.25,
    },
}

_STOP_CAP_WORDS = {
    "A", "An", "And", "Are", "As", "At", "Because", "Before", "Between", "Both",
    "But", "By", "Can", "Did", "Do", "Does", "Even", "Few", "For", "From", "How",
    "However", "I", "If", "In", "Instead", "It", "Its", "Most", "My", "No",
    "Nobody", "Not", "Of", "On", "Once", "One", "Only", "Or", "Over", "People",
    "Per", "She", "Since", "So", "Some", "Still", "That", "The", "Their", "Then",
    "There", "These", "They", "This", "Though", "Until", "We", "What", "When",
    "Where", "While", "Who", "Why", "With", "Without", "Yet", "You", "Your",
    "English", "Spanish", "French", "German", "Chinese", "Japanese", "American", "European",
}

_BANNED_PHRASES = (
    "delve", "tapestry", "testament", "pivotal", "multifaceted", "paradigm",
    "synergy", "in conclusion", "it is worth noting", "here is the rewritten",
    "rewritten sentence", "as requested", "known name:", "known text:",
)


def normalize_strength(strength: Optional[str]) -> str:
    if strength is None or not str(strength).strip():
        return "balanced"
    val = str(strength).strip().lower()
    if val not in VALID_STRENGTHS:
        raise ValueError(f"Unsupported strength '{strength}'. Expected one of: {', '.join(VALID_STRENGTHS)}.")
    return val


@dataclass
class FactLockResult:
    passed: bool
    missing_numbers: List[str] = field(default_factory=list)
    missing_entities: List[str] = field(default_factory=list)
    reason: str = "ok"


@dataclass
class SentenceEdit:
    paragraph_index: int
    sentence_index: int
    original: str
    revised: str
    changed: bool
    orig_std_res: float
    new_std_res: float
    semantic_sim: float
    perplexity: float
    reasons: List[str] = field(default_factory=list)


@dataclass
class EntropyRewriteReport:
    strength: str
    generator_model: str
    scorer_model: str
    original_text: str
    revised_text: str
    before_ai_probability: float
    after_ai_probability: float
    before_win_z_mean: float
    after_win_z_mean: float
    edits: List[SentenceEdit] = field(default_factory=list)
    fact_lock_failures: int = 0
    quality_metrics: Dict[str, Any] = field(default_factory=dict)
    stages_executed: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "strength": self.strength,
            "generator_model": self.generator_model,
            "scorer_model": self.scorer_model,
            "original_text": self.original_text,
            "revised_text": self.revised_text,
            "before_ai_probability": self.before_ai_probability,
            "after_ai_probability": self.after_ai_probability,
            "ai_delta": round(self.after_ai_probability - self.before_ai_probability, 1),
            "before_win_z_mean": self.before_win_z_mean,
            "after_win_z_mean": self.after_win_z_mean,
            "edits_applied": sum(1 for e in self.edits if e.changed),
            "fact_lock_failures": self.fact_lock_failures,
            "stages_executed": self.stages_executed,
            "quality_metrics": self.quality_metrics,
            "edits": [asdict(e) for e in self.edits],
        }
        if self.warnings:
            out["warnings"] = self.warnings
        return out


class FactLockVerifier:
    """Deterministic guard preserving numbers, bindings, polarity, entities, and syntax sanity."""

    @staticmethod
    def _normalize_numeric_tokens(text: str) -> Set[str]:
        return extract_numeric_tokens(text)

    @staticmethod
    def _extract_entities(text: str) -> Set[str]:
        return extract_entities(text)

    @classmethod
    def verify(cls, original: str, candidate: str) -> FactLockResult:
        cand = candidate.strip()
        if not cand or len(cand.split()) < 4:
            return FactLockResult(False, reason="empty_or_too_short")

        orig_words = len(original.split())
        cand_words = len(cand.split())
        if cand_words < max(4, int(orig_words * 0.45)) or cand_words > max(16, int(orig_words * 1.45)):
            return FactLockResult(False, reason="length_out_of_bounds")

        cand_lower = cand.lower()
        for banned in _BANNED_PHRASES:
            if banned in cand_lower:
                return FactLockResult(False, reason=f"banned_phrase:{banned}")

        if "`" in cand or "**" in cand or cand.startswith("#"):
            return FactLockResult(False, reason="markdown_leak")

        if "[" not in original and re.search(r"\[[^\]]{1,40}\]", cand):
            return FactLockResult(False, reason="bracket_placeholder_leak")

        if re.search(
            r"https?://ref\d+\.local|\b(?:ProjectLink(?:Alpha|Beta|Gamma|Delta|Epsilon|Zeta|\d+)|AlphaLinkProj)\b",
            cand,
            re.IGNORECASE,
        ) and not re.search(r"https?://ref\d+\.local", original, re.IGNORECASE):
            return FactLockResult(False, reason="url_placeholder_leak")

        if re.search(
            r"\b(?:KNOWN|ORIGINAL|PARAPHRASED|REVISED)\s+(?:USERS?|FACTS?|TEXT|NAME|INFO|AUTHOR)\b",
            cand,
        ) and not re.search(
            r"\b(?:KNOWN|ORIGINAL|PARAPHRASED|REVISED)\s+(?:USERS?|FACTS?|TEXT|NAME|INFO|AUTHOR)\b",
            original,
        ):
            return FactLockResult(False, reason="prompt_leak")

        if re.search(r"\b(?:[A-Z]{3,}\s+){4,}[A-Z]{3,}\b", cand) and not re.search(
            r"\b(?:[A-Z]{3,}\s+){4,}[A-Z]{3,}\b", original
        ):
            return FactLockResult(False, reason="caps_hallucination")

        orig_urls = [u.rstrip(".,;:!?)") for u in re.findall(r"https?://\S+", original)]
        missing_urls = [u for u in orig_urls if u.lower() not in cand_lower]
        if missing_urls:
            return FactLockResult(False, missing_entities=missing_urls, reason="missing_urls")

        if "\ufffd" in cand and "\ufffd" not in original:
            return FactLockResult(False, reason="unexpected_script_or_encoding")
        if re.search(r"[\u0370-\u1fff\u2e80-\uffef]", cand) and not re.search(r"[\u0370-\u1fff\u2e80-\uffef]", original):
            return FactLockResult(False, reason="unexpected_script_or_encoding")

        if cand.count('"') % 2 != 0 or cand.count("(") != cand.count(")"):
            return FactLockResult(False, reason="unbalanced_punctuation")

        # Require clean sentence termination
        if cand[-1] not in ".!?\"'":
            return FactLockResult(False, reason="incomplete_ending")

        orig_nums = cls._normalize_numeric_tokens(original)
        cand_nums = cls._normalize_numeric_tokens(cand)
        missing_nums = sorted(orig_nums - cand_nums)
        if missing_nums:
            return FactLockResult(False, missing_numbers=missing_nums, reason="missing_numbers")

        pol_score, pol_flags = check_polarity_and_causality(original, cand)
        if pol_flags:
            if any(f.startswith("direction_order_altered") for f in pol_flags):
                return FactLockResult(False, reason="direction_order_altered")
            return FactLockResult(False, reason=pol_flags[0])

        bind_score, broken_bindings = check_fact_binding(original, cand)
        if bind_score < 1.0:
            return FactLockResult(False, reason=f"fact_binding_altered:{broken_bindings[0]}")

        _, syntax_issues = check_fluency_syntax(cand)
        if "adjacent_duplicate_word" in syntax_issues or "compound_prefix_echo" in syntax_issues:
            return FactLockResult(False, reason=f"syntax_glitch:{syntax_issues[0]}")

        orig_ents = cls._extract_entities(original)
        cand_lower_words = set(re.findall(r"[a-z0-9\-.]+", cand_lower))
        cand_compact = re.sub(r"\s+", "", cand_lower)
        missing_ents = [
            e for e in sorted(orig_ents)
            if e not in cand_lower
            and e not in cand_compact
            and not any(part in cand_lower_words for part in e.split("-"))
        ]
        if missing_ents:
            return FactLockResult(False, missing_entities=missing_ents, reason="missing_entities")

        return FactLockResult(True)


def build_anti_curvature_processor(
    target_entropy: float = 3.2,
    top1_cap: float = 0.58,
    min_p: float = 0.04,
    base_temp: float = 1.0,
    protected_token_mask: Any = None,
):
    """Build a PyTorch LogitsProcessor applying adaptive entropy + Top-1 peak dampening + min_p."""
    import torch
    import torch.nn.functional as F
    from transformers import LogitsProcessor

    class AntiCurvatureLogitsProcessor(LogitsProcessor):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            logits = scores.float() / max(base_temp, 0.25)

            # Identify whether the greedy next token is a protected digit/unit token so Fact Lock isn't mangled
            raw_top1 = logits.argmax(dim=-1)
            if protected_token_mask is not None:
                is_prot = protected_token_mask[raw_top1].unsqueeze(-1)
            else:
                is_prot = None

            # Single log_softmax over full vocab -> reuse probs/log_probs for entropy scaling
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            ent = -(probs * log_probs).sum(dim=-1, keepdim=True)
            scale = torch.clamp(target_entropy / torch.clamp(ent, min=0.4), min=0.75, max=1.55)
            if is_prot is not None:
                scale = torch.where(is_prot, torch.ones_like(scale), scale)
            logits = logits / scale

            # Fast top-k check for Top-1 dominance & min_p pruning without full-vocab softmax
            top_vals, top_idx = torch.topk(logits, k=min(64, logits.shape[-1]), dim=-1)
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            top1_prob = torch.exp(top_vals[:, :1] - lse)
            over_cap = top1_prob > top1_cap
            if is_prot is not None:
                over_cap = over_cap & (~is_prot)
            if over_cap.any():
                excess = torch.clamp(top1_prob - top1_cap, min=0.0)
                penalty = torch.where(over_cap, torch.log1p(excess * 12.0) * 1.4, torch.zeros_like(excess))
                logits.scatter_add_(-1, top_idx[:, :1], -penalty)

            # min_p floor in log-space relative to max_logit (exact monotonic equivalence to p < min_p * p_max)
            max_logit = logits.max(dim=-1, keepdim=True).values
            log_thresh = max_logit + math.log(max(min_p, 1e-6))
            mask = logits < log_thresh
            top1_idx = logits.argmax(dim=-1, keepdim=True)
            mask.scatter_(-1, top1_idx, False)
            return logits.masked_fill(mask, float("-inf"))

    return AntiCurvatureLogitsProcessor()


class EntropyRewriter:
    """Dual-model AuthorMist-3B GRPO / Qwen2.5-0.5B + SmolLM2-135M Fact-Locked Best-of-K rewriter."""

    GENERATOR_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
    AUTHORMIST_MODEL_ID = "authormist/authormist-originality (Qwen2.5-3B-GRPO Q4_K_M)"
    _cached_gen_tok = None
    _cached_gen_mod = None
    _cached_prot_mask = None

    @staticmethod
    def _resolve_authormist_paths() -> Optional[Tuple[str, str]]:
        return CandidateGenerator.resolve_authormist_paths()

    @staticmethod
    def _clean_authormist_output(raw: str, source_text: str) -> str:
        return CandidateGenerator.clean_authormist_output(raw, source_text)

    @classmethod
    def _run_authormist_cli(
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
        return CandidateGenerator.run_authormist_cli(
            exe_path=exe_path,
            gguf_path=gguf_path,
            block_text=block_text,
            temp=temp,
            top_p=top_p,
            min_p=min_p,
            rep_penalty=rep_penalty,
            seed=seed,
            prefill=prefill,
        )

    @classmethod
    def _ensure_generator(cls) -> Tuple[Any, Any]:
        if cls._cached_gen_tok is not None and cls._cached_gen_mod is not None:
            return cls._cached_gen_tok, cls._cached_gen_mod

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        snap = LocalTransformerGenerator._resolve_local_snapshot(cls.GENERATOR_REPO)
        if not snap:
            raise FileNotFoundError(f"Local HF cache missing snapshot for '{cls.GENERATOR_REPO}'.")
        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        mod = AutoModelForCausalLM.from_pretrained(snap, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mod.eval()

        vocab_size = int(getattr(mod.config, "vocab_size", len(tok)))
        prot_mask = torch.zeros(vocab_size, dtype=torch.bool)
        for tid in range(min(vocab_size, len(tok))):
            piece = tok.decode([tid], skip_special_tokens=True)
            if any(ch.isdigit() or ch in "%$" for ch in piece):
                prot_mask[tid] = True

        cls._cached_gen_tok = tok
        cls._cached_gen_mod = mod
        cls._cached_prot_mask = prot_mask
        return tok, mod

    @staticmethod
    def _clean_candidate(raw: str) -> str:
        text = raw.strip().splitlines()[0].strip() if raw.strip() else ""
        text = re.sub(r"^(?:rewrite|rewritten(?:\s+sentence)?|output)\s*:\s*", "", text, flags=re.I).strip()
        if len(text) >= 2 and ((text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'")):
            text = text[1:-1].strip()
        # Keep only the first complete sentence if model emitted extras
        sents = NonDestructivePreprocessor.segment_sentences(text)
        return sents[0].strip() if sents else text

    @classmethod
    def _score_sentence_candidates(
        cls,
        context_prefix: str,
        original_sent: str,
        candidates: List[str],
        scorer_tok: Any,
        scorer_mod: Any,
    ) -> Tuple[float, float, List[Dict[str, float]]]:
        """Score original + candidate sentences in context on SmolLM2-135M for curvature, ppl, & similarity."""
        import torch
        import torch.nn.functional as F

        all_sents = [original_sent] + candidates
        clean_pref = context_prefix.strip()
        pref_trimmed = ""
        pref_len = 0
        if clean_pref:
            raw_pref_ids = scorer_tok.encode(clean_pref, add_special_tokens=False)[-80:]
            pref_trimmed = scorer_tok.decode(raw_pref_ids, skip_special_tokens=True).rstrip()
            pref_len = len(scorer_tok.encode(pref_trimmed, add_special_tokens=False)) if pref_trimmed else 0

        seqs: List[List[int]] = []
        sent_starts: List[int] = []
        for s in all_sents:
            full_str = (pref_trimmed + " " + s) if pref_trimmed else s
            full_ids = scorer_tok.encode(full_str, add_special_tokens=False)
            if len(full_ids) > 256:
                overflow = len(full_ids) - 256
                full_ids = full_ids[-256:]
                sent_starts.append(max(0, pref_len - overflow))
            else:
                sent_starts.append(pref_len)
            seqs.append(full_ids)

        pad_id = scorer_tok.pad_token_id if scorer_tok.pad_token_id is not None else scorer_tok.eos_token_id
        max_len = max(len(x) for x in seqs)
        batch_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for idx, seq in enumerate(seqs):
            batch_ids[idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[idx, : len(seq)] = 1

        with torch.no_grad():
            out = scorer_mod(batch_ids, attention_mask=attn_mask, output_hidden_states=True)
            logits_all = out.logits.float()
            hidden_all = out.hidden_states[-1].float()

        orig_emb = None
        results: List[Dict[str, float]] = []
        for idx, seq in enumerate(seqs):
            L = len(seq)
            st = max(1, sent_starts[idx])
            if L - 1 < st:
                results.append({"std_res": -1.0, "ppl": 999.0, "sem_sim": 0.0})
                continue

            logits = logits_all[idx, : L - 1, :]
            targets = batch_ids[idx, 1:L]
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            mu = (probs * log_probs).sum(dim=-1)
            var = torch.clamp((probs * (log_probs ** 2)).sum(dim=-1) - (mu ** 2), min=1e-6)
            std_res = (token_lp - mu) / torch.sqrt(var)

            # Slice strictly to the candidate sentence tokens (indices >= st - 1)
            sl = slice(max(0, st - 1), L - 1)
            sent_res = float(std_res[sl].mean().item())
            sent_nll = float((-token_lp[sl]).mean().item())
            sent_ppl = math.exp(min(sent_nll, 10.0))

            emb = hidden_all[idx, st:L, :].mean(dim=0)
            emb = emb / (torch.norm(emb) + 1e-8)
            if idx == 0:
                orig_emb = emb
                sem_sim = 1.0
            else:
                sem_sim = float(torch.dot(orig_emb, emb).item())

            results.append({"std_res": sent_res, "ppl": sent_ppl, "sem_sim": sem_sim})

        orig_res = results[0]["std_res"]
        orig_ppl = results[0]["ppl"]
        return orig_res, orig_ppl, results[1:]

    @staticmethod
    def _safe_sts_cosine(orig: str, rev: str) -> float:
        return CandidateSelector.safe_sts_cosine(orig, rev)

    @staticmethod
    def _safe_nli_max_contradiction(orig: str, rev: str) -> float:
        return CandidateSelector.safe_nli_max_contradiction(orig, rev)

    @staticmethod
    def _entity_prefill_for(orig: str, missing_ents: List[str]) -> str:
        return CandidateGenerator.entity_prefill_for(orig, missing_ents)

    @staticmethod
    def _split_long_colon_sentences(text: str) -> str:
        return StructuralPreparer.split_long_colon_sentences(text)

    @staticmethod
    def _distributional_ai_penalty(rep: Any, cand_text: str, orig_text: Optional[str] = None) -> float:
        return CandidateSelector.distributional_ai_penalty(rep, cand_text, orig_text=orig_text)

    @staticmethod
    def _generate_preserving_urls(
        generate_fn: Callable[[str, float, int, str], str],
        src_text: str,
        temp: float,
        seed: int,
        prefill: str = "",
    ) -> str:
        """Mask URLs cleanly across Stage-4 generation and restore them before FactLock."""
        masked, url_map = StructuralPreparer.protect_urls(src_text)
        raw_out = generate_fn(masked, temp, seed, prefill)
        return StructuralPreparer.restore_urls(raw_out, url_map) if url_map else raw_out

    @classmethod
    def _pick_best_segment_candidate(
        cls,
        orig_seg: str,
        mode: str,
        generate_fn: Callable[[str, float, int, str], str],
        temps: Tuple[float, ...],
        seeds_seq: Tuple[int, ...],
        target_para_ai: float,
        allow_prefill: bool = False,
    ) -> Tuple[Optional[str], float, int]:
        """Stage 4 -> Stage 5 -> Stage 6 segment synthesis: generate, FactLock, and score candidates."""
        rewrite_src = StructuralPreparer.split_long_colon_sentences(orig_seg) if mode != "light" else orig_seg
        orig_seg_rep = AIDetector.analyze(orig_seg, allow_neural=True)
        best_seg: Optional[str] = None
        best_seg_ai = float("inf")
        best_seg_obj = float("inf")
        last_missing_ents: List[str] = []
        fl_fails = 0

        def _try_accept(s_cand: str) -> None:
            nonlocal best_seg, best_seg_ai, best_seg_obj, last_missing_ents, fl_fails
            fl = FactLockVerifier.verify(orig_seg, s_cand)
            if not fl.passed:
                fl_fails += 1
                if fl.missing_entities:
                    last_missing_ents = fl.missing_entities
                return
            scored = CandidateSelector.score_segment(orig_seg, s_cand)
            if scored is None:
                return
            s_obj, s_rep, _ = scored
            if s_obj < best_seg_obj:
                best_seg_obj = s_obj
                best_seg_ai = s_rep.ai_probability
                best_seg = s_cand

        for temp, seed in zip(temps, seeds_seq):
            _try_accept(cls._generate_preserving_urls(generate_fn, rewrite_src, temp, seed, ""))
            if best_seg is not None and best_seg_obj <= target_para_ai * 0.65:
                break

        if best_seg is None and allow_prefill and last_missing_ents:
            pf = CandidateGenerator.entity_prefill_for(orig_seg, last_missing_ents)
            if pf:
                _try_accept(cls._generate_preserving_urls(generate_fn, rewrite_src, temps[-1], seeds_seq[0] + 97, pf))

        if best_seg is not None and orig_seg_rep.ai_probability >= 40.0 and best_seg_ai > orig_seg_rep.ai_probability + 2.0:
            return None, orig_seg_rep.ai_probability, fl_fails
        return best_seg, best_seg_ai, fl_fails

    @classmethod
    def _refine_hot_paragraphs(
        cls,
        clean: str,
        paras: List[str],
        para_out: List[str],
        mode: str,
        generate_fn: Callable[[str, float, int, str], str],
        temp_base: float,
        target_doc_ai: float,
        target_para_ai: float,
    ) -> int:
        """Pass-2 in-document heatmap + distributional refinement across cross-paragraph windows."""
        fl_fails = 0
        cur_doc = "\n\n".join(para_out)
        cur_rep = AIDetector.analyze(cur_doc, allow_neural=True)
        cur_dist_pen = CandidateSelector.distributional_ai_penalty(cur_rep, cur_doc, clean)

        for p_idx, p_text in enumerate(paras):
            if StructuralPreparer.is_protected_paragraph(p_text) or len(extract_numeric_tokens(p_text)) > 5:
                continue
            cur_p_ai = (
                cur_rep.paragraph_heatmap[p_idx]["ai_probability"]
                if p_idx < len(cur_rep.paragraph_heatmap)
                else cur_rep.ai_probability
            )
            cur_p_nli = CandidateSelector.safe_nli_max_contradiction(p_text, para_out[p_idx])
            if CandidateSelector.meets_ai_targets(
                cur_rep.ai_probability,
                cur_p_ai,
                mode,
                cur_dist_pen,
                cur_p_nli,
                win_z_mean=float(cur_rep.signals.get("win_z_mean", 0.0)),
                win_z_min=float(cur_rep.signals.get("win_z_min", 0.0)),
            ):
                continue

            refine_specs = (
                (min(0.77, temp_base + 0.04), 211 + p_idx * 37),
                (min(0.79, temp_base + 0.06), 313 + p_idx * 41),
            )
            best_slot_obj = (
                0.45 * cur_rep.ai_probability
                + 0.55 * cur_p_ai
                + 0.65 * cur_dist_pen
                + (25.0 if cur_p_nli >= 0.85 else 0.0)
            )
            rewrite_p = StructuralPreparer.split_long_colon_sentences(p_text)
            for r_temp, r_seed in refine_specs:
                r_cand = cls._generate_preserving_urls(generate_fn, rewrite_p, r_temp, r_seed, "")
                if not FactLockVerifier.verify(p_text, r_cand).passed:
                    fl_fails += 1
                    continue
                _, r_syn = check_fluency_syntax(r_cand)
                if r_syn or CandidateSelector.safe_sts_cosine(p_text, r_cand) < 0.78:
                    continue
                r_nli = CandidateSelector.safe_nli_max_contradiction(p_text, r_cand)
                trial_out = list(para_out)
                trial_out[p_idx] = r_cand
                trial_doc = "\n\n".join(trial_out)
                trial_rep = AIDetector.analyze(trial_doc, allow_neural=True)
                trial_p_ai = (
                    trial_rep.paragraph_heatmap[p_idx]["ai_probability"]
                    if p_idx < len(trial_rep.paragraph_heatmap)
                    else trial_rep.ai_probability
                )
                trial_dist_pen = CandidateSelector.distributional_ai_penalty(trial_rep, trial_doc, clean)
                trial_obj = (
                    0.45 * trial_rep.ai_probability
                    + 0.55 * trial_p_ai
                    + 0.65 * trial_dist_pen
                    + (25.0 if r_nli >= 0.85 else 0.0)
                )
                if trial_obj < best_slot_obj:
                    best_slot_obj = trial_obj
                    para_out[p_idx] = r_cand
                    cur_rep, cur_p_ai, cur_dist_pen, cur_p_nli = trial_rep, trial_p_ai, trial_dist_pen, r_nli
                if cur_p_ai <= target_para_ai * 0.85 and cur_rep.ai_probability <= target_doc_ai and cur_dist_pen <= 4.0 and cur_p_nli < 0.85:
                    break
        return fl_fails

    @classmethod
    def _rewrite_with_provider(
        cls,
        clean: str,
        mode: str,
        cfg: Dict[str, Any],
        before_report: Any,
        generator_model_id: str,
        generate_fn: Callable[[str, float, int, str], str],
        num_candidates: int,
        voice: Optional[VoiceRecord] = None,
        metrics_version: str = "v1",
    ) -> EntropyRewriteReport:
        """Orchestrate Stages 3->4->5->6 for any pluggable Stage-4 generator with FactLock & scoring."""
        weights_cfg = AIDetector._load_weights()
        scorer_tok, scorer_mod = AIDetector._ensure_lm(
            weights_cfg.get("model_repo", "HuggingFaceTB/SmolLM2-135M-Instruct")
        )
        targets = MODE_TARGETS[mode]
        temp_base = targets["temp_base"]
        target_doc_ai = targets["target_doc_ai"]
        target_para_ai = targets["target_para_ai"]
        k_blocks = max(2, min(int(num_candidates), 3))
        stages_trace: List[str] = ["stage2_audit", "stage3_structural_prepare"]

        plan = StructuralPreparer.plan_strategy(clean, mode)
        paras = plan.paragraphs
        before_mean_para = (
            statistics.mean(h["ai_probability"] for h in before_report.paragraph_heatmap)
            if before_report.paragraph_heatmap
            else before_report.ai_probability
        )
        before_max_para = (
            max(h["ai_probability"] for h in before_report.paragraph_heatmap)
            if before_report.paragraph_heatmap
            else before_report.ai_probability
        )
        before_obj = (
            0.45 * before_report.ai_probability
            + 0.55 * before_mean_para
            + 0.35 * max(0.0, before_max_para - target_para_ai)
            + 0.65 * CandidateSelector.distributional_ai_penalty(before_report, clean, None)
        )

        candidates: List[str] = []
        fact_lock_failures = 0

        # Stage 4 + 5: Whole-document candidates when numeric density allows
        if plan.use_full_doc:
            stages_trace.append("stage4_full_doc_generate")
            seeds = (1, 7, 19)
            for c_idx in range(k_blocks):
                temp = min(0.79, temp_base + 0.03 * c_idx)
                seed = seeds[c_idx] if c_idx < len(seeds) else (31 + c_idx * 11)
                cand = cls._generate_preserving_urls(generate_fn, clean, temp, seed, "")
                if FactLockVerifier.verify(clean, cand).passed:
                    candidates.append(cand)
                else:
                    fact_lock_failures += 1

        need_para_opt = mode == "light" or not candidates
        if not need_para_opt and candidates:
            need_para_opt = True
            for cand in candidates:
                crep = AIDetector.analyze(cand, allow_neural=True)
                cmax = max((h["ai_probability"] for h in crep.paragraph_heatmap), default=crep.ai_probability)
                if CandidateSelector.meets_ai_targets(
                    crep.ai_probability,
                    cmax,
                    mode,
                    CandidateSelector.distributional_ai_penalty(crep, cand, clean),
                    CandidateSelector.safe_nli_max_contradiction(clean, cand),
                    win_z_mean=float(crep.signals.get("win_z_mean", 0.0)),
                    win_z_min=float(crep.signals.get("win_z_min", 0.0)),
                ):
                    need_para_opt = False
                    break

        # Stage 4 + 5: Per-paragraph & chunked candidate generation + Pass-2 refinement
        if need_para_opt and paras:
            stages_trace.append("stage4_para_chunk_generate")
            para_out = list(paras)
            para_temps = (
                (temp_base, min(0.75, temp_base + 0.05))
                if mode == "light"
                else (temp_base, min(0.76, temp_base + 0.04), min(0.78, temp_base + 0.06))
            )
            chunk_temps = (max(0.62, temp_base - 0.03), min(0.77, temp_base + 0.05))

            for p_idx, p_text in enumerate(paras):
                if StructuralPreparer.is_protected_paragraph(p_text):
                    continue
                if mode == "light" and before_report.paragraph_heatmap and p_idx < len(before_report.paragraph_heatmap):
                    if float(before_report.paragraph_heatmap[p_idx]["ai_probability"]) < 55.0:
                        continue

                p_nums = plan.paragraph_num_counts[p_idx]
                p_orig_ai = AIDetector.analyze(p_text, allow_neural=True).ai_probability
                p_best: Optional[str] = None
                p_best_ai = p_orig_ai

                if p_nums <= 5:
                    p_seeds = tuple(17 + p_idx * 13 + attempt * 53 for attempt in range(len(para_temps)))
                    cand_p, cand_p_ai, fl_cnt = cls._pick_best_segment_candidate(
                        p_text, mode, generate_fn, para_temps, p_seeds, target_para_ai, allow_prefill=(mode != "light")
                    )
                    fact_lock_failures += fl_cnt
                    if cand_p is not None:
                        para_out[p_idx], p_best, p_best_ai = cand_p, cand_p, cand_p_ai

                if (p_best is None) or (mode != "light" and p_best_ai > target_para_ai + 8.0 and p_best_ai >= 40.0):
                    step, chunks = StructuralPreparer.chunk_paragraph(p_text, p_nums)
                    if len(chunks) >= 2 or (chunks and p_best is None):
                        rebuilt: List[str] = []
                        for s_i, chunk in enumerate(chunks):
                            if len(chunk.split()) < 8:
                                rebuilt.append(chunk)
                                continue
                            c_seeds = (29 + p_idx * 17 + s_i * 7, 73 + p_idx * 31 + s_i * 11, 131 + p_idx * 19 + s_i * 13)
                            c_temps = chunk_temps if step == 2 else (chunk_temps[0], chunk_temps[1], min(0.79, chunk_temps[1] + 0.02))
                            best_c, _, fl_cnt = cls._pick_best_segment_candidate(
                                chunk, mode, generate_fn, c_temps, c_seeds, target_para_ai, allow_prefill=(mode != "light")
                            )
                            fact_lock_failures += fl_cnt
                            rebuilt.append(best_c if best_c is not None else chunk)
                        joined = " ".join(rebuilt).strip()
                        if joined != p_text and FactLockVerifier.verify(p_text, joined).passed:
                            joined_ai = AIDetector.analyze(joined, allow_neural=True).ai_probability
                            if p_best is None or joined_ai < p_best_ai:
                                para_out[p_idx] = joined

            if mode != "light":
                stages_trace.append("stage6_indoc_heatmap_refine")
                fact_lock_failures += cls._refine_hot_paragraphs(
                    clean, paras, para_out, mode, generate_fn, temp_base, target_doc_ai, target_para_ai
                )

            merged_para = "\n\n".join(para_out)
            if merged_para != clean and FactLockVerifier.verify(clean, merged_para).passed:
                candidates.append(merged_para)

        # Stage 6: Multi-objective candidate selection & post-hoc quality verification
        stages_trace.append("stage6_select_and_verify")
        best_text, best_report, best_obj = clean, before_report, before_obj
        best_sem, best_ppl = 1.0, 0.0

        if candidates:
            before_vclose, _, _, _, _ = QualityEvaluator._voice_closeness(clean, voice)
            _, orig_ppl, doc_scores = cls._score_sentence_candidates("", clean, candidates, scorer_tok, scorer_mod)
            max_allowed_ppl = max(cfg["max_ppl"] * 1.4, orig_ppl * 1.35)
            for cand, sc in zip(candidates, doc_scores):
                if sc["sem_sim"] < max(0.74, cfg["min_sem_sim"] - 0.04) or sc["ppl"] > max_allowed_ppl:
                    continue
                scored = CandidateSelector.score_document(clean, cand, mode, voice=voice, before_vclose=before_vclose)
                if scored is None:
                    continue
                cand_obj, cand_rep, cand_max_para = scored
                cand_z = float(cand_rep.signals.get("win_z_mean", 0.0))
                orig_z = float(before_report.signals.get("win_z_mean", 0.0))
                curvature_improved = orig_z < -4.5 and cand_z > orig_z + 0.4
                if cand_obj < best_obj and (
                    cand_rep.ai_probability <= before_report.ai_probability + 2.0
                    or cand_max_para < before_max_para - 5.0
                    or curvature_improved
                ):
                    best_text, best_report, best_obj = cand, cand_rep, cand_obj
                    best_sem, best_ppl = sc["sem_sim"], sc["ppl"]

        rev_paras = StructuralPreparer.segment_paragraphs(best_text)
        edits: List[SentenceEdit] = []
        for idx in range(max(len(paras), len(rev_paras))):
            orig_p = paras[idx] if idx < len(paras) else ""
            rev_p = rev_paras[idx] if idx < len(rev_paras) else ""
            if not orig_p and not rev_p:
                continue
            b_pct = before_report.paragraph_heatmap[idx]["ai_probability"] if idx < len(before_report.paragraph_heatmap) else before_report.ai_probability
            a_pct = best_report.paragraph_heatmap[idx]["ai_probability"] if idx < len(best_report.paragraph_heatmap) else best_report.ai_probability
            edits.append(
                SentenceEdit(
                    paragraph_index=idx,
                    sentence_index=0,
                    original=orig_p,
                    revised=rev_p,
                    changed=(orig_p != rev_p),
                    orig_std_res=round(float(b_pct), 1),
                    new_std_res=round(float(a_pct), 1),
                    semantic_sim=round(best_sem if best_text != clean else 1.0, 3),
                    perplexity=round(best_ppl, 1),
                    reasons=[f"{generator_model_id} paragraph rewrite ({mode})"],
                )
            )

        report_warnings: List[str] = []
        if best_text == clean:
            report_warnings.append(
                f"No Stage-4 candidate improved the draft cleanly (valid_candidates={len(candidates)}, "
                f"fact_lock_failures={fact_lock_failures}); returned original text unchanged."
            )

        q_dict = cls._evaluate_quality(clean, best_text, voice=voice, metrics_version=metrics_version)
        return EntropyRewriteReport(
            strength=mode,
            generator_model=generator_model_id,
            scorer_model=best_report.model_id,
            original_text=clean,
            revised_text=best_text,
            before_ai_probability=before_report.ai_probability,
            after_ai_probability=best_report.ai_probability,
            before_win_z_mean=float(before_report.signals.get("win_z_mean", 0.0)),
            after_win_z_mean=float(best_report.signals.get("win_z_mean", 0.0)),
            edits=edits,
            fact_lock_failures=fact_lock_failures,
            quality_metrics=q_dict,
            stages_executed=stages_trace,
            warnings=report_warnings,
        )

    @staticmethod
    def _evaluate_quality(
        original_text: str,
        revised_text: str,
        voice: Optional[VoiceRecord],
        metrics_version: str,
    ) -> Dict[str, Any]:
        mv = (metrics_version or "v1").strip().lower()
        if mv == "v2":
            return QualityEvaluatorV2.evaluate(
                original_text, revised_text, voice=voice, run_neural_detector=True
            ).to_dict()
        if mv == "v1":
            return QualityEvaluator.evaluate(
                original_text, revised_text, voice=voice, allow_neural=True
            ).to_dict()
        raise ValueError(f"Unsupported metrics_version '{metrics_version}'. Expected 'v1' or 'v2'.")

    @classmethod
    def rewrite(
        cls,
        text: str,
        voice: Optional[VoiceRecord] = None,
        strength: str = "balanced",
        max_edits: int = 3,
        num_candidates: int = 4,
        backend: str = "auto",
        metrics_version: str = "v1",
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> EntropyRewriteReport:
        """Rewrite flagged prose via pluggable Stage-4 providers (GGUF/AuthorMist, Ollama, OpenAI-compatible) or Qwen2.5-0.5B."""
        clean = text.strip()
        mode = normalize_strength(strength)
        backend_norm = (backend or "auto").strip().lower()
        allowed_backends = ("auto", "authormist", "gguf", "ollama", "openai", "openai_compatible", "chatgpt", "qwen")
        if backend_norm not in allowed_backends:
            raise ValueError(
                f"Unsupported backend '{backend}'. Expected one of: {', '.join(allowed_backends)}."
            )
        mv_norm = (metrics_version or "v1").strip().lower()
        if mv_norm not in ("v1", "v2"):
            raise ValueError(f"Unsupported metrics_version '{metrics_version}'. Expected 'v1' or 'v2'.")
        cfg = _STRENGTH_CONFIG[mode]
        k = max(2, min(int(num_candidates), 8))
        limit = max(1, min(int(max_edits), 8))

        before_report = AIDetector.analyze(clean, allow_neural=True)
        if before_report.detector_mode != "neural_windowed_v1":
            warn_msg = (
                f"Neural AI detector unavailable ({before_report.fallback_reason}); returned draft unrewritten."
                if before_report.fallback_reason
                else "Draft is below minimum neural window length (24 tokens) or neural detector disabled; returned unrewritten."
            )
            return EntropyRewriteReport(
                strength=mode,
                generator_model=cls.GENERATOR_REPO,
                scorer_model=before_report.model_id,
                original_text=clean,
                revised_text=clean,
                before_ai_probability=before_report.ai_probability,
                after_ai_probability=before_report.ai_probability,
                before_win_z_mean=float(before_report.signals.get("win_z_mean", 0.0)),
                after_win_z_mean=float(before_report.signals.get("win_z_mean", 0.0)),
                warnings=[warn_msg],
            )

        gen_spec = (
            None
            if backend_norm == "qwen"
            else CandidateGenerator.make_generator(
                backend=backend_norm, model_name=model_name, base_url=base_url, api_key=api_key
            )
        )
        if gen_spec is not None:
            gen_model_id, generate_fn = gen_spec
            report = cls._rewrite_with_provider(
                clean=clean,
                mode=mode,
                cfg=cfg,
                before_report=before_report,
                generator_model_id=gen_model_id,
                generate_fn=generate_fn,
                num_candidates=k,
                voice=voice,
                metrics_version=mv_norm,
            )
            if mode == "balanced":
                after_rep = AIDetector.analyze(report.revised_text, allow_neural=True)
                after_max_para = (
                    max(h["ai_probability"] for h in after_rep.paragraph_heatmap)
                    if after_rep.paragraph_heatmap
                    else after_rep.ai_probability
                )
                if CandidateSelector.needs_escalation(
                    report.after_ai_probability,
                    after_max_para,
                    mode,
                    win_z_mean=float(after_rep.signals.get("win_z_mean", 0.0)),
                    win_z_min=float(after_rep.signals.get("win_z_min", 0.0)),
                ):
                    strong_report = cls._rewrite_with_provider(
                        clean=report.revised_text,
                        mode="strong",
                        cfg=_STRENGTH_CONFIG["strong"],
                        before_report=after_rep,
                        generator_model_id=gen_model_id,
                        generate_fn=generate_fn,
                        num_candidates=k,
                        voice=voice,
                        metrics_version=mv_norm,
                    )
                    if (
                        strong_report.after_ai_probability < report.after_ai_probability
                        and FactLockVerifier.verify(clean, strong_report.revised_text).passed
                    ):
                        strong_report.original_text = clean
                        strong_report.before_ai_probability = before_report.ai_probability
                        strong_report.before_win_z_mean = float(before_report.signals.get("win_z_mean", 0.0))
                        strong_report.fact_lock_failures += report.fact_lock_failures
                        strong_report.stages_executed = report.stages_executed + ["stage6_auto_escalate_strong"] + strong_report.stages_executed
                        strong_report.quality_metrics = cls._evaluate_quality(
                            clean, strong_report.revised_text, voice=voice, metrics_version=mv_norm
                        )
                        return strong_report
            return report

        # Build editable paragraph->sentence matrix
        paras = [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip()]
        para_sents: List[List[str]] = [
            [s.strip() for s in NonDestructivePreprocessor.segment_sentences(p) if s.strip()] or [p]
            for p in paras
        ]

        # Rank target sentences by curvature (flagged_sentences prioritized)
        flagged_lookup = {(fs.paragraph_index, fs.text[:80]): fs for fs in before_report.flagged_sentences}
        targets: List[Tuple[int, int, str, float, List[str]]] = []
        for p_idx, s_list in enumerate(para_sents):
            if paras[p_idx].startswith("#") or paras[p_idx] == "---":
                continue
            for s_idx, sent in enumerate(s_list):
                if len(sent.split()) < 7:
                    continue
                fs = flagged_lookup.get((p_idx, sent[:80]))
                if fs and fs.mean_std_res <= cfg["std_res_trigger"]:
                    targets.append((p_idx, s_idx, sent, fs.mean_std_res, fs.reasons))

        # If not enough matched exact trigger, fall back to top flagged_sentences
        if not targets and before_report.flagged_sentences:
            for fs in before_report.flagged_sentences:
                if fs.paragraph_index < len(para_sents):
                    for s_idx, sent in enumerate(para_sents[fs.paragraph_index]):
                        if sent[:80] == fs.text[:80] and len(sent.split()) >= 7:
                            targets.append((fs.paragraph_index, s_idx, sent, fs.mean_std_res, fs.reasons))
                            break

        targets.sort(key=lambda item: item[3])
        targets = targets[:limit]

        if not targets:
            return EntropyRewriteReport(
                strength=mode,
                generator_model=cls.GENERATOR_REPO,
                scorer_model=before_report.model_id,
                original_text=clean,
                revised_text=clean,
                before_ai_probability=before_report.ai_probability,
                after_ai_probability=before_report.ai_probability,
                before_win_z_mean=float(before_report.signals.get("win_z_mean", 0.0)),
                after_win_z_mean=float(before_report.signals.get("win_z_mean", 0.0)),
            )

        import torch
        from transformers import LogitsProcessorList

        gen_tok, gen_mod = cls._ensure_generator()
        weights_cfg = AIDetector._load_weights()
        scorer_tok, scorer_mod = AIDetector._ensure_lm(
            weights_cfg.get("model_repo", "HuggingFaceTB/SmolLM2-135M-Instruct")
        )

        voice_cue = ""
        if voice and voice.style_metrics:
            sm = voice.style_metrics
            msl = sm.get("mean_sentence_length", 16.0)
            c_rate = float(sm.get("contraction_per_100w", 0.0))
            con_hint = "Use natural contractions." if c_rate >= 1.0 else "Keep contractions restrained."
            voice_cue = f" Style target: ~{msl} words per sentence, plain direct language. {con_hint}"

        proc = build_anti_curvature_processor(
            target_entropy=cfg["target_entropy"],
            top1_cap=cfg["top1_cap"],
            min_p=cfg["min_p"],
            base_temp=cfg["base_temp"],
            protected_token_mask=cls._cached_prot_mask,
        )

        edits: List[SentenceEdit] = []
        fact_lock_failures = 0

        for p_idx, s_idx, orig_sent, _, reasons in targets:
            left_ctx = " ".join(para_sents[p_idx][:s_idx][-2:])
            # Keep Qwen's prompt isolated to the target sentence so 0.5B never leaks adjacent numbers/clauses;
            # full left_ctx is still used in _score_sentence_candidates on SmolLM2-135M.
            sys_msg = (
                "Paraphrase this sentence into plain, direct, varied human prose while keeping the exact meaning. "
                "Keep EVERY number, percentage, year, unit, and proper noun exact. "
                "Output strictly one complete sentence ending with punctuation and nothing else." + voice_cue
            )
            usr_msg = f"Target sentence:\n{orig_sent}"
            prompt = gen_tok.apply_chat_template(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inp = gen_tok(prompt, return_tensors="pt")
            orig_tok_len = len(gen_tok.encode(orig_sent, add_special_tokens=False))
            max_new = min(112, max(44, int(orig_tok_len * 2.2) + 16))

            with torch.no_grad():
                out = gen_mod.generate(
                    **inp,
                    max_new_tokens=max_new,
                    do_sample=True,
                    repetition_penalty=cfg["rep_penalty"],
                    logits_processor=LogitsProcessorList([proc]),
                    num_return_sequences=k,
                    pad_token_id=gen_tok.eos_token_id,
                )

            p_len = inp["input_ids"].shape[1]
            raw_cands = [
                cls._clean_candidate(gen_tok.decode(out[i, p_len:], skip_special_tokens=True))
                for i in range(k)
            ]

            valid_cands: List[str] = []
            seen: Set[str] = {orig_sent}
            for cand in raw_cands:
                if cand in seen:
                    continue
                fl = FactLockVerifier.verify(orig_sent, cand)
                if fl.passed:
                    seen.add(cand)
                    valid_cands.append(cand)
                else:
                    fact_lock_failures += 1

            if not valid_cands:
                edits.append(SentenceEdit(
                    paragraph_index=p_idx,
                    sentence_index=s_idx,
                    original=orig_sent,
                    revised=orig_sent,
                    changed=False,
                    orig_std_res=0.0,
                    new_std_res=0.0,
                    semantic_sim=1.0,
                    perplexity=0.0,
                    reasons=reasons + ["all_candidates_rejected_by_fact_lock"],
                ))
                continue

            orig_res, orig_ppl, cand_scores = cls._score_sentence_candidates(
                left_ctx, orig_sent, valid_cands, scorer_tok, scorer_mod
            )

            max_allowed_ppl = max(cfg["max_ppl"], orig_ppl * 1.30)
            best_cand = orig_sent
            best_score = {"std_res": orig_res, "ppl": orig_ppl, "sem_sim": 1.0}
            for cand, sc in zip(valid_cands, cand_scores):
                if sc["sem_sim"] < cfg["min_sem_sim"] or sc["ppl"] > max_allowed_ppl:
                    continue
                if sc["std_res"] > best_score["std_res"] + 0.02:
                    best_cand = cand
                    best_score = sc

            changed = best_cand != orig_sent
            if changed:
                para_sents[p_idx][s_idx] = best_cand

            edits.append(SentenceEdit(
                paragraph_index=p_idx,
                sentence_index=s_idx,
                original=orig_sent,
                revised=best_cand,
                changed=changed,
                orig_std_res=round(orig_res, 3),
                new_std_res=round(best_score["std_res"], 3),
                semantic_sim=round(best_score["sem_sim"], 3),
                perplexity=round(best_score["ppl"], 1),
                reasons=reasons,
            ))

        revised_text = "\n\n".join(" ".join(s_list) for s_list in para_sents)
        after_report = AIDetector.analyze(revised_text, allow_neural=True)
        q_dict = cls._evaluate_quality(clean, revised_text, voice=voice, metrics_version=mv_norm)
        return EntropyRewriteReport(
            strength=mode,
            generator_model=cls.GENERATOR_REPO,
            scorer_model=after_report.model_id,
            original_text=clean,
            revised_text=revised_text,
            before_ai_probability=before_report.ai_probability,
            after_ai_probability=after_report.ai_probability,
            before_win_z_mean=float(before_report.signals.get("win_z_mean", 0.0)),
            after_win_z_mean=float(after_report.signals.get("win_z_mean", 0.0)),
            edits=edits,
            fact_lock_failures=fact_lock_failures,
            quality_metrics=q_dict,
        )
