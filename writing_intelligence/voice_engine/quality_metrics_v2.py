"""
Quality Metrics v2 — Pretrained Specialized Encoder Evaluator.

Replaces v1 causal-LM cosine and regex fluency heuristics with four dedicated,
research-backed pretrained transformers alongside deterministic Fact Lock checks:
1. Fact Fidelity: `cross-encoder/nli-deberta-v3-small` bidirectional sentence NLI
   + deterministic numeric/entity/binding verification.
2. Semantic Closeness: `sentence-transformers/all-MiniLM-L6-v2` STS bi-encoder cosine.
3. Voice Closeness: `AnnaWegmann/Style-Embedding` (CISR content-independent style space)
   + 1D Wasserstein sentence-cadence distance & non-copying audit.
4. Fluency & Grammar: `textattack/roberta-base-CoLA` per-sentence acceptability
   + HygieneAuditor non-AI craft checks.
"""

from dataclasses import asdict, dataclass, field
import gc
import logging
import re
import statistics
from typing import Any, Callable, Dict, List, Optional, Tuple

from writing_intelligence.ingestion.preprocessor import NonDestructivePreprocessor
from writing_intelligence.models.transformer_generator import LocalTransformerGenerator
from writing_intelligence.voice_engine.ai_detector import AIDetector
from writing_intelligence.voice_engine.hygiene_auditor import HygieneAuditor
from writing_intelligence.voice_engine.quality_metrics import (
    QualityEvaluator,
    check_fact_binding,
    check_fluency_syntax,
    check_polarity_and_causality,
    extract_entities,
    extract_numeric_tokens,
)
from writing_intelligence.voice_engine.voice_store import VoiceRecord, VoiceStore, compute_style_metrics


@dataclass
class RewriteQualityReportV2:
    version: str
    models_used: Dict[str, str]
    # 1. Fact Fidelity (Bidirectional NLI + Numeric/Binding Lock)
    fact_fidelity_score: float
    nli_forward_entailment: float
    nli_reverse_coverage: float
    nli_max_contradiction: float
    nli_flagged_claims: List[Dict[str, Any]] = field(default_factory=list)
    numeric_retention: float = 1.0
    entity_retention: float = 1.0
    fact_binding_score: float = 1.0
    polarity_direction_score: float = 1.0
    # 2. Semantic Closeness (MiniLM STS)
    semantic_closeness_score: float = 0.0
    sts_doc_cosine: float = 0.0
    sts_sentence_alignment: float = 0.0
    length_ratio: float = 1.0
    # 3. Voice Closeness (CISR Style-Embedding Contrastive Margin + POV + Cadence W1)
    voice_closeness_score: Optional[float] = None
    cisr_author_cosine: Optional[float] = None
    cisr_stage1_cosine: Optional[float] = None
    cisr_voice_delta: Optional[float] = None
    cisr_peer_max_cosine: Optional[float] = None
    cisr_closest_peer_id: Optional[str] = None
    cisr_author_margin: Optional[float] = None
    voice_mismatch_reasons: List[str] = field(default_factory=list)
    cadence_w1_distance: Optional[float] = None
    max_4gram_copy_risk: float = 0.0
    # 4. Fluency & Hygiene (RoBERTa-CoLA + HygieneAuditor)
    fluency_score: float = 0.0
    cola_mean_acceptability: float = 0.0
    cola_min_acceptability: float = 0.0
    cola_flagged_sentences: List[Dict[str, Any]] = field(default_factory=list)
    syntax_glitches: List[str] = field(default_factory=list)
    hygiene_passed: bool = True
    hygiene_issue_codes: List[str] = field(default_factory=list)
    # 5. Local Humanness Snapshot
    doc_ai_probability: float = 0.0
    mean_para_ai_probability: float = 0.0
    max_para_ai_probability: float = 0.0
    overall_quality_index: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QualityEvaluatorV2:
    """Specialized encoder-based evaluation suite (offline HF cache safe)."""

    STS_REPO = "sentence-transformers/all-MiniLM-L6-v2"
    NLI_REPO = "cross-encoder/nli-deberta-v3-small"
    STYLE_REPO = "AnnaWegmann/Style-Embedding"
    COLA_REPO = "textattack/roberta-base-CoLA"

    _model_cache: Dict[str, Tuple[Any, Any]] = {}

    @classmethod
    def release_cached_models(cls) -> None:
        """Evict cached encoder weights from RAM/VRAM before launching external GGUF runtimes."""
        if cls._model_cache:
            cls._model_cache.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @classmethod
    def _load_model(cls, repo_id: str, auto_cls: Any, keep_cached: bool) -> Tuple[Any, Any]:
        if keep_cached and repo_id in cls._model_cache:
            return cls._model_cache[repo_id]

        from transformers import AutoTokenizer

        snap = LocalTransformerGenerator._resolve_local_snapshot(repo_id)
        if not snap:
            raise FileNotFoundError(
                f"Local HF cache missing snapshot for '{repo_id}'. "
                "Download it once to evaluate with QualityEvaluatorV2 offline."
            )
        try:
            tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
            mod = auto_cls.from_pretrained(snap, local_files_only=True)
        except OSError as exc:
            logging.getLogger("kaboo.quality_v2").warning(
                "Evicting cached encoders after OS memory error loading %s: %s", repo_id, exc
            )
            cls.release_cached_models()
            try:
                tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
                mod = auto_cls.from_pretrained(snap, local_files_only=True)
            except OSError as retry_exc:
                raise RuntimeError(
                    f"Unable to load quality model '{repo_id}' (free RAM/pagefile may be exhausted): {retry_exc}"
                ) from retry_exc
        mod.eval()
        if keep_cached:
            cls._model_cache[repo_id] = (tok, mod)
        return tok, mod

    @classmethod
    def _with_model(
        cls,
        repo_id: str,
        auto_cls: Any,
        keep_cached: bool,
        fn: Callable[[Any, Any], Any],
    ) -> Any:
        tok, mod = cls._load_model(repo_id, auto_cls, keep_cached=keep_cached)
        try:
            return fn(tok, mod)
        finally:
            if not keep_cached:
                del mod, tok
                gc.collect()

    @staticmethod
    def _mean_pool_embeddings(tok: Any, mod: Any, texts: List[str], max_length: int = 384):
        import torch
        import torch.nn.functional as F

        enc = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = mod(**enc)
            token_emb = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
            summed = torch.sum(token_emb * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = summed / counts
            return F.normalize(pooled, p=2, dim=1)

    @classmethod
    def _score_nli(cls, orig: str, rev: str, keep_cached: bool) -> Tuple[float, float, float, List[Dict[str, Any]]]:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForSequenceClassification

        orig_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(orig) if s.strip()] or [orig]
        rev_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(rev) if s.strip()] or [rev]

        def _run(tok: Any, mod: Any):
            id2lbl = {int(k): str(v).lower() for k, v in getattr(mod.config, "id2label", {}).items()}
            idx_c = next((i for i, l in id2lbl.items() if "contradict" in l), 0)
            idx_e = next((i for i, l in id2lbl.items() if "entail" in l), 1)

            def _pair_probs(pairs: List[Tuple[str, str]]) -> List[Tuple[float, float]]:
                if not pairs:
                    return []
                enc = tok(
                    [p[0] for p in pairs],
                    [p[1] for p in pairs],
                    padding=True,
                    truncation=True,
                    max_length=384,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    logits = mod(**enc).logits.float()
                    probs = F.softmax(logits, dim=-1)
                return [(float(p[idx_e].item()), float(p[idx_c].item())) for p in probs]

            # Forward check: is every sentence in `rev` entailed by `orig` (and uncontradicted by matching `orig` sentence)?
            fwd_doc_scores = _pair_probs([(orig, rs) for rs in rev_sents])
            fwd_entails: List[float] = []
            max_contra = 0.0
            flagged: List[Dict[str, Any]] = []

            for r_idx, rs in enumerate(rev_sents):
                doc_e, doc_c = fwd_doc_scores[r_idx]
                sent_pairs = [(os_, rs) for os_ in orig_sents]
                sent_ec = _pair_probs(sent_pairs)
                best_sent_e = max((e for e, _ in sent_ec), default=doc_e)
                # Contradiction against the most relevant source sentence + whole source
                worst_sent_c = max((c for _, c in sent_ec), default=0.0)
                eff_e = max(doc_e, best_sent_e)
                eff_c = max(doc_c, worst_sent_c if best_sent_e < 0.50 else doc_c)
                fwd_entails.append(eff_e)
                max_contra = max(max_contra, eff_c)
                if eff_c >= 0.45 or (eff_e < 0.25 and len(rs.split()) >= 7):
                    flagged.append({
                        "direction": "forward",
                        "sentence": rs[:140],
                        "entailment": round(eff_e, 3),
                        "contradiction": round(eff_c, 3),
                    })

            # Reverse coverage: does `rev` retain key claims of every `orig` sentence?
            rev_doc_scores = _pair_probs([(rev, os_) for os_ in orig_sents])
            rev_entails: List[float] = []
            for o_idx, os_ in enumerate(orig_sents):
                r_e, r_c = rev_doc_scores[o_idx]
                sent_ec = _pair_probs([(rs, os_) for rs in rev_sents])
                best_r_e = max([r_e] + [e for e, _ in sent_ec])
                rev_entails.append(best_r_e)
                max_contra = max(max_contra, r_c)
                if r_c >= 0.50 or (best_r_e < 0.22 and len(os_.split()) >= 8):
                    flagged.append({
                        "direction": "reverse_coverage_drop",
                        "sentence": os_[:140],
                        "entailment": round(best_r_e, 3),
                        "contradiction": round(r_c, 3),
                    })

            fwd_mean = statistics.mean(fwd_entails) if fwd_entails else 1.0
            rev_mean = statistics.mean(rev_entails) if rev_entails else 1.0
            return round(fwd_mean, 3), round(rev_mean, 3), round(max_contra, 3), flagged[:6]

        return cls._with_model(cls.NLI_REPO, AutoModelForSequenceClassification, keep_cached, _run)

    @classmethod
    def _score_sts(cls, orig: str, rev: str, keep_cached: bool) -> Tuple[float, float]:
        import torch
        from transformers import AutoModel

        orig_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(orig) if s.strip()] or [orig]
        rev_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(rev) if s.strip()] or [rev]

        def _run(tok: Any, mod: Any):
            doc_emb = cls._mean_pool_embeddings(tok, mod, [orig, rev], max_length=384)
            doc_cos = float(torch.dot(doc_emb[0], doc_emb[1]).item())

            sent_emb = cls._mean_pool_embeddings(tok, mod, orig_sents + rev_sents, max_length=160)
            o_emb = sent_emb[: len(orig_sents)]
            r_emb = sent_emb[len(orig_sents) :]
            sim_mat = torch.matmul(o_emb, r_emb.T)
            o_to_r = sim_mat.max(dim=1).values.mean().item()
            r_to_o = sim_mat.max(dim=0).values.mean().item()
            sent_align = 0.5 * (float(o_to_r) + float(r_to_o))
            return round(max(0.0, min(1.0, doc_cos)), 3), round(max(0.0, min(1.0, sent_align)), 3)

        return cls._with_model(cls.STS_REPO, AutoModel, keep_cached, _run)

    _DEFAULT_PEER_IDS = ("noah_smith", "matt_levine", "ben_thompson", "paul_graham", "dan_luu")

    @staticmethod
    def _extract_style_chunks(voice: VoiceRecord, max_chunks: int = 6) -> List[str]:
        chunks: List[str] = []
        for smp in voice.samples:
            paras = [p.strip() for p in re.split(r"\n\s*\n", smp) if len(p.strip().split()) >= 20]
            chunks.extend(paras if paras else ([smp.strip()] if smp.strip() else []))
        return [c for c in chunks if c][:max_chunks]

    @classmethod
    def _load_peer_voices(cls, target_author_id: str, max_peers: int = 4) -> List[VoiceRecord]:
        store = VoiceStore()
        peers: List[VoiceRecord] = []
        for pid in cls._DEFAULT_PEER_IDS:
            if pid == target_author_id:
                continue
            rec = store.load(pid)
            if rec and rec.samples:
                peers.append(rec)
            if len(peers) >= max_peers:
                break
        return peers

    @staticmethod
    def _check_pov_and_rhetoric_alignment(rev: str, voice: Optional[VoiceRecord]) -> Tuple[float, List[str]]:
        """Penalize POV flattening (dropping 1st-person) and magazine puzzle/hype framing."""
        if not voice:
            return 0.0, []
        ref_m = voice.style_metrics or compute_style_metrics(voice.raw_corpus)
        rev_m = compute_style_metrics(rev)
        penalty = 0.0
        reasons: List[str] = []

        target_1st = float(ref_m.get("first_person_singular_density", 0.0))
        rev_1st = float(rev_m.get("first_person_singular_density", 0.0))
        if target_1st >= 0.70 and rev_1st < 0.25:
            penalty += 22.0
            reasons.append(f"missing_first_person_pov (author={target_1st:.2f}/100w, draft={rev_1st:.2f}/100w)")

        # Detect staged magazine puzzle/hook framing & unearned exclamation marks
        staged_hits = len(
            re.findall(
                r"(?:^|[.!?]\s+)(?:there(?:'s| is)\s+(?:a\s+)?(?:really\s+)?interesting\s+puzzle|"
                r"(?:even\s+)?more\s+surprising(?:ly)?,|wait\s*[—-]\s*more\s+surprisingly|"
                r"why\s+(?:would|do)\s+(?:strong|smart|most|good)\s+[a-z]+\s+[^?]{5,55}\?)",
                rev,
                re.I,
            )
        )
        if staged_hits > 0:
            penalty += min(18.0, 9.0 * staged_hits)
            reasons.append(f"staged_magazine_rhetoric (hits={staged_hits})")

        target_excl = float(ref_m.get("exclamation_density", 0.0))
        excl_count = rev.count("!")
        if excl_count > 0 and target_excl < 0.25:
            penalty += min(10.0, 6.0 * excl_count)
            reasons.append(f"unearned_exclamation (count={excl_count})")

        return penalty, reasons

    @classmethod
    def _score_cisr_style(
        cls,
        orig: Optional[str],
        rev: str,
        voice: Optional[VoiceRecord],
        keep_cached: bool,
        peer_voices: Optional[List[VoiceRecord]] = None,
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[str], Optional[float]]:
        if not voice or not voice.samples:
            return None, None, None, None, None, None

        import torch
        import torch.nn.functional as F
        from transformers import AutoModel

        ref_chunks = cls._extract_style_chunks(voice, max_chunks=8)
        if not ref_chunks:
            return None, None, None, None, None, None

        peers = peer_voices if peer_voices is not None else cls._load_peer_voices(voice.author_id)
        peer_blocks: List[Tuple[str, List[str]]] = []
        for p in peers:
            p_chunks = cls._extract_style_chunks(p, max_chunks=4)
            if p_chunks:
                peer_blocks.append((p.author_id, p_chunks))

        def _run(tok: Any, mod: Any):
            inputs = [rev]
            has_orig = bool(orig and orig.strip() != rev.strip())
            if has_orig:
                inputs.append(orig)
            target_start = len(inputs)
            inputs.extend(ref_chunks)
            target_end = len(inputs)

            peer_spans: List[Tuple[str, int, int]] = []
            for pid, p_chunks in peer_blocks:
                st = len(inputs)
                inputs.extend(p_chunks)
                peer_spans.append((pid, st, len(inputs)))

            embs = cls._mean_pool_embeddings(tok, mod, inputs, max_length=384)
            rev_emb = embs[0]
            orig_emb = embs[1] if has_orig else rev_emb

            centroid = F.normalize(embs[target_start:target_end].mean(dim=0, keepdim=True), p=2, dim=1)[0]
            rev_cos = float(torch.dot(rev_emb, centroid).item())
            orig_cos = float(torch.dot(orig_emb, centroid).item())

            peer_max = None
            closest_peer = None
            for pid, st, en in peer_spans:
                p_cent = F.normalize(embs[st:en].mean(dim=0, keepdim=True), p=2, dim=1)[0]
                p_cos = float(torch.dot(rev_emb, p_cent).item())
                if peer_max is None or p_cos > peer_max:
                    peer_max = round(p_cos, 3)
                    closest_peer = pid

            margin = round(rev_cos - peer_max, 3) if peer_max is not None else None
            return round(rev_cos, 3), round(orig_cos, 3), round(rev_cos - orig_cos, 3), peer_max, closest_peer, margin

        return cls._with_model(cls.STYLE_REPO, AutoModel, keep_cached, _run)

    @classmethod
    def _score_cola_fluency(cls, rev: str, keep_cached: bool) -> Tuple[float, float, List[Dict[str, Any]]]:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForSequenceClassification

        sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(rev) if s.strip()] or [rev]

        def _run(tok: Any, mod: Any):
            enc = tok(sents, padding=True, truncation=True, max_length=192, return_tensors="pt")
            with torch.no_grad():
                logits = mod(**enc).logits.float()
                probs = F.softmax(logits, dim=-1)
            # Verified label index 1 = grammatically acceptable in textattack/roberta-base-CoLA
            accept_probs = [float(p[1].item()) for p in probs]
            flagged = [
                {"sentence": s[:140], "acceptability": round(ap * 100.0, 1)}
                for s, ap in zip(sents, accept_probs)
                if ap < 0.72
            ]
            mean_acc = round(statistics.mean(accept_probs) * 100.0, 1) if accept_probs else 100.0
            min_acc = round(min(accept_probs) * 100.0, 1) if accept_probs else 100.0
            return mean_acc, min_acc, flagged

        return cls._with_model(cls.COLA_REPO, AutoModelForSequenceClassification, keep_cached, _run)

    @classmethod
    def evaluate(
        cls,
        original_text: str,
        revised_text: str,
        voice: Optional[VoiceRecord] = None,
        keep_models_loaded: bool = False,
        run_neural_detector: bool = True,
        facts_or_notes: Optional[List[str]] = None,
    ) -> RewriteQualityReportV2:
        """Evaluate rewrite quality across pretrained NLI, STS, CISR style, CoLA, and neural AI detector."""
        orig = (original_text or revised_text).strip()
        rev = revised_text.strip()
        is_pair = bool(original_text and original_text.strip() and original_text.strip() != rev)

        # 1. Deterministic Fact Lock signals
        o_nums = extract_numeric_tokens(orig)
        c_nums = extract_numeric_tokens(rev)
        num_ret = len(o_nums & c_nums) / len(o_nums) if o_nums else 1.0

        o_ents = extract_entities(orig)
        rev_low = rev.lower()
        rev_compact = re.sub(r"\s+", "", rev_low)
        rev_words_set = set(re.findall(r"[a-z0-9\-.]+", rev_low))
        kept_ents = [
            e for e in o_ents
            if e in rev_low or e in rev_compact or any(p in rev_words_set for p in e.split("-"))
        ]
        ent_ret = len(kept_ents) / len(o_ents) if o_ents else 1.0
        bind_score, _ = check_fact_binding(orig, rev)
        pol_score, _ = check_polarity_and_causality(orig, rev)

        # Bidirectional DeBERTa-v3 NLI
        if is_pair:
            fwd_ent, rev_cov, max_contra, nli_flagged = cls._score_nli(orig, rev, keep_cached=keep_models_loaded)
            nli_score = max(0.0, 100.0 * (0.50 * fwd_ent + 0.50 * rev_cov - 0.65 * max(0.0, max_contra - 0.25)))
        else:
            fwd_ent, rev_cov, max_contra, nli_flagged = 1.0, 1.0, 0.0, []
            nli_score = 100.0

        det_fact = 100.0 * (0.35 * num_ret + 0.25 * ent_ret + 0.20 * bind_score + 0.20 * pol_score)
        fact_fidelity = round(0.55 * nli_score + 0.45 * det_fact, 1)

        # 2. MiniLM STS Semantic Closeness
        if is_pair:
            doc_cos, sent_align = cls._score_sts(orig, rev, keep_cached=keep_models_loaded)
        else:
            doc_cos, sent_align = 1.0, 1.0
        len_ratio = round(len(rev.split()) / max(1, len(orig.split())), 3)
        len_pen = max(0.0, abs(len_ratio - 1.0) - 0.15)
        sem_close = max(0.0, round(100.0 * (0.45 * doc_cos + 0.55 * sent_align - 0.4 * len_pen), 1))

        # 3. CISR Style-Embedding Contrastive Margin + POV/Rhetoric + Cadence W1 Voice Closeness
        cisr_rev, cisr_orig, cisr_delta, peer_max, closest_peer, author_margin = cls._score_cisr_style(
            orig if is_pair else None, rev, voice, keep_cached=keep_models_loaded
        )
        v_heur, w1, _, _, copy_risk = QualityEvaluator._voice_closeness(rev, voice)
        pov_pen, voice_mismatch_reasons = cls._check_pov_and_rhetoric_alignment(rev, voice)
        if cisr_rev is not None:
            cisr_pct = max(0.0, min(100.0, round(((cisr_rev + 0.1) / 0.85) * 100.0, 1)))
            if author_margin is not None:
                margin_score = max(0.0, min(100.0, round(62.0 + author_margin * 200.0, 1)))
                raw_voice = 0.60 * margin_score + 0.20 * cisr_pct + 0.20 * (v_heur if v_heur is not None else cisr_pct)
                if author_margin < -0.05 and closest_peer:
                    voice_mismatch_reasons.append(
                        f"closer_to_peer_author:{closest_peer} (margin={author_margin:+.3f})"
                    )
            else:
                raw_voice = 0.65 * cisr_pct + 0.35 * (v_heur if v_heur is not None else cisr_pct)
            voice_close = max(0.0, round(raw_voice - pov_pen, 1))
        else:
            voice_close = max(0.0, round(v_heur - pov_pen, 1)) if v_heur is not None else None

        # 4. RoBERTa-CoLA Grammaticality + HygieneAuditor
        cola_mean, cola_min, cola_flagged = cls._score_cola_fluency(rev, keep_cached=keep_models_loaded)
        _, syntax_glitches = check_fluency_syntax(rev)
        ref_facts = facts_or_notes if facts_or_notes is not None else ([orig] if is_pair else None)
        hyg = HygieneAuditor.audit(rev, voice=voice, facts_or_notes=ref_facts, run_neural_detector=run_neural_detector)
        issue_codes = [i.code for i in hyg.issues]
        non_ai_issues = sum(1 for c in issue_codes if c != "AI_DETECTION_FLAGGED")
        fluency = max(
            0.0,
            round(0.65 * cola_mean + 0.35 * cola_min - 8.0 * len(syntax_glitches) - 8.0 * non_ai_issues, 1),
        )

        # 5. Local Humanness Snapshot
        ai_rep = hyg.ai_detection or AIDetector.analyze(rev, allow_neural=run_neural_detector).to_dict()
        doc_ai = float(ai_rep.get("ai_probability", 0.0))
        heatmap = ai_rep.get("paragraph_heatmap") or []
        mean_para_ai = round(statistics.mean(h["ai_probability"] for h in heatmap), 1) if heatmap else doc_ai
        max_para_ai = round(max(h["ai_probability"] for h in heatmap), 1) if heatmap else doc_ai
        humanness = max(0.0, round(100.0 - (0.45 * doc_ai + 0.55 * mean_para_ai), 1))

        if voice_close is not None:
            overall = round(0.30 * fact_fidelity + 0.20 * sem_close + 0.20 * voice_close + 0.15 * fluency + 0.15 * humanness, 1)
        else:
            overall = round(0.35 * fact_fidelity + 0.25 * sem_close + 0.20 * fluency + 0.20 * humanness, 1)

        return RewriteQualityReportV2(
            version="v2_pretrained_encoders",
            models_used={
                "nli": cls.NLI_REPO,
                "sts": cls.STS_REPO,
                "style": cls.STYLE_REPO,
                "cola": cls.COLA_REPO,
                "detector": str(ai_rep.get("model_id", "none")),
            },
            fact_fidelity_score=fact_fidelity,
            nli_forward_entailment=fwd_ent,
            nli_reverse_coverage=rev_cov,
            nli_max_contradiction=max_contra,
            nli_flagged_claims=nli_flagged,
            numeric_retention=round(num_ret, 3),
            entity_retention=round(ent_ret, 3),
            fact_binding_score=round(bind_score, 3),
            polarity_direction_score=round(pol_score, 3),
            semantic_closeness_score=sem_close,
            sts_doc_cosine=doc_cos,
            sts_sentence_alignment=sent_align,
            length_ratio=len_ratio,
            voice_closeness_score=voice_close,
            cisr_author_cosine=cisr_rev,
            cisr_stage1_cosine=cisr_orig,
            cisr_voice_delta=cisr_delta,
            cisr_peer_max_cosine=peer_max,
            cisr_closest_peer_id=closest_peer,
            cisr_author_margin=author_margin,
            voice_mismatch_reasons=voice_mismatch_reasons,
            cadence_w1_distance=w1,
            max_4gram_copy_risk=copy_risk,
            fluency_score=fluency,
            cola_mean_acceptability=cola_mean,
            cola_min_acceptability=cola_min,
            cola_flagged_sentences=cola_flagged,
            syntax_glitches=syntax_glitches,
            hygiene_passed=hyg.passed,
            hygiene_issue_codes=issue_codes,
            doc_ai_probability=round(doc_ai, 1),
            mean_para_ai_probability=mean_para_ai,
            max_para_ai_probability=max_para_ai,
            overall_quality_index=overall,
        )
