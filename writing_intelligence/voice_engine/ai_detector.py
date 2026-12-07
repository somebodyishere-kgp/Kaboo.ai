"""
Local Neural + Token-Curvature + Discourse AI Detector.

Combines:
1. Analytical Fast-DetectGPT conditional probability curvature (d_tilde & mean residual)
   over sliding 128-token windows via cached local causal LM (`SmolLM2-135M-Instruct`).
2. GLTR token-rank distribution (Top-10, Top-100, Tail>1000, mean log-rank) and entropy spread.
3. Hidden-state embedding cosine smoothness across adjacent windows.
4. Syntactic/discourse features (sentence/paragraph CV, Latinate abstraction rate, lone pivots,
   concession slots, contractions) calibrated via Leave-One-Author-Out cross-validation.

Provides document-level AI probability, per-paragraph AI heatmaps, and targeted
DELIteraTeR-style `flagged_spans` identifying exact synthetic ridges to revise.
"""

from dataclasses import asdict, dataclass, field
import gc
import json
import logging
import math
from pathlib import Path
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

from writing_intelligence.ingestion.preprocessor import NonDestructivePreprocessor


DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "detector_weights.json"


@dataclass
class SpanDetection:
    paragraph_index: int
    ai_probability: float
    fast_detect_z: float
    excerpt: str
    reasons: List[str] = field(default_factory=list)


@dataclass
class SentenceDetection:
    paragraph_index: int
    sentence_index: int
    mean_std_res: float
    top10_ratio: float
    text: str
    reasons: List[str] = field(default_factory=list)


@dataclass
class AIDetectionReport:
    ai_probability: float  # 0.0 - 100.0
    human_probability: float  # 0.0 - 100.0
    verdict: str  # "LIKELY_HUMAN" (<35%), "MIXED_OR_UNCERTAIN" (35-60%), "LIKELY_AI" (>=60%)
    detector_mode: str  # "neural_windowed_v1" | "discourse_fallback"
    model_id: str
    loao_benchmark: Dict[str, Any] = field(default_factory=dict)
    paragraph_heatmap: List[Dict[str, Any]] = field(default_factory=list)
    flagged_spans: List[SpanDetection] = field(default_factory=list)
    flagged_sentences: List[SentenceDetection] = field(default_factory=list)
    signals: Dict[str, float] = field(default_factory=dict)
    fallback_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "ai_probability": self.ai_probability,
            "human_probability": self.human_probability,
            "verdict": self.verdict,
            "detector_mode": self.detector_mode,
            "model_id": self.model_id,
            "loao_benchmark": self.loao_benchmark,
            "paragraph_heatmap": self.paragraph_heatmap,
            "flagged_spans": [asdict(s) for s in self.flagged_spans],
            "flagged_sentences": [asdict(s) for s in self.flagged_sentences],
            "signals": self.signals,
        }
        if self.fallback_reason:
            out["fallback_reason"] = self.fallback_reason
        return out


def _split_prose_paragraphs(text: str) -> List[str]:
    return [
        p.strip()
        for p in re.split(r"\n\s*\n", text.strip())
        if p.strip() and not p.strip().startswith("#") and p.strip() != "---"
    ]


def extract_discourse_features(text: str) -> Dict[str, float]:
    """Compute surface-invariant structural & syntactic features."""
    paras = _split_prose_paragraphs(text)
    sents = [
        s.strip()
        for p in paras
        for s in NonDestructivePreprocessor.segment_sentences(p)
        if s.strip()
    ] or NonDestructivePreprocessor.segment_sentences(text.strip())
    words = re.findall(r"\b[\w'’-]+\b", text.lower())
    n_w = max(len(words), 1)

    sent_lens = [len(re.findall(r"\b[\w'’-]+\b", s)) for s in sents]
    sent_cv = (statistics.stdev(sent_lens) / max(statistics.mean(sent_lens), 1.0)) if len(sent_lens) >= 2 else 0.35

    para_lens = [len(re.findall(r"\b[\w'’-]+\b", p)) for p in paras]
    para_cv = (statistics.stdev(para_lens) / max(statistics.mean(para_lens), 1.0)) if len(para_lens) >= 2 else 0.35

    latin = sum(1 for w in words if len(w) >= 8 and re.search(r"(?:tion|ment|ity|ism|ness|ence|ance|ize)$", w))
    latin_rate = (latin / n_w) * 100.0

    lone_pivot_hits = sum(
        1
        for p in paras
        if len(p.split()) <= 28
        and re.match(
            r"^(?:consider\s+what|consider\s+why|think\s+about|look\s+closer|notice\s+what|here\s+is\s+the\s+(?:catch|twist|problem))",
            p,
            re.I,
        )
    )
    closing_triad_hits = 0
    if paras:
        last_p = paras[-1]
        closing_triad_hits = len(
            re.findall(
                r"\b[a-z]+(?:\s+[a-z]+){0,2},\s+[a-z]+(?:\s+[a-z]+){0,2},\s+and\s+[a-z]+(?:\s+[a-z]+){0,2}[.!?]",
                last_p,
                re.I,
            )
        )

    concession_hits = sum(
        1
        for p in paras
        if re.match(
            r"^(?:yes,|admittedly,|to\s+be\s+fair,|on\s+the\s+other\s+hand,|critics\s+(?:rightly\s+)?argue|there\s+is\s+a\s+(?:sensible|fair|respectable))",
            p,
            re.I,
        )
    )

    contraction_hits = len(
        re.findall(
            r"\b(?:[a-z]+n['’]t|i['’]m|(?:i|you|we|they|would|could|should)['’](?:ve|ll|d|re)|(?:it|that|there|here|what|who|he|she)['’]s)\b",
            text,
            re.IGNORECASE,
        )
    )
    contraction_rate = (contraction_hits / n_w) * 100.0

    return {
        "sent_cv": float(sent_cv),
        "para_cv": float(para_cv),
        "latin_rate": float(latin_rate),
        "lone_pivot_hits": float(lone_pivot_hits),
        "closing_triad_hits": float(closing_triad_hits),
        "concession_hits": float(concession_hits),
        "contraction_rate": float(contraction_rate),
    }


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _resolve_local_snapshot(repo_id: str) -> Optional[str]:
    formatted = "models--" + repo_id.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / formatted / "snapshots"
    if not hub_dir.exists():
        return None
    snaps = sorted(p for p in hub_dir.iterdir() if p.is_dir())
    return str(snaps[0]) if snaps else None


class AIDetector:
    """
    Lazy-loaded local Neural + Curvature + Discourse AI detector.
    Caches the tokenizer and causal LM in memory once loaded so subsequent audits run in ~1-2s.
    """

    _cached_model = None
    _cached_tokenizer = None
    _cached_repo: Optional[str] = None
    _cached_weights: Optional[Dict[str, Any]] = None

    @classmethod
    def _load_weights(cls, weights_path: Optional[Path] = None) -> Dict[str, Any]:
        if cls._cached_weights is not None and weights_path is None:
            return cls._cached_weights
        path = weights_path or DEFAULT_WEIGHTS_PATH
        data = json.loads(path.read_text(encoding="utf-8"))
        if weights_path is None:
            cls._cached_weights = data
        return data

    @classmethod
    def _ensure_lm(cls, repo_id: str) -> Tuple[Any, Any]:
        if cls._cached_model is not None and cls._cached_tokenizer is not None and cls._cached_repo == repo_id:
            return cls._cached_tokenizer, cls._cached_model

        snap = _resolve_local_snapshot(repo_id)
        if not snap:
            raise FileNotFoundError(f"Local HF cache missing snapshot for '{repo_id}'.")

        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        mod = AutoModelForCausalLM.from_pretrained(snap, local_files_only=True)
        mod.eval()
        cls._cached_tokenizer = tok
        cls._cached_model = mod
        cls._cached_repo = repo_id
        return tok, mod

    @classmethod
    def release_cached_lm(cls) -> None:
        """Release cached detector causal LM weights to reclaim host/GPU memory."""
        cls._cached_model = None
        cls._cached_tokenizer = None
        cls._cached_repo = None
        gc.collect()

    @classmethod
    def _score_vector(cls, feature_map: Dict[str, float], weights_cfg: Dict[str, Any]) -> float:
        names = weights_cfg["feature_names"]
        means = weights_cfg["scaler_mean"]
        scales = weights_cfg["scaler_scale"]
        weights = weights_cfg["weights"]
        bias = float(weights_cfg["bias"])

        logit = bias
        for name, m, sc, w in zip(names, means, scales, weights):
            val = float(feature_map.get(name, m))
            z_val = (val - m) / (sc if abs(sc) > 1e-8 else 1.0)
            logit += z_val * w
        return _sigmoid(logit)

    @classmethod
    def _verdict_for(cls, ai_pct: float) -> str:
        if ai_pct >= 60.0:
            return "LIKELY_AI"
        if ai_pct >= 35.0:
            return "MIXED_OR_UNCERTAIN"
        return "LIKELY_HUMAN"

    @classmethod
    def analyze(
        cls,
        text: str,
        allow_neural: bool = True,
        weights_path: Optional[Path] = None,
    ) -> AIDetectionReport:
        clean = text.strip()
        if not clean:
            return AIDetectionReport(
                ai_probability=0.0,
                human_probability=100.0,
                verdict="LIKELY_HUMAN",
                detector_mode="discourse_fallback",
                model_id="none",
            )

        weights_cfg = cls._load_weights(weights_path)
        repo_id = weights_cfg.get("model_repo", "HuggingFaceTB/SmolLM2-135M-Instruct")
        win_size = int(weights_cfg.get("window_tokens", 128))
        stride = int(weights_cfg.get("stride_tokens", 96))
        d_feats = extract_discourse_features(clean)
        paras = _split_prose_paragraphs(clean)

        if not allow_neural:
            return cls._fallback_report(clean, paras, d_feats, weights_cfg)

        try:
            import torch
            import torch.nn.functional as F

            tok, mod = cls._ensure_lm(repo_id)
        except (ImportError, FileNotFoundError) as exc:
            logging.getLogger("kaboo.ai_detector").info("Using discourse fallback (%s)", exc)
            return cls._fallback_report(clean, paras, d_feats, weights_cfg, fallback_reason=str(exc))
        except Exception as exc:
            logging.getLogger("kaboo.ai_detector").warning("Neural AI detector failed (%s); falling back to discourse.", exc)
            return cls._fallback_report(
                clean, paras, d_feats, weights_cfg, fallback_reason=f"{type(exc).__name__}: {exc}"
            )

        # Tokenize whole document & preserve exact paragraph + sentence token spans for localization
        # Replace bare URLs before neural tokenization so rare path tokens do not inflate tail1k.
        para_token_spans: List[Tuple[int, int, str]] = []
        sent_token_spans: List[Tuple[int, int, int, int, str]] = []
        all_ids: List[int] = []
        sep_ids = tok.encode("\n\n", add_special_tokens=False)
        space_ids = tok.encode(" ", add_special_tokens=False)
        for p_idx, p in enumerate(paras):
            start_p = len(all_ids)
            p_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(p) if s.strip()] or [p]
            for s_idx, sent in enumerate(p_sents):
                neural_sent = re.sub(r"https?://\S+", "the site", sent)
                s_ids = tok.encode(neural_sent, add_special_tokens=False)
                start_s = len(all_ids)
                all_ids.extend(s_ids)
                end_s = len(all_ids)
                sent_token_spans.append((p_idx, len(sent_token_spans), start_s, end_s, sent))
                if s_idx < len(p_sents) - 1:
                    all_ids.extend(space_ids)
            end_p = len(all_ids)
            para_token_spans.append((start_p, end_p, p))
            if p_idx < len(paras) - 1:
                all_ids.extend(sep_ids)

        if len(all_ids) < 24:
            return cls._fallback_report(clean, paras, d_feats, weights_cfg)

        windows: List[Tuple[int, int, List[int]]] = []
        for start in range(0, len(all_ids), stride):
            chunk = all_ids[start : start + win_size]
            if len(chunk) >= 24:
                windows.append((start, start + len(chunk), chunk))
            if start + win_size >= len(all_ids):
                break
        if not windows:
            windows = [(0, min(len(all_ids), win_size), all_ids[:win_size])]
        windows = windows[:8]  # cover up to ~850 tokens in one batch

        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        max_len = max(len(w[2]) for w in windows)
        batch_ids = torch.full((len(windows), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(windows), max_len), dtype=torch.long)
        for b_idx, (_, _, w_ids) in enumerate(windows):
            batch_ids[b_idx, : len(w_ids)] = torch.tensor(w_ids, dtype=torch.long)
            attn_mask[b_idx, : len(w_ids)] = 1

        with torch.no_grad():
            out = mod(batch_ids, attention_mask=attn_mask, output_hidden_states=True)
            logits_all = out.logits.float()
            last_hidden = out.hidden_states[-1].float()

        win_stats = []
        embs = []
        tok_res_sums: Dict[int, float] = {}
        tok_top10_sums: Dict[int, float] = {}
        tok_counts: Dict[int, int] = {}
        for b_idx, (w_start, w_end, w_ids) in enumerate(windows):
            L = len(w_ids)
            logits = logits_all[b_idx, : L - 1, :]
            targets = batch_ids[b_idx, 1:L]
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)

            token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            mu = (probs * log_probs).sum(dim=-1)
            var = torch.clamp((probs * (log_probs ** 2)).sum(dim=-1) - (mu ** 2), min=1e-6)
            std_res = (token_lp - mu) / torch.sqrt(var)

            z_val = float(((token_lp - mu).sum() / torch.sqrt(var.sum())).item())
            m_res_val = float(std_res.mean().item())
            ent_val = float((-mu).mean().item())
            estd_val = float((-mu).std().item())
            lp_dstd_val = float((token_lp[1:] - token_lp[:-1]).std().item()) if len(token_lp) > 2 else 0.0

            t_logits = logits.gather(-1, targets.unsqueeze(-1))
            ranks = (logits > t_logits).sum(dim=-1) + 1
            is_top10 = (ranks <= 10).float()
            top10 = float(is_top10.mean().item())
            top100 = float((ranks <= 100).float().mean().item())
            tail1k = float((ranks > 1000).float().mean().item())
            mlrank = float(torch.log(ranks.float()).mean().item())

            res_list = std_res.tolist()
            t10_list = is_top10.tolist()
            for t_idx in range(len(res_list)):
                g_pos = w_start + 1 + t_idx
                tok_res_sums[g_pos] = tok_res_sums.get(g_pos, 0.0) + float(res_list[t_idx])
                tok_top10_sums[g_pos] = tok_top10_sums.get(g_pos, 0.0) + float(t10_list[t_idx])
                tok_counts[g_pos] = tok_counts.get(g_pos, 0) + 1

            emb = last_hidden[b_idx, :L, :].mean(dim=0)
            emb = emb / (torch.norm(emb) + 1e-8)
            embs.append(emb)

            win_stats.append({
                "start_t": w_start,
                "end_t": w_end,
                "z": z_val,
                "m_res": m_res_val,
                "ent": ent_val,
                "estd": estd_val,
                "lp_dstd": lp_dstd_val,
                "top10": top10,
                "top100": top100,
                "tail1k": tail1k,
                "mlrank": mlrank,
            })

        adj_cos = [float(torch.dot(a, b).item()) for a, b in zip(embs[:-1], embs[1:])]
        adj_cos_mean = float(statistics.mean(adj_cos)) if adj_cos else 0.90

        merged = {
            "win_z_mean": float(statistics.mean(w["z"] for w in win_stats)),
            "win_z_min": float(min(w["z"] for w in win_stats)),
            "win_m_res_mean": float(statistics.mean(w["m_res"] for w in win_stats)),
            "win_m_res_min": float(min(w["m_res"] for w in win_stats)),
            "win_ent_mean": float(statistics.mean(w["ent"] for w in win_stats)),
            "win_ent_std": float(statistics.mean(w["estd"] for w in win_stats)),
            "win_lp_dstd_mean": float(statistics.mean(w["lp_dstd"] for w in win_stats)),
            "win_top10_mean": float(statistics.mean(w["top10"] for w in win_stats)),
            "win_top100_mean": float(statistics.mean(w["top100"] for w in win_stats)),
            "win_tail1k_mean": float(statistics.mean(w["tail1k"] for w in win_stats)),
            "win_mlrank_mean": float(statistics.mean(w["mlrank"] for w in win_stats)),
            "adj_win_cos_mean": adj_cos_mean,
            **d_feats,
        }

        doc_prob = cls._score_vector(merged, weights_cfg)
        ai_pct = round(doc_prob * 100.0, 1)

        # Per-window & per-paragraph localization (DELIteraTeR-style span flagging)
        for ws in win_stats:
            local_vec = dict(merged)
            local_vec.update({
                "win_z_mean": ws["z"],
                "win_z_min": ws["z"],
                "win_m_res_mean": ws["m_res"],
                "win_m_res_min": ws["m_res"],
                "win_ent_mean": ws["ent"],
                "win_ent_std": ws["estd"],
                "win_lp_dstd_mean": ws["lp_dstd"],
                "win_top10_mean": ws["top10"],
                "win_top100_mean": ws["top100"],
                "win_tail1k_mean": ws["tail1k"],
                "win_mlrank_mean": ws["mlrank"],
            })
            ws["ai_pct"] = round(cls._score_vector(local_vec, weights_cfg) * 100.0, 1)

        heatmap: List[Dict[str, Any]] = []
        flagged_spans: List[SpanDetection] = []
        for p_idx, (p_start, p_end, p_text) in enumerate(para_token_spans):
            overlapping = [
                w for w in win_stats if max(p_start, w["start_t"]) < min(p_end, w["end_t"])
            ]
            if not overlapping:
                overlapping = [min(win_stats, key=lambda w: abs(w["start_t"] - p_start))]

            p_ai = round(max(w["ai_pct"] for w in overlapping), 1)
            p_z = round(min(w["z"] for w in overlapping), 2)
            p_feats = extract_discourse_features(p_text)
            reasons: List[str] = []
            if p_z <= -3.8:
                reasons.append(f"strong negative Fast-DetectGPT curvature (z={p_z:+.2f})")
            if p_feats["lone_pivot_hits"] > 0:
                reasons.append("lone template transition line")
            if p_feats["concession_hits"] > 0:
                reasons.append("stock concession opener")
            if p_idx == len(para_token_spans) - 1 and d_feats["closing_triad_hits"] > 0:
                reasons.append("closing 3-noun summary triad")
            if p_feats["latin_rate"] >= 4.0:
                reasons.append(f"high abstract nominalization density ({p_feats['latin_rate']:.1f}%)")

            heatmap.append({
                "paragraph_index": p_idx,
                "word_count": len(p_text.split()),
                "ai_probability": p_ai,
                "min_window_z": p_z,
                "preview": p_text[:95] + ("..." if len(p_text) > 95 else ""),
            })
            if p_ai >= 55.0 or (p_z <= -4.5 and p_ai >= 40.0) or reasons:
                flagged_spans.append(
                    SpanDetection(
                        paragraph_index=p_idx,
                        ai_probability=p_ai,
                        fast_detect_z=p_z,
                        excerpt=p_text[:180],
                        reasons=reasons or [f"high statistical LLM pattern score ({p_ai}%)"],
                    )
                )

        # Keep most severe spans first (top 4)
        flagged_spans.sort(key=lambda s: s.ai_probability, reverse=True)
        flagged_spans = flagged_spans[:4]

        # Sentence-level Fast-DetectGPT residual localization (DELIteraTeR fine-grained diagnostic)
        flagged_sentences: List[SentenceDetection] = []
        for p_idx, s_idx, s_start, s_end, s_text in sent_token_spans:
            if len(s_text.split()) < 6:
                continue
            pos_list = [pos for pos in range(s_start, s_end) if tok_counts.get(pos, 0) > 0]
            if len(pos_list) < 5:
                continue
            mean_sr = statistics.mean(tok_res_sums[pos] / tok_counts[pos] for pos in pos_list)
            t10_rat = statistics.mean(tok_top10_sums[pos] / tok_counts[pos] for pos in pos_list)
            s_reasons: List[str] = []
            if mean_sr <= -0.65:
                s_reasons.append(f"high token predictability (std_res={mean_sr:+.2f})")
            if t10_rat >= 0.55:
                s_reasons.append(f"top-10 canonical wording ({t10_rat*100:.0f}%)")
            if s_reasons:
                flagged_sentences.append(
                    SentenceDetection(
                        paragraph_index=p_idx,
                        sentence_index=s_idx,
                        mean_std_res=round(mean_sr, 3),
                        top10_ratio=round(t10_rat, 3),
                        text=s_text[:200],
                        reasons=s_reasons,
                    )
                )
        flagged_sentences.sort(key=lambda item: item.mean_std_res)
        flagged_sentences = flagged_sentences[:5]

        return AIDetectionReport(
            ai_probability=ai_pct,
            human_probability=round(100.0 - ai_pct, 1),
            verdict=cls._verdict_for(ai_pct),
            detector_mode="neural_windowed_v1",
            model_id=repo_id,
            loao_benchmark=weights_cfg.get("calibration_metrics", {}),
            paragraph_heatmap=heatmap,
            flagged_spans=flagged_spans,
            flagged_sentences=flagged_sentences,
            signals={k: round(v, 4) for k, v in merged.items()},
        )

    @classmethod
    def _fallback_report(
        cls,
        text: str,
        paras: List[str],
        d_feats: Dict[str, float],
        weights_cfg: Dict[str, Any],
        fallback_reason: Optional[str] = None,
    ) -> AIDetectionReport:
        """Discourse-only estimate when neural LM cannot load."""
        score = 0.25
        score += 0.15 * min(d_feats["lone_pivot_hits"], 2)
        score += 0.12 * min(d_feats["closing_triad_hits"], 2)
        score += 0.12 * min(d_feats["concession_hits"], 2)
        if d_feats["latin_rate"] > 3.5:
            score += 0.12
        if d_feats["para_cv"] < 0.25 and len(paras) >= 4:
            score += 0.12
        ai_pct = round(min(95.0, max(5.0, score * 100.0)), 1)
        heatmap: List[Dict[str, Any]] = []
        flagged_spans: List[SpanDetection] = []
        for idx, p in enumerate(paras):
            pf = extract_discourse_features(p)
            p_score = 0.25 + 0.20 * min(pf["lone_pivot_hits"], 1) + 0.18 * min(pf["concession_hits"], 1)
            if idx == len(paras) - 1 and d_feats["closing_triad_hits"] > 0:
                p_score += 0.18
            if pf["latin_rate"] > 3.5:
                p_score += 0.12
            p_pct = round(min(95.0, max(5.0, p_score * 100.0)), 1)
            reasons: List[str] = []
            if pf["lone_pivot_hits"] > 0:
                reasons.append("lone template transition line")
            if pf["concession_hits"] > 0:
                reasons.append("stock concession opener")
            if idx == len(paras) - 1 and d_feats["closing_triad_hits"] > 0:
                reasons.append("closing 3-noun summary triad")
            heatmap.append({
                "paragraph_index": idx,
                "word_count": len(p.split()),
                "ai_probability": p_pct,
                "min_window_z": 0.0,
                "preview": p[:95] + ("..." if len(p) > 95 else ""),
            })
            if reasons or p_pct >= 55.0:
                flagged_spans.append(SpanDetection(
                    paragraph_index=idx,
                    ai_probability=p_pct,
                    fast_detect_z=0.0,
                    excerpt=p[:180],
                    reasons=reasons or [f"discourse fallback pattern score ({p_pct}%)"],
                ))
        return AIDetectionReport(
            ai_probability=ai_pct,
            human_probability=round(100.0 - ai_pct, 1),
            verdict=cls._verdict_for(ai_pct),
            detector_mode="discourse_fallback",
            model_id="heuristic_only",
            loao_benchmark=weights_cfg.get("calibration_metrics", {}),
            paragraph_heatmap=heatmap,
            flagged_spans=flagged_spans[:4],
            signals={k: round(v, 4) for k, v in d_feats.items()},
            fallback_reason=fallback_reason,
        )
