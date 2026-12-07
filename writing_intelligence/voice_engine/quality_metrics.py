"""
High-End Rewrite & Voice Evaluation Metrics.

Provides non-circular, interpretable diagnostics beyond raw AI detection:
1. FactFidelity: numeric retention (including unit-bound word numbers), entity retention,
   sentence-level number-anchor binding, directional order, and causal/polarity consistency.
2. SemanticCloseness: standalone SmolLM2-135M representation cosine + content stem recall + length parity.
3. VoiceCloseness: 1D Wasserstein cadence distance against real author sentence lengths +
   punctuation/contraction/pronoun alignment + non-copying audit + phrasing novelty vs AI source.
4. FluencyIntegrity: relative perplexity ratio, duplicate-word & run-on checks, and hygiene issue counts.
"""

from dataclasses import asdict, dataclass, field
import logging
import math
import re
import statistics
from typing import Any, Dict, List, Optional, Set, Tuple

from scipy.stats import wasserstein_distance

from writing_intelligence.ingestion.preprocessor import NonDestructivePreprocessor
from writing_intelligence.voice_engine.ai_detector import AIDetector
from writing_intelligence.voice_engine.hygiene_auditor import HygieneAuditor
from writing_intelligence.voice_engine.voice_store import VoiceRecord, compute_style_metrics

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can",
    "could", "did", "do", "does", "doing", "done", "for", "from", "had", "has", "have",
    "having", "he", "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "just", "may", "might", "more", "most", "much", "must", "my",
    "no", "not", "of", "on", "only", "or", "other", "our", "out", "over", "own",
    "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "though", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours",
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

_WORD_NUMBERS: Dict[str, str] = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
}

_UNIT_WORDS = (
    "hundred", "thousand", "million", "billion", "trillion",
    "percent", "percentage", "days", "weeks", "months", "years",
    "times", "x", "shares", "dollars", "bucks", "people", "percent",
)

_NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "nothing", "nobody", "none", "without", "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "cannot", "isn't", "aren't"}
_UP_VERBS = {"rose", "jumped", "climbed", "surged", "increased", "grew", "pushed", "higher", "risen", "soared"}
_DOWN_VERBS = {"fell", "dropped", "slipped", "declined", "shrank", "shrinks", "decreased", "lower", "decline", "drop", "hinder", "hurt"}


def _stem_lite(word: str) -> str:
    w = word.lower()
    for suf in ("ations", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "ed", "ly", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            if suf in ("ies", "ied"):
                return w[:-3] + "y"
            return w[: -len(suf)]
    return w


def extract_numeric_tokens(text: str) -> Set[str]:
    """Normalize digits, decimals, multipliers, and unit-bound word numbers."""
    tokens: Set[str] = set()
    cleaned = re.sub(r"(\d),(\d{3})", r"\1\2", text)
    for m in re.finditer(r"\$?\d+(?:\.\d+)?(?:\s*(?:%|percent|billion|million|thousand))?", cleaned, re.I):
        digits = re.findall(r"\d+(?:\.\d+)?", m.group(0))
        if digits:
            tokens.add(digits[0])

    # Unit-bound or >=2 spelled-out numbers ("three billion" -> "3", "eleven days" -> "11")
    unit_pat = "|".join(_UNIT_WORDS)
    word_pat = "|".join(_WORD_NUMBERS.keys())
    for m in re.finditer(rf"\b({word_pat})\s+(?:[a-z]+\s+){{0,1}}({unit_pat})\b", cleaned, re.I):
        tokens.add(_WORD_NUMBERS[m.group(1).lower()])
    for m in re.finditer(r"\b(one)\s+(hundred|thousand|million|billion|trillion)\b", cleaned, re.I):
        tokens.add("1_" + m.group(2).lower())

    if re.search(r"\b(?:eightfold|8x|8-fold|eight\s+times|8\s+times)\b", cleaned, re.I):
        tokens.add("8x_mult")
    if re.search(r"\btwo-thirds\b", cleaned, re.I):
        tokens.add("two-thirds")
    return tokens


def extract_entities(text: str) -> Set[str]:
    """Extract proper entities/dates per sentence, skipping plain capitalized sentence-starters."""
    entities: Set[str] = set()
    sents = NonDestructivePreprocessor.segment_sentences(text) or [text]
    for sent in sents:
        s = sent.strip()
        for m in re.finditer(r"\b(?:[A-Z]{2,}(?:-\d+)+|[A-Z][A-Za-z0-9]*(?:[-.][A-Za-z0-9]+)*)\b", s):
            tok = m.group(0)
            if tok in _STOP_CAP_WORDS or len(tok) <= 1:
                continue
            if m.start() == 0 and tok[1:].islower() and tok.isalpha():
                continue
            entities.add(tok.lower())
    return entities


def _extract_sentence_anchors(sent: str) -> Set[str]:
    anchors = set()
    for w in re.findall(r"[A-Za-z]{3,}", sent.lower()):
        if w not in _STOPWORDS:
            anchors.add(_stem_lite(w))
    anchors.update(extract_entities(sent))
    return anchors


def check_fact_binding(original: str, candidate: str) -> Tuple[float, List[str]]:
    """Verify multi-number / number+entity associations keep their local binding."""
    orig_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(original) if s.strip()]
    cand_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(candidate) if s.strip()]
    if not orig_sents or not cand_sents:
        return 1.0, []

    cand_sent_nums = [extract_numeric_tokens(s) for s in cand_sents]
    cand_sent_ents = [extract_entities(s) for s in cand_sents]
    cand_sent_anchors = [_extract_sentence_anchors(s) for s in cand_sents]
    cand_all_toks = extract_numeric_tokens(candidate) | (
        set().union(*cand_sent_anchors) if cand_sent_anchors else set()
    )

    total_checks = 0
    passed_checks = 0
    broken: List[str] = []

    for sent in orig_sents:
        nums = sorted(extract_numeric_tokens(sent))
        ents = sorted(extract_entities(sent))
        if len(nums) < 2 and not (nums and ents):
            continue
        expected_ents = {e for e in ents if e in cand_all_toks}
        for num in nums:
            expected_nums = {n for n in nums if n != num and n in cand_all_toks}
            if not expected_ents and not expected_nums:
                continue
            total_checks += 1
            matched = False
            for idx, c_nums in enumerate(cand_sent_nums):
                if num not in c_nums:
                    continue
                scope = set(cand_sent_nums[idx]) | set(cand_sent_anchors[idx])
                # Allow pronoun/split continuity from immediate predecessor sentence only when
                # sentence `idx` introduces no foreign entities relative to the source sentence.
                if idx > 0 and (cand_sent_ents[idx] <= set(ents)):
                    scope |= set(cand_sent_nums[idx - 1]) | set(cand_sent_anchors[idx - 1])
                ents_ok = (not expected_ents) or (expected_ents <= scope)
                nums_ok = (not expected_nums) or bool(expected_nums & scope)
                if ents_ok and nums_ok:
                    matched = True
                    break
            if matched:
                passed_checks += 1
            else:
                broken.append(f"{num}!~{sorted(expected_ents | expected_nums)[:2]}")

    score = round(passed_checks / total_checks, 4) if total_checks > 0 else 1.0
    return score, broken


def check_polarity_and_causality(original: str, candidate: str) -> Tuple[float, List[str]]:
    """Detect negation flips, upward/downward movement inversions, and role swaps."""
    flags: List[str] = []

    # 1. All "from X ... to Y" directional checks
    for m in re.finditer(r"\bfrom\s+(\d+(?:\.\d+)?)\b[^.!?]{0,45}\bto\s+(\d+(?:\.\d+)?)\b", original, re.I):
        x_val, y_val = m.group(1), m.group(2)
        ix, iy = candidate.find(x_val), candidate.find(y_val)
        if ix == -1 or iy == -1 or ix > iy:
            flags.append(f"direction_order_altered:{x_val}->{y_val}")

    # 2. Negation + negative outcome inversion ("tidy ... don't protect" -> "decline in tidiness")
    orig_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(original) if s.strip()]
    cand_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(candidate) if s.strip()]
    orig_low = original.lower()
    cand_low = candidate.lower()

    # Check sentence pairs / whole-text spurious upward causal claim on share dilution ("sell shares that pushed prices higher")
    if re.search(r"\bsell(?:ing)?\s+(?:\w+\s+){0,2}shares\s+into\s+(?:the\s+)?(?:rally|rise|surge)\b", orig_low):
        if re.search(r"\bsell(?:ing)?\s+(?:\w+\s+){0,2}shares\s+(?:that|which)\s+(?:pushed|drove|forced|sent)\s+(?:\w+\s+){0,3}(?:higher|up|rising)\b", cand_low):
            flags.append("causal_inversion:sell_into_rally->pushed_prices_higher")

    # Check giver/receiver swap on transfer verbs ("crowds keep handing a company..." vs "company is handing crowds...")
    for m in re.finditer(
        r"\b(crowds?|investors?|shareholders?|buyers?|users?|customers?|companies?|company)\b[^.!?]{0,25}"
        r"\b(?:keep\s+)?(handing|giving|paying|sending)\s+(?:a\s+|the\s+)?(crowds?|investors?|shareholders?|buyers?|companies?|company)\b",
        orig_low,
    ):
        subj, verb, obj = m.group(1).rstrip("s"), m.group(2), m.group(3).rstrip("s")
        if subj != obj:
            rev_pat = rf"\b{re.escape(obj)}s?\b[^.!?]{{0,25}}\b{verb}\b[^.!?]{{0,20}}\b{re.escape(subj)}s?\b"
            if re.search(rev_pat, cand_low):
                flags.append(f"role_reversal:{obj}_{verb}_{subj}")

    # Single-sentence / short-block negation vs negative-noun flip
    if len(orig_sents) == 1 and len(cand_sents) <= 2:
        o_words = set(re.findall(r"[a-z]+(?:'[a-z]+)?", orig_low))
        c_words = set(re.findall(r"[a-z]+(?:'[a-z]+)?", cand_low))
        o_neg = len(o_words & _NEGATION_WORDS)
        c_neg = len(c_words & _NEGATION_WORDS)
        # Positive trait turned into "decline/drop/loss in <trait>" while losing negation
        if o_neg > 0 and c_neg == 0 and (c_words & {"decline", "drop", "loss", "lack", "absence", "fall"}):
            flags.append("polarity_flip:negation_replaced_by_decline_noun")
        # Movement verb flip when single trend sentence has only one side originally
        o_up = bool(o_words & _UP_VERBS)
        o_down = bool(o_words & _DOWN_VERBS)
        c_up = bool(c_words & _UP_VERBS)
        c_down = bool(c_words & _DOWN_VERBS)
        if (o_up and not o_down and c_down and not c_up) or (o_down and not o_up and c_up and not c_down):
            flags.append("trend_direction_flipped")

    score = max(0.0, round(1.0 - 0.5 * len(flags), 4))
    return score, flags


def check_fluency_syntax(text: str) -> Tuple[float, List[str]]:
    """Detect mechanical syntax glitches: duplicate words, comma splices, bloated unpunctuated run-ons."""
    issues: List[str] = []
    low = text.lower()
    if re.search(r"\b([a-z]{2,})\s+\1\b", low):
        issues.append("adjacent_duplicate_word")
    if re.search(r"\b([a-z]{3,})\s+(?:[a-z]+-)*\1(?:-[a-z]+)*\b", low):
        issues.append("compound_prefix_echo")
    if re.search(
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:st|nd|rd|th)?\s+[a-z]+ing\b",
        low,
    ):
        issues.append("missing_comma_before_participle")

    sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(text) if s.strip()]
    for s in sents:
        wc = len(s.split())
        if wc >= 36 and s.count(",") == 0 and ";" not in s and "—" not in s:
            issues.append("unpunctuated_long_runon")
            break

    score = max(0.0, round(100.0 - len(issues) * 18.0, 1))
    return score, issues


@dataclass
class RewriteQualityReport:
    fact_fidelity_score: float
    numeric_retention: float
    entity_retention: float
    fact_binding_score: float
    polarity_direction_score: float
    polarity_flags: List[str] = field(default_factory=list)
    broken_bindings: List[str] = field(default_factory=list)
    semantic_closeness_score: float = 0.0
    neural_cosine: float = 0.0
    content_recall: float = 0.0
    length_ratio: float = 1.0
    voice_closeness_score: Optional[float] = None
    cadence_w1_distance: Optional[float] = None
    cadence_closeness: Optional[float] = None
    register_closeness: Optional[float] = None
    max_4gram_copy_risk: float = 0.0
    phrasing_novelty_vs_source: float = 0.0
    fluency_score: float = 100.0
    perplexity_ratio: Optional[float] = None
    syntax_glitches: List[str] = field(default_factory=list)
    hygiene_passed: bool = True
    hygiene_issue_codes: List[str] = field(default_factory=list)
    doc_ai_probability: float = 0.0
    mean_para_ai_probability: float = 0.0
    max_para_ai_probability: float = 0.0
    overall_quality_index: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QualityEvaluator:
    """Comprehensive fact, semantic, voice-closeness, fluency, and anti-detection evaluator."""

    @classmethod
    def _neural_similarity_and_ppl(cls, orig: str, rev: str) -> Tuple[float, float, float]:
        """Compute standalone SmolLM2-135M hidden-state cosine + perplexity ratio."""
        import torch
        import torch.nn.functional as F

        weights_cfg = AIDetector._load_weights()
        tok, mod = AIDetector._ensure_lm(weights_cfg.get("model_repo", "HuggingFaceTB/SmolLM2-135M-Instruct"))

        def _embed_and_ppl(txt: str) -> Tuple[Any, float]:
            ids = tok.encode(txt.strip(), add_special_tokens=False)[:384]
            if len(ids) < 3:
                return None, 50.0
            t = torch.tensor([ids], dtype=torch.long)
            with torch.no_grad():
                out = mod(t, output_hidden_states=True)
                logits = out.logits[0, :-1, :].float()
                hidden = out.hidden_states[-1][0].float()
            lp = F.log_softmax(logits, dim=-1)
            nll = float((-lp.gather(-1, t[0, 1:].unsqueeze(-1)).squeeze(-1)).mean().item())
            ppl = math.exp(min(nll, 10.0))
            emb = hidden.mean(dim=0)
            emb = emb / (torch.norm(emb) + 1e-8)
            return emb, ppl

        e1, p1 = _embed_and_ppl(orig)
        e2, p2 = _embed_and_ppl(rev)
        if e1 is None or e2 is None:
            return 1.0, p1, p2
        cos = float(torch.dot(e1, e2).item())
        return cos, p1, p2

    @classmethod
    def _voice_closeness(cls, revised: str, voice: Optional[VoiceRecord]) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], float]:
        if not voice or not voice.raw_corpus.strip():
            return None, None, None, None, 0.0

        rev_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(revised) if s.strip()]
        ref_sents = [s.strip() for s in NonDestructivePreprocessor.segment_sentences(voice.raw_corpus) if s.strip()]
        rev_lens = [len(re.findall(r"\b\w+\b", s)) for s in rev_sents] or [15]
        ref_lens = [len(re.findall(r"\b\w+\b", s)) for s in ref_sents] or [15]

        w1 = float(wasserstein_distance(rev_lens, ref_lens))
        cadence_close = max(0.0, round(100.0 - w1 * 5.0, 1))

        rev_m = compute_style_metrics(revised)
        ref_m = voice.style_metrics or compute_style_metrics(voice.raw_corpus)
        # Normalized trait error across core author signature dimensions
        trait_scales = [
            ("mean_sentence_length", 8.0),
            ("sentence_length_std", 6.0),
            ("contraction_per_100w", 2.0),
            ("question_pct", 15.0),
            ("em_dash_per_100w", 2.5),
            ("semicolon_per_100w", 1.5),
            ("first_person_sg_per_100w", 2.5),
            ("second_person_per_100w", 2.5),
        ]
        errs = []
        for key, scale in trait_scales:
            errs.append(min(1.5, abs(float(rev_m.get(key, 0.0)) - float(ref_m.get(key, 0.0))) / scale))
        reg_close = max(0.0, round(100.0 * (1.0 - statistics.mean(errs)), 1))

        # 4-gram copying risk against training samples
        rev_toks = [w.lower() for w in NonDestructivePreprocessor.tokenize_words(revised)]
        rev_4g = {tuple(rev_toks[i : i + 4]) for i in range(max(0, len(rev_toks) - 3))}
        max_copy = 0.0
        if rev_4g:
            for smp in voice.samples:
                s_toks = [w.lower() for w in NonDestructivePreprocessor.tokenize_words(smp)]
                s_4g = {tuple(s_toks[i : i + 4]) for i in range(max(0, len(s_toks) - 3))}
                if s_4g:
                    jac = len(rev_4g & s_4g) / max(1, len(rev_4g | s_4g))
                    max_copy = max(max_copy, jac)

        voice_close = round(0.55 * cadence_close + 0.45 * reg_close, 1)
        if max_copy > 0.25:
            voice_close = round(voice_close * max(0.5, 1.0 - (max_copy - 0.25)), 1)
        return voice_close, round(w1, 2), cadence_close, reg_close, round(max_copy, 4)

    @classmethod
    def evaluate(
        cls,
        original_text: str,
        revised_text: str,
        voice: Optional[VoiceRecord] = None,
        allow_neural: bool = True,
        facts_or_notes: Optional[List[str]] = None,
    ) -> RewriteQualityReport:
        """Score a rewrite across Fact Lock, Semantic Closeness, Voice Closeness, Fluency, and Humanness."""
        orig = original_text.strip()
        rev = revised_text.strip()

        # 1. Fact Fidelity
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

        bind_score, broken_bindings = check_fact_binding(orig, rev)
        pol_score, pol_flags = check_polarity_and_causality(orig, rev)
        fact_fidelity = round(100.0 * (0.30 * num_ret + 0.25 * ent_ret + 0.25 * bind_score + 0.20 * pol_score), 1)

        # 2. Semantic Closeness & Novelty vs Source
        o_stems = {_stem_lite(w) for w in re.findall(r"[a-z]{3,}", orig.lower()) if w not in _STOPWORDS}
        r_stems = {_stem_lite(w) for w in re.findall(r"[a-z]{3,}", rev.lower()) if w not in _STOPWORDS}
        content_recall = len(o_stems & r_stems) / len(o_stems) if o_stems else 1.0
        len_ratio = len(rev.split()) / max(1, len(orig.split()))
        len_pen = max(0.0, abs(len_ratio - 1.0) - 0.15)

        o_3g = {tuple(orig.lower().split()[i : i + 3]) for i in range(max(0, len(orig.split()) - 2))}
        r_3g = {tuple(rev.lower().split()[i : i + 3]) for i in range(max(0, len(rev.split()) - 2))}
        src_overlap = (len(o_3g & r_3g) / len(o_3g | r_3g)) if (o_3g and r_3g) else 1.0
        phrasing_novelty = round(1.0 - src_overlap, 3)

        neural_cos = content_recall
        ppl_ratio = None
        if allow_neural:
            try:
                cos, p_orig, p_rev = cls._neural_similarity_and_ppl(orig, rev)
                neural_cos = max(0.0, min(1.0, cos))
                ppl_ratio = round(p_rev / max(p_orig, 1.0), 3)
            except Exception as exc:
                logging.getLogger("kaboo.quality_metrics").warning(
                    "Neural similarity/perplexity skipped: %s", exc
                )

        sem_close = max(0.0, round(100.0 * (0.55 * neural_cos + 0.45 * content_recall - 0.5 * len_pen), 1))

        # 3. Fluency & Hygiene
        syntax_fluency, syntax_glitches = check_fluency_syntax(rev)
        ref_facts = facts_or_notes if facts_or_notes is not None else ([orig] if orig and orig != rev else None)
        hyg = HygieneAuditor.audit(rev, voice=voice, facts_or_notes=ref_facts, run_neural_detector=allow_neural)
        issue_codes = [i.code for i in hyg.issues]
        fluency = syntax_fluency
        if ppl_ratio is not None and ppl_ratio > 1.35:
            fluency = max(0.0, round(fluency - (ppl_ratio - 1.35) * 35.0, 1))
        fluency = max(0.0, round(fluency - 8.0 * sum(1 for c in issue_codes if c != "AI_DETECTION_FLAGGED"), 1))

        # 4. Detection & Humanness
        ai_rep = hyg.ai_detection or AIDetector.analyze(rev, allow_neural=allow_neural).to_dict()
        doc_ai = float(ai_rep.get("ai_probability", 0.0))
        heatmap = ai_rep.get("paragraph_heatmap") or []
        mean_para_ai = round(statistics.mean(h["ai_probability"] for h in heatmap), 1) if heatmap else doc_ai
        max_para_ai = round(max(h["ai_probability"] for h in heatmap), 1) if heatmap else doc_ai
        humanness = max(0.0, round(100.0 - (0.45 * doc_ai + 0.55 * mean_para_ai), 1))

        # 5. Voice Closeness
        v_close, w1, cad_close, reg_close, copy_risk = cls._voice_closeness(rev, voice)

        # Composite index balancing Facts, Semantics, Fluency, Humanness, and Voice Closeness
        if v_close is not None:
            overall = round(0.30 * fact_fidelity + 0.20 * sem_close + 0.20 * v_close + 0.15 * fluency + 0.15 * humanness, 1)
        else:
            overall = round(0.35 * fact_fidelity + 0.25 * sem_close + 0.20 * fluency + 0.20 * humanness, 1)

        return RewriteQualityReport(
            fact_fidelity_score=fact_fidelity,
            numeric_retention=round(num_ret, 3),
            entity_retention=round(ent_ret, 3),
            fact_binding_score=round(bind_score, 3),
            polarity_direction_score=round(pol_score, 3),
            polarity_flags=pol_flags,
            broken_bindings=broken_bindings,
            semantic_closeness_score=sem_close,
            neural_cosine=round(neural_cos, 3),
            content_recall=round(content_recall, 3),
            length_ratio=round(len_ratio, 3),
            voice_closeness_score=v_close,
            cadence_w1_distance=w1,
            cadence_closeness=cad_close,
            register_closeness=reg_close,
            max_4gram_copy_risk=copy_risk,
            phrasing_novelty_vs_source=phrasing_novelty,
            fluency_score=fluency,
            perplexity_ratio=ppl_ratio,
            syntax_glitches=syntax_glitches,
            hygiene_passed=hyg.passed,
            hygiene_issue_codes=issue_codes,
            doc_ai_probability=round(doc_ai, 1),
            mean_para_ai_probability=mean_para_ai,
            max_para_ai_probability=max_para_ai,
            overall_quality_index=overall,
        )
