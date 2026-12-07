"""
Persistent store for authentic author/user voice samples, empirical rhythm metrics,
and verified personal anchors. Reads/writes clean `{author_id}_voice.json` files and
transparently hydrates legacy `user_profiles/{author_id}_profile.json` records.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import difflib
import json
import logging
from pathlib import Path
import re
import statistics
from typing import Any, Dict, List, Optional

from writing_intelligence.encoder.profiler import LinguisticProfiler
from writing_intelligence.ingestion.preprocessor import NonDestructivePreprocessor


DEFAULT_PROFILES_DIR = Path(__file__).resolve().parent.parent.parent / "user_profiles"
VALID_CONTEXTS = ("general", "longform", "shortform")

_LEXICON_STOPWORDS = {
    "the", "and", "that", "this", "with", "for", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "our", "their", "they",
    "its", "it's", "about", "into", "when", "what", "which", "will", "would",
    "can", "could", "should", "there", "here", "then", "than", "more", "most",
    "just", "only", "some", "very", "also", "been", "being", "like", "make",
}


def normalize_context(context: Optional[str]) -> str:
    """Validate and normalize writing context ('general', 'longform', 'shortform')."""
    if context is None or not str(context).strip():
        return "general"
    ctx = str(context).strip().lower()
    if ctx not in VALID_CONTEXTS:
        raise ValueError(
            f"Unsupported context '{context}'. Expected one of: {', '.join(VALID_CONTEXTS)}."
        )
    return ctx


def _extract_lexicon_words(text: str) -> List[str]:
    return [
        w for w in re.findall(r"\b[a-z]+(?:['’][a-z]+)?\b", text.lower())
        if "'" not in w and "’" not in w and len(w) >= 4 and w not in _LEXICON_STOPWORDS
    ]


def _update_active_lexicon(
    existing: Optional[Dict[str, Dict[str, Any]]],
    words_to_boost: List[str],
    boost_weight: float = 1.0,
    now: Optional[datetime] = None,
    half_life_days: float = 30.0,
) -> Dict[str, Dict[str, Any]]:
    """Apply exponential recency decay to personal lexicon entries and boost new words."""
    ref_now = now or datetime.now(timezone.utc)
    now_iso = ref_now.isoformat()
    decayed: Dict[str, Dict[str, Any]] = {}

    for word, meta in (existing or {}).items():
        if not isinstance(meta, dict):
            continue
        raw_w = float(meta.get("weight", 0.0))
        cnt = int(meta.get("count", 1))
        last_seen = meta.get("last_seen", now_iso)
        try:
            prev_dt = datetime.fromisoformat(last_seen)
            if prev_dt.tzinfo is None:
                prev_dt = prev_dt.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (ref_now - prev_dt).total_seconds() / 86400.0)
        except (ValueError, TypeError) as exc:
            logging.getLogger("kaboo.voice_store").warning(
                "Invalid last_seen timestamp %r for lexicon word %r: %s", last_seen, word, exc
            )
            age_days = 0.0
        new_w = raw_w * (0.5 ** (age_days / max(half_life_days, 1.0)))
        if new_w >= 0.05:
            decayed[word] = {"weight": round(new_w, 4), "count": cnt, "last_seen": now_iso}

    for word in words_to_boost:
        entry = decayed.get(word, {"weight": 0.0, "count": 0, "last_seen": now_iso})
        entry["weight"] = round(float(entry["weight"]) + boost_weight, 4)
        entry["count"] = int(entry["count"]) + 1
        entry["last_seen"] = now_iso
        decayed[word] = entry

    ranked = sorted(decayed.items(), key=lambda kv: kv[1]["weight"], reverse=True)[:200]
    return dict(ranked)


@dataclass
class PersonalAnchors:
    """Verified facts, lived observations, and real beliefs supplied by the writer."""
    lived_experiences: List[str] = field(default_factory=list)
    strong_opinions: List[str] = field(default_factory=list)
    verified_facts: List[str] = field(default_factory=list)
    phrases_to_avoid: List[str] = field(default_factory=list)


@dataclass
class VoiceRecord:
    """Complete empirical voice record for a single writer."""
    author_id: str
    display_name: str
    samples: List[str]
    raw_corpus: str
    word_count: int
    sample_count: int
    quality_status: str  # "ready" (>=500w), "partial" (>=150w), "insufficient"
    personal_anchors: PersonalAnchors = field(default_factory=PersonalAnchors)
    style_metrics: Dict[str, Any] = field(default_factory=dict)
    context_samples: Dict[str, List[str]] = field(default_factory=dict)
    context_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    edit_deltas: List[Dict[str, Any]] = field(default_factory=list)
    active_lexicon: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def samples_for_context(self, context: str = "general") -> List[str]:
        ctx = normalize_context(context)
        scoped = self.context_samples.get(ctx)
        return scoped if scoped else self.samples

    def metrics_for_context(self, context: str = "general") -> Dict[str, Any]:
        ctx = normalize_context(context)
        scoped = self.context_metrics.get(ctx)
        return scoped if scoped else self.style_metrics

    def top_lexicon_words(self, limit: int = 12) -> List[str]:
        if not self.active_lexicon:
            return []
        refreshed = _update_active_lexicon(self.active_lexicon, [], boost_weight=0.0)
        return [w for w, _ in sorted(refreshed.items(), key=lambda kv: kv[1]["weight"], reverse=True)[:limit]]


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def split_corpus_samples(corpus_text: str) -> List[str]:
    """Split multi-article text delimited by `---` (or keep single sample cleanly)."""
    parts = [p.strip() for p in re.split(r"\n\s*---\s*\n", corpus_text) if p.strip()]
    return parts if parts else ([corpus_text.strip()] if corpus_text.strip() else [])


def compute_style_metrics(raw_corpus: str) -> Dict[str, Any]:
    """Extract interpretable stylometric + structural metrics directly from raw samples."""
    if not raw_corpus.strip():
        return {}

    profile = LinguisticProfiler.profile_text(raw_corpus)
    paragraphs = [
        p.strip() for p in re.split(r"\n\s*\n", raw_corpus)
        if p.strip() and p.strip() != "---"
    ]
    para_word_counts = [len(re.findall(r"\b[\w'’-]+\b", p)) for p in paragraphs if p]
    para_word_mean = round(statistics.mean(para_word_counts), 1) if para_word_counts else 0.0
    para_word_std = round(statistics.stdev(para_word_counts), 1) if len(para_word_counts) >= 2 else 0.0

    heading_lines = len(re.findall(r"(?m)^#{1,4}\s+\S+", raw_corpus))
    list_lines = len(re.findall(r"(?m)^\s*(?:[-*+]|\d+\.)\s+\S+", raw_corpus))
    blockquote_lines = len(re.findall(r"(?m)^>\s+\S+", raw_corpus))
    bold_hits = len(re.findall(r"\*\*[^*]+\*\*", raw_corpus))
    inline_code_hits = len(re.findall(r"`[^`]+`", raw_corpus))
    raw_words = re.findall(r"\b[\w'’-]+\b", raw_corpus)
    contraction_hits = len(
        re.findall(
            r"\b(?:[a-z]+n['’]t|i['’]m|(?:i|you|we|they|would|could|should)['’](?:ve|ll|d|re)|"
            r"(?:it|that|there|here|what|who|he|she)['’]s)\b",
            raw_corpus,
            re.IGNORECASE,
        )
    )
    contraction_per_100w = round((contraction_hits / max(len(raw_words), 1)) * 100.0, 2)

    return {
        "mean_sentence_length": round(profile.mean_sentence_length, 1),
        "sentence_length_std": round(profile.sentence_length_std, 1),
        "fragment_ratio": round(profile.sentence_fragment_ratio, 3),
        "long_sentence_ratio": round(profile.long_sentence_ratio, 3),
        "contraction_per_100w": contraction_per_100w,
        "contraction_density": round(profile.contraction_density, 1),
        "first_person_singular_density": round(profile.first_person_singular_density, 2),
        "second_person_density": round(profile.second_person_density, 2),
        "semicolon_density": round(profile.semicolon_density, 2),
        "dash_density": round(profile.dash_density, 2),
        "parentheses_density": round(profile.parentheses_density, 2),
        "question_ratio": round(profile.question_sentence_ratio, 3),
        "carrier_ratio": round(profile.carrier_ratio, 3),
        "paragraph_word_mean": para_word_mean,
        "paragraph_word_std": para_word_std,
        "uses_headings": heading_lines > 0,
        "uses_lists": list_lines > 0,
        "uses_blockquotes": blockquote_lines > 0,
        "uses_bold": bold_hits > 0,
        "uses_inline_code": inline_code_hits > 0,
    }


def _classify_quality(word_count: int) -> str:
    if word_count >= 500:
        return "ready"
    if word_count >= 150:
        return "partial"
    return "insufficient"


class VoiceStore:
    """Manages persistent storage and loading of `VoiceRecord` files."""

    def __init__(self, profiles_dir: Optional[Path] = None):
        self.profiles_dir = Path(profiles_dir) if profiles_dir else DEFAULT_PROFILES_DIR
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

    def _voice_path(self, author_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", author_id.strip().lower())
        return self.profiles_dir / f"{safe_id}_voice.json"

    def _legacy_profile_path(self, author_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", author_id.strip().lower())
        return self.profiles_dir / f"{safe_id}_profile.json"

    def _legacy_deep_ctx_path(self, author_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", author_id.strip().lower())
        return self.profiles_dir / f"{safe_id}_deep_context.json"

    def save(
        self,
        author_id: str,
        samples: List[str],
        display_name: Optional[str] = None,
        personal_anchors: Optional[PersonalAnchors] = None,
        append: bool = False,
        context: str = "general",
    ) -> VoiceRecord:
        """Save or append real writing samples and personal anchors for an author."""
        clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", author_id.strip().lower())
        ctx = normalize_context(context)
        new_samples: List[str] = []
        for s in samples:
            new_samples.extend(split_corpus_samples(s))

        existing = self.load(clean_id) if (append or ctx != "general") else None
        if existing:
            anchors = existing.personal_anchors
            if personal_anchors:
                anchors = PersonalAnchors(
                    lived_experiences=_dedupe_preserve_order(anchors.lived_experiences + personal_anchors.lived_experiences),
                    strong_opinions=_dedupe_preserve_order(anchors.strong_opinions + personal_anchors.strong_opinions),
                    verified_facts=_dedupe_preserve_order(anchors.verified_facts + personal_anchors.verified_facts),
                    phrases_to_avoid=_dedupe_preserve_order(anchors.phrases_to_avoid + personal_anchors.phrases_to_avoid),
                )
            resolved_name = display_name or existing.display_name
            ctx_samples = {k: list(v) for k, v in existing.context_samples.items() if v}
            if not ctx_samples and existing.samples:
                ctx_samples["general"] = list(existing.samples)
            if append:
                ctx_samples[ctx] = _dedupe_preserve_order(ctx_samples.get(ctx, []) + new_samples)
                merged_samples = _dedupe_preserve_order(existing.samples + new_samples)
            else:
                ctx_samples[ctx] = _dedupe_preserve_order(new_samples)
                combined: List[str] = []
                for v in ctx_samples.values():
                    combined.extend(v)
                merged_samples = _dedupe_preserve_order(combined)
            prev_deltas = list(existing.edit_deltas)
            prev_lexicon = dict(existing.active_lexicon)
        else:
            merged_samples = _dedupe_preserve_order(new_samples)
            anchors = personal_anchors or PersonalAnchors()
            resolved_name = display_name or clean_id.replace("_", " ").title()
            ctx_samples = {ctx: list(merged_samples)} if merged_samples else {}
            prev_deltas = []
            prev_lexicon = {}

        ctx_metrics = {
            k: compute_style_metrics("\n\n---\n\n".join(v))
            for k, v in ctx_samples.items()
            if v
        }
        boost_words: List[str] = []
        for s in new_samples:
            boost_words.extend(_extract_lexicon_words(s))
        active_lexicon = _update_active_lexicon(prev_lexicon, boost_words, boost_weight=0.5)

        raw_corpus = "\n\n---\n\n".join(merged_samples)
        words = [t for t in NonDestructivePreprocessor.tokenize_words(raw_corpus) if re.search(r"\w", t)]
        word_count = len(words)

        record = VoiceRecord(
            author_id=clean_id,
            display_name=resolved_name,
            samples=merged_samples,
            raw_corpus=raw_corpus,
            word_count=word_count,
            sample_count=len(merged_samples),
            quality_status=_classify_quality(word_count),
            personal_anchors=anchors,
            style_metrics=compute_style_metrics(raw_corpus),
            context_samples=ctx_samples,
            context_metrics=ctx_metrics,
            edit_deltas=prev_deltas,
            active_lexicon=active_lexicon,
        )

        self._write_record(record)
        return record

    def _write_record(self, record: VoiceRecord) -> None:
        self._voice_path(record.author_id).write_text(
            json.dumps(asdict(record), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def learn_from_edits(
        self,
        author_id: str,
        generated_draft: str,
        user_final_draft: str,
        context: str = "general",
    ) -> Dict[str, Any]:
        """Extract edit preferences (deleted/added phrases, rhythm shifts) into the profile."""
        clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", author_id.strip().lower())
        ctx = normalize_context(context)
        record = self.load(clean_id)
        if record is None:
            raise KeyError(f"Voice profile '{author_id}' not found.")

        gen_words = re.findall(r"\b[\w'’-]+\b", generated_draft)
        usr_words = re.findall(r"\b[\w'’-]+\b", user_final_draft)
        matcher = difflib.SequenceMatcher(None, [w.lower() for w in gen_words], [w.lower() for w in usr_words])

        deleted_phrases: List[str] = []
        added_phrases: List[str] = []
        added_lex_words: List[str] = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag in ("replace", "delete"):
                span = " ".join(gen_words[i1:i2]).strip()
                span_words = re.findall(r"[a-z]{3,}", span.lower())
                if 2 <= (i2 - i1) <= 5 and len(span_words) >= 2:
                    deleted_phrases.append(span)
            if tag in ("replace", "insert"):
                span = " ".join(usr_words[j1:j2]).strip()
                if 1 <= (j2 - j1) <= 5 and len(_extract_lexicon_words(span)) >= 1:
                    added_phrases.append(span)
                added_lex_words.extend(_extract_lexicon_words(span))

        deleted_phrases = _dedupe_preserve_order(deleted_phrases)[:12]
        added_phrases = _dedupe_preserve_order(added_phrases)[:12]

        gen_m = compute_style_metrics(generated_draft)
        usr_m = compute_style_metrics(user_final_draft)
        learned_rules: List[str] = []

        gen_msl = float(gen_m.get("mean_sentence_length", 0.0))
        usr_msl = float(usr_m.get("mean_sentence_length", 0.0))
        if gen_msl and usr_msl and (usr_msl - gen_msl) <= -2.0:
            learned_rules.append(f"Tighten sentence length toward ~{usr_msl}w (edited down from {gen_msl}w).")
        elif gen_msl and usr_msl and (usr_msl - gen_msl) >= 2.0:
            learned_rules.append(f"Allow longer developed sentences (~{usr_msl}w vs {gen_msl}w).")

        gen_con = float(gen_m.get("contraction_per_100w", 0.0))
        usr_con = float(usr_m.get("contraction_per_100w", 0.0))
        if (usr_con - gen_con) >= 0.4:
            learned_rules.append(f"Use more natural contractions ({usr_con}/100w vs {gen_con}/100w).")
        elif (gen_con - usr_con) >= 0.5:
            learned_rules.append(f"Keep contractions restrained ({usr_con}/100w vs {gen_con}/100w).")

        if float(usr_m.get("first_person_singular_density", 0.0)) - float(gen_m.get("first_person_singular_density", 0.0)) >= 0.35:
            learned_rules.append("Bring in concrete first-person stance when grounded.")
        if float(usr_m.get("parentheses_density", 0.0)) - float(gen_m.get("parentheses_density", 0.0)) >= 0.3:
            learned_rules.append("Include explanatory parenthetical qualifiers.")

        if deleted_phrases:
            learned_rules.append(f"Cut phrases like: {', '.join(deleted_phrases[:4])}.")
        if added_phrases:
            learned_rules.append(f"Favor phrasing added by writer: {', '.join(added_phrases[:4])}.")

        # Only add repeated/multi-word deleted phrases (skip tiny fragments) to phrases_to_avoid
        multi_word_deletes = [p for p in deleted_phrases if 2 <= len(p.split()) <= 4][:4]
        record.personal_anchors.phrases_to_avoid = _dedupe_preserve_order(
            record.personal_anchors.phrases_to_avoid + multi_word_deletes
        )
        record.active_lexicon = _update_active_lexicon(record.active_lexicon, added_lex_words, boost_weight=1.5)

        delta_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "context": ctx,
            "edit_similarity": round(matcher.ratio(), 3),
            "deleted_phrases": deleted_phrases,
            "added_phrases": added_phrases,
            "learned_rules": learned_rules,
        }
        record.edit_deltas = (record.edit_deltas + [delta_entry])[-25:]
        record.updated_at = datetime.now(timezone.utc).isoformat()
        self._write_record(record)

        return {
            "status": "learned",
            "author_id": record.author_id,
            "context": ctx,
            "edit_similarity": delta_entry["edit_similarity"],
            "deleted_phrases": deleted_phrases,
            "added_phrases": added_phrases,
            "learned_rules": learned_rules,
            "total_edit_deltas": len(record.edit_deltas),
            "top_active_lexicon": record.top_lexicon_words(10),
        }

    def load(self, author_id: str) -> Optional[VoiceRecord]:
        """Load clean `_voice.json`, or transparently hydrate from legacy profile JSONs."""
        clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", author_id.strip().lower())
        vpath = self._voice_path(clean_id)
        if vpath.exists():
            try:
                data = json.loads(vpath.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise ValueError(f"Failed reading voice profile '{vpath.name}': {exc}") from exc
            pa_data = data.get("personal_anchors") or {}
            samples = data.get("samples", [])
            ctx_samples = data.get("context_samples") or ({"general": list(samples)} if samples else {})
            return VoiceRecord(
                author_id=data["author_id"],
                display_name=data.get("display_name", clean_id),
                samples=samples,
                raw_corpus=data.get("raw_corpus", ""),
                word_count=int(data.get("word_count", 0)),
                sample_count=int(data.get("sample_count", len(samples))),
                quality_status=data.get("quality_status", "insufficient"),
                personal_anchors=PersonalAnchors(
                    lived_experiences=pa_data.get("lived_experiences", []),
                    strong_opinions=pa_data.get("strong_opinions", []),
                    verified_facts=pa_data.get("verified_facts", []),
                    phrases_to_avoid=pa_data.get("phrases_to_avoid", []),
                ),
                style_metrics=data.get("style_metrics", {}),
                context_samples=ctx_samples,
                context_metrics=data.get("context_metrics", {}),
                edit_deltas=data.get("edit_deltas", []),
                active_lexicon=data.get("active_lexicon", {}),
                updated_at=data.get("updated_at", ""),
            )

        # Fallback: migrate legacy `_profile.json` + `_deep_context.json` non-destructively
        lpath = self._legacy_profile_path(clean_id)
        if not lpath.exists():
            return None

        try:
            pdata = json.loads(lpath.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(f"Failed reading legacy profile '{lpath.name}': {exc}") from exc
        raw_corpus = pdata.get("raw_corpus") or pdata.get("corpus_text") or ""
        samples = split_corpus_samples(raw_corpus)

        anchors = PersonalAnchors()
        dc_path = self._legacy_deep_ctx_path(clean_id)
        if dc_path.exists():
            dc = json.loads(dc_path.read_text(encoding="utf-8"))
            pa = dc.get("personal_anchors") or {}
            anchors = PersonalAnchors(
                lived_experiences=pa.get("lived_observations", []),
                strong_opinions=pa.get("contrarian_tensions", []),
                verified_facts=[],
                phrases_to_avoid=[],
            )
            if not samples and dc.get("authentic_corpus_excerpts"):
                samples = [s for s in dc["authentic_corpus_excerpts"] if s.strip()]
                raw_corpus = "\n\n---\n\n".join(samples)

        words = [t for t in NonDestructivePreprocessor.tokenize_words(raw_corpus) if re.search(r"\w", t)]
        wc = len(words)
        return VoiceRecord(
            author_id=clean_id,
            display_name=clean_id.replace("_", " ").title(),
            samples=samples,
            raw_corpus=raw_corpus,
            word_count=wc,
            sample_count=len(samples),
            quality_status=_classify_quality(wc),
            personal_anchors=anchors,
            style_metrics=compute_style_metrics(raw_corpus),
        )

    def list_profiles(self) -> List[Dict[str, Any]]:
        """List all stored voice records (preferring clean `_voice.json`, deduplicating legacy files)."""
        seen = set()
        results: List[Dict[str, Any]] = []

        for path in sorted(self.profiles_dir.glob("*_voice.json")):
            aid = path.stem[:-6]
            if aid in seen:
                continue
            rec = self.load(aid)
            if rec:
                seen.add(aid)
                results.append(self._summarize(rec, source="voice_json"))

        for path in sorted(self.profiles_dir.glob("*_profile.json")):
            aid = path.stem[:-8]
            if aid in seen:
                continue
            rec = self.load(aid)
            if rec and rec.word_count > 0:
                seen.add(aid)
                results.append(self._summarize(rec, source="legacy_migrated"))

        return results

    @staticmethod
    def _summarize(rec: VoiceRecord, source: str) -> Dict[str, Any]:
        return {
            "author_id": rec.author_id,
            "display_name": rec.display_name,
            "word_count": rec.word_count,
            "sample_count": rec.sample_count,
            "quality_status": rec.quality_status,
            "contexts": sorted(rec.context_samples.keys()) or ["general"],
            "edit_delta_count": len(rec.edit_deltas),
            "mean_sentence_length": rec.style_metrics.get("mean_sentence_length", 0.0),
            "sentence_length_std": rec.style_metrics.get("sentence_length_std", 0.0),
            "has_personal_anchors": any([
                rec.personal_anchors.lived_experiences,
                rec.personal_anchors.strong_opinions,
                rec.personal_anchors.verified_facts,
            ]),
            "source": source,
        }
