"""
Diverse, position-aware verbatim exemplar retrieval.
Selects real excerpts spanning opening, middle turn/pivot, and ending across distinct
source documents so in-context synthesis captures rhythm without topic leakage.
"""

from dataclasses import dataclass
import math
import re
from typing import Dict, List, Set

from writing_intelligence.voice_engine.voice_store import VoiceRecord


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "her", "his", "how", "i", "in", "is", "it", "its",
    "more", "not", "of", "on", "or", "our", "she", "so", "that", "the",
    "their", "them", "there", "they", "this", "to", "us", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "you", "your",
}


@dataclass
class RetrievedExemplar:
    doc_index: int
    role_label: str  # "opening", "middle_turn", "closing"
    word_count: int
    text: str


def _content_tokens(text: str) -> Set[str]:
    tokens = set(re.findall(r"\b[a-z]{3,}\b", text.lower()))
    return tokens - STOPWORDS


def _chunk_sample(sample: str, doc_index: int, max_chunk_words: int = 160) -> List[RetrievedExemplar]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", sample) if p.strip()]
    if not paragraphs:
        return []

    chunks: List[str] = []
    current: List[str] = []
    cur_words = 0

    for para in paragraphs:
        pw = len(para.split())
        if current and (cur_words + pw > max_chunk_words):
            chunks.append("\n\n".join(current))
            current = [para]
            cur_words = pw
        else:
            current.append(para)
            cur_words += pw
    if current:
        chunks.append("\n\n".join(current))

    exemplars: List[RetrievedExemplar] = []
    n = len(chunks)
    for idx, chunk in enumerate(chunks):
        if idx == 0:
            role = "opening"
        elif idx == n - 1:
            role = "closing"
        else:
            role = "middle_turn"
        exemplars.append(
            RetrievedExemplar(
                doc_index=doc_index,
                role_label=role,
                word_count=len(chunk.split()),
                text=chunk,
            )
        )
    return exemplars


class ExemplarRetriever:
    """Retrieves 3-4 verbatim excerpts maximizing structural diversity + cadence richness."""

    @classmethod
    def retrieve(
        cls,
        voice: VoiceRecord,
        topic: str,
        max_exemplars: int = 4,
        context: str = "general",
    ) -> List[RetrievedExemplar]:
        scoped_samples = voice.samples_for_context(context) if hasattr(voice, "samples_for_context") else voice.samples
        scoped_metrics = voice.metrics_for_context(context) if hasattr(voice, "metrics_for_context") else voice.style_metrics
        candidates: List[RetrievedExemplar] = []
        for doc_idx, sample in enumerate(scoped_samples):
            candidates.extend(_chunk_sample(sample, doc_idx))

        if not candidates:
            return []

        topic_terms = _content_tokens(topic)
        target_mean = float(scoped_metrics.get("mean_sentence_length", 16.0) or 16.0)

        def score_candidate(ex: RetrievedExemplar) -> float:
            ex_terms = _content_tokens(ex.text)
            overlap = len(topic_terms & ex_terms)
            # Mild topic signal, heavy preference for rich rhetorical turns (questions, contrasts, dialogue)
            rhetorical_bonus = (
                0.8 * ex.text.count("?")
                + 0.6 * ex.text.count("—")
                + (1.0 if re.search(r"\b(but|yet|still|look,|here's the thing)\b", ex.text, re.I) else 0.0)
            )
            # Prefer well-formed excerpts (~60-165w) close to author mean sentence length
            length_ok = 1.5 if 50 <= ex.word_count <= 170 else 0.3
            sents = [s for s in re.split(r"[.!?]+", ex.text) if s.strip()]
            ex_mean = (ex.word_count / len(sents)) if sents else target_mean
            cadence_fit = max(0.0, 2.0 - abs(ex_mean - target_mean) / 6.0)
            return math.log1p(overlap) + rhetorical_bonus + length_ok + cadence_fit

        ranked = sorted(candidates, key=score_candidate, reverse=True)

        selected: List[RetrievedExemplar] = []
        used_texts: Set[str] = set()
        used_roles: Dict[str, int] = {}
        used_docs: Set[int] = set()

        # Pass 1: Cover distinct structural roles (opening, middle_turn, closing) from distinct docs
        for target_role in ("opening", "middle_turn", "closing"):
            for ex in ranked:
                if len(selected) >= max_exemplars:
                    break
                if ex.role_label == target_role and ex.text not in used_texts:
                    # Prefer unrepresented source document when multiple docs exist
                    if len(scoped_samples) > 1 and ex.doc_index in used_docs:
                        continue
                    selected.append(ex)
                    used_texts.add(ex.text)
                    used_roles[ex.role_label] = used_roles.get(ex.role_label, 0) + 1
                    used_docs.add(ex.doc_index)
                    break

        # Pass 2: Fill remaining slots up to max_exemplars prioritizing unseen docs then highest score
        for ex in ranked:
            if len(selected) >= max_exemplars:
                break
            if ex.text in used_texts:
                continue
            if len(scoped_samples) > len(used_docs) and ex.doc_index in used_docs:
                continue
            selected.append(ex)
            used_texts.add(ex.text)
            used_docs.add(ex.doc_index)

        for ex in ranked:
            if len(selected) >= max_exemplars:
                break
            if ex.text not in used_texts:
                selected.append(ex)
                used_texts.add(ex.text)

        return selected
