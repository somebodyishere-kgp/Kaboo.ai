"""
Honest, non-circular Hygiene Auditor for drafted prose.

Never emits fake "97% Human" self-scores. Inspects concrete, verifiable failure modes:
- AI cliché vocabulary (contrastively whitelisted against author corpus)
- Third-person author-name leaks inside first-person/direct voice
- Ungrounded self-citation / forged publishing history
- Phantom attributions and unattributed percentage statistics
- Consecutive anaphora tics ("Zero X. Zero Y. Zero Z."), repeated paragraph/sentence starters,
  symmetrical "[A], while [B]." antithesis, and late-essay steelman openers
- Generic leaked template headers, uniform paragraph pacing, and high 4-gram copying from exemplars
"""

from dataclasses import asdict, dataclass, field
import re
import statistics
from typing import Any, Dict, List, Optional, Set

from writing_intelligence.ingestion.preprocessor import NonDestructivePreprocessor
from writing_intelligence.voice_engine.ai_detector import AIDetector
from writing_intelligence.voice_engine.voice_store import VoiceRecord


DEFAULT_AI_CLICHES = {
    "delve", "tapestry", "testament", "underscore", "underscores", "pivotal",
    "multifaceted", "nuanced", "embark", "beacon", "paradigm", "synergy",
    "cognitive debt", "goal-architecture", "digital flywheel", "sovereign distribution",
    "high-fidelity signal", "double-edged sword", "in conclusion", "to summarize",
    "it is worth noting", "at the end of the day",
}

TEMPLATE_HEADERS = {
    "what the data actually shows",
    "what follows",
    "why this creates asymmetric leverage",
    "historical & economic baseline",
    "value-chain & competitive mechanics",
    "strategic verdict",
}

PHANTOM_ATTRIBUTION_RE = re.compile(
    r"\baccording\s+to\s+(?:industry\s+(?:data|analysts?|experts?|reports?)|"
    r"experts?|analysts?|market\s+observers?|company\s+(?:public\s+)?disclosures?|data|studies)\b",
    re.IGNORECASE,
)

FORGED_HISTORY_RE = re.compile(
    r"\b(?:in\s+earlier\s+(?:\w+\s+){0,2}(?:essays?|columns?|posts?|newsletters?)\s+(?:on|about|where)\b|"
    r"in\s+earlier\s+\w+\s+essays?,?\s+i\s+(?:argued|wrote|noted)|"
    r"the\s+argument\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+and\s+i\s+have\s+been\s+making)\b",
    re.IGNORECASE,
)

ANTITHESIS_WHILE_RE = re.compile(
    r"(?:^|[.!?]\s+)([^.!?]{15,90},\s+while\s+[^.!?]{15,90}\.)",
    re.IGNORECASE,
)

LATE_STEELMAN_RE = re.compile(
    r"^(?:admittedly|to\s+be\s+fair|on\s+the\s+other\s+hand|that\s+said|even\s+so|"
    r"critics\s+(?:rightly\s+)?argue|skeptics\s+(?:point\s+out|counter))[,\s]",
    re.IGNORECASE,
)

LONE_PIVOT_OPENER_RE = re.compile(
    r"^(?:consider\s+what|notice\s+how|look\s+closely\s+at|look\s+closer\s+at|think\s+about\s+what)\b",
    re.IGNORECASE,
)

CLOSING_NOUN_TRIAD_RE = re.compile(
    r"\b[a-z][a-z\-]+(?:\s+[a-z][a-z\-]+){0,2},\s+"
    r"[a-z][a-z\-]+(?:\s+[a-z][a-z\-]+){0,2},\s+and\s+"
    r"[a-z][a-z\-]+(?:\s+[a-z][a-z\-]+){0,2}[.!?]\s*$",
    re.IGNORECASE,
)

SWEEPING_ABSOLUTE_RE = re.compile(
    r"\b(?:regulators|banks|markets|investors|institutions)\s+"
    r"(?:never|always)\s+(?:fine|punish|care|notice|allow|fail)\b",
    re.IGNORECASE,
)

CONCESSION_MACRO_SLOT_RE = re.compile(
    r"^(?:yes|sure|of\s+course),\s+[^.!?]{8,100}[.!?]\s+"
    r"(?:startups|teams|engineers|companies|founders)\s+tend\s+to\s+",
    re.IGNORECASE,
)

BINARY_CONTRAST_RE = re.compile(
    r"(?:"
    r"\b(?:isn't|aren't|don't|doesn't|didn't|won't|(?:is|are|was|were|do|does|did)\s+not)\b[^.!?]{3,55}(?:—|;|\.|,\s+(?:they|it|we)\s+(?:are|is|just|instead))\s*[^.!?]{3,55}"
    r"|\bless\s+like\s+[^.!?]{3,40}\s+and\s+more\s+like\s+[^.!?]{3,40}"
    r"|\bstops\s+behaving\s+like\s+[^.!?]{3,35}\s+and\s+"
    r")",
    re.IGNORECASE,
)

TRANSITION_GLUE_RE = re.compile(
    r"^(?:meanwhile|more\s+broadly|in\s+practice|at\s+the\s+same\s+time|"
    r"on\s+the\s+(?:demand|supply|software|flip)\s+side)\b[,\s]",
    re.IGNORECASE,
)

WRAP_PREDICTION_CLOSE_RE = re.compile(
    r"\bwhat\s+happens\s+next\b[^.!?]{0,40}\bdepends\s+on\b",
    re.IGNORECASE,
)

NARRATIVE_FILLER_RE = re.compile(
    r"\b(?:for\s+a\s+while\s+it\s+looked\s+like\s+[^.!?]{3,65}\s+had\s+learned\s+(?:its|their)\s+lesson|"
    r"and\s+the\s+rest\s+is\s+history|the\s+lesson\s+seems?\s+obvious)\b",
    re.IGNORECASE,
)

MORAL_BOW_CLOSE_RE = re.compile(
    r"\b(?:until\s+something\s+goes\s+wrong|when\s+nobody\s+is\s+watching|"
    r"before\s+it['’]?s\s+too\s+late|and\s+that['’]s\s+the\s+real\s+lesson)\b[.!?]?\s*$",
    re.IGNORECASE,
)

STAT_FIGURE_RE = re.compile(
    r"(?:\$\d[\d,]*(?:\.\d+)?(?:\s*(?:billion|million|thousand))?|\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s+percent\b)",
    re.IGNORECASE,
)


@dataclass
class HygieneIssue:
    severity: str  # "high" | "warning"
    code: str
    excerpt: str
    explanation: str
    suggested_fix: str


@dataclass
class HygieneReport:
    passed: bool
    word_count: int
    sentence_mean: float
    sentence_std: float
    paragraph_word_std: float
    max_4gram_overlap: float
    issues: List[HygieneIssue] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    ai_detection: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "word_count": self.word_count,
            "sentence_mean": self.sentence_mean,
            "sentence_std": self.sentence_std,
            "paragraph_word_std": self.paragraph_word_std,
            "max_4gram_overlap": self.max_4gram_overlap,
            "high_severity_count": sum(1 for i in self.issues if i.severity == "high"),
            "warning_count": sum(1 for i in self.issues if i.severity == "warning"),
            "issues": [asdict(i) for i in self.issues],
            "metrics": self.metrics,
            "ai_detection": self.ai_detection,
        }


def _ngrams(words: List[str], n: int = 4) -> Set[tuple]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _has_source_context(window_text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:according\s+to|reported\s+by|per\s+|from\s+|filed\s+|"
            r"10-K|10-Q|SEC|LBNL|DOE|NERC|BLM|FERC|Fed|Wood\s+Mackenzie|Bloomberg|"
            r"Reuters|Bureau|Department|University|study|report|survey|\[VERIFY)\b",
            window_text,
            re.IGNORECASE,
        )
    )


class HygieneAuditor:
    """Deterministic, non-circular hygiene & grounding check for human-grade drafts."""

    @classmethod
    def audit(
        cls,
        draft_text: str,
        voice: Optional[VoiceRecord] = None,
        facts_or_notes: Optional[List[str]] = None,
        run_neural_detector: bool = True,
    ) -> HygieneReport:
        text = draft_text.strip()
        if not text:
            return HygieneReport(
                passed=False,
                word_count=0,
                sentence_mean=0.0,
                sentence_std=0.0,
                paragraph_word_std=0.0,
                max_4gram_overlap=0.0,
                issues=[HygieneIssue("high", "EMPTY_DRAFT", "", "Draft is empty.", "Provide draft text.")],
            )

        words = [w for w in NonDestructivePreprocessor.tokenize_words(text) if re.search(r"\w", w)]
        sentences = NonDestructivePreprocessor.segment_sentences(text)
        sent_lengths = [len(re.findall(r"\b[\w'’-]+\b", s)) for s in sentences]
        sent_mean = round(statistics.mean(sent_lengths), 1) if sent_lengths else 0.0
        sent_std = round(statistics.stdev(sent_lengths), 1) if len(sent_lengths) >= 2 else 0.0

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        prose_paras = [p for p in paragraphs if not p.startswith("#")]
        para_counts = [len(re.findall(r"\b[\w'’-]+\b", p)) for p in prose_paras]
        para_std = round(statistics.stdev(para_counts), 1) if len(para_counts) >= 2 else 0.0

        issues: List[HygieneIssue] = []

        # Build whitelists from author's own corpus & supplied notes
        corpus_lower = (voice.raw_corpus.lower() if voice else "")
        corpus_words = set(re.findall(r"\b[a-z]+\b", corpus_lower))
        supplied_blob = " ".join(facts_or_notes or []).lower()
        if voice:
            supplied_blob += " " + " ".join(
                voice.personal_anchors.lived_experiences
                + voice.personal_anchors.strong_opinions
                + voice.personal_anchors.verified_facts
            ).lower()

        # 1. Contrastive AI cliché scan
        for phrase in sorted(DEFAULT_AI_CLICHES):
            if " " in phrase:
                if phrase in text.lower() and phrase not in corpus_lower:
                    issues.append(HygieneIssue(
                        "high", "AI_CLICHE_LEAK", phrase,
                        f"Coined/generic LLM phrase '{phrase}' not found in author's real writing.",
                        f"Replace '{phrase}' with plain, concrete speech.",
                    ))
            else:
                if re.search(r"\b" + re.escape(phrase) + r"\b", text.lower()) and phrase not in corpus_words:
                    issues.append(HygieneIssue(
                        "high", "AI_CLICHE_LEAK", phrase,
                        f"Generic LLM marker '{phrase}' absent from author's corpus vocabulary.",
                        f"Swap '{phrase}' for an everyday word.",
                    ))

        if voice and voice.personal_anchors.phrases_to_avoid:
            for custom in voice.personal_anchors.phrases_to_avoid:
                if custom.strip() and re.search(r"\b" + re.escape(custom.strip().lower()) + r"\b", text.lower()):
                    issues.append(HygieneIssue(
                        "high", "AVOID_PHRASE_HIT", custom,
                        f"Draft uses phrase '{custom}' explicitly listed in writer's phrases_to_avoid.",
                        f"Remove '{custom}'.",
                    ))

        # 2. Third-person author-name leakage
        if voice and voice.display_name:
            name_parts = [p for p in re.split(r"\s+", voice.display_name.strip()) if len(p) >= 4]
            full_esc = re.escape(voice.display_name.strip())
            first_esc = re.escape(name_parts[0]) if name_parts else ""
            if re.search(r"\b" + full_esc + r"(?:'s)?\b", text, re.IGNORECASE):
                issues.append(HygieneIssue(
                    "high", "AUTHOR_NAME_LEAK", voice.display_name,
                    f"Author's own name '{voice.display_name}' leaked into the text.",
                    "Remove self-referential author name.",
                ))
            elif first_esc and re.search(r"\b" + first_esc + r"(?:'s)?\s+(?:own|bookshelf|framework|style|rule)\b", text, re.IGNORECASE):
                m = re.search(r"\b" + first_esc + r"(?:'s)?\s+(?:own|bookshelf|framework|style|rule)\b", text, re.IGNORECASE)
                issues.append(HygieneIssue(
                    "high", "AUTHOR_NAME_LEAK", m.group(0),
                    f"Third-person persona leak ('{m.group(0)}') breaks authentic first-person voice.",
                    "Rewrite from inside the writer's perspective without naming them.",
                ))

        # 3. Forged self-citation / ungrounded co-authorship claims
        for match in FORGED_HISTORY_RE.finditer(text):
            snippet = match.group(0)
            if snippet.lower() not in supplied_blob and snippet.lower() not in corpus_lower:
                issues.append(HygieneIssue(
                    "high", "FORGED_SELF_HISTORY", snippet,
                    "Asserts prior published essay/book history not present in supplied notes or corpus.",
                    "Remove fabricated backstory unless grounded in a verified supplied note.",
                ))

        # 4. Phantom citations & unsourced percentages
        for match in PHANTOM_ATTRIBUTION_RE.finditer(text):
            issues.append(HygieneIssue(
                "high", "PHANTOM_CITATION", match.group(0),
                "Vague boilerplate attribution hides missing specific source.",
                "Name the exact filing, institution, or report, or insert [VERIFY_SOURCE].",
            ))

        for match in re.finditer(r"\b\d+(?:\.\d+)?%", text):
            pct = match.group(0)
            start = max(0, match.start() - 140)
            end = min(len(text), match.end() + 140)
            window = text[start:end]
            num_bare = pct.rstrip("%")
            in_notes = bool(supplied_blob and (pct.lower() in supplied_blob or f"{num_bare} percent" in supplied_blob))
            if not in_notes and not _has_source_context(window):
                issues.append(HygieneIssue(
                    "warning", "UNATTRIBUTED_PERCENTAGE", window.strip(),
                    f"Numeric claim '{pct}' lacks adjacent source citation or match in supplied facts.",
                    f"Cite the source directly beside '{pct}' or tag [VERIFY_SOURCE].",
                ))

        # 5. Template headers & "Things Happen" misuse
        for heading in re.findall(r"(?m)^#{1,4}\s+(.+)$", text):
            clean_h = heading.strip().lower()
            if clean_h in TEMPLATE_HEADERS:
                issues.append(HygieneIssue(
                    "high", "TEMPLATE_HEADER_REUSE", heading.strip(),
                    f"Generic pipeline header '{heading.strip()}' signals multi-author template reuse.",
                    "Replace with a topic-specific heading natural to this essay (or cut the heading).",
                ))
            elif clean_h == "things happen":
                # Check if section after heading actually contains multi-item blurbs/links rather than 1 thesis wrap
                issues.append(HygieneIssue(
                    "warning", "THINGS_HAPPEN_HEADER", heading.strip(),
                    "'Things Happen' is for unrelated roundup items, not a single-topic conclusion.",
                    "Rename to an actual subtopic heading or fold into closing section.",
                ))

        # 6. Anaphora tics (3+ consecutive sentences starting with same word) & repeated paragraph starters
        first_words = [
            (re.findall(r"[a-z]+", s.lower())[:1] or [""])[0]
            for s in sentences
        ]
        streak = 1
        for i in range(1, len(first_words)):
            if first_words[i] and first_words[i] == first_words[i - 1] and first_words[i] not in {"the", "a", "in", "it", "he", "she", "they"}:
                streak += 1
                if streak == 3:
                    issues.append(HygieneIssue(
                        "high", "ANAPHORA_TIC", " / ".join(sentences[i - 2 : i + 1])[:160],
                        f"Repeated sentence-opening tic '{first_words[i]}' 3+ times consecutively.",
                        "Break up parallel starter cadence with ordinary varied phrasing.",
                    ))
            else:
                streak = 1

        para_starters: Dict[str, int] = {}
        for p in prose_paras:
            pw0 = (re.findall(r"^[a-z']+", p.lower()) or [""])[0]
            if pw0 in {"look", "wait", "honestly", "basically", "still"}:
                para_starters[pw0] = para_starters.get(pw0, 0) + 1
        for word, cnt in para_starters.items():
            if cnt >= 3:
                issues.append(HygieneIssue(
                    "high", "REPEATED_OPENER_TIC", f"'{word}' x{cnt}",
                    f"Conversational starter '{word}' opens {cnt} separate paragraphs (reads like a tic).",
                    f"Keep '{word}' at most once or twice; vary other paragraph openings.",
                ))

        # 7. Symmetrical antithesis epigram & late steelman slot
        for match in ANTITHESIS_WHILE_RE.finditer(text):
            clause = match.group(1)
            left, right = clause.split(", while ", 1)
            if 4 <= len(left.split()) <= 14 and 4 <= len(right.split()) <= 14:
                issues.append(HygieneIssue(
                    "warning", "SYMMETRICAL_ANTITHESIS", clause.strip(),
                    "Balanced '[A], while [B].' antithesis epigram reads polished/synthetic.",
                    "State the asymmetry in plain, uneven sentences.",
                ))

        n_paras = len(prose_paras)
        for idx, p in enumerate(prose_paras):
            rel_pos = idx / max(n_paras - 1, 1)
            if n_paras >= 4 and rel_pos >= 0.65 and LATE_STEELMAN_RE.match(p):
                issues.append(HygieneIssue(
                    "high", "LATE_STEELMAN_SLOT", p[:110],
                    "Concessive steelman opener appears in final third (mechanical AI essay slot).",
                    "Weave counter-tension earlier mid-analysis rather than a late 'To be fair' block.",
                ))

        # 8. Paragraph length uniformity (when >= 4 prose paragraphs)
        if len(para_counts) >= 4 and para_std < 7.0:
            issues.append(HygieneIssue(
                "warning", "UNIFORM_PARAGRAPHS", f"para_word_std={para_std} ({para_counts})",
                "Paragraph lengths are unnaturally uniform across the piece.",
                "Mix shorter punchy paragraphs with fuller exploratory ones.",
            ))

        # 9. Markdown formatting & pronoun calibration against author's real samples
        if voice and voice.style_metrics:
            sm = voice.style_metrics
            if not sm.get("uses_inline_code", False):
                code_hits = re.findall(r"`[^`\n]+`", text)
                if code_hits:
                    issues.append(HygieneIssue(
                        "high", "MARKDOWN_STYLE_LEAK", ", ".join(code_hits[:3]),
                        "Inline `backticks` used in prose where author's real writing uses none.",
                        "Strip backticks from plain numbers, names, and concepts.",
                    ))
            if not sm.get("uses_bold", False):
                bold_hits = re.findall(r"\*\*[^*\n]+\*\*", text)
                if bold_hits:
                    issues.append(HygieneIssue(
                        "warning", "MARKDOWN_STYLE_LEAK", ", ".join(bold_hits[:3]),
                        "Inline **bold** emphasis used where author's real prose uses plain text.",
                        "Remove bold emphasis inside paragraphs.",
                    ))
            if float(sm.get("first_person_singular_density", 1.0)) < 0.25:
                hedge_i = re.search(r"\bI\s+(?:think|believe|guess)\b[^.!?]{0,60}\b\d+\s*(?:percent|%)", text, re.IGNORECASE)
                if hedge_i:
                    issues.append(HygieneIssue(
                        "warning", "REGISTER_PRONOUN_MISMATCH", hedge_i.group(0),
                        "First-person percentage hedge conflicts with author's impersonal baseline.",
                        "State the analytical tension directly without 'I think ...%' hedging.",
                    ))

        # 10. Non-copying 4-gram Jaccard audit against author's samples
        max_4gram = 0.0
        if voice and voice.samples:
            draft_tokens = [w.lower() for w in words]
            d4 = _ngrams(draft_tokens, 4)
            if d4:
                for sample in voice.samples:
                    s_tokens = [w.lower() for w in NonDestructivePreprocessor.tokenize_words(sample) if re.search(r"\w", w)]
                    s4 = _ngrams(s_tokens, 4)
                    if not s4:
                        continue
                    jaccard = len(d4 & s4) / len(d4 | s4)
                    max_4gram = max(max_4gram, jaccard)
        max_4gram = round(max_4gram, 4)
        if max_4gram >= 0.08:
            issues.append(HygieneIssue(
                "high", "EXEMPLAR_COPYING_RISK", f"max_4gram={max_4gram}",
                "High 4-gram phrase overlap with source samples indicates regurgitation.",
                "Rewrite overlapping phrasing originally while preserving sentence rhythm.",
            ))

        # 11. Discourse-level AI structure tells (lone teaser lines, closing triads, absolutes, stock concession)
        for idx, p in enumerate(prose_paras):
            pw_cnt = len(re.findall(r"\b[\w'’-]+\b", p))
            if pw_cnt <= 30 and LONE_PIVOT_OPENER_RE.match(p):
                issues.append(HygieneIssue(
                    "warning", "LONE_PIVOT_OPENER", p[:100],
                    "Short standalone teaser paragraph signals formulaic transition padding.",
                    "Merge into the next paragraph or open directly with the concrete claim.",
                ))
            if CONCESSION_MACRO_SLOT_RE.match(p):
                issues.append(HygieneIssue(
                    "warning", "CONCESSION_MACRO_SLOT", p[:110],
                    "Uses stock 'Yes, X. Startups tend to...' two-step concession slot.",
                    "State the specific counter-example in natural prose without formulaic framing.",
                ))

        if prose_paras and CLOSING_NOUN_TRIAD_RE.search(prose_paras[-1]):
            triad_m = CLOSING_NOUN_TRIAD_RE.search(prose_paras[-1])
            issues.append(HygieneIssue(
                "warning", "CLOSING_NOUN_TRIAD", triad_m.group(0).strip() if triad_m else prose_paras[-1][-90:],
                "Ends with a tidy three-item noun triad (classic LLM cadence wrap).",
                "End on a concrete operational consequence or dry understated observation instead.",
            ))

        for abs_m in SWEEPING_ABSOLUTE_RE.finditer(text):
            issues.append(HygieneIssue(
                "warning", "SWEEPING_ABSOLUTE", abs_m.group(0),
                "Unhedged institutional absolute ('never/always') reads synthetic to domain practitioners.",
                "Qualify the incentive or frequency realistically (e.g., rarely fine solely for...).",
            ))

        contrast_hits = [m.group(0).strip() for m in BINARY_CONTRAST_RE.finditer(text)]
        if len(contrast_hits) >= 3:
            issues.append(HygieneIssue(
                "warning",
                "BINARY_CONTRAST_SPAM",
                contrast_hits[0][:100],
                f"Found {len(contrast_hits)} formulaic 'not X; Y' / 'less like A and more like B' antithesis frames.",
                "Replace binary contrast templates with straightforward causal statements.",
            ))

        bow_streak = 0
        max_bow_streak = 0
        for p in prose_paras:
            p_sents = NonDestructivePreprocessor.segment_sentences(p)
            if len(p_sents) >= 2 and len(p_sents[-1].split()) <= 12:
                bow_streak += 1
                max_bow_streak = max(max_bow_streak, bow_streak)
            else:
                bow_streak = 0
        if max_bow_streak >= 3:
            issues.append(HygieneIssue(
                "warning",
                "EPIGRAM_PARAGRAPH_END_STREAK",
                f"{max_bow_streak} consecutive paragraphs ending in <=12w bows",
                "Consecutive paragraphs follow a synthetic 'setup -> short punchline close' bow pattern.",
                "Let paragraphs end neutrally on causal explanation or evidence.",
            ))

        glue_hits = [p[:60] for p in prose_paras if TRANSITION_GLUE_RE.match(p)]
        if len(glue_hits) >= 2:
            issues.append(HygieneIssue(
                "warning",
                "TRANSITION_GLUE_SPAM",
                glue_hits[0],
                f"{len(glue_hits)} paragraphs start with formulaic bridge glue ('Meanwhile,', 'On the ... side,').",
                "Start each paragraph directly on its concrete actor or datum without directional signposts.",
            ))

        if prose_paras:
            wrap_m = WRAP_PREDICTION_CLOSE_RE.search(prose_paras[-1])
            if wrap_m:
                issues.append(HygieneIssue(
                    "warning",
                    "WRAP_PREDICTION_CLOSE",
                    wrap_m.group(0),
                    "Ends with boilerplate predictive wrap ('What happens next depends on...').",
                    "Close directly on the underlying operational constraint or empirical outcome.",
                ))
            moral_m = MORAL_BOW_CLOSE_RE.search(prose_paras[-1])
            if moral_m:
                issues.append(HygieneIssue(
                    "warning",
                    "MORAL_BOW_CLOSE",
                    moral_m.group(0),
                    "Ends on a tidy moralizing cliché instead of an understated factual or analytical landing.",
                    "Stop cleanly on the direct argument or concrete takeaway without a dramatic tagline.",
                ))

        for filler_m in NARRATIVE_FILLER_RE.finditer(text):
            issues.append(HygieneIssue(
                "warning",
                "NARRATIVE_FILLER_BRIDGE",
                filler_m.group(0),
                "Stock editorial narration filler ('it looked like ... had learned its lesson') adds fluff.",
                "Cut the transition phrase or state the actual change directly.",
            ))

        for sent in sentences:
            stat_hits = STAT_FIGURE_RE.findall(sent)
            if len(stat_hits) >= 3:
                issues.append(HygieneIssue(
                    "warning",
                    "STAT_STACKING_DENSITY",
                    sent[:120],
                    f"Single sentence packs {len(stat_hits)} separate numeric/percentage figures ({', '.join(stat_hits[:3])}).",
                    "Pick the single telling number that supports the claim instead of reciting a table row.",
                ))

        if voice and voice.style_metrics and len(sentences) >= 8:
            target_msl = float(voice.style_metrics.get("mean_sentence_length", 0.0) or 0.0)
            if target_msl > 0 and abs(sent_mean - target_msl) >= 7.0:
                issues.append(HygieneIssue(
                    "warning",
                    "CADENCE_DRIFT_FROM_VOICE",
                    f"draft_mean={sent_mean}w vs target_mean={target_msl}w",
                    f"Sentence length ({sent_mean}w) drifted far from {voice.display_name}'s baseline ({target_msl}w).",
                    f"Match {voice.display_name}'s natural spoken sentence pacing (~{target_msl}w) instead of heavy multi-clause reporting.",
                ))

        # 12. Neural + Statistical AI Detector (Fast-DetectGPT curvature + GLTR + Discourse LOAO model)
        ai_report = AIDetector.analyze(text, allow_neural=run_neural_detector)
        ai_dict = ai_report.to_dict()
        if ai_report.detector_mode == "neural_windowed_v1" and ai_report.ai_probability >= 60.0:
            flagged_preview = (
                f" | top span para #{ai_report.flagged_spans[0].paragraph_index}: {ai_report.flagged_spans[0].excerpt[:80]}"
                if ai_report.flagged_spans
                else ""
            )
            issues.append(HygieneIssue(
                "high",
                "AI_DETECTION_FLAGGED",
                f"ai_probability={ai_report.ai_probability}%{flagged_preview}",
                f"Local neural detector rated this draft {ai_report.ai_probability}% AI (threshold < 60%).",
                "Revise ONLY the localized flagged spans using human-grounded uneven phrasing and explanatory caveats.",
            ))

        passed = not any(i.severity == "high" for i in issues)
        return HygieneReport(
            passed=passed,
            word_count=len(words),
            sentence_mean=sent_mean,
            sentence_std=sent_std,
            paragraph_word_std=para_std,
            max_4gram_overlap=max_4gram,
            issues=issues,
            metrics={
                "sentence_count": len(sentences),
                "paragraph_count": len(prose_paras),
                "paragraph_word_counts": para_counts,
            },
            ai_detection=ai_dict,
        )
