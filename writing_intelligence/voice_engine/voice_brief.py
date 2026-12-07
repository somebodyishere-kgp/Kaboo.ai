"""
Builds a concise, non-dogmatic Voice Brief for natural drafting in a writer's real voice.

Avoids rigid section templates, hardcoded headers ("What the Data Actually Shows"),
forced closing 3-item summary lists, and pseudo-numeric circular constraints.
"""

from typing import List, Optional

from writing_intelligence.voice_engine.exemplar_retriever import ExemplarRetriever, RetrievedExemplar
from writing_intelligence.voice_engine.voice_store import VoiceRecord, normalize_context


class VoiceBriefBuilder:
    """Assembles empirical rhythm cues, verified materials, and verbatim style exemplars."""

    @classmethod
    def build(
        cls,
        voice: VoiceRecord,
        topic: str,
        facts_or_notes: Optional[List[str]] = None,
        target_words: int = 800,
        format_hint: Optional[str] = None,
        context: str = "general",
    ) -> dict:
        ctx = normalize_context(context)
        exemplars: List[RetrievedExemplar] = ExemplarRetriever.retrieve(
            voice, topic=topic, max_exemplars=4, context=ctx
        )
        if isinstance(facts_or_notes, str):
            raw_notes = [s.strip() for s in facts_or_notes.splitlines() if s.strip()]
        else:
            raw_notes = list(facts_or_notes or [])
        notes = [n.strip() for n in raw_notes if isinstance(n, str) and n.strip()]
        m = voice.metrics_for_context(ctx) if hasattr(voice, "metrics_for_context") else voice.style_metrics

        c_rate = float(m.get("contraction_per_100w", 0.0))
        contraction_style = (
            "Frequent natural contractions (e.g., it's, don't, didn't)"
            if c_rate >= 1.2
            else "Mostly uncontracted formal clarity (e.g., it is, do not)"
            if c_rate <= 0.3
            else "Balanced mix of contractions and full forms"
        )
        layout_notes = []
        if m.get("uses_headings"):
            layout_notes.append("Organic topic-specific subheadings when helpful (never generic labels)")
        else:
            layout_notes.append("Plain prose flow with NO markdown subheadings unless explicitly requested")
        layout_notes.append(
            "Occasional inline lists only if naturally operational"
            if m.get("uses_lists")
            else "Continuous prose paragraphs — avoid numbered takeaway lists"
        )
        if m.get("uses_blockquotes"):
            layout_notes.append("Verbatim '>' blockquotes ONLY for exact cited quotes")
        else:
            layout_notes.append("No blockquotes; quote inline or paraphrase cleanly")
        if not m.get("uses_bold", False):
            layout_notes.append("No **bold** emphasis inside body paragraphs")
        if not m.get("uses_inline_code", False):
            layout_notes.append("No `backticks` around dollar figures, tickers, or concepts")

        sections: List[str] = [
            f"# VOICE BRIEF — {voice.display_name} (`{voice.author_id}`)",
            f"**Topic:** {topic} | **Context:** `{ctx}`",
            f"**Target Length:** ~{target_words} words" + (f" | **Format:** {format_hint}" if format_hint else ""),
            f"**Corpus Readiness:** `{voice.quality_status}` ({voice.word_count} words across {voice.sample_count} sample(s))",
        ]

        if voice.quality_status != "ready":
            sections.append(
                "> Note: Corpus has under 500 words; rhythm stability improves with 500–1,500 words of real samples."
            )

        # 1. Empirical Cadence & Formatting Profile
        sections.extend([
            "",
            "## 1. Empirical Voice Habit (Measured From Real Samples)",
            f"- **Sentence Rhythm:** Mean ~{m.get('mean_sentence_length', 16.0)}w, spread `std={m.get('sentence_length_std', 7.0)}w`, short fragments `{round(m.get('fragment_ratio', 0)*100, 1)}%`",
            f"- **Paragraph Asymmetry:** Mean paragraph ~{m.get('paragraph_word_mean', 55)}w, spread `std={m.get('paragraph_word_std', 20)}w` (vary paragraph sizes naturally)",
            f"- **Register & Punctuation:** {contraction_style} | 1st-person sg `{m.get('first_person_singular_density', 0)}/100w` | 2nd-person `{m.get('second_person_density', 0)}/100w` | Semicolons `{m.get('semicolon_density', 0)}` | Em-dashes `{m.get('dash_density', 0)}` | Parentheticals `{m.get('parentheses_density', 0)}` | Questions `{round(m.get('question_ratio', 0)*100, 1)}%`",
            f"- **Layout:** {'; '.join(layout_notes)}.",
        ])

        # Adaptive Edit-Delta Preferences & Active Lexicon (Grammarly PDL / PLM equivalent)
        learned_deltas = [d for d in getattr(voice, "edit_deltas", []) if d.get("context") in (ctx, "general")][-5:]
        top_lex = voice.top_lexicon_words(10) if hasattr(voice, "top_lexicon_words") else []
        if learned_deltas or top_lex:
            sections.extend(["", "## 1b. Adaptive Edit Preferences & Active Personal Lexicon"])
            seen_rules = set()
            for delta in reversed(learned_deltas):
                for rule in delta.get("learned_rules", []):
                    if rule not in seen_rules:
                        seen_rules.add(rule)
                        sections.append(f"- {rule}")
            if top_lex:
                sections.append(f"- **Active Vocabulary Signature (recency-weighted):** {', '.join(top_lex)}")

        # 2. Grounded Facts & Personal Anchors
        sections.extend(["", "## 2. Verified Facts & Personal Anchors (Zero Fabrication Rule)"])
        if notes:
            sections.append("**Supplied Notes / Facts:**")
            for n in notes:
                sections.append(f"- {n}")
        else:
            sections.append("- *(No external fact notes supplied. Do not invent statistics, dates, people, or filings; insert `[VERIFY_SOURCE]` if a specific claim is needed.)*")

        pa = voice.personal_anchors
        if pa.lived_experiences:
            sections.append("**Lived Experiences / Observations:**")
            for item in pa.lived_experiences:
                sections.append(f"- {item}")
        if pa.strong_opinions:
            sections.append("**Genuine Beliefs / Contrarian Takes:**")
            for item in pa.strong_opinions:
                sections.append(f"- {item}")
        if pa.verified_facts:
            sections.append("**Verified Background Anchors:**")
            for item in pa.verified_facts:
                sections.append(f"- {item}")

        # 3. Verbatim Exemplars
        sections.extend(["", "## 3. Verbatim Voice Exemplars (Study Rhythm & Stance — Do NOT Copy Nouns)"])
        for i, ex in enumerate(exemplars, 1):
            sections.append(f"### Exemplar {i} (`{ex.role_label}`, {ex.word_count}w)")
            sections.append(ex.text)
            sections.append("")

        # 4. Lean Craft Guardrails (framed positively without listing banned catchphrases)
        first_p_rate = float(m.get("first_person_singular_density", 0.0))
        pov_rule = (
            "- **Preserve first-person epistemic stance (`I`/`my`):** This writer's real corpus uses first-person "
            f"singular (`{first_p_rate:.2f}/100w`). Use calibrated first-person reasoning (`\"I think...\"`, "
            "`\"my guess is...\"`, `\"what stands out to me...\"`) and concrete mechanism talk—never flatten into "
            "a detached third-person explainer, while still never fabricating fake past personal anecdotes."
            if first_p_rate >= 0.7
            else "- **Match observer POV:** Keep the writer's natural observer framing consistent with Section 1."
        )
        avoid_custom = f" Also avoid: {', '.join(pa.phrases_to_avoid)}." if pa.phrases_to_avoid else ""
        sections.extend([
            "## 4. Non-Negotiable Craft Rules",
            pov_rule,
            "- **Flat, direct openings (zero magazine staging):** Start plainly with the observation or mechanism. Never stage a 'really interesting puzzle', dramatic exclamation hype, or rhetorical Q+A trivia lead-ins unless the author explicitly uses them in Section 3.",
            "- **Anti-template paragraph flow:** Do NOT follow a 'Punchy Hook -> Mechanism -> Micro-Aphorism Bow' recipe in every paragraph. Let most paragraphs end neutrally on causal evidence, calibrated uncertainty, or a practical rule of thumb without a mic-drop tagline.",
            "- **Progression over binary contrasts:** Let plain declarative sentences carry 75%+ of the weight. Avoid repeating 'isn't X, it's Y', 'less like A and more like B', or rhetorical 'So why...?' Q+A beats.",
            "- **Evidence over invented vignettes & zero synthetic recaps:** Build arguments around concrete supplied numbers, dates, institutions, and named events—never generic 'suppose an agent...' parables, and never end with a parallel 'where ...; where ...' list that merely repeats facts already stated earlier.",
            "- **Pick one telling number & match actual spoken cadence:** Never pack 3+ percentages or dollar figures into one breathless sentence, never generalize beyond what a survey measured, and write inside the author's real sentence rhythm and point of view instead of dense wire-service reporting.",
            "- **Drop paragraph-bridge glue & tidy morals:** Avoid textbook paragraph openers ('Meanwhile,', 'On the demand side,', 'In practice,'), stock narration ('it looked like the industry had learned its lesson'), and moralizing closers ('until something goes wrong', 'What happens next depends on...').",
            "- **Organic structure & natural endings:** Vary sentence length strongly (short factual statements beside detailed multi-clause causal sentences). Never drop a lone teaser line (`Consider what...`) or wrap up with a 3-noun summary triad (`X, Y, and Z.`).",
            "- **No persona or history forgery:** Write strictly *from inside* the voice. Never refer to the author in the third person and never assert prior essays, co-authored books, or conversations unless verified above.",
            "- **No mechanical tics:** Never stack 3+ consecutive parallel fragment openers, repeat the same conversational word at the start of 3+ paragraphs, write symmetrical comma-while aphorisms, or drop a late stock concession block." + avoid_custom,
            "- **Verify after drafting:** Call `check_draft_hygiene` on the completed draft (inspecting `flagged_sentences` + `flagged_spans`) before presenting it.",
        ])

        return {
            "author_id": voice.author_id,
            "display_name": voice.display_name,
            "context": ctx,
            "topic": topic,
            "exemplars": [
                {"doc_index": e.doc_index, "role": e.role_label, "word_count": e.word_count, "text": e.text}
                for e in exemplars
            ],
            "brief_markdown": "\n".join(sections),
        }
