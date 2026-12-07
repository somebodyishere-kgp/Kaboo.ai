"""Writing Intelligence — Interpretable Stylometric Profiler.

Extracts 45+ fine-grained stylometric metrics spanning:
1. Lexical features (TTR, hapax, word length, pronouns, contractions, informalities)
2. Syntactic features (mean sentence length, variance, fragments, coordination)
3. Punctuation distributions (comma, semicolon, dash, ellipsis, exclamation, casing)
4. Structural characteristics (paragraph length, cadence)
5. Rhetorical features (questions, assertions, hedges, contrasts)
"""

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from writing_intelligence.ingestion.document import Document
from writing_intelligence.ingestion.preprocessor import NonDestructivePreprocessor


@dataclass
class LinguisticProfile:
    # Lexical
    ttr: float = 0.0                      # Type-Token Ratio
    hapax_ratio: float = 0.0              # Single-occurrence word ratio
    mean_word_length: float = 0.0
    word_length_std: float = 0.0
    contraction_density: float = 0.0      # Contractions per 100 words
    first_person_singular_density: float = 0.0 # I, me, my, mine
    first_person_plural_density: float = 0.0   # we, us, our
    second_person_density: float = 0.0         # you, your
    informal_slang_density: float = 0.0

    # Syntactic
    mean_sentence_length: float = 0.0     # in words
    sentence_length_std: float = 0.0
    sentence_fragment_ratio: float = 0.0   # Sentences with <= 4 words
    long_sentence_ratio: float = 0.0       # Sentences with >= 25 words
    passive_voice_density: float = 0.0
    coordination_ratio: float = 0.0        # sentences starting with and/but/so

    # Punctuation (per 100 words)
    comma_density: float = 0.0
    semicolon_density: float = 0.0
    colon_density: float = 0.0
    dash_density: float = 0.0              # - or -- or em-dash
    ellipsis_density: float = 0.0          # ...
    exclamation_density: float = 0.0
    question_density: float = 0.0
    parentheses_density: float = 0.0
    lowercase_start_ratio: float = 0.0     # Sentences starting with lowercase

    # Rhetorical & Discourse
    question_sentence_ratio: float = 0.0
    hedging_density: float = 0.0           # maybe, perhaps, possibly
    assertive_density: float = 0.0         # obviously, definitely, clearly, honestly
    contrast_density: float = 0.0          # however, but, though, yet

    # Structural
    mean_paragraph_length: float = 0.0     # in sentences
    total_words: int = 0
    total_sentences: int = 0

    # ==========================================
    # DCSA v2.0 De-Normalized Extensions
    # ==========================================
    # 1. Cadence Dynamics (5x5 Markov Transition Matrix)
    # Buckets: 0: 1-5w, 1: 6-12w, 2: 13-22w, 3: 23-35w, 4: >=36w
    cadence_transition_matrix: List[List[float]] = field(default_factory=lambda: [[0.2]*5 for _ in range(5)])

    # 2. Saliency & Sparsity Baselines (Solving the Try-Hard Trap)
    carrier_ratio: float = 0.70               # Ratio of plain workhorse sentences (0.0 to 1.0)
    peak_ratio: float = 0.30                  # Ratio of stylistic voice peaks
    cooldown_sentences: int = 2               # Dynamic carrier cooldown after a peak

    # 3. Exposition & Interiority Mode
    interiority_index: float = 0.30           # Cognitive/Emotional verbs vs. Physical Action verbs (0.0 to 1.0)
    exposition_mode: str = "balanced"         # "behavioral" (I < 0.25), "balanced" (0.25-0.60), "interior" (I > 0.60)

    # 4. Rhetorical, Epigrammatic & Humor Topology
    epigrammatic_density: float = 0.05        # Ratio of universal/philosophical generalizations (Naval: ~0.70, Backman: ~0.05)
    parallelism_index: float = 0.05           # Intentional anaphora/repetition rate
    simile_density: float = 0.0               # Explicit comparisons per 100 words ("like a", "as if")
    humor_mode: str = "deadpan"               # "deadpan" vs. "playful"
    discourse_topology: float = 0.50          # Peak signal location (0.0 = BLUF, 1.0 = end-punchline)
    resolution_topology: str = "friction"     # "friction" (unresolved realistic tension) vs. "resolved" (cozy/clean ending)
    narrative_bow_allowed: bool = False       # True ONLY if author writes myth, fables, or folklore

    # 5. Sensory Anchors & Paragraph Rhythm (Measured per Author)
    sensory_anchor_density: float = 0.20      # Measured density of tangible objects per 100 words
    neutral_paragraph_end_ratio: float = 0.40 # Measured percentage of paragraphs ending on flat/neutral facts

    # 6. Effortfulness Baseline
    effortfulness_baseline: float = 0.25      # Measured empirical EI of author's corpus

    # 7. Contrastive Sludge Whitelist
    author_vocabulary_whitelist: List[str] = field(default_factory=list) # Words author genuinely uses

    def to_vector(self) -> np.ndarray:
        """Converts numerical features into an ordered 1D numpy vector."""
        vec = [
            self.ttr, self.hapax_ratio, self.mean_word_length, self.word_length_std,
            self.contraction_density, self.first_person_singular_density,
            self.first_person_plural_density, self.second_person_density,
            self.informal_slang_density, self.mean_sentence_length,
            self.sentence_length_std, self.sentence_fragment_ratio,
            self.long_sentence_ratio, self.passive_voice_density,
            self.coordination_ratio, self.comma_density, self.semicolon_density,
            self.colon_density, self.dash_density, self.ellipsis_density,
            self.exclamation_density, self.question_density,
            self.parentheses_density, self.lowercase_start_ratio,
            self.question_sentence_ratio, self.hedging_density,
            self.assertive_density, self.contrast_density,
            self.mean_paragraph_length
        ]
        return np.array(vec, dtype=np.float32)

    def to_dict(self) -> Dict[str, float]:
        d = asdict(self)
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}

    def to_conditioning_prompt(self) -> str:
        """Translates numerical stylometric signature into structured guidance."""
        rules = []
        if self.lowercase_start_ratio > 0.3:
            rules.append("Consistently write sentences starting in lowercase.")
        if self.mean_sentence_length < 9.0:
            rules.append(f"Write very brief, punchy sentences (target ~{int(self.mean_sentence_length)} words per sentence).")
        elif self.mean_sentence_length > 18.0:
            rules.append(f"Write elaborate, complex sentences (target ~{int(self.mean_sentence_length)} words per sentence).")
        
        if self.sentence_fragment_ratio > 0.25:
            rules.append("Use frequent sentence fragments and terse phrasing.")
        if self.contraction_density > 2.0:
            rules.append("Freely use natural contractions (can't, won't, it's, let's).")
        elif self.contraction_density < 0.2:
            rules.append("Avoid contractions entirely; use formal full forms.")
        
        if self.semicolon_density > 0.5:
            rules.append("Employ semicolons to link related independent clauses.")
        if self.ellipsis_density > 0.5:
            rules.append("Use ellipses (...) to denote pauses or trailing thoughts.")
        if self.dash_density > 1.0:
            rules.append("Frequently use dashes (- or —) for parenthetical interruptions.")
        if self.assertive_density > 1.0:
            rules.append("State opinions assertively and directly (e.g. honestly, clearly).")
        if self.informal_slang_density > 1.0:
            rules.append("Use casual colloquial expressions and direct tone.")
        
        # Saliency & carrier scheduling (Try-Hard Trap prevention)
        carrier_pct = int(self.carrier_ratio * 100)
        rules.append(f"Maintain ~{carrier_pct}% plain workhorse carrier sentences; schedule at least {self.cooldown_sentences} cooldown carrier sentences after any punchline or stylistic peak.")
        
        # Exposition mode
        if self.exposition_mode == "behavioral":
            rules.append("Behavioral grounding: Reveal character and state strictly through physical actions and concrete micro-habits rather than interior thoughts.")
        elif self.exposition_mode == "interior":
            rules.append("Psychological interiority: Explore deep interior psychological reflection, nuance, and memory.")

        # Epigrammatic / Quotability guidance (Anti-Quotability Trap)
        if self.epigrammatic_density > 0.40:
            rules.append("Freely formulate high-level philosophical principles and universal observations.")
        else:
            rules.append(f"Philosophical sparsity: Keep ~95% of sentences grounded in concrete immediate physical reality; universal philosophical assertions are rare (~{int(self.epigrammatic_density * 100)}%).")
        
        # Syntactic asymmetry / anti-stencil
        rules.append("Syntactic asymmetry: Avoid repeating identical sentence stencils (e.g. 'Not X, not Y, not the sort of Z') across separate paragraphs.")
        
        # Narrative bow
        if not self.narrative_bow_allowed:
            rules.append("No storybook bows: Do not end the passage with movie-trailer wrap-ups ('And that was how it all began'). Stop naturally on a concrete physical detail.")

        # Paragraph closures & sensory displacement (Document 10 & Spec 08 Rev 4)
        neutral_end_pct = int(self.neutral_paragraph_end_ratio * 100)
        rules.append(f"Asymmetrical paragraph closures: Approximately {neutral_end_pct}% of paragraphs must end flat/neutral on a physical detail without an ironic punchline.")
        rules.append(f"Sensory object displacement: Anchor emotion in tangible objects (~{self.sensory_anchor_density:.1f} objects/100w).")

        if not rules:
            rules.append("Maintain the author's balanced natural cadence.")
        
        return "Target Author Stylistic Constraints:\n- " + "\n- ".join(rules)


# Backward compatibility & interchangeable naming alias
StylometricProfile = LinguisticProfile


class LinguisticProfiler:
    """Extracts LinguisticProfile from text or collections of documents."""

    # Curated lexical markers
    CONTRACTIONS = {
        "can't", "won't", "don't", "didn't", "isn't", "aren't", "wasn't", "weren't",
        "haven't", "hasn't", "hadn't", "it's", "that's", "i'm", "i've", "i'll",
        "i'd", "you're", "you've", "you'll", "you'd", "we're", "we've", "they're",
        "couldn't", "shouldn't", "wouldn't", "let's", "there's", "what's"
    }

    INFORMAL_SLANG = {
        "gonna", "wanna", "gotta", "yep", "nope", "yeah", "nah", "hey", "cool",
        "btw", "tbh", "imo", "dunno", "kinda", "sorta", "stuff", "thing", "guys"
    }

    HEDGES = {"maybe", "perhaps", "possibly", "probably", "seem", "seems", "likely", "somewhat"}
    ASSERTIVES = {"definitely", "clearly", "obviously", "honestly", "certainly", "truly", "simply"}
    CONTRASTS = {"however", "but", "though", "although", "yet", "nevertheless", "instead"}

    PASSIVE_REGEX = re.compile(r'\b(?:am|is|are|was|were|be|been|being)\s+([a-z]+ed|[a-z]+en)\b', re.IGNORECASE)

    CADENCE_BUCKETS = [(1, 5), (6, 12), (13, 22), (23, 35), (36, 999)]

    COGNITIVE_VERBS = {
        "felt", "feel", "pondered", "believed", "believe", "recalled", 
        "realized", "yearned", "feared", "wondered", "thought", "considered"
    }

    PHYSICAL_VERBS = {
        "locked", "tapped", "stepped", "looked", "turned", "dropped", 
        "screwed", "walked", "opened", "closed", "pulled", "pushed", "cut", "held"
    }

    SENSORY_OBJECT_REGEX = re.compile(
        r'\b(coat|clock|shoes|book|paperback|spine|train|platform|door|valve|'
        r'hammer|wrench|gravel|driveway|coffee|screen|desk|lock|car|keys|cup|pen|wall)\b', 
        re.IGNORECASE
    )

    NARRATIVE_BOW_REGEX = re.compile(r'\band\s+that.*?(was\s+how|was\s+the\s+way).*?(began|started|ended)\.?$', re.IGNORECASE)

    @classmethod
    def _compute_neutral_paragraph_end_ratio(cls, text: str) -> float:
        """Measures the author's ground-truth percentage of paragraphs that end flat/neutral."""
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        if not paragraphs:
            return 0.40
        
        neutral_ends = 0
        for p in paragraphs:
            sents = NonDestructivePreprocessor.segment_sentences(p)
            if not sents:
                continue
            last_s = sents[-1].lower()
            has_epigram = any(re.search(pat, last_s) for pat in cls.EPIGRAM_PATTERNS)
            has_irony = bool(re.search(r'\b(obviously|instead|strange way|problem|began|difference|correct way|stopped)\b', last_s))
            if not has_epigram and not has_irony:
                neutral_ends += 1
                
        return round(neutral_ends / len(paragraphs), 3)

    @classmethod
    def _compute_sensory_anchor_density(cls, text: str) -> float:
        """Measures the author's ground-truth density of physical sensory/tactile objects."""
        words = re.findall(r'\b\w+\b', text.lower())
        if not words:
            return 0.20
        hits = len(cls.SENSORY_OBJECT_REGEX.findall(text))
        return round((hits / len(words)) * 100, 2)

    @classmethod
    def _check_narrative_bow_usage(cls, text: str) -> bool:
        """Checks if author naturally uses storybook narrative bow closures."""
        return bool(cls.NARRATIVE_BOW_REGEX.search(text))

    @classmethod
    def _compute_cadence_matrix(cls, sentences: List[str]) -> List[List[float]]:
        """Computes empirical 5x5 first-order Markov transition probabilities."""
        counts = np.zeros((5, 5), dtype=np.float32)
        
        def get_bucket(sentence: str) -> int:
            words = len(re.findall(r'\b\w+\b', sentence))
            for idx, (low, high) in enumerate(cls.CADENCE_BUCKETS):
                if low <= words <= high:
                    return idx
            return 4

        if len(sentences) < 2:
            return (np.eye(5) * 0.2 + 0.16).tolist()

        prev_b = get_bucket(sentences[0])
        for s in sentences[1:]:
            curr_b = get_bucket(s)
            counts[prev_b, curr_b] += 1.0
            prev_b = curr_b

        # Normalize rows to probabilities with Laplace smoothing
        matrix = []
        for row in counts:
            row_sum = np.sum(row)
            if row_sum > 0:
                matrix.append((row / row_sum).tolist())
            else:
                matrix.append([0.2, 0.2, 0.2, 0.2, 0.2])
        return matrix

    @classmethod
    def _compute_carrier_peak_ratio(cls, sentences: List[str]) -> Tuple[float, float, int]:
        """Identifies Carrier vs Peak sentences and calculates natural cooldown."""
        if not sentences:
            return 0.70, 0.30, 2
        
        peak_count = 0
        for s in sentences:
            words = re.findall(r'\b\w+\b', s.lower())
            word_count = len(words)
            has_simile = bool(re.search(r'\b(like a|as if|resembled)\b', s.lower()))
            is_fragment = word_count <= 4
            is_serpentine = word_count >= 36
            
            if has_simile or is_fragment or is_serpentine:
                peak_count += 1
                
        total = len(sentences)
        peak_ratio = peak_count / total if total > 0 else 0.30
        carrier_ratio = 1.0 - peak_ratio
        cooldown = max(1, int(round(carrier_ratio / max(peak_ratio, 0.05))))
        return round(carrier_ratio, 3), round(peak_ratio, 3), cooldown

    @classmethod
    def _compute_interiority_index(cls, text: str) -> Tuple[float, str]:
        """Measures ratio of internal cognitive reflection to physical external action."""
        tokens = set(re.findall(r'\b\w+\b', text.lower()))
        cog_hits = len(tokens.intersection(cls.COGNITIVE_VERBS))
        phys_hits = len(tokens.intersection(cls.PHYSICAL_VERBS))
        
        total = cog_hits + phys_hits
        if total == 0:
            return 0.30, "balanced"
        
        index = round(cog_hits / total, 3)
        if index < 0.25:
            mode = "behavioral"
        elif index > 0.60:
            mode = "interior"
        else:
            mode = "balanced"
        return index, mode

    EPIGRAM_PATTERNS = [
        r"\b(all|most|every)\b.*?\b(men|people|world|things|life)\b.*?\b(are|is|begin|end)\b",
        r"\bthe truth (is|was) that\b",
        r"\bthat (is|was) the whole point of\b",
        r"\bdifference between .*? and the rest of\b"
    ]

    @classmethod
    def _compute_epigrammatic_density(cls, sentences: List[str]) -> float:
        """Calculates ground-truth frequency of universal philosophical assertions."""
        if not sentences:
            return 0.05
        epigram_hits = 0
        for s in sentences:
            if any(re.search(p, s.lower()) for p in cls.EPIGRAM_PATTERNS):
                epigram_hits += 1
        return round(epigram_hits / len(sentences), 3)

    @classmethod
    def _compute_parallelism_index(cls, sentences: List[str]) -> float:
        """Calculates the rate of intentional immediate structural anaphora/parallelism."""
        if len(sentences) < 2:
            return 0.05
        parallel_hits = 0
        for i in range(len(sentences) - 1):
            w1 = re.findall(r'\b\w+\b', sentences[i].lower())
            w2 = re.findall(r'\b\w+\b', sentences[i+1].lower())
            if w1 and w2 and w1[0] == w2[0]:
                parallel_hits += 1
        return round(parallel_hits / (len(sentences) - 1), 3)

    @classmethod
    def _compute_effortfulness_index(cls, text: str) -> float:
        """Computes raw Effortfulness Index (EI)."""
        sentences = NonDestructivePreprocessor.segment_sentences(text)
        if not sentences:
            return 0.20
        
        n_sent = len(sentences)
        n_metaphors = len(re.findall(r'\b(like a|as if|resembled|testament to|beacon of)\b', text.lower()))
        n_aphorisms = len(re.findall(r'\b(always|never|every man|wisdom is|truth is)\b', text.lower()))
        n_carrier = sum(1 for s in sentences if len(re.findall(r'\b\w+\b', s)) in range(8, 22) and not re.search(r'[;!?—]', s))
        
        ei = (1.0 * n_metaphors + 1.2 * n_aphorisms) / n_sent - 0.5 * (n_carrier / n_sent)
        return max(0.05, round(ei, 3))

    @classmethod
    def profile_text(cls, text: str) -> LinguisticProfile:
        sentences = NonDestructivePreprocessor.segment_sentences(text)
        words = [w for w in NonDestructivePreprocessor.tokenize_words(text) if re.search(r'\w', w)]
        
        total_words = len(words)
        total_sentences = len(sentences)

        if total_words == 0 or total_sentences == 0:
            return LinguisticProfile()

        words_lower = [w.lower() for w in words]
        word_counts = {}
        for w in words_lower:
            word_counts[w] = word_counts.get(w, 0) + 1

        # Lexical
        ttr = len(word_counts) / total_words
        hapax = sum(1 for c in word_counts.values() if c == 1) / total_words
        word_lens = [len(w) for w in words]
        mean_word_len = float(np.mean(word_lens))
        std_word_len = float(np.std(word_lens))

        contraction_cnt = sum(1 for w in words_lower if w in cls.CONTRACTIONS)
        c_density = (contraction_cnt / total_words) * 100.0

        p1s_cnt = sum(1 for w in words_lower if w in {"i", "me", "my", "mine"})
        p1s_density = (p1s_cnt / total_words) * 100.0

        p1p_cnt = sum(1 for w in words_lower if w in {"we", "us", "our", "ours"})
        p1p_density = (p1p_cnt / total_words) * 100.0

        p2_cnt = sum(1 for w in words_lower if w in {"you", "your", "yours"})
        p2_density = (p2_cnt / total_words) * 100.0

        slang_cnt = sum(1 for w in words_lower if w in cls.INFORMAL_SLANG)
        slang_density = (slang_cnt / total_words) * 100.0

        # Syntactic
        sent_lens = [len(NonDestructivePreprocessor.tokenize_words(s)) for s in sentences]
        mean_sent_len = float(np.mean(sent_lens))
        std_sent_len = float(np.std(sent_lens))

        frag_cnt = sum(1 for l in sent_lens if l <= 4)
        frag_ratio = frag_cnt / total_sentences

        long_cnt = sum(1 for l in sent_lens if l >= 25)
        long_ratio = long_cnt / total_sentences

        passive_matches = len(cls.PASSIVE_REGEX.findall(text))
        passive_density = (passive_matches / total_words) * 100.0

        coord_cnt = sum(1 for s in sentences if s.lower().startswith(("and ", "but ", "so ", "or ")))
        coord_ratio = coord_cnt / total_sentences

        # Punctuation counts
        comma_cnt = text.count(",")
        semi_cnt = text.count(";")
        colon_cnt = text.count(":")
        dash_cnt = len(re.findall(r'[-–—]{1,2}', text))
        ellipsis_cnt = len(re.findall(r'\.\.\.', text))
        excl_cnt = text.count("!")
        q_cnt = text.count("?")
        paren_cnt = text.count("(") + text.count(")")

        # Sentences starting lowercase
        lc_start_cnt = sum(1 for s in sentences if s and s[0].islower())
        lc_start_ratio = lc_start_cnt / total_sentences

        # Rhetorical
        q_sent_cnt = sum(1 for s in sentences if s.rstrip().endswith("?"))
        q_sent_ratio = q_sent_cnt / total_sentences

        hedge_cnt = sum(1 for w in words_lower if w in cls.HEDGES)
        hedge_density = (hedge_cnt / total_words) * 100.0

        assertive_cnt = sum(1 for w in words_lower if w in cls.ASSERTIVES)
        assertive_density = (assertive_cnt / total_words) * 100.0

        contrast_cnt = sum(1 for w in words_lower if w in cls.CONTRASTS)
        contrast_density = (contrast_cnt / total_words) * 100.0

        # Structural
        paragraphs = [p for p in text.split("\n") if p.strip()]
        para_lens = [len(NonDestructivePreprocessor.segment_sentences(p)) for p in paragraphs]
        mean_para_len = float(np.mean(para_lens)) if para_lens else 1.0

        # DCSA v2.0 De-Normalized Extensions
        cadence_matrix = cls._compute_cadence_matrix(sentences)
        carrier_ratio, peak_ratio, cooldown = cls._compute_carrier_peak_ratio(sentences)
        interiority_idx, expo_mode = cls._compute_interiority_index(text)
        epigrammatic_density = cls._compute_epigrammatic_density(sentences)
        parallelism_index = cls._compute_parallelism_index(sentences)
        effortfulness_baseline = cls._compute_effortfulness_index(text)
        
        n_similes = len(re.findall(r'\b(like a|as if|resembled)\b', text.lower()))
        simile_density = (n_similes / total_words) * 100.0
        humor_mode = "playful" if simile_density >= 0.5 or (slang_density > 1.5) else "deadpan"
        author_whitelist = sorted(list(set(words_lower)))

        neutral_para_end_ratio = cls._compute_neutral_paragraph_end_ratio(text)
        sensory_anchor_density = cls._compute_sensory_anchor_density(text)
        narrative_bow_allowed = cls._check_narrative_bow_usage(text)

        return LinguisticProfile(
            ttr=ttr,
            hapax_ratio=hapax,
            mean_word_length=mean_word_len,
            word_length_std=std_word_len,
            contraction_density=c_density,
            first_person_singular_density=p1s_density,
            first_person_plural_density=p1p_density,
            second_person_density=p2_density,
            informal_slang_density=slang_density,
            mean_sentence_length=mean_sent_len,
            sentence_length_std=std_sent_len,
            sentence_fragment_ratio=frag_ratio,
            long_sentence_ratio=long_ratio,
            passive_voice_density=passive_density,
            coordination_ratio=coord_ratio,
            comma_density=(comma_cnt / total_words) * 100.0,
            semicolon_density=(semi_cnt / total_words) * 100.0,
            colon_density=(colon_cnt / total_words) * 100.0,
            dash_density=(dash_cnt / total_words) * 100.0,
            ellipsis_density=(ellipsis_cnt / total_words) * 100.0,
            exclamation_density=(excl_cnt / total_words) * 100.0,
            question_density=(q_cnt / total_words) * 100.0,
            parentheses_density=(paren_cnt / total_words) * 100.0,
            lowercase_start_ratio=lc_start_ratio,
            question_sentence_ratio=q_sent_ratio,
            hedging_density=hedge_density,
            assertive_density=assertive_density,
            contrast_density=contrast_density,
            mean_paragraph_length=mean_para_len,
            total_words=total_words,
            total_sentences=total_sentences,
            cadence_transition_matrix=cadence_matrix,
            carrier_ratio=carrier_ratio,
            peak_ratio=peak_ratio,
            cooldown_sentences=cooldown,
            interiority_index=interiority_idx,
            exposition_mode=expo_mode,
            epigrammatic_density=epigrammatic_density,
            parallelism_index=parallelism_index,
            simile_density=simile_density,
            humor_mode=humor_mode,
            discourse_topology=0.50,
            resolution_topology="friction",
            narrative_bow_allowed=narrative_bow_allowed,
            sensory_anchor_density=sensory_anchor_density,
            neutral_paragraph_end_ratio=neutral_para_end_ratio,
            effortfulness_baseline=effortfulness_baseline,
            author_vocabulary_whitelist=author_whitelist,
        )

    @classmethod
    def profile_documents(cls, docs: List[Document]) -> LinguisticProfile:
        """Aggregates multiple documents for an author, weighting by length."""
        combined_text = "\n\n".join(d.text for d in docs)
        return cls.profile_text(combined_text)
