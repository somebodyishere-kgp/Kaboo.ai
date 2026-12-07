"""Writing Intelligence — Non-Destructive Preprocessor.

Critical Rule: Never aggressively normalize text. Preserve casing habits,
unusual punctuation, sentence fragments, informal contractions, and spacing.
"""

import re
from typing import List, Tuple


class NonDestructivePreprocessor:
    """Preprocesses text while preserving all stylistic idiosyncrasies."""

    # Sentence boundary regex that respects ellipses (...), multi-exclamations, etc.
    SENTENCE_SPLIT_REGEX = re.compile(r'(?<=[.!?])\s+(?=[A-Za-z0-9"\'\(\[])')

    @classmethod
    def segment_sentences(cls, text: str) -> List[str]:
        """Segments text into sentences without altering internal punctuation or casing."""
        if not text or not text.strip():
            return []
        
        # Split on paragraph breaks first, preserving structure
        paragraphs = [p for p in text.split("\n") if p.strip()]
        sentences: List[str] = []
        
        for para in paragraphs:
            para_sentences = cls.SENTENCE_SPLIT_REGEX.split(para.strip())
            for s in para_sentences:
                clean_s = s.strip()
                if clean_s:
                    sentences.append(clean_s)
        return sentences

    @classmethod
    def tokenize_words(cls, text: str) -> List[str]:
        """Tokenizes words while preserving contractions, internal hyphens, and casing."""
        # Captures words including internal apostrophes and hyphens
        tokens = re.findall(r"\b[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*\b|[^\w\s]", text)
        return tokens

    @classmethod
    def extract_punctuation_sequence(cls, text: str) -> List[str]:
        """Extracts the sequential stream of punctuation characters used by the author."""
        return re.findall(r'[,;:\.\!\?\-\–\—\(\)\[\]"\'\/]', text)

    @classmethod
    def is_carrier_sentence(cls, sentence: str) -> bool:
        """Determines whether a sentence is a functional carrier sentence vs a stylistic peak."""
        words = re.findall(r'\b\w+\b', sentence.lower())
        word_count = len(words)
        if word_count < 5 or word_count > 30:
            return False
        if bool(re.search(r'\b(like a|as if|resembled|beacon of|testament to)\b', sentence.lower())):
            return False
        if bool(re.search(r'[;!?—–]', sentence)):
            return False
        return True

    @classmethod
    def tag_sentence_type(cls, sentence: str) -> str:
        """Tags sentence as either 'carrier' or 'peak'."""
        return "carrier" if cls.is_carrier_sentence(sentence) else "peak"
