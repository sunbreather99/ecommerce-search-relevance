"""Simple spell-correction and synonym-expansion query rewriter."""
import difflib
import re
from typing import Dict, List, Set, Tuple


ECOMMERCE_SYNONYMS: Dict[str, List[str]] = {
    "sneakers": ["shoes", "running"],
    "shoes": ["sneakers", "footwear"],
    "laptop": ["notebook", "computer"],
    "earbuds": ["headphones", "earphones"],
    "headphones": ["earbuds", "headset"],
    "phone": ["smartphone", "mobile"],
    "tv": ["television"],
    "sofa": ["couch"],
    "couch": ["sofa"],
    "mug": ["cup"],
    "cup": ["mug"],
    "tshirt": ["shirt", "tee"],
    "pants": ["trousers"],
    "bag": ["backpack", "tote"],
    "kids": ["children", "youth"],
    "mens": ["men"],
    "womens": ["women"],
    "wireless": ["bluetooth"],
    "bluetooth": ["wireless"],
    "bottle": ["flask"],
    "pan": ["skillet"],
    "skillet": ["pan"],
}


class QueryRewriter:
    """Lightweight spell-correction + synonym-expansion rewriter."""

    def __init__(self, vocabulary: Set[str] = None, synonyms: Dict[str, List[str]] = None):
        self.vocabulary = vocabulary or set()
        self.synonyms = synonyms or ECOMMERCE_SYNONYMS

    def fit_vocabulary(self, texts: List[str], min_freq: int = 3) -> "QueryRewriter":
        """Build trusted vocabulary from product titles/queries for spell correction."""
        counts: Dict[str, int] = {}
        for text in texts:
            for tok in re.findall(r"\b[a-z]{3,}\b", str(text).lower()):
                counts[tok] = counts.get(tok, 0) + 1
        self.vocabulary = {tok for tok, c in counts.items() if c >= min_freq}
        return self

    def correct_token(self, token: str) -> str:
        """Correct likely typos using difflib against high-frequency catalog vocabulary."""
        if not self.vocabulary or token in self.vocabulary or len(token) < 4 or not token.isalpha():
            return token
        matches = difflib.get_close_matches(token, self.vocabulary, n=1, cutoff=0.86)
        return matches[0] if matches else token

    def rewrite(self, query: str, enable_spellcheck: bool = True, enable_synonyms: bool = True) -> str:
        """Rewrite a query with optional spell correction and synonym expansion."""
        tokens = re.findall(r"\b[a-zA-Z0-9/]+\b", str(query).lower())
        corrected = [self.correct_token(t) if enable_spellcheck else t for t in tokens]

        expanded = list(corrected)
        if enable_synonyms:
            seen = set(expanded)
            for tok in corrected:
                for syn in self.synonyms.get(tok, [])[:1]:
                    if syn not in seen:
                        expanded.append(syn)
                        seen.add(syn)

        return " ".join(expanded)
