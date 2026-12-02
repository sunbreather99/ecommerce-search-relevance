"""Query intent classification for e-commerce search queries."""
import re
from typing import Dict


KNOWN_COLORS_MATERIALS = {
    "black", "white", "red", "blue", "green", "pink", "silver", "gold", "grey", "gray",
    "wood", "wooden", "metal", "steel", "stainless", "plastic", "glass", "leather", "cotton",
    "silicone", "ceramic", "linen", "velvet", "nylon", "aluminum", "bamboo"
}

KNOWN_MODIFIERS = {
    "men", "mens", "women", "womens", "kids", "girls", "boys", "baby", "toddler",
    "large", "small", "medium", "xl", "mini", "pro", "plus", "max", "wireless",
    "portable", "waterproof", "rechargeable", "organic", "heavy", "duty", "set", "pack"
}


def classify_query_intent(query: str) -> Dict[str, str]:
    """Classify search query intent into structured e-commerce intent categories.

    Categories:
        - exact_spec_or_model: Contains numbers, dimensions, or model-like tokens (e.g., '1/2cc', 'iphone 13').
        - attribute_constrained: Contains color, material, or demographic/size modifiers.
        - broad_category: Short 1-2 word generic product search.
        - multi_term_descriptive: Longer descriptive query without explicit numeric specs.
    """
    q = (query or "").strip().lower()
    tokens = re.findall(r"\b[a-zA-Z0-9/]+\b", q)

    has_numeric_spec = any(re.search(r"\d", t) for t in tokens)
    has_attr = any(t in KNOWN_COLORS_MATERIALS or t in KNOWN_MODIFIERS for t in tokens)

    if has_numeric_spec:
        intent = "exact_spec_or_model"
    elif has_attr:
        intent = "attribute_constrained"
    elif len(tokens) <= 2:
        intent = "broad_category"
    else:
        intent = "multi_term_descriptive"

    return {
        "intent": intent,
        "token_count": len(tokens),
        "has_numeric_spec": has_numeric_spec,
        "has_attribute_modifier": has_attr,
    }
