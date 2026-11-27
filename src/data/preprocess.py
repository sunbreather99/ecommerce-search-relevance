"""Text preprocessing and cleaning utilities for search query and product text."""
import re
import html
import unicodedata
from typing import Tuple


def clean_text(text: str) -> str:
    """Normalize and clean raw text from product titles and queries.
    
    Performs HTML unescaping, Unicode normalization (NFKD), removal of 
    extraneous HTML tags, control character stripping, and whitespace collapse.
    """
    if text is None or not isinstance(text, str):
        return ""
    
    # Unescape HTML entities (e.g. &amp; -> &)
    text = html.unescape(text)
    
    # Strip HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    
    # Unicode NFKD normalization
    text = unicodedata.normalize("NFKD", text)
    
    # Replace non-printable control characters
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)
    
    # Normalize multiple whitespace characters to single space
    text = re.sub(r"\s+", " ", text).strip()
    
    return text.lower()


def build_pair_text(query: str, title: str, description: str = "", brand: str = "") -> str:
    """Combine product attributes into a coherent text representation for ranking."""
    cleaned_query = clean_text(query)
    cleaned_title = clean_text(title)
    cleaned_brand = clean_text(brand)
    cleaned_desc = clean_text(description)[:250]  # Cap description to prevent blowup
    
    parts = []
    if cleaned_brand:
        parts.append(f"brand: {cleaned_brand}")
    if cleaned_title:
        parts.append(f"title: {cleaned_title}")
    if cleaned_desc:
        parts.append(f"description: {cleaned_desc}")
        
    product_str = " | ".join(parts)
    return cleaned_query, product_str
