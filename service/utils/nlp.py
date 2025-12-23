import re
import spacy
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# Global variable to hold the loaded model
_nlp = None

def get_nlp():
    """
    Returns the loaded Spacy model. Loads it if not already loaded.
    """
    global _nlp
    if _nlp is None:
        logger.info("Loading Spacy model...")
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.info("Downloading en_core_web_sm...")
            from spacy.cli import download
            download("en_core_web_sm")
            _nlp = spacy.load("en_core_web_sm")
    return _nlp

def mask_concept(text: str, concept: str, mask_token: str = "[MASK]") -> str:
    """
    Replaces all occurrences of the concept with the mask token.
    If mask_token is empty, removes the concept and cleans up spaces.
    """
    pattern = re.compile(r'\b' + re.escape(concept) + r'\b', re.IGNORECASE)
    masked_text = pattern.sub(mask_token, text)
    
    if mask_token == "":
        masked_text = re.sub(r'\s+', ' ', masked_text).strip()
    return masked_text

def simple_tokenize(text: str) -> List[str]:
    """Simple alphanumeric tokenization, lowercased."""
    return re.findall(r"\b\w+\b", text.lower())

def lemmatize_tokens(tokens: List[str], nlp) -> List[str]:
    """Lemmatization (if nlp provided). Otherwise returns tokens as is."""
    if nlp is None or not tokens:
        return tokens
    # Process in a single doc to preserve order
    doc = nlp(" ".join(tokens))
    # Return only lemmas of alpha-numeric tokens
    return [t.lemma_.lower() for t in doc if t.is_alpha]

def get_head_noun(text: str, nlp) -> str:
    """
    Extracts the head noun (ROOT) of a phrase.
    """
    doc = nlp(text)
    root = None
    for token in doc:
        if token.dep_ == "ROOT":
            root = token
            break
    
    # Fallback to last token if no root found
    if not root and len(doc) > 0:
        root = doc[-1]
        
    return root.text if root else text
