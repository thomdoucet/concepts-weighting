import math
import numpy as np
from typing import Dict, List, Optional
from wordfreq import word_frequency, tokenize
from concept_weighting.service.utils.nlp import simple_tokenize, lemmatize_tokens

def element_rarity_hybrid(
    element: str,
    freqs_corpus: Dict[str, float],
    lambda_factor: float = 0.5,
    lang: str = 'en',
    nlp=None,
    eps: float = 1e-9
) -> float:
    """
    Calculates the rarity score of a single element (concept) using a hybrid approach.
    
    Combines the frequency in a specific corpus (Solr) with the general language frequency (Wordfreq).
    Formula: F_mix = lambda * F_corpus + (1 - lambda) * F_wordfreq
    Score = log10(1 / F_mix)

    Args:
        element (str): The concept string to evaluate.
        freqs_corpus (Dict[str, float]): Dictionary of token frequencies from the specific corpus.
        lambda_factor (float, optional): Weighting factor for the corpus frequency (0 to 1). 
            Higher values prioritize corpus specificity. Defaults to 0.5.
        lang (str, optional): Language code for Wordfreq. Defaults to 'en'.
        nlp (optional): Spacy model for lemmatization. Defaults to None.
        eps (float, optional): Epsilon to avoid division by zero. Defaults to 1e-9.

    Returns:
        float: The calculated rarity score.
    """
    # 1. Tokenization & Lemmatization (aligned with corpus)
    tokens = simple_tokenize(element)
    tokens = lemmatize_tokens(tokens, nlp) if nlp is not None else tokens
    
    if not tokens:
        return math.log10(1.0 / eps)
        
    # 2. Retrieve mixed frequencies for each token
    mixed_freqs = []
    
    for token in tokens:
        # Corpus Frequency (Normalized)
        f_corpus = freqs_corpus.get(token, eps)
        
        # Wordfreq Frequency (Already normalized 0-1)
        # Use lemmatized token to search in wordfreq for consistency
        f_wordfreq = word_frequency(token, lang)
        if f_wordfreq < eps: f_wordfreq = eps
        
        # Linear combination of frequencies (Smoothing)
        f_mix = (lambda_factor * f_corpus) + ((1 - lambda_factor) * f_wordfreq)
        mixed_freqs.append(f_mix)
        
    # 3. Min-Max Strategy (Bottleneck) -> Take the rarest word
    f_min = min(mixed_freqs) if mixed_freqs else eps
    
    if f_min < eps:
        f_min = eps
        
    return math.log10(1.0 / f_min)


def rarity_hybrid_for_list(
    elements: List[str],
    freqs_corpus: Dict[str, float],
    lambda_factor: float = 0.5,
    lang: str = 'en',
    nlp=None,
    alpha: float = 1.0
) -> Dict[str, float]:
    """
    Calculates hybrid rarity scores for a list of concepts and normalizes them via Softmax.

    Args:
        elements (List[str]): List of concepts to score.
        freqs_corpus (Dict[str, float]): Dictionary of token frequencies from the specific corpus.
        lambda_factor (float, optional): Weighting factor for the corpus frequency. Defaults to 0.5.
        lang (str, optional): Language code. Defaults to 'en'.
        nlp (optional): Spacy model for lemmatization. Defaults to None.
        alpha (float, optional): Temperature parameter for Softmax. Higher values make the distribution sharper. Defaults to 1.0.

    Returns:
        Dict[str, float]: Dictionary mapping concepts to their normalized importance scores.
    """
    # 1. Raw scores
    logits = np.array([
        element_rarity_hybrid(e, freqs_corpus, lambda_factor, lang, nlp) 
        for e in elements
    ])
    
    # 2. Softmax
    scaled = alpha * logits
    exps = np.exp(scaled - np.max(scaled))
    probs = exps / np.sum(exps) if exps.sum() > 0 else np.full_like(exps, 1.0 / len(exps))
    
    return {elem: float(round(p, 6)) for elem, p in zip(elements, probs)}


def element_rarity_wordfreq(element: str, lang: str = 'en', eps: float = 1e-9) -> float:
    """
    Calculates rarity based solely on a generalist corpus (Wordfreq).
    Score = log10(1 / min_token_frequency)

    Args:
        element (str): The concept string.
        lang (str, optional): Language code. Defaults to 'en'.
        eps (float, optional): Epsilon. Defaults to 1e-9.

    Returns:
        float: The rarity score.
    """
    tokens = tokenize(element, lang)
    
    if not tokens:
        return math.log10(1.0 / eps)
        
    freqs = [word_frequency(token, lang) for token in tokens]
    f_min = min(freqs) if freqs else eps
    
    if f_min < eps:
        f_min = eps
        
    return math.log10(1.0 / f_min)


def rarity_wordfreq_for_list(
    elements: List[str], 
    lang: str = 'en', 
    alpha: float = 1.0
) -> Dict[str, float]:
    """
    Applies Wordfreq rarity on a list of concepts and normalizes via Softmax.

    Args:
        elements (List[str]): List of concepts.
        lang (str, optional): Language code. Defaults to 'en'.
        alpha (float, optional): Temperature parameter for Softmax. Defaults to 1.0.

    Returns:
        Dict[str, float]: Dictionary mapping concepts to their normalized importance scores.
    """
    logits = np.array([element_rarity_wordfreq(e, lang) for e in elements])
    
    scaled = alpha * logits
    exps = np.exp(scaled - np.max(scaled))
    probs = exps / np.sum(exps) if exps.sum() > 0 else np.full_like(exps, 1.0 / len(exps))
    
    return {elem: float(p) for elem, p in zip(elements, probs)}
