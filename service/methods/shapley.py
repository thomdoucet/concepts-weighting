import re
import numpy as np
from scipy.spatial.distance import cosine
from scipy.special import softmax
from typing import Dict, List
from concept_weighting.service.utils.embeddings import get_embedding
from concept_weighting.service.utils.nlp import mask_concept

def compute_concept_importance_shapley(
    prompt: str, 
    concepts: List[str], 
    instruction: str = "Represent the sentence for semantic similarity:",
    mask_token: str = "[MASK]",
    normalization: str = "l1"
) -> Dict[str, float]:
    """
    Calculates concept importance via the Shapley Light method (Embedding Sensitivity).
    
    Measures how much the sentence embedding changes when a specific concept is masked.
    Higher distance between original and masked embedding implies higher importance.

    Args:
        prompt (str): The full text prompt.
        concepts (List[str]): List of concepts to evaluate.
        instruction (str, optional): Instruction for the embedding model. Defaults to "Represent the sentence for semantic similarity:".
        mask_token (str, optional): Token used to replace the concept. Defaults to "[MASK]".
        normalization (str, optional): Method to normalize scores ("l1", "softmax", or "none"). Defaults to "l1".

    Returns:
        Dict[str, float]: Dictionary mapping concepts to their importance scores.
    """
    e_full = get_embedding(prompt, instruction)
    
    distances = []
    valid_concepts = []

    for concept in concepts:
        masked_prompt = mask_concept(prompt, concept, mask_token)
        
        if masked_prompt == prompt:
            distances.append(0.0)
        else:
            e_masked = get_embedding(masked_prompt, instruction)
            dist = cosine(e_full, e_masked)
            distances.append(dist)
            
        valid_concepts.append(concept)

    if not distances:
        return {}

    if normalization == "softmax":
        scores = softmax(distances)
    elif normalization == "l1":
        total_dist = sum(distances)
        if total_dist == 0:
            scores = [1.0 / len(distances)] * len(distances)
        else:
            scores = [d / total_dist for d in distances]
    else:
        scores = distances
    
    return {c: float(s) for c, s in zip(valid_concepts, scores)}


def get_generic_replacement(text: str, nlp) -> str:
    """
    Finds a generic replacement adapted to the grammatical nature (POS)
    of the main word of the expression.

    Args:
        text (str): The text (concept) to replace.
        nlp: Spacy NLP model.

    Returns:
        str: A generic replacement term (e.g., "something", "do", "quality").
    """
    doc = nlp(text)
    
    root = None
    for token in doc:
        if token.dep_ == "ROOT":
            root = token
            break
            
    if not root and len(doc) > 0:
        root = doc[-1]
        
    if not root:
        return "thing"

    if root.pos_ in ["NOUN", "PROPN", "PRON"]:
        return "something" 
    elif root.pos_ == "VERB":
        return "do"
    elif root.pos_ == "ADJ":
        return "quality"
    elif root.pos_ == "ADV":
        return "somewhat"
    else:
        return "thing"


def compute_concept_importance_replacement(
    prompt: str, 
    concepts: List[str], 
    nlp,
    normalization: str = "l1"
) -> Dict[str, float]:
    """
    Variant of Shapley Light where the concept is REPLACED by a generic term
    instead of being removed/masked.
    
    This helps preserve the syntactic structure of the sentence, potentially leading
    to more accurate semantic comparisons.

    Args:
        prompt (str): The full text prompt.
        concepts (List[str]): List of concepts to evaluate.
        nlp: Spacy NLP model used for POS tagging to determine replacement terms.
        normalization (str, optional): Method to normalize scores ("l1", "softmax", or "none"). Defaults to "l1".

    Returns:
        Dict[str, float]: Dictionary mapping concepts to their importance scores.
    """
    e_full = get_embedding(prompt)
    
    distances = []
    valid_concepts = []

    for concept in concepts:
        replacement = get_generic_replacement(concept, nlp)
        
        pattern = re.compile(re.escape(concept), re.IGNORECASE)
        masked_prompt = pattern.sub(replacement, prompt)
        
        if masked_prompt == prompt:
            distances.append(0.0)
        else:
            e_masked = get_embedding(masked_prompt)
            dist = cosine(e_full, e_masked)
            distances.append(dist)
            
        valid_concepts.append(concept)

    if normalization == "softmax":
        scores = softmax(distances)
    elif normalization == "l1":
        total_dist = sum(distances)
        scores = [d / total_dist if total_dist > 0 else 0 for d in distances]
    else:
        scores = distances
    
    return {c: float(s) for c, s in zip(valid_concepts, scores)}
