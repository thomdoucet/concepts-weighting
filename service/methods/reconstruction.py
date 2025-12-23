import numpy as np
import logging
from scipy.optimize import nnls
from typing import Dict, List
from concept_weighting.service.utils.embeddings import get_embedding, get_embeddings_batch
from concept_weighting.service.utils.nlp import get_head_noun

logger = logging.getLogger(__name__)

def compute_concept_importance_reconstruction(
    prompt: str, 
    concepts: List[str],
    nlp,
    use_head_enhancement: bool = True,
    use_contextual_instruction: bool = False
) -> Dict[str, float]:
    """
    Calculates concept importance via NNLS (Non-Negative Least Squares) reconstruction method.
    
    This method attempts to reconstruct the embedding of the full prompt as a weighted sum
    of the embeddings of its constituent concepts. The weights obtained from NNLS represent
    the importance of each concept in forming the overall meaning of the prompt.

    Args:
        prompt (str): The full text prompt to analyze.
        concepts (List[str]): The list of concepts extracted from the prompt.
        nlp: The Spacy NLP model used for linguistic analysis (head noun extraction).
        use_head_enhancement (bool, optional): If True, enhances concept embeddings by mixing them
            with the embedding of their head noun (root). This helps focus on the core meaning
            of complex noun phrases. Defaults to True.
        use_contextual_instruction (bool, optional): If True, uses a context-aware instruction
            for the embedding model ("Represent this concept in the context of...").
            Defaults to False.

    Returns:
        Dict[str, float]: A dictionary mapping each concept to its calculated importance weight (normalized to sum to 1).
    """
    if use_contextual_instruction:
        instruction_prompt = "Represent the semantic meaning:"
        instruction_concepts = f"Represent this concept in the context of: {prompt}"
    else:
        instruction_prompt = "Represent the semantic meaning:"
        instruction_concepts = "Represent the semantic meaning:"
    
    v_prompt = get_embedding(prompt, instruction=instruction_prompt)
    
    texts_to_embed = concepts.copy()
    heads = []
    if use_head_enhancement:
        heads = [get_head_noun(c, nlp) for c in concepts]
        texts_to_embed += heads
        
    embeddings_concepts = get_embeddings_batch(
        texts_to_embed, 
        instruction=instruction_concepts
    )
    
    v_concepts_full = embeddings_concepts[:len(concepts)]
    
    if use_head_enhancement:
        v_heads = embeddings_concepts[len(concepts):]
        v_concepts_mixed = 0.7 * v_concepts_full + 0.3 * v_heads
    else:
        v_concepts_mixed = v_concepts_full
        
    def l2_norm(v):
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    v_prompt = l2_norm(v_prompt)
    v_concepts_final = np.array([l2_norm(v) for v in v_concepts_mixed])
    
    # NNLS Resolution
    # nnls expects (A, b) where we solve Ax = b.
    # Here our concepts are the columns of A.
    try:
        weights, _ = nnls(v_concepts_final.T, v_prompt)
    except Exception as e:
        logger.error(f"NNLS solver failed: {e}")
        return {c: 0.0 for c in concepts}
    
    total = weights.sum()
    if total > 0:
        weights /= total
        
    return {c: float(w) for c, w in zip(concepts, weights)}
