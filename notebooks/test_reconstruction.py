import numpy as np
import requests
import time
import spacy
from scipy.optimize import nnls
from typing import List, Dict, Optional

# Configuration
PORT_EMBEDDER = 2222 
EMBEDDER_URL = f"http://10.2.3.152:{PORT_EMBEDDER}/embed"

# Load Spacy for Head Noun Extraction
print("Loading spaCy model...")
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading en_core_web_sm...")
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def get_embeddings_batch(texts: List[str], instruction: str = "") -> np.ndarray:
    """
    Fetches embeddings for a list of texts in ONE request.
    """
    payload = {
        "inputs": texts,
        "instruction": instruction
    }
    try:
        response = requests.post(EMBEDDER_URL, json=payload)
        response.raise_for_status()
        return np.array(response.json())
    except Exception as e:
        print(f"Error calling embedder: {e}")
        # Mock for testing if API is unreachable
        print("⚠️ Using random embeddings for testing")
        return np.random.rand(len(texts), 768)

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

def l2_normalize(v: np.ndarray) -> np.ndarray:
    """
    L2-normalizes a vector (Euclidean norm).
    """
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm

def compute_concept_importance_reconstruction(
    prompt: str, 
    concepts: List[str],
    nlp,
    use_head_enhancement: bool = True
) -> Dict[str, float]:
    
    # 1. Prepare Texts
    # We need embeddings for: Prompt, Concepts, and (optionally) Head Nouns
    texts_to_embed = [prompt] + concepts
    
    heads = []
    if use_head_enhancement:
        heads = [get_head_noun(c, nlp) for c in concepts]
        texts_to_embed += heads
        
    # 2. Batch API Call
    # Use a generic semantic instruction
    instruction = "Represent the semantic meaning:"
    
    t0 = time.time()
    embeddings = get_embeddings_batch(texts_to_embed, instruction)
    t_api = time.time() - t0
    
    # 3. Process Vectors
    v_prompt = embeddings[0]
    v_concepts_full = embeddings[1:1+len(concepts)]
    
    if use_head_enhancement:
        v_heads = embeddings[1+len(concepts):]
        # Mix: 0.7 * Full + 0.3 * Head
        # This reinforces the core object of the concept
        v_concepts_mixed = 0.7 * v_concepts_full + 0.3 * v_heads
    else:
        v_concepts_mixed = v_concepts_full
        
    # 4. L2 Normalization (CRITICAL for NNLS on semantic vectors)
    v_prompt = l2_normalize(v_prompt)
    v_concepts_final = np.array([l2_normalize(v) for v in v_concepts_mixed])
    
    # 5. Solve NNLS
    # Problem: A * x = b
    # A = Matrix of concept vectors (Features x Samples) -> Transpose needed
    # b = Prompt vector
    A = v_concepts_final.T 
    b = v_prompt
    
    t0 = time.time()
    weights, residual = nnls(A, b)
    t_solve = time.time() - t0
    
    print(f"  [Timing] API: {t_api*1000:.1f}ms, Solver: {t_solve*1000:.1f}ms")
    
    # 6. Normalize Weights (Sum = 1)
    total_weight = np.sum(weights)
    if total_weight > 0:
        norm_weights = weights / total_weight
    else:
        norm_weights = weights
        
    return {c: float(w) for c, w in zip(concepts, norm_weights)}

# --- Test Execution ---
prompt = "Manufacturers of microfluidic diagnostic cartridges for rapid infectious disease detection"
concepts = ["manufacturers", "microfluidic cartridges", "disease detection", "rapid"]

print(f"\nPrompt: {prompt}")
print("-" * 40)

# Test with Head Enhancement
print("\nRunning NNLS Reconstruction (with Head Enhancement)...")
scores = compute_concept_importance_reconstruction(prompt, concepts, nlp, use_head_enhancement=True)

for c, s in sorted(scores.items(), key=lambda x: x[1], reverse=True):
    print(f"{c}: {s:.4f}")
