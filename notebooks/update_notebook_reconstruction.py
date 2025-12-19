import json
import os

notebook_path = '/home/tdoucet/ponderation_concept/notebooks/words_rarity.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    notebook = json.load(f)

new_code = r"""# --------------------------
# Méthode 2 : Reconstruction Vectorielle (NNLS)
# --------------------------

from scipy.optimize import nnls
import numpy as np

def get_embeddings_batch(texts: List[str], instruction: str = "Represent the semantic meaning:") -> np.ndarray:
    """
    Récupère les embeddings pour une LISTE de textes en un seul appel API.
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
        print(f"Erreur embedder batch: {e}")
        return np.zeros((len(texts), EMBEDDER_SIZE))

def get_head_noun(text: str, nlp) -> str:
    """
    Extrait le nom principal (ROOT) d'une expression.
    """
    doc = nlp(text)
    root = None
    for token in doc:
        if token.dep_ == "ROOT":
            root = token
            break
    if not root and len(doc) > 0:
        root = doc[-1]
    return root.text if root else text

def compute_concept_importance_reconstruction(
    prompt: str, 
    concepts: List[str],
    nlp,
    use_head_enhancement: bool = True
) -> Dict[str, float]:
    
    # 1. Préparation des textes
    texts_to_embed = [prompt] + concepts
    
    heads = []
    if use_head_enhancement:
        heads = [get_head_noun(c, nlp) for c in concepts]
        texts_to_embed += heads
        
    # 2. Appel API Batché
    embeddings = get_embeddings_batch(texts_to_embed)
    
    # 3. Mixage des vecteurs
    v_prompt = embeddings[0]
    v_concepts_full = embeddings[1:1+len(concepts)]
    
    if use_head_enhancement:
        v_heads = embeddings[1+len(concepts):]
        # Mix : 70% concept complet + 30% tête grammaticale
        v_concepts_mixed = 0.7 * v_concepts_full + 0.3 * v_heads
    else:
        v_concepts_mixed = v_concepts_full
        
    # 4. Normalisation L2
    def l2_norm(v):
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    v_prompt = l2_norm(v_prompt)
    v_concepts_final = np.array([l2_norm(v) for v in v_concepts_mixed])
    
    # 5. Résolution NNLS
    weights, _ = nnls(v_concepts_final.T, v_prompt)
    
    # 6. Normalisation (Somme = 1)
    total = weights.sum()
    if total > 0:
        weights /= total
        
    return {c: float(w) for c, w in zip(concepts, weights)}

# --- Exemple d'utilisation ---
test_prompt = "Manufacturers of microfluidic diagnostic cartridges for rapid infectious disease detection"
test_concepts = ["manufacturers", "microfluidic cartridges", "disease detection", "rapid"]

print(f"Prompt: {test_prompt}")
print("-" * 30)

scores = compute_concept_importance_reconstruction(test_prompt, test_concepts, nlp)

for c, s in sorted(scores.items(), key=lambda x: x[1], reverse=True):
    print(f"{c}: {s:.4f}")
"""

new_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": new_code.splitlines(keepends=True)
}

notebook['cells'].append(new_cell)

with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1)

print("Notebook updated successfully with Reconstruction Method.")
