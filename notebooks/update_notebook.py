import json
import os

notebook_path = '/home/tdoucet/ponderation_concept/notebooks/words_rarity.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    notebook = json.load(f)

new_code = r"""# --------------------------
# Visualisation Comparative
# --------------------------

import pandas as pd
import IPython.display

def compare_concept_importance_methods(
    prompt: str,
    concepts: List[str],
    freqs: Dict[str, float],
    methods: List[str] = None,
    nlp = None
):
    """
    Compare les résultats de différentes méthodes de pondération de concepts.
    
    Args:
        prompt: La requête ou phrase complète.
        concepts: Liste des concepts à évaluer.
        freqs: Dictionnaire de fréquences pour la méthode Rarity.
        methods: Liste des méthodes à tester. Par défaut: ["Rarity", "Shapley Light", "CCE", "CIE", "CCE Scen 3"].
        nlp: Modèle spaCy pour la lemmatisation (utilisé par Rarity).
    """
    
    # 1. Définition des méthodes disponibles
    if methods is None:
        methods = ["Rarity", "Shapley Light", "CCE", "CIE", "CCE Scen 3"]
        
    results = {}
    
    print(f"Prompt: {prompt}\n")
    
    # 2. Exécution des méthodes demandées
    # Rarity Softmax
    if "Rarity" in methods:
        # Note: rarity_softmax_for_list renvoie un dict {concept: score}
        res = rarity_softmax_for_list(concepts, freqs, nlp=nlp, alpha=1.0)
        results["Rarity"] = res
        
    # Shapley Light (Embedding Sensitivity)
    if "Shapley Light" in methods:
        res = compute_concept_importance(prompt, concepts, mask_token="", normalization="l1")
        results["Shapley Light"] = res

    # CCE (Contextual Concept Embedding)
    if "CCE" in methods:
        res = compute_concept_importance_cce(prompt, concepts, normalization="l1")
        results["CCE"] = res
        
    # CIE (Comparative Instruction Embedding)
    if "CIE" in methods:
        res = compute_concept_importance_cie(prompt, concepts, normalization="l1")
        results["CIE"] = res
        
    # CCE Scenario 3
    if "CCE Scen 3" in methods:
        res = compute_concept_importance_scenario3(prompt, concepts, normalization="l1")
        results["CCE Scen 3"] = res

    # 3. Construction du DataFrame
    df = pd.DataFrame(results, index=concepts)
    
    # Remplacer les NaN par 0 si une méthode a échoué ou n'a pas renvoyé de score pour un concept
    df = df.fillna(0.0)

    # 4. Affichage avec Heatmap (Rouge -> Vert)
    # axis=0 applique le dégradé par colonne (comparaison des concepts pour une même méthode)
    styled_df = df.style.background_gradient(cmap='RdYlGn', axis=0).format("{:.4f}")
    
    return styled_df

# Exemple d'utilisation
test_prompt = "Manufacturers of microfluidic diagnostic cartridges for rapid infectious disease detection"
test_concepts = ["manufacturers", "microfluidic cartridges", "disease detection", "rapid"]

# Assurez-vous que 'freqs' est chargé (il devrait l'être si vous avez exécuté les cellules précédentes)
# Sinon: freqs = load_frequencies("freqs_lemmas.json")

compare_concept_importance_methods(test_prompt, test_concepts, freqs, nlp=nlp)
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

print("Notebook updated successfully.")
