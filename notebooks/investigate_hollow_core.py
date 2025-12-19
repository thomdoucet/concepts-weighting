"""
Script d'investigation pour "Hollow-core optical fibers for high-power transmission"
Utilise les vraies données extraites du notebook.
"""

import json
import numpy as np
import pandas as pd
import spacy
import sys
import os

# Ajouter le répertoire courant au path pour importer utils_ponderations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils_ponderations import (
    rarity_softmax_for_list,
    rarity_wordfreq_for_list,
    compute_concept_importance,
    compute_concept_importance_replacement,
    compute_concept_importance_reconstruction
)


# =============================================================================
# DONNÉES RÉELLES
# =============================================================================

QUERY = "Hollow-core optical fibers for high-power transmission"

# Données extraites du notebook
REAL_DATA = {
    "concepts": [
        "hollow-core optical fibers",  # PLURIEL
        "high-power transmission"
    ],
    "concepts_principaux": [
        "hollow-core optical fiber"  # SINGULIER ⚠️
    ],
    "concepts_secondaires": [
        "high-power transmission"
    ]
}

print("⚠️  ATTENTION: Incohérence détectée!")
print(f"   Concepts: {REAL_DATA['concepts']}")
print(f"   Principaux: {REAL_DATA['concepts_principaux']}")
print(f"   → 'hollow-core optical fibers' (pluriel) vs 'hollow-core optical fiber' (singulier)")
print()


# =============================================================================
# FONCTIONS D'ANALYSE
# =============================================================================

def display_scores(scores: dict, principaux: list, secondaires: list, neutres: list, method_name: str):
    """
    Affiche les scores de manière organisée avec classification.
    """
    print(f"\n🔍 Méthode: {method_name}")
    print("-" * 80)
    
    # Tri par score décroissant
    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    for concept, score in sorted_scores:
        if concept in principaux:
            label = "🟢 PRINCIPAL"
        elif concept in secondaires:
            label = "🔴 SECONDAIRE"
        elif concept in neutres:
            label = "🟡 NEUTRE"
        else:
            label = "⚪ INCONNU"
        
        print(f"   {label:20s} | {concept:40s} | {score:.6f}")
    
    # Calcul des moyennes
    vals_p = [scores.get(c, 0.0) for c in principaux]
    vals_s = [scores.get(c, 0.0) for c in secondaires]
    vals_n = [scores.get(c, 0.0) for c in neutres]
    
    if vals_p:
        avg_p = np.mean(vals_p)
        print(f"\n   📈 Moyenne Principaux: {avg_p:.6f}")
    else:
        avg_p = 0.0
        print(f"\n   📈 Moyenne Principaux: N/A (aucun concept principal trouvé dans les scores)")
    
    if vals_s:
        avg_s = np.mean(vals_s)
        print(f"   📉 Moyenne Secondaires: {avg_s:.6f}")
    else:
        avg_s = 0.0
    
    if vals_n:
        avg_n = np.mean(vals_n)
        print(f"   📊 Moyenne Neutres: {avg_n:.6f}")
    
    if vals_p and vals_s:
        ratio = avg_p / avg_s if avg_s > 0 else float('inf')
        print(f"\n   ⚖️  Ratio P/S: {ratio:.4f}")
        if avg_s > avg_p:
            print(f"   ❌ ÉCHEC: Moyenne Secondaires ({avg_s:.6f}) > Moyenne Principaux ({avg_p:.6f})")
        else:
            print(f"   ✅ SUCCÈS: Moyenne Principaux ({avg_p:.6f}) > Moyenne Secondaires ({avg_s:.6f})")
    elif not vals_p:
        print(f"\n   ⚠️  PROBLÈME: Aucun concept principal trouvé dans les scores!")
        print(f"       Cela explique pourquoi la requête est marquée en échec.")


def analyze_query_detailed(query: str, data: dict, freqs: dict, nlp):
    """
    Analyse détaillée avec diagnostic du problème.
    """
    concepts = data["concepts"]
    principaux = data["concepts_principaux"]
    secondaires = data["concepts_secondaires"]
    neutres = [c for c in concepts if c not in principaux and c not in secondaires]
    
    print("=" * 80)
    print(f"ANALYSE DE LA REQUÊTE: {query}")
    print("=" * 80)
    print(f"\n📋 Concepts:")
    print(f"   - Concepts (dans les scores): {concepts}")
    print(f"   - Principaux (pour l'évaluation): {principaux}")
    print(f"   - Secondaires (pour l'évaluation): {secondaires}")
    print(f"   - Neutres: {neutres}")
    
    # DIAGNOSTIC
    print("\n" + "=" * 80)
    print("🔬 DIAGNOSTIC DU PROBLÈME")
    print("=" * 80)
    
    # Vérifier si les principaux sont dans les concepts
    principaux_in_concepts = [p for p in principaux if p in concepts]
    principaux_not_in_concepts = [p for p in principaux if p not in concepts]
    
    if principaux_not_in_concepts:
        print(f"\n❌ PROBLÈME IDENTIFIÉ:")
        print(f"   Les concepts principaux suivants ne sont PAS dans la liste des concepts:")
        for p in principaux_not_in_concepts:
            print(f"      - '{p}'")
        print(f"\n   Concepts disponibles: {concepts}")
        print(f"\n💡 EXPLICATION:")
        print(f"   Quand evaluate_methods_performance calcule la moyenne des principaux,")
        print(f"   elle cherche les scores pour '{principaux[0]}' mais les méthodes")
        print(f"   ont calculé des scores pour '{concepts[0]}'.")
        print(f"   Résultat: scores.get('{principaux[0]}', 0.0) = 0.0")
        print(f"   → La moyenne des principaux est 0.0")
        print(f"   → La moyenne des secondaires est > 0.0")
        print(f"   → Échec détecté!")
    else:
        print(f"\n✅ Tous les concepts principaux sont dans la liste des concepts.")
    
    print("\n" + "=" * 80)
    print("📊 ANALYSE DES SCORES PAR MÉTHODE")
    print("=" * 80)
    
    # Résultats par méthode
    results = {}
    
    # 1. Rarity
    scores_rarity = rarity_softmax_for_list(concepts, freqs, nlp=nlp, alpha=1.0)
    results["Rarity"] = scores_rarity
    display_scores(scores_rarity, principaux, secondaires, neutres, "Rarity")
    
    # 2. Wordfreq
    scores_wordfreq = rarity_wordfreq_for_list(concepts, lang="en", alpha=1.0)
    results["Wordfreq"] = scores_wordfreq
    display_scores(scores_wordfreq, principaux, secondaires, neutres, "Wordfreq")
    
    # 3. Shapley Light
    scores_shapley = compute_concept_importance(query, concepts, mask_token="[MASK]", normalization="l1")
    results["Shapley Light"] = scores_shapley
    display_scores(scores_shapley, principaux, secondaires, neutres, "Shapley Light")
    
    # 4. Replacement
    scores_replacement = compute_concept_importance_replacement(query, concepts, nlp=nlp, normalization="l1")
    results["Replacement"] = scores_replacement
    display_scores(scores_replacement, principaux, secondaires, neutres, "Replacement")
    
    # 5. Reconstruction
    scores_reconstruction = compute_concept_importance_reconstruction(query, concepts, nlp=nlp, use_head_enhancement=False)
    results["Reconstruction"] = scores_reconstruction
    display_scores(scores_reconstruction, principaux, secondaires, neutres, "Reconstruction")
    
    # Tableau récapitulatif
    print("\n" + "=" * 80)
    print("📊 TABLEAU RÉCAPITULATIF")
    print("=" * 80)
    
    comparison_data = []
    for method, scores in results.items():
        vals_p = [scores.get(c, 0.0) for c in principaux]
        vals_s = [scores.get(c, 0.0) for c in secondaires]
        
        avg_p = np.mean(vals_p) if vals_p else 0.0
        avg_s = np.mean(vals_s) if vals_s else 0.0
        
        ratio = avg_p / avg_s if avg_s > 0 else float('inf')
        is_failure = avg_s > avg_p
        
        comparison_data.append({
            "Méthode": method,
            "Moy Principaux": round(avg_p, 6),
            "Moy Secondaires": round(avg_s, 6),
            "Ratio P/S": round(ratio, 4) if ratio != float('inf') else "∞",
            "Échec?": "❌ OUI" if is_failure else "✅ NON"
        })
    
    df = pd.DataFrame(comparison_data)
    print("\n" + df.to_string(index=False))
    
    # Conclusion
    print("\n" + "=" * 80)
    print("💡 CONCLUSION")
    print("=" * 80)
    
    if principaux_not_in_concepts:
        print(f"\n🎯 Le problème est une INCOHÉRENCE dans les données:")
        print(f"   - Concepts: {concepts}")
        print(f"   - Principaux: {principaux}")
        print(f"\n   Solution: Corriger les données pour que les concepts principaux")
        print(f"   correspondent exactement aux concepts dans la liste.")
        print(f"\n   Exemple de correction:")
        print(f"   'concepts_principaux': ['hollow-core optical fibers']  # avec 's'")
    else:
        print(f"\n✅ Les données sont cohérentes. Le problème vient d'ailleurs.")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n🚀 Investigation: Hollow-core optical fibers for high-power transmission")
    print("=" * 80)
    
    # Chargement des données
    print("\n📂 Chargement des données...")
    
    freqs_path = "freqs_lemmas.json"
    if not os.path.exists(freqs_path):
        print(f"❌ Erreur: {freqs_path} introuvable!")
        print(f"   Assurez-vous d'être dans le bon répertoire.")
        return
    
    with open(freqs_path, "r", encoding="utf-8") as f:
        freqs = json.load(f)
    print(f"   ✅ Fréquences chargées: {len(freqs)} lemmes")
    
    # Chargement du modèle spaCy
    print("\n🧠 Chargement du modèle spaCy...")
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "textcat"])
    print("   ✅ Modèle chargé")
    
    # Analyse
    analyze_query_detailed(QUERY, REAL_DATA, freqs, nlp)
    
    print("\n" + "=" * 80)
    print("✅ Investigation terminée!")
    print("=" * 80)


if __name__ == "__main__":
    main()
