# Investigation des Méthodes de Pondération

Ce dossier contient les outils pour analyser et déboguer les méthodes de pondération de concepts.

## Fichiers créés

### 1. `utils_ponderations.py`
Module Python contenant toutes les fonctions de pondération extraites du notebook :

**Fonctions d'embedding:**
- `get_embedding()` - Embedding d'un texte unique
- `get_embeddings_batch()` - Embedding par batch (plus rapide)
- `mask_concept()` - Masquage de concepts

**Méthodes de pondération:**
- `rarity_softmax_for_list()` - Rareté basée sur le corpus SATT
- `rarity_wordfreq_for_list()` - Rareté basée sur Wordfreq
- `compute_concept_importance()` - Shapley Light
- `compute_concept_importance_replacement()` - Replacement (Shapley amélioré)
- `compute_concept_importance_reconstruction()` - Reconstruction (NNLS)

### 2. `investigate_hollow_core.py`
Script d'investigation pour analyser les requêtes problématiques.

**Fonctionnalités:**
- Analyse détaillée des scores pour chaque méthode
- Classification des concepts (Principaux, Secondaires, Neutres)
- Calcul des moyennes et ratios
- Diagnostic des échecs

### 3. `evaluate_methods_performance_fixed.py`
Version corrigée de la fonction `evaluate_methods_performance` avec :
- Calcul cohérent des moyennes
- Tracking des requêtes en échec
- Statistiques détaillées (N pour chaque catégorie)

## Utilisation

### Investigation d'une requête spécifique

```python
# 1. Modifier investigate_hollow_core.py avec vos données
test_data = {
    "concepts": ["concept1", "concept2", "concept3"],
    "concepts_principaux": ["concept1"],
    "concepts_secondaires": ["concept2"]
}

# 2. Lancer le script
python investigate_hollow_core.py
```

### Utilisation dans un notebook

```python
from utils_ponderations import (
    rarity_softmax_for_list,
    compute_concept_importance,
    # ... autres fonctions
)
import json
import spacy

# Charger les données
with open("freqs_lemmas.json", "r") as f:
    freqs = json.load(f)

nlp = spacy.load("en_core_web_sm")

# Utiliser les méthodes
query = "Hollow-core optical fibers for high-power transmission"
concepts = ["hollow-core optical fibers", "high-power transmission"]

scores_rarity = rarity_softmax_for_list(concepts, freqs, nlp=nlp, alpha=1.0)
scores_shapley = compute_concept_importance(query, concepts, normalization="l1")

print(scores_rarity)
print(scores_shapley)
```

### Utilisation de la fonction d'évaluation corrigée

```python
from evaluate_methods_performance_fixed import evaluate_methods_performance

# Vos données
data_dict = {...}  # Format: {query: {concepts, concepts_principaux, concepts_secondaires}}
methods = ["Reconstruction", "Wordfreq", "Replacement", "Rarity", "Shapley Light"]

# Évaluation
results_df, failures_by_method = evaluate_methods_performance(
    data_dict=data_dict,
    methods=methods,
    freqs=freqs,
    nlp=nlp
)

# Affichage
print(results_df)

# Voir les échecs pour une méthode
print(f"Échecs pour Rarity: {failures_by_method['Rarity']}")
```

## Dépendances

```bash
pip install numpy scipy spacy wordfreq requests pandas tqdm
python -m spacy download en_core_web_sm
```

## Fichiers de données requis

- `freqs_lemmas.json` - Fréquences des lemmes du corpus SATT
- `data_dict.json` (optionnel) - Dictionnaire des requêtes avec concepts

## Notes

1. **Configuration de l'embedder**: Le port est configuré à 2222 par défaut dans `utils_ponderations.py`. Modifiez `PORT_EMBEDDER` si nécessaire.

2. **Données de test**: Le script `investigate_hollow_core.py` utilise des données de test par défaut. Pour analyser vos vraies données, chargez-les depuis `data_dict.json`.

3. **Correction du bug**: La fonction `evaluate_methods_performance_fixed.py` corrige le problème de calcul des moyennes. Les moyennes sont maintenant calculées de manière cohérente pour tous les concepts, indépendamment de la présence de principaux ET secondaires.

## Exemple de sortie

```
================================================================================
ANALYSE DE LA REQUÊTE: Hollow-core optical fibers for high-power transmission
================================================================================

📋 Concepts:
   - Principaux: ['hollow-core optical fibers']
   - Secondaires: ['high-power transmission']
   - Neutres: ['optical', 'fibers']

🔍 Méthode: Rarity
--------------------------------------------------------------------------------
   🟢 PRINCIPAL         | hollow-core optical fibers               | 0.450000
   🔴 SECONDAIRE        | high-power transmission                  | 0.350000
   🟡 NEUTRE            | optical                                  | 0.120000
   🟡 NEUTRE            | fibers                                   | 0.080000

   📈 Moyenne Principaux: 0.450000
   📉 Moyenne Secondaires: 0.350000
   📊 Moyenne Neutres: 0.100000

   ⚖️  Ratio P/S: 1.2857
   ✅ SUCCÈS: Moyenne Principaux > Moyenne Secondaires
```
