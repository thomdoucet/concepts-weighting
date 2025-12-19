# Documentation - Pondération de Concepts

Cette documentation détaille les méthodes et algorithmes implémentés pour la pondération des concepts dans les prompts.

## Architecture

Le projet est organisé autour de trois modules principaux :

### 1. `prompt_engineering.py`
Contient les classes pour la manipulation des prompts :
- `Prompt` : Représentation d'un prompt avec ses concepts pondérés
- `PromptEngineer` : Outils d'ingénierie avancée des prompts

### 2. `concept_weighting.py`
Implémente les différentes stratégies de pondération :
- `StaticWeighting` : Poids fixes
- `NormalizedWeighting` : Poids normalisés (somme = 1)
- `ExponentialWeighting` : Pondération exponentielle
- `AdaptiveWeighting` : Pondération adaptative basée sur les performances

### 3. `evaluation.py`
Fournit les métriques d'évaluation :
- `CoherenceMetric` : Cohérence du texte généré
- `RelevanceMetric` : Pertinence par rapport aux concepts
- `CreativityMetric` : Créativité du contenu

## Utilisation Basique

```python
from src.prompt_engineering import Prompt, PromptEngineer
from src.concept_weighting import ConceptWeighter, NormalizedWeighting
from src.evaluation import PromptEvaluator

# Créer un prompt
engineer = PromptEngineer()
prompt = engineer.create_prompt("Créer une histoire sur l'IA et la créativité")

# Ajouter des concepts avec leurs poids
prompt.add_concept("IA", 2.0)
prompt.add_concept("créativité", 1.5)
prompt.add_concept("histoire", 1.0)

# Appliquer une pondération
weighter = ConceptWeighter(NormalizedWeighting())
weighted_concepts = weighter.weight_concepts(prompt.concepts)

# Évaluer (simulation)
evaluator = PromptEvaluator()
evaluator.add_relevance_metric(list(weighted_concepts.keys()))
# scores = evaluator.evaluate(generated_text, weighted_concepts)
```

## Méthodes de Pondération

### Pondération Statique
Les poids sont utilisés tels quels, sans modification.

### Pondération Normalisée
Les poids sont normalisés pour que leur somme égale 1.

### Pondération Exponentielle
Les poids sont élevés à une puissance (par défaut 2.0), amplifiant les différences.

### Pondération Adaptative
Les poids sont ajustés dynamiquement basé sur les performances passées du modèle.

## Métriques d'Évaluation

### Cohérence
Mesure la cohérence interne du texte généré, basée sur la diversité lexicale et la longueur appropriée.

### Pertinence
Évalue dans quelle mesure le texte généré couvre les concepts souhaités, pondérés par leur importance.

### Créativité
Mesure l'originalité du contenu généré, basée sur l'unicité des expressions.

## Développement

### Ajouter une Nouvelle Stratégie de Pondération

1. Créer une classe héritant de `WeightingStrategy`
2. Implémenter la méthode `compute_weights`
3. L'ajouter à `ConceptWeighter.create_strategy`

### Ajouter une Nouvelle Métrique

1. Créer une classe héritant de `Metric`
2. Implémenter `compute` et `name`
3. L'ajouter à `PromptEvaluator`

## Expérimentation

Les expériences sont stockées dans le dossier `experiments/` avec :
- `configs/` : Configurations des expériences
- `results/` : Résultats sauvegardés
- `logs/` : Logs d'exécution

Voir les notebooks dans `notebooks/` pour des exemples d'utilisation.
