# Pondération de Concepts dans les Prompts

Ce projet explore les méthodes de pondération des concepts dans les prompts utilisés avec les modèles de langage. L'objectif est de comprendre comment la pondération des différents concepts influence les performances et les comportements des modèles d'IA.

## Structure du Projet

```
ponderation_concept/
├── src/                    # Code source principal
├── data/                   # Données d'entraînement/test
├── notebooks/              # Notebooks Jupyter d'expérimentation
├── experiments/            # Résultats d'expériences et configurations
├── docs/                   # Documentation supplémentaire
├── tests/                  # Tests unitaires
├── .gitignore             # Fichiers à ignorer par Git
└── README.md              # Ce fichier
```

## Installation

1. Cloner le repository :
```bash
git clone <url-du-repo>
cd ponderation_concept
```

2. Créer un environnement virtuel :
```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
```

3. Installer les dépendances :
```bash
pip install -r requirements.txt
```

## Utilisation

### Structure des dossiers

- **`src/`** : Contient le code source principal
  - `prompt_engineering.py` : Classes et fonctions pour la manipulation des prompts
  - `concept_weighting.py` : Algorithmes de pondération des concepts
  - `evaluation.py` : Métriques d'évaluation

- **`notebooks/`** : Notebooks d'expérimentation
  - `exploration_initiale.ipynb` : Analyse exploratoire
  - `experiences_ponderation.ipynb` : Tests des différentes méthodes

- **`experiments/`** : Stockage des résultats
  - `configs/` : Configurations d'expériences
  - `results/` : Résultats sauvegardés
  - `logs/` : Logs d'exécution

## Concepts Clés

### Pondération de Concepts
La pondération de concepts fait référence à l'attribution de poids différents aux différents éléments conceptuels dans un prompt. Cela peut influencer :
- L'attention du modèle sur certains aspects
- La génération de réponses plus ciblées
- L'équilibre entre différents objectifs

### Méthodes Explored
- Pondération statique (poids fixes)
- Pondération dynamique (basée sur le contexte)
- Pondération adaptative (apprentissage automatique)

## Contribution

1. Fork le projet
2. Créer une branche pour votre fonctionnalité (`git checkout -b feature/AmazingFeature`)
3. Commit vos changements (`git commit -m 'Add some AmazingFeature'`)
4. Push vers la branche (`git push origin feature/AmazingFeature`)
5. Ouvrir une Pull Request

## Tests

Exécuter les tests :
```bash
python -m pytest tests/
```

## Licence

Ce projet est sous licence MIT - voir le fichier LICENSE pour plus de détails.

## Contact

Pour toute question ou suggestion, n'hésitez pas à ouvrir une issue sur GitHub.
