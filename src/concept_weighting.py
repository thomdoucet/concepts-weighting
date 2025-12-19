"""
Module contenant les algorithmes de pondération des concepts.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from abc import ABC, abstractmethod


class WeightingStrategy(ABC):
    """Classe abstraite pour les stratégies de pondération."""

    @abstractmethod
    def compute_weights(self, concepts: Dict[str, float],
                       context: Optional[Dict] = None) -> Dict[str, float]:
        """
        Calcule les poids pour les concepts.

        Args:
            concepts: Dictionnaire concept -> poids initial
            context: Contexte additionnel (optionnel)

        Returns:
            Dictionnaire concept -> poids calculé
        """
        pass


class StaticWeighting(WeightingStrategy):
    """Stratégie de pondération statique (poids fixes)."""

    def compute_weights(self, concepts: Dict[str, float],
                       context: Optional[Dict] = None) -> Dict[str, float]:
        """Retourne les poids tels quels."""
        return concepts.copy()


class NormalizedWeighting(WeightingStrategy):
    """Stratégie de pondération normalisée (somme = 1)."""

    def compute_weights(self, concepts: Dict[str, float],
                       context: Optional[Dict] = None) -> Dict[str, float]:
        """Normalise les poids pour que leur somme fasse 1."""
        total = sum(concepts.values())
        if total == 0:
            return {concept: 1.0 / len(concepts) for concept in concepts}

        return {concept: weight / total for concept, weight in concepts.items()}


class ExponentialWeighting(WeightingStrategy):
    """Stratégie de pondération exponentielle."""

    def __init__(self, exponent: float = 2.0):
        """
        Initialise la stratégie exponentielle.

        Args:
            exponent: L'exposant à appliquer (défaut: 2.0)
        """
        self.exponent = exponent

    def compute_weights(self, concepts: Dict[str, float],
                       context: Optional[Dict] = None) -> Dict[str, float]:
        """Applique une transformation exponentielle aux poids."""
        return {concept: weight ** self.exponent
                for concept, weight in concepts.items()}


class AdaptiveWeighting(WeightingStrategy):
    """Stratégie de pondération adaptative basée sur les performances."""

    def __init__(self, learning_rate: float = 0.1):
        """
        Initialise la stratégie adaptative.

        Args:
            learning_rate: Taux d'apprentissage (défaut: 0.1)
        """
        self.learning_rate = learning_rate
        self.performance_history: Dict[str, List[float]] = {}

    def compute_weights(self, concepts: Dict[str, float],
                       context: Optional[Dict] = None) -> Dict[str, float]:
        """
        Ajuste les poids basé sur les performances passées.

        Args:
            concepts: Concepts avec leurs poids actuels
            context: Contexte contenant les métriques de performance

        Returns:
            Nouveaux poids ajustés
        """
        if context and "performance_scores" in context:
            return self._update_weights_with_performance(concepts, context)
        else:
            return concepts.copy()

    def _update_weights_with_performance(self, concepts: Dict[str, float],
                                       context: Dict) -> Dict[str, float]:
        """Met à jour les poids basé sur les scores de performance."""
        performance_scores = context["performance_scores"]

        # Initialiser l'historique si nécessaire
        for concept in concepts:
            if concept not in self.performance_history:
                self.performance_history[concept] = []

        # Ajouter les nouveaux scores à l'historique
        for concept, score in performance_scores.items():
            if concept in self.performance_history:
                self.performance_history[concept].append(score)

        # Calculer les nouveaux poids basé sur la moyenne des performances
        new_weights = {}
        for concept in concepts:
            if self.performance_history[concept]:
                avg_performance = np.mean(self.performance_history[concept])
                # Ajuster le poids en fonction de la performance
                adjustment = (avg_performance - 0.5) * self.learning_rate
                new_weights[concept] = max(0.1, concepts[concept] + adjustment)
            else:
                new_weights[concept] = concepts[concept]

        return new_weights


class ConceptWeighter:
    """Classe principale pour la pondération des concepts."""

    def __init__(self, strategy: WeightingStrategy):
        """
        Initialise le pondérateur avec une stratégie.

        Args:
            strategy: La stratégie de pondération à utiliser
        """
        self.strategy = strategy

    def weight_concepts(self, concepts: Dict[str, float],
                       context: Optional[Dict] = None) -> Dict[str, float]:
        """
        Pondère les concepts selon la stratégie définie.

        Args:
            concepts: Dictionnaire concept -> poids initial
            context: Contexte additionnel pour la pondération

        Returns:
            Dictionnaire concept -> poids pondéré
        """
        return self.strategy.compute_weights(concepts, context)

    def change_strategy(self, new_strategy: WeightingStrategy) -> None:
        """
        Change la stratégie de pondération.

        Args:
            new_strategy: La nouvelle stratégie à utiliser
        """
        self.strategy = new_strategy

    def get_available_strategies(self) -> List[str]:
        """Retourne la liste des stratégies disponibles."""
        return [
            "static",
            "normalized",
            "exponential",
            "adaptive"
        ]

    def create_strategy(self, strategy_name: str, **kwargs) -> WeightingStrategy:
        """
        Crée une stratégie par son nom.

        Args:
            strategy_name: Nom de la stratégie
            **kwargs: Paramètres pour la stratégie

        Returns:
            L'instance de la stratégie

        Raises:
            ValueError: Si la stratégie n'existe pas
        """
        if strategy_name == "static":
            return StaticWeighting()
        elif strategy_name == "normalized":
            return NormalizedWeighting()
        elif strategy_name == "exponential":
            return ExponentialWeighting(**kwargs)
        elif strategy_name == "adaptive":
            return AdaptiveWeighting(**kwargs)
        else:
            raise ValueError(f"Stratégie inconnue: {strategy_name}")
