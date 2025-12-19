"""
Module pour l'évaluation des prompts pondérés.
"""

from typing import Dict, List, Optional, Union, Any
import numpy as np
from abc import ABC, abstractmethod


class Metric(ABC):
    """Classe abstraite pour les métriques d'évaluation."""

    @abstractmethod
    def compute(self, prediction: Any, reference: Any = None) -> float:
        """
        Calcule la métrique.

        Args:
            prediction: La prédiction du modèle
            reference: La référence (optionnel)

        Returns:
            Score de la métrique
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Nom de la métrique."""
        pass


class CoherenceMetric(Metric):
    """Métrique de cohérence du texte généré."""

    @property
    def name(self) -> str:
        return "coherence"

    def compute(self, prediction: str, reference: Optional[str] = None) -> float:
        """
        Calcule la cohérence du texte.

        Pour l'instant, retourne un score basé sur la longueur et la diversité lexicale.
        TODO: Implémenter une vraie mesure de cohérence.
        """
        if not prediction:
            return 0.0

        # Score simple basé sur la diversité lexicale
        words = prediction.lower().split()
        unique_words = set(words)
        diversity_score = len(unique_words) / len(words) if words else 0

        # Bonus pour la longueur appropriée
        length_score = min(1.0, len(words) / 50.0)

        return (diversity_score + length_score) / 2.0


class RelevanceMetric(Metric):
    """Métrique de pertinence par rapport aux concepts pondérés."""

    def __init__(self, target_concepts: List[str]):
        """
        Initialise la métrique de pertinence.

        Args:
            target_concepts: Liste des concepts cibles
        """
        self.target_concepts = [c.lower() for c in target_concepts]

    @property
    def name(self) -> str:
        return "relevance"

    def compute(self, prediction: str, reference: Optional[Dict] = None) -> float:
        """
        Calcule la pertinence par rapport aux concepts cibles.

        Args:
            prediction: Le texte généré
            reference: Dictionnaire contenant les poids des concepts
        """
        if not prediction or not reference:
            return 0.0

        prediction_lower = prediction.lower()
        concept_scores = []

        for concept in self.target_concepts:
            # Compter les occurrences du concept
            count = prediction_lower.count(concept)
            weight = reference.get(concept, 1.0)
            concept_scores.append(min(1.0, count * weight))

        return np.mean(concept_scores) if concept_scores else 0.0


class CreativityMetric(Metric):
    """Métrique de créativité du texte généré."""

    @property
    def name(self) -> str:
        return "creativity"

    def compute(self, prediction: str, reference: Optional[str] = None) -> float:
        """
        Calcule la créativité du texte.

        TODO: Implémenter une vraie mesure de créativité.
        Pour l'instant, score basé sur l'uniqueité des phrases.
        """
        if not prediction:
            return 0.0

        # Diviser en phrases (simple)
        sentences = [s.strip() for s in prediction.split('.') if s.strip()]
        if len(sentences) < 2:
            return 0.5

        # Calculer la similarité moyenne entre les phrases
        unique_sentences = set(sentences)
        uniqueness_score = len(unique_sentences) / len(sentences)

        return uniqueness_score


class PromptEvaluator:
    """Classe principale pour l'évaluation des prompts."""

    def __init__(self):
        """Initialise l'évaluateur avec les métriques par défaut."""
        self.metrics: Dict[str, Metric] = {}
        self.add_default_metrics()

    def add_default_metrics(self):
        """Ajoute les métriques par défaut."""
        self.add_metric(CoherenceMetric())
        self.add_metric(CreativityMetric())

    def add_metric(self, metric: Metric) -> None:
        """
        Ajoute une métrique à l'évaluateur.

        Args:
            metric: L'instance de métrique à ajouter
        """
        self.metrics[metric.name] = metric

    def add_relevance_metric(self, concepts: List[str]) -> None:
        """
        Ajoute une métrique de pertinence pour des concepts spécifiques.

        Args:
            concepts: Liste des concepts à évaluer
        """
        relevance_metric = RelevanceMetric(concepts)
        self.add_metric(relevance_metric)

    def evaluate(self, prediction: Any, reference: Any = None,
                metrics: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Évalue une prédiction avec les métriques spécifiées.

        Args:
            prediction: La prédiction à évaluer
            reference: La référence pour l'évaluation
            metrics: Liste des métriques à utiliser (toutes par défaut)

        Returns:
            Dictionnaire métrique -> score
        """
        if metrics is None:
            metrics = list(self.metrics.keys())

        results = {}
        for metric_name in metrics:
            if metric_name in self.metrics:
                score = self.metrics[metric_name].compute(prediction, reference)
                results[metric_name] = score

        return results

    def evaluate_multiple(self, predictions: List[Any],
                         references: Optional[List[Any]] = None,
                         metrics: Optional[List[str]] = None) -> Dict[str, List[float]]:
        """
        Évalue plusieurs prédictions.

        Args:
            predictions: Liste des prédictions
            references: Liste des références (optionnel)
            metrics: Liste des métriques à utiliser

        Returns:
            Dictionnaire métrique -> liste de scores
        """
        if references is None:
            references = [None] * len(predictions)

        results = {metric: [] for metric in (metrics or self.metrics.keys())}

        for pred, ref in zip(predictions, references):
            eval_results = self.evaluate(pred, ref, metrics)
            for metric, score in eval_results.items():
                results[metric].append(score)

        return results

    def get_average_scores(self, predictions: List[Any],
                          references: Optional[List[Any]] = None,
                          metrics: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Calcule les scores moyens pour plusieurs prédictions.

        Args:
            predictions: Liste des prédictions
            references: Liste des références
            metrics: Liste des métriques

        Returns:
            Dictionnaire métrique -> score moyen
        """
        multi_results = self.evaluate_multiple(predictions, references, metrics)
        return {metric: np.mean(scores) for metric, scores in multi_results.items()}

    def compare_weightings(self, predictions_dict: Dict[str, List[Any]],
                          references: Optional[List[Any]] = None,
                          metrics: Optional[List[str]] = None) -> Dict[str, Dict[str, float]]:
        """
        Compare différentes stratégies de pondération.

        Args:
            predictions_dict: Dictionnaire méthode -> liste de prédictions
            references: Liste des références
            metrics: Liste des métriques

        Returns:
            Dictionnaire méthode -> {métrique -> score moyen}
        """
        results = {}

        for method, predictions in predictions_dict.items():
            avg_scores = self.get_average_scores(predictions, references, metrics)
            results[method] = avg_scores

        return results
