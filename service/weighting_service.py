import json
import os
import numpy as np
import logging
from typing import Dict, List
from concept_weighting.config.settings import FREQS_PATH
from concept_weighting.service.utils.nlp import get_nlp
from concept_weighting.service.utils.embeddings import EmbeddingError
from concept_weighting.service.methods.rarity import rarity_hybrid_for_list, rarity_wordfreq_for_list
from concept_weighting.service.methods.shapley import compute_concept_importance_shapley, compute_concept_importance_replacement
from concept_weighting.service.methods.reconstruction import compute_concept_importance_reconstruction

logger = logging.getLogger(__name__)

class WeightingService:
    """
    Service responsible for computing concept weights using various methods.
    It manages resources like NLP models and frequency dictionaries.
    """
    def __init__(self):
        self.freqs = {}
        self.nlp = get_nlp()
        self.load_frequencies()

    def load_frequencies(self):
        """
        Loads word frequencies from the JSON file specified in settings.
        """
        if os.path.exists(FREQS_PATH):
            logger.info(f"Loading frequencies from {FREQS_PATH}...")
            with open(FREQS_PATH, "r", encoding="utf-8") as f:
                self.freqs = json.load(f)
        else:
            logger.warning(f"Frequencies file not found at {FREQS_PATH}. Hybrid Rarity will fail.")
            self.freqs = {}

    def compute_aggregated_importance(
        self,
        prompt: str,
        concepts: List[str],
        config: Dict
    ) -> Dict[str, float]:
        """
        Aggregates scores from multiple weighting methods via a weighted average.
        
        Args:
            prompt (str): The full text prompt.
            concepts (List[str]): The list of concepts to weight.
            config (Dict): Configuration dictionary specifying which methods to use and their parameters.
            
        Returns:
            Dict[str, float]: A dictionary mapping each concept to its aggregated importance score.
        """
        weighted_sum_scores = {c: 0.0 for c in concepts}
        total_weight_applied = 0.0
        
        for method_name, method_config in config.items():
            if not method_config.get("active", False):
                continue
                
            weight = method_config.get("weight", 1.0)
            params = method_config.get("params", {})
            
            scores = {}
            try:
                # Dispatch to the appropriate method
                if method_name == "Hybrid Rarity":
                    scores = rarity_hybrid_for_list(concepts, self.freqs, nlp=self.nlp, **params)
                elif method_name == "Wordfreq":
                    scores = rarity_wordfreq_for_list(concepts, **params)
                elif method_name == "Shapley Light":
                    scores = compute_concept_importance_shapley(prompt, concepts, **params)
                elif method_name == "Replacement":
                    scores = compute_concept_importance_replacement(prompt, concepts, nlp=self.nlp, **params)
                elif method_name == "Reconstruction":
                    scores = compute_concept_importance_reconstruction(prompt, concepts, nlp=self.nlp, **params)
                
                # Accumulate weighted scores
                if scores:
                    for c in concepts:
                        weighted_sum_scores[c] += scores.get(c, 0.0) * weight
                    total_weight_applied += weight
            
            except EmbeddingError as e:
                logger.warning(f"Method {method_name} failed due to embedding error: {e}. Skipping this method.")
                pass
            except Exception as e:
                logger.error(f"Unexpected error in method {method_name}: {e}", exc_info=True)
                pass

        # Final Normalization
        final_scores = {}
        if total_weight_applied > 0:
            for c in concepts:
                final_scores[c] = weighted_sum_scores[c] / total_weight_applied
        else:
            # Fallback to uniform distribution if no method succeeded or all weights were 0
            logger.warning("No method succeeded or total weight is 0. Returning uniform distribution.")
            val = 1.0 / len(concepts) if concepts else 0.0
            final_scores = {c: val for c in concepts}
            
        return final_scores

# Singleton instance
_service = None

def get_weighting_service():
    """
    Returns a singleton instance of WeightingService.
    """
    global _service
    if _service is None:
        _service = WeightingService()
    return _service
