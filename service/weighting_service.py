import json
import os
import numpy as np
from typing import Dict, List
from ponderation_concept.config.settings import FREQS_PATH
from ponderation_concept.service.utils.nlp import get_nlp
from ponderation_concept.service.methods.rarity import rarity_hybrid_for_list, rarity_wordfreq_for_list
from ponderation_concept.service.methods.shapley import compute_concept_importance_shapley, compute_concept_importance_replacement
from ponderation_concept.service.methods.reconstruction import compute_concept_importance_reconstruction

class WeightingService:
    def __init__(self):
        self.freqs = {}
        self.nlp = get_nlp()
        self.load_frequencies()

    def load_frequencies(self):
        if os.path.exists(FREQS_PATH):
            print(f"Loading frequencies from {FREQS_PATH}...")
            with open(FREQS_PATH, "r", encoding="utf-8") as f:
                self.freqs = json.load(f)
        else:
            print(f"WARNING: Frequencies file not found at {FREQS_PATH}. Hybrid Rarity will fail.")
            self.freqs = {}

    def compute_aggregated_importance(
        self,
        prompt: str,
        concepts: List[str],
        config: Dict
    ) -> Dict[str, float]:
        """
        Aggregates scores from multiple methods via weighted average.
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
                
                # Accumulate
                if scores:
                    for c in concepts:
                        weighted_sum_scores[c] += scores.get(c, 0.0) * weight
                    total_weight_applied += weight
                    
            except Exception as e:
                print(f"Warning: Method {method_name} failed: {e}")
                pass

        # Final Normalization
        final_scores = {}
        if total_weight_applied > 0:
            for c in concepts:
                final_scores[c] = weighted_sum_scores[c] / total_weight_applied
        else:
            # Fallback to uniform distribution
            val = 1.0 / len(concepts) if concepts else 0.0
            final_scores = {c: val for c in concepts}
            
        return final_scores

# Singleton instance
_service = None

def get_weighting_service():
    global _service
    if _service is None:
        _service = WeightingService()
    return _service
