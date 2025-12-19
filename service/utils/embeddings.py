import requests
import numpy as np
from typing import List
from ponderation_concept.config.settings import EMBEDDER_URL, EMBEDDER_SIZE

def get_embedding(text: str, instruction: str = "Represent the sentence for semantic similarity:", embedder_size: int = EMBEDDER_SIZE) -> np.ndarray:
    """
    Calls the Instructor embedder API for a single text.
    """
    payload = {
        "inputs": [text],
        "instruction": instruction
    }
    try:
        response = requests.post(EMBEDDER_URL, json=payload)
        response.raise_for_status()
        return np.array(response.json()[0])
    except Exception as e:
        print(f"Error calling embedder: {e}")
        return np.zeros(embedder_size)

def get_embeddings_batch(texts: List[str], instruction: str = "Represent the semantic meaning:", embedder_size: int = EMBEDDER_SIZE) -> np.ndarray:
    """
    Retrieves embeddings for a LIST of texts in a single API call.
    """
    if not texts:
        return np.array([])
        
    payload = {
        "inputs": texts,
        "instruction": instruction
    }
    try:
        response = requests.post(EMBEDDER_URL, json=payload)
        response.raise_for_status()
        return np.array(response.json())
    except Exception as e:
        print(f"Error calling embedder batch: {e}")
        return np.zeros((len(texts), embedder_size))
