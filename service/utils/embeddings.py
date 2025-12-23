import requests
import numpy as np
import logging
from typing import List
from concept_weighting.config.settings import EMBEDDER_URL, EMBEDDER_SIZE

logger = logging.getLogger(__name__)

class EmbeddingError(Exception):
    """Custom exception raised when embedding service fails."""
    pass

def get_embedding(text: str, instruction: str = "Represent the sentence for semantic similarity:", embedder_size: int = EMBEDDER_SIZE) -> np.ndarray:
    """
    Calls the Instructor embedder API for a single text.

    Args:
        text (str): The text to embed.
        instruction (str): The instruction for the embedding model.
        embedder_size (int): The expected size of the embedding vector.

    Returns:
        np.ndarray: The embedding vector.

    Raises:
        EmbeddingError: If the API call fails or returns an error status.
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
        logger.error(f"Error calling embedder for text '{text[:30]}...': {e}")
        raise EmbeddingError(f"Failed to get embedding: {e}")

def get_embeddings_batch(texts: List[str], instruction: str = "Represent the semantic meaning:", embedder_size: int = EMBEDDER_SIZE) -> np.ndarray:
    """
    Retrieves embeddings for a LIST of texts in a single API call.

    Args:
        texts (List[str]): List of texts to embed.
        instruction (str): The instruction for the embedding model.
        embedder_size (int): The expected size of the embedding vector.

    Returns:
        np.ndarray: A matrix of embeddings (shape: [n_texts, embedder_size]).

    Raises:
        EmbeddingError: If the API call fails or returns an error status.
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
        logger.error(f"Error calling embedder batch for {len(texts)} texts: {e}")
        raise EmbeddingError(f"Failed to get batch embeddings: {e}")
