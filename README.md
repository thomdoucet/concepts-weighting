# Concept Weighting API

This project provides a FastAPI-based service to compute the importance weights of concepts within a text prompt. It aggregates results from multiple weighting methods to provide a robust score for each concept.

## Features

- **Multiple Weighting Methods**: Supports various algorithms to determine concept importance.
- **Aggregation**: Combines scores from different methods using a weighted average.
- **Configurable**: Methods and their parameters can be configured per request or globally.
- **REST API**: Easy-to-use HTTP endpoint for integration.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd ponderation_concept
    ```

2.  **Install dependencies**:
    ```bash
    make install
    # OR
    pip install -r requirements.txt
    ```

3.  **Download Resources**:
    Ensure you have the necessary spaCy model and Solr/Embedder connections if required.
    ```bash
    python -m spacy download en_core_web_sm
    ```

## Data Preparation

**Crucial for Rarity & Hybrid Rarity Methods:**

If you intend to use the **Hybrid Rarity** or **Rarity** methods, you must pre-calculate the term frequencies from your Solr corpus.
1.  Ensure your Solr instance is reachable.
2.  Run the frequency generation script (if available) or ensure `data/freqs_lemmas.json` is present.
    *   *Note: This file is required for these methods to function correctly as they compare corpus frequency vs. general language frequency.*

## Configuration

### Environment Variables
Configuration is managed via environment variables and `config/settings.py`.

| Variable | Description | Default |
| :--- | :--- | :--- |
| `API_PORT` | Port for the API server | `8000` |
| `API_HOST` | Host for the API server | `0.0.0.0` |
| `PORT_EMBEDDER` | Port for the embedding service | `2222` |
| `EMBEDDER_HOST` | Host for the embedding service | `10.2.3.152` |
| `SOLR_HOST` | Host for the Solr instance | `10.4.1.245` |

### Method Weights & Parameters

The default configuration for weighting methods (active status, weights, parameters) is defined in **`config/settings.py`** under the `AGG_CONFIG` dictionary.

You can modify this file to change the default behavior or override it per request via the API.

```python
# config/settings.py
AGG_CONFIG = {
    "Hybrid Rarity":  {"active": False, "weight": 0.1, ...},
    "Reconstruction": {"active": True, "weight": 0.6, ...},
    ...
}
```

## Usage

### Running the Application

You can start the API server using the Makefile:

```bash
make run
```

Or manually:

```bash
python -m ponderation_concept.main
```

The API will be available at `http://localhost:8000`.
Documentation (Swagger UI) is available at `http://localhost:8000/docs`.

### API Endpoint

**POST** `/api/v1/weight-concepts`

**Request Body:**

```json
{
  "prompt": "Manufacturers of microfluidic diagnostic cartridges for rapid infectious disease detection",
  "concepts": [
    "manufacturers",
    "microfluidic cartridges",
    "disease detection",
    "rapid"
  ],
  "config": {
    "Hybrid Rarity": { "active": true, "weight": 0.1 },
    "Reconstruction": { "active": true, "weight": 0.6 },
    "Replacement": { "active": true, "weight": 0.4 }
  }
}
```

**Response:**

```json
{
  "weights": {
    "microfluidic cartridges": 0.45,
    "disease detection": 0.30,
    "manufacturers": 0.15,
    "rapid": 0.10
  }
}
```

## Weighting Methods

The service implements several methods to evaluate concept importance. Here is a brief overview of how they work:

### 1. Hybrid Rarity
Combines term frequency (TF) from a custom corpus (Solr) and general language usage (Wordfreq).
- **Logic**: Rare terms in general language that appear frequently in the specific corpus are considered important technical terms.
- **Use Case**: Good for identifying domain-specific jargon.

### 2. Reconstruction (Vector Reconstruction)
Uses Non-Negative Least Squares (NNLS) to reconstruct the sentence embedding using a weighted sum of concept embeddings.
- **Logic**: If a concept is essential to the meaning of the sentence, it will have a high weight in the reconstruction of the sentence vector.
- **Use Case**: Very effective for capturing semantic importance.

### 3. Shapley Light (Embedding Sensitivity)
Measures the impact of masking a concept on the sentence embedding.
- **Logic**: If removing (masking) a concept significantly changes the sentence embedding, that concept is important.
- **Use Case**: Good for understanding the contribution of each word to the overall meaning.

### 4. Replacement
Similar to Shapley Light, but replaces the concept with a generic term (e.g., "entity", "thing") instead of masking it.
- **Logic**: Preserves the syntactic structure while removing the specific semantic content.
- **Use Case**: Robust alternative to masking, especially for grammatical correctness.

### 5. Wordfreq
Purely based on the frequency of the word in general English.
- **Logic**: The rarer a word is in general usage, the more information it likely carries.
- **Use Case**: Simple baseline, good for filtering out stop words and very common terms.

## Project Structure

```
ponderation_concept/
├── config/             # Configuration settings
├── data/               # Data files (frequencies, etc.)
├── notebooks/          # Jupyter notebooks (ignored in git)
├── routers/            # API route definitions
├── service/            # Business logic and weighting methods
│   ├── methods/        # Implementation of specific algorithms
│   └── utils/          # NLP and helper utilities
├── main.py             # Application entry point
├── Makefile            # Build and run commands
└── requirements.txt    # Python dependencies
```
