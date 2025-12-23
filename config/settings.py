import os

# Aggregation Configuration
AGG_CONFIG = {
    "Hybrid Rarity":  {"active": False, "weight": 0.1, "params": {"lambda_factor": 0.5}},
    "Reconstruction": {"active": True, "weight": 0.6, "params": {"use_head_enhancement": True}},
    "Shapley Light":  {"active": False, "weight": 0.1, "params": {"normalization": "l1"}},
    "Wordfreq":       {"active": False, "weight": 0.5, "params": {"lang": "en"}},
    # "Rarity":       {"active": False, "weight": 1.0, "params": {}}, # Disabled as duplicate of Hybrid
    "Replacement":    {"active": True, "weight": 0.4, "params": {}}
}

# External Services
PORT_EMBEDDER = int(os.getenv("PORT_EMBEDDER", 2222))
EMBEDDER_HOST = os.getenv("EMBEDDER_HOST", "10.2.3.152")
EMBEDDER_URL = f"http://{EMBEDDER_HOST}:{PORT_EMBEDDER}/embed"
EMBEDDER_SIZE = 768 if PORT_EMBEDDER == 3333 else 1536

# Solr Configuration
SOLR_HOST = os.getenv("SOLR_HOST", "10.4.1.245")
SOLR_PORT = os.getenv("SOLR_PORT", "8983")
SOLR_COLLECTION = os.getenv("SOLR_COLLECTION", "activity_enterprise_0825")
SOLR_URL = f"http://{SOLR_HOST}:{SOLR_PORT}/solr"

# API Configuration
API_PORT = int(os.getenv("API_PORT", 8000))
API_HOST = os.getenv("API_HOST", "0.0.0.0")

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FREQS_PATH = os.path.join(DATA_DIR, "freqs_lemmas.json")
