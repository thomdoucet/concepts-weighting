import spacy

# Load the model (assuming it's installed as per the notebook)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Downloading en_core_web_sm...")
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def get_generic_replacement(text: str, nlp) -> str:
    """
    Trouve un remplaçant générique adapté à la nature grammaticale (POS)
    du mot principal de l'expression.
    """
    doc = nlp(text)
    
    # On cherche la racine (root) de l'expression
    # Ex: dans "high performance computing", la racine est "computing" (NOUN)
    root = None
    for token in doc:
        # Debug print
        print(f"Token: {token.text}, POS: {token.pos_}, Dep: {token.dep_}")
        if token.dep_ == "ROOT":
            root = token
            # Don't break immediately to see all tokens in debug
            
    if not root:
        print("No ROOT found.")
        return "thing" # Fallback
        
    print(f"ROOT identified: {root.text} ({root.pos_})")

    # Choix du remplaçant selon le POS tag
    if root.pos_ in ["NOUN", "PROPN"]:
        return "entity"  # ou "thing", "object", "item"
    elif root.pos_ == "VERB":
        return "action"  # ou "do", "process"
    elif root.pos_ == "ADJ":
        return "quality" # ou "feature", "good"
    elif root.pos_ == "ADV":
        return "somewhat"
    else:
        return "thing"

# Test cases
test_phrases = [
    "high performance computing",
    "rapidly",
    "eat",
    "blue",
    "The quick brown fox",
    "manufacturers",
    "microfluidic diagnostic cartridges"
]

print("--- Starting Tests ---")
for phrase in test_phrases:
    print(f"\nTesting: '{phrase}'")
    replacement = get_generic_replacement(phrase, nlp)
    print(f"Replacement: {replacement}")
