"""
Utility functions for concept importance weighting methods.

This module contains all the core functions for computing concept importance
using various methods: Rarity, Wordfreq, Semantic IDF, Shapley Light, 
Replacement, and Reconstruction.
"""

import requests
import numpy as np
from scipy.spatial.distance import cosine
from scipy.special import softmax
from scipy.optimize import nnls
import re
import math
import spacy
from typing import Dict, List, Optional
from wordfreq import word_frequency, tokenize


# =============================================================================
# CONFIGURATION
# =============================================================================

PORT_EMBEDDER = 2222
if PORT_EMBEDDER == 3333:
    EMBEDDER_SIZE = 768
else:
    EMBEDDER_SIZE = 1536

EMBEDDER_URL = f"http://10.2.3.152:{PORT_EMBEDDER}/embed"


# =============================================================================
# EMBEDDING FUNCTIONS
# =============================================================================

def get_embedding(text: str, instruction: str = "Represent the sentence for semantic similarity:", embedder_size=EMBEDDER_SIZE) -> np.ndarray:
    """
    Appelle l'API de l'embedder Instructor.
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
        print(f"Erreur lors de l'appel à l'embedder: {e}")
        return np.zeros(embedder_size)


def get_embeddings_batch(texts: List[str], instruction: str = "Represent the semantic meaning:", embedder_size=EMBEDDER_SIZE) -> np.ndarray:
    """
    Récupère les embeddings pour une LISTE de textes en un seul appel API.
    (Beaucoup plus rapide que d'appeler get_embedding en boucle)
    """
    payload = {
        "inputs": texts,
        "instruction": instruction
    }
    try:
        response = requests.post(EMBEDDER_URL, json=payload)
        response.raise_for_status()
        return np.array(response.json())
    except Exception as e:
        print(f"Erreur embedder batch: {e}")
        return np.zeros((len(texts), embedder_size))


def mask_concept(text: str, concept: str, mask_token: str = "[MASK]") -> str:
    """
    Remplace toutes les occurrences du concept par le token de masque.
    Si mask_token est vide, supprime le concept et nettoie les espaces.
    """
    pattern = re.compile(r'\b' + re.escape(concept) + r'\b', re.IGNORECASE)
    masked_text = pattern.sub(mask_token, text)
    
    if mask_token == "":
        masked_text = re.sub(r'\s+', ' ', masked_text).strip()
    return masked_text


# =============================================================================
# TOKENIZATION & LEMMATIZATION
# =============================================================================

def _tokenize(text: str) -> List[str]:
    """Tokenisation simple alphanumérique, en minuscules."""
    return re.findall(r"\b\w+\b", text.lower())


def lemmatize_tokens(tokens: List[str], nlp) -> List[str]:
    """Lemmatisation (si nlp donné). Sinon, renvoie les tokens tels quels."""
    if nlp is None or not tokens:
        return tokens
    # Traitement en un seul doc pour garder l'ordre
    doc = nlp(" ".join(tokens))
    # On ne renvoie que les lemmes des tokens α-numériques
    return [t.lemma_.lower() for t in doc if t.is_alpha]


# =============================================================================
# RARITY METHODS
# =============================================================================

def element_rarity_log_inverse(
    element: str,
    freqs: Dict[str, float],
    nlp: Optional[object] = None,
    eps: float = 1e-9,
) -> float:
    """
    Score brut par élément = log10(1 / f_min) sur les tokens de CET élément
    (f_min = fréquence minimale parmi les tokens de l'élément)
    """
    tokens = _tokenize(element)
    tokens = lemmatize_tokens(tokens, nlp) if nlp is not None else tokens

    # Si l'élément n'a aucun token "valide", on lui donne la rareté max (eps)
    if not tokens:
        f_min = eps
    else:
        # Fréquence minimale parmi les tokens de l'élément
        token_freqs = [freqs.get(tok, eps) for tok in tokens]
        f_min = min(token_freqs) if token_freqs else eps

    # Score brut de rareté (pas de normalisation intra-liste ici)
    return math.log10(1.0 / f_min)


def rarity_softmax_for_list(
    elements: List[str],
    freqs: Dict[str, float],
    nlp: Optional[object] = None,
    alpha: float = 1.0,
) -> Dict[str, float]:
    """
    Pour chaque élément (multi-mots possible) :
      - calcule la rareté via le mot le plus rare de CET élément (min fréquence)
      - applique un softmax sur les éléments de la liste (somme = 1)
    """
    # 1) scores bruts (log10(1/f_min) par élément)
    logits = np.array([
        element_rarity_log_inverse(elem, freqs, nlp=nlp) for elem in elements
    ], dtype=float)

    # 2) softmax stable (avec facteur de contraste alpha)
    #    (ici alpha>1 accentue les différences, alpha<1 les atténue)
    scaled = alpha * logits
    exps = np.exp(scaled - np.max(scaled))
    probs = exps / np.sum(exps) if exps.sum() > 0 else np.full_like(exps, 1.0 / len(exps))

    # 3) dict {élément_original: poids}
    return {elem: float(round(p, 6)) for elem, p in zip(elements, probs)}


def element_rarity_wordfreq(element: str, lang: str = 'en', eps: float = 1e-9) -> float:
    """
    Calcule la rareté basée sur un corpus généraliste (Wordfreq).
    Score = log10(1 / fréquence_min_des_tokens)
    """
    # Tokenisation robuste multilingue incluse dans wordfreq
    tokens = tokenize(element, lang)
    
    if not tokens:
        return math.log10(1.0 / eps)
        
    # Récupération des fréquences (0.0 à 1.0)
    # word_frequency gère automatiquement la casse et la ponctuation
    freqs = [word_frequency(token, lang) for token in tokens]
    
    # On prend le mot le plus rare de l'expression (le goulot d'étranglement)
    f_min = min(freqs) if freqs else eps
    
    # Sécurité pour éviter log(0)
    if f_min < eps:
        f_min = eps
        
    return math.log10(1.0 / f_min)


def rarity_wordfreq_for_list(
    elements: list, 
    lang: str = 'en', 
    alpha: float = 1.0
) -> dict:
    """
    Applique la rareté Wordfreq sur une liste et normalise par Softmax.
    """
    # 1. Calcul des scores bruts
    logits = np.array([element_rarity_wordfreq(e, lang) for e in elements])
    
    # 2. Softmax avec température (alpha)
    scaled = alpha * logits
    # Stabilité numérique (soustraction du max)
    exps = np.exp(scaled - np.max(scaled))
    probs = exps / np.sum(exps)
    
    return {elem: float(p) for elem, p in zip(elements, probs)}


# =============================================================================
# SEMANTIC IDF
# =============================================================================

def compute_concept_importance_semantic_idf(
    concepts: List[str],
    centroid: np.ndarray,
    normalization: str = "l1"
) -> Dict[str, float]:
    """
    Calcule l'importance via Semantic IDF.
    Importance = Distance Cosine(Concept, Centroïde du Corpus).
    Plus un concept est loin du sujet moyen du corpus, plus il est spécifique/important.
    """
    # 1. Embeddings des concepts
    # On utilise l'instruction "Represent the semantic meaning" pour être cohérent avec le centroïde
    concept_embeddings = get_embeddings_batch(concepts, instruction="Represent the semantic meaning:")
    
    distances = []
    valid_concepts = []
    
    # 2. Calcul des distances
    for i, concept in enumerate(concepts):
        emb = concept_embeddings[i]
        
        # Distance Cosine = 1 - Similarité
        # Si le concept est très générique (proche du centre), distance faible -> score faible
        # Si le concept est très spécifique (loin du centre), distance élevée -> score élevé
        dist = cosine(centroid, emb)
        
        distances.append(dist)
        valid_concepts.append(concept)
        
    # 3. Normalisation
    if normalization == "softmax":
        scores = softmax(distances)
    elif normalization == "l1":
        total = sum(distances)
        scores = [d / total if total > 0 else 0 for d in distances]
    else:
        scores = distances
        
    return {c: float(s) for c, s in zip(valid_concepts, scores)}


# =============================================================================
# SHAPLEY LIGHT
# =============================================================================

def compute_concept_importance(
    prompt: str, 
    concepts: List[str], 
    instruction: str = "Represent the sentence for semantic similarity:",
    mask_token: str = "[MASK]",
    normalization: str = "l1"  # Options: "softmax", "l1", "none"
) -> Dict[str, float]:
    """
    Calcule l'importance de chaque concept via la méthode Shapley Light.
    
    Args:
        normalization: 
            - "l1": Division par la somme (préserve les proportions, somme=1).
            - "softmax": Exponentielle normalisée (écrase les écarts, somme=1).
            - "none": Distances brutes Cosine (pas de somme=1).
    """
    # 1. Embedding de référence
    e_full = get_embedding(prompt, instruction)
    
    distances = []
    valid_concepts = []

    # 2. Calcul des perturbations
    for concept in concepts:
        masked_prompt = mask_concept(prompt, concept, mask_token)
        
        if masked_prompt == prompt:
            distances.append(0.0)
        else:
            e_masked = get_embedding(masked_prompt, instruction)
            dist = cosine(e_full, e_masked)
            distances.append(dist)
            
        valid_concepts.append(concept)

    if not distances:
        return {}

    # 3. Normalisation selon le choix
    if normalization == "softmax":
        scores = softmax(distances)
        
    elif normalization == "l1":
        total_dist = sum(distances)
        if total_dist == 0:
            scores = [1.0 / len(distances)] * len(distances)
        else:
            scores = [d / total_dist for d in distances]
            
    else:  # "none" ou autre -> renvoie les distances brutes
        scores = distances
    
    return {c: float(s) for c, s in zip(valid_concepts, scores)}


# =============================================================================
# REPLACEMENT (SHAPLEY IMPROVED)
# =============================================================================

def get_generic_replacement(text: str, nlp) -> str:
    """
    Trouve un remplaçant générique adapté à la nature grammaticale (POS)
    du mot principal de l'expression.
    """
    # Analyse de l'expression
    doc = nlp(text)
    
    # 1. Recherche de la racine (ROOT)
    root = None
    for token in doc:
        if token.dep_ == "ROOT":
            root = token
            break
            
    # 2. Fallback : si pas de racine trouvée (rare), on prend le dernier mot
    # (En anglais, le noyau du groupe nominal est souvent à la fin : "car engine")
    if not root and len(doc) > 0:
        root = doc[-1]
        
    if not root:
        return "thing"

    # 3. Choix du remplaçant selon le POS tag
    # NOUN = Nom commun, PROPN = Nom propre, PRON = Pronom
    if root.pos_ in ["NOUN", "PROPN", "PRON"]:
        return "something" 
    elif root.pos_ == "VERB":
        return "do"
    elif root.pos_ == "ADJ":
        return "quality"
    elif root.pos_ == "ADV":
        return "somewhat"
    else:
        # Pour tout le reste (prépositions, etc.), "thing" est le plus neutre
        return "thing"


def compute_concept_importance_replacement(
    prompt: str, 
    concepts: List[str], 
    nlp,
    normalization: str = "l1"
) -> Dict[str, float]:
    """
    Variante de Shapley Light où l'on REMPLACE le concept par un terme générique
    (au lieu de le supprimer) pour préserver la syntaxe.
    """
    # 1. Embedding de référence
    e_full = get_embedding(prompt)
    
    distances = []
    valid_concepts = []

    for concept in concepts:
        # Trouver le bon remplaçant (ex: "entity" pour un nom)
        replacement = get_generic_replacement(concept, nlp)
        
        # Création de la phrase perturbée
        # On utilise une regex insensible à la casse pour remplacer
        pattern = re.compile(re.escape(concept), re.IGNORECASE)
        masked_prompt = pattern.sub(replacement, prompt)
        
        # Si le remplacement n'a pas marché (ex: concept pas trouvé exactement), distance 0
        if masked_prompt == prompt:
            distances.append(0.0)
        else:
            e_masked = get_embedding(masked_prompt)
            dist = cosine(e_full, e_masked)
            distances.append(dist)
            
        valid_concepts.append(concept)

    # 3. Normalisation (identique aux autres méthodes)
    if normalization == "softmax":
        scores = softmax(distances)
    elif normalization == "l1":
        total_dist = sum(distances)
        scores = [d / total_dist if total_dist > 0 else 0 for d in distances]
    else:
        scores = distances
    
    return {c: float(s) for c, s in zip(valid_concepts, scores)}


# =============================================================================
# RECONSTRUCTION (NNLS)
# =============================================================================

def get_head_noun(text: str, nlp) -> str:
    """
    Extracts the head noun (ROOT) of a phrase.
    """
    doc = nlp(text)
    root = None
    for token in doc:
        if token.dep_ == "ROOT":
            root = token
            break
    
    # Fallback to last token if no root found
    if not root and len(doc) > 0:
        root = doc[-1]
        
    return root.text if root else text


def compute_concept_importance_reconstruction(
    prompt: str, 
    concepts: List[str],
    nlp,
    use_head_enhancement: bool = True,
    use_contextual_instruction: bool = False
) -> Dict[str, float]:
    """
    Calcule l'importance des concepts via la méthode de reconstruction NNLS.
    """
    # 1. Préparation des instructions
    if use_contextual_instruction:
        instruction_prompt = "Represent the semantic meaning:"
        instruction_concepts = f"Represent this concept in the context of: {prompt}"
    else:
        instruction_prompt = "Represent the semantic meaning:"
        instruction_concepts = "Represent the semantic meaning:"
    
    # 2. Embedding du prompt (instruction neutre)
    v_prompt = get_embedding(prompt, instruction=instruction_prompt)
    
    # 3. Préparation des concepts
    texts_to_embed = concepts.copy()
    heads = []
    if use_head_enhancement:
        heads = [get_head_noun(c, nlp) for c in concepts]
        texts_to_embed += heads
        
    # 4. Embedding des concepts (instruction contextualisée)
    embeddings_concepts = get_embeddings_batch(
        texts_to_embed, 
        instruction=instruction_concepts
    )
    
    # 5. Récupération et Mixage
    v_concepts_full = embeddings_concepts[:len(concepts)]
    
    if use_head_enhancement:
        v_heads = embeddings_concepts[len(concepts):]
        v_concepts_mixed = 0.7 * v_concepts_full + 0.3 * v_heads
    else:
        v_concepts_mixed = v_concepts_full
        
    # 6. Normalisation L2
    def l2_norm(v):
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    v_prompt = l2_norm(v_prompt)
    v_concepts_final = np.array([l2_norm(v) for v in v_concepts_mixed])
    
    # 7. Résolution NNLS
    weights, _ = nnls(v_concepts_final.T, v_prompt)
    
    # 8. Normalisation des poids
    total = weights.sum()
    if total > 0:
        weights /= total
        
    return {c: float(w) for c, w in zip(concepts, weights)}
