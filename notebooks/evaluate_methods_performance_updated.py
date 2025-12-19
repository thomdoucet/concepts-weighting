import numpy as np
import pandas as pd
import tqdm

def evaluate_methods_performance(
    data_dict: dict,
    methods: list,
    freqs: dict,
    centroid_satt=None,
    centroid_general=None,
    nlp=None
):
    """
    Évaluation adaptée aux concepts Neutres.
    - Top-1 : Le gagnant DOIT être un Principal (les Neutres sont des distracteurs).
    - Bottom-1 : Le perdant DOIT être un Secondaire.
    - Ratio/Marge : Calculés uniquement sur les cas complets (Principal vs Secondaire).
    - NOUVEAU : Moyennes séparées pour Principaux, Neutres et Secondaires
    - NOUVEAU : Tracking des requêtes en échec par méthode
    - NOUVEAU : Stats de distribution (Volatilité, Range, CV)
    """
    
    # On utilise des compteurs distincts car tous les prompts n'ont pas forcément de secondaires
    stats = {m: {
        "sum_principaux": 0.0, 
        "sum_secondaires": 0.0,
        "sum_neutres": 0.0,
        "sum_margin": 0.0,
        "failure_count": 0,
        
        # Nouveaux accumulateurs pour la distribution
        "sum_volatility": 0.0,
        "sum_range": 0.0,
        "sum_cv": 0.0,
        "count_global": 0,   # Compteur pour les stats de distribution (tous prompts valides)
        
        "count_ratio": 0,    # Pour Moyennes, Marge, Failure (nécessite P et S)
        "count_top1": 0,     # Pour Top-1 (nécessite P)
        "count_bottom1": 0,  # Pour Bottom-1 (nécessite S)
        
        "top1_success": 0,
        "bottom1_success": 0,
        "failed_queries": []
    } for m in methods}
    
    print(f"🚀 Démarrage de l'évaluation (avec gestion des Neutres) sur {len(data_dict)} requêtes...")
    
    # Utilisation de tqdm.tqdm pour éviter l'erreur de module
    for prompt, data in tqdm.tqdm(data_dict.items()):
        concepts = data["concepts"]
        principaux = data["concepts_principaux"]
        secondaires = data["concepts_secondaires"]
        
        # Identification des concepts neutres (ni principaux ni secondaires)
        neutres = [c for c in concepts if c not in principaux and c not in secondaires]
        
        # On ne skip plus tout le bloc si une liste est vide
        if not concepts: 
            continue
            
        for method in methods:
            scores = {}
            try:
                # --- Appels Méthodes (Repris de votre code) ---
                if method == "Rarity":
                    scores = rarity_softmax_for_list(concepts, freqs, nlp=nlp, alpha=1.0)
                elif method == "Wordfreq":
                    scores = rarity_wordfreq_for_list(concepts, lang="en", alpha=1.0)
                elif method == "Semantic IDF SATT":
                    scores = compute_concept_importance_semantic_idf(concepts, centroid_satt, normalization="l1")
                elif method == "Semantic IDF GENERAL":
                    scores = compute_concept_importance_semantic_idf(concepts, centroid_general, normalization="l1")
                elif method == "Shapley Light":
                    scores = compute_concept_importance(prompt, concepts, mask_token="[MASK]", normalization="l1")
                elif method == "Replacement":
                    scores = compute_concept_importance_replacement(prompt, concepts, nlp=nlp, normalization="l1")
                elif method == "Reconstruction":
                    scores = compute_concept_importance_reconstruction(prompt, concepts, nlp=nlp, use_head_enhancement=False)
                elif method == "CCE":
                    scores = compute_concept_importance_cce(prompt, concepts, normalization="l1")
                elif method == "CIE":
                    scores = compute_concept_importance_cie(prompt, concepts, normalization="l1")
                elif method == "CCE Scen 3":
                    scores = compute_concept_importance_scenario3(prompt, concepts, normalization="l1")
                
                if not scores: continue

                # --- Calculs Statistiques ---
                
                vals_principaux = [scores.get(c, 0.0) for c in principaux]
                vals_secondaires = [scores.get(c, 0.0) for c in secondaires]
                vals_neutres = [scores.get(c, 0.0) for c in neutres]
                
                # NOUVEAU : Stats de distribution sur TOUS les scores du prompt
                all_values = list(scores.values())
                if all_values:
                    std_val = np.std(all_values)
                    range_val = max(all_values) - min(all_values)
                    mean_val = np.mean(all_values)
                    cv_val = std_val / mean_val if mean_val > 1e-9 else 0.0
                    
                    stats[method]["sum_volatility"] += std_val
                    stats[method]["sum_range"] += range_val
                    stats[method]["sum_cv"] += cv_val
                    stats[method]["count_global"] += 1
                
                # 1. Top-1 (Le meilleur DOIT être Principal, même face aux Neutres)
                if principaux:
                    best_concept = max(scores, key=scores.get)
                    if best_concept in principaux:
                        stats[method]["top1_success"] += 1
                    stats[method]["count_top1"] += 1

                # 2. Bottom-1 (Le pire DOIT être Secondaire)
                if secondaires:
                    worst_concept = min(scores, key=scores.get)
                    if worst_concept in secondaires:
                        stats[method]["bottom1_success"] += 1
                    stats[method]["count_bottom1"] += 1
                
                # 3. Métriques comparatives (Ratio, Marge, Failure)
                # Nécessitent d'avoir À LA FOIS Principaux et Secondaires pour avoir du sens
                if principaux and secondaires:
                    avg_p = np.mean(vals_principaux)
                    avg_s = np.mean(vals_secondaires)
                    
                    stats[method]["sum_principaux"] += avg_p
                    stats[method]["sum_secondaires"] += avg_s
                    
                    if vals_neutres:
                        avg_n = np.mean(vals_neutres)
                        stats[method]["sum_neutres"] += avg_n
                    
                    max_p = max(vals_principaux)
                    max_s = max(vals_secondaires)
                    stats[method]["sum_margin"] += (max_p - max_s)
                    
                    if avg_s > avg_p:
                        stats[method]["failure_count"] += 1
                        stats[method]["failed_queries"].append(prompt)
                        
                    stats[method]["count_ratio"] += 1
                
            except Exception as e:
                pass

    # --- Synthèse ---
    results_table = []
    
    for method, data in stats.items():
        c_ratio = data["count_ratio"]
        c_top1 = data["count_top1"]
        c_bot1 = data["count_bottom1"]
        c_global = data["count_global"]
        
        # Calculs sécurisés (division par zéro)
        ratio = 0
        avg_margin = 0
        fail_rate = 0
        moy_principaux = 0
        moy_secondaires = 0
        moy_neutres = 0
        
        avg_vol = 0
        avg_range = 0
        avg_cv = 0
        
        if c_ratio > 0:
            global_avg_p = data["sum_principaux"] / c_ratio
            global_avg_s = data["sum_secondaires"] / c_ratio
            global_avg_n = data["sum_neutres"] / c_ratio
            
            ratio = global_avg_p / global_avg_s if global_avg_s > 0 else 0
            avg_margin = data["sum_margin"] / c_ratio
            fail_rate = (data["failure_count"] / c_ratio) * 100
            
            moy_principaux = global_avg_p
            moy_secondaires = global_avg_s
            moy_neutres = global_avg_n
            
        if c_global > 0:
            avg_vol = data["sum_volatility"] / c_global
            avg_range = data["sum_range"] / c_global
            avg_cv = data["sum_cv"] / c_global
            
        top1_acc = (data["top1_success"] / c_top1 * 100) if c_top1 > 0 else 0
        bot1_acc = (data["bottom1_success"] / c_bot1 * 100) if c_bot1 > 0 else 0
        
        results_table.append({
            "Méthode": method,
            "Ratio": round(ratio, 2),
            "Top-1 Acc (%)": round(top1_acc, 1),
            "Bottom-1 Acc (%)": round(bot1_acc, 1),
            "Marge Moy": round(avg_margin, 3),
            "Taux Échec (%)": round(fail_rate, 1),
            "Moy Principaux": round(moy_principaux, 4),
            "Moy Neutres": round(moy_neutres, 4),
            "Moy Secondaires": round(moy_secondaires, 4),
            "Volatilité": round(avg_vol, 3),
            "Range": round(avg_range, 3),
            "CV": round(avg_cv, 3),
            "N (Ratio)": c_ratio
        })
    
    failures_by_method = {method: data["failed_queries"] for method, data in stats.items()}
    
    return pd.DataFrame(results_table).sort_values("Ratio", ascending=False), failures_by_method
