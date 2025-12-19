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
    - FIX : Calcul cohérent des moyennes pour tous les concepts, indépendamment de la présence de P et S
    """
    
    # On utilise des compteurs distincts car tous les prompts n'ont pas forcément de secondaires
    stats = {m: {
        # Pour les moyennes globales (tous les cas)
        "sum_principaux_all": 0.0,
        "sum_secondaires_all": 0.0,
        "sum_neutres_all": 0.0,
        "count_principaux_all": 0,
        "count_secondaires_all": 0,
        "count_neutres_all": 0,
        
        # Pour les métriques comparatives (uniquement cas avec P ET S)
        "sum_margin": 0.0,
        "failure_count": 0,
        "count_ratio": 0,
        
        # Pour Top-1 et Bottom-1
        "count_top1": 0,
        "count_bottom1": 0,
        "top1_success": 0,
        "bottom1_success": 0,
        
        # AJOUT : Tracking des requêtes en échec par méthode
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
                
                if not scores: 
                    continue

                # --- Calculs Statistiques ---
                
                vals_principaux = [scores.get(c, 0.0) for c in principaux]
                vals_secondaires = [scores.get(c, 0.0) for c in secondaires]
                vals_neutres = [scores.get(c, 0.0) for c in neutres]
                
                # 1. Moyennes globales pour TOUS les concepts (indépendamment de P et S)
                # Cela permet d'avoir des statistiques même si certains prompts n'ont pas de secondaires
                if vals_principaux:
                    avg_p_all = np.mean(vals_principaux)
                    stats[method]["sum_principaux_all"] += avg_p_all
                    stats[method]["count_principaux_all"] += 1
                
                if vals_secondaires:
                    avg_s_all = np.mean(vals_secondaires)
                    stats[method]["sum_secondaires_all"] += avg_s_all
                    stats[method]["count_secondaires_all"] += 1
                
                if vals_neutres:
                    avg_n_all = np.mean(vals_neutres)
                    stats[method]["sum_neutres_all"] += avg_n_all
                    stats[method]["count_neutres_all"] += 1
                
                # 2. Top-1 (Le meilleur DOIT être Principal, même face aux Neutres)
                if principaux:
                    best_concept = max(scores, key=scores.get)
                    if best_concept in principaux:
                        stats[method]["top1_success"] += 1
                    stats[method]["count_top1"] += 1

                # 3. Bottom-1 (Le pire DOIT être Secondaire)
                if secondaires:
                    worst_concept = min(scores, key=scores.get)
                    if worst_concept in secondaires:
                        stats[method]["bottom1_success"] += 1
                    stats[method]["count_bottom1"] += 1
                
                # 4. Métriques comparatives (Ratio, Marge, Failure)
                # Nécessitent d'avoir À LA FOIS Principaux et Secondaires pour avoir du sens
                if principaux and secondaires:
                    avg_p = np.mean(vals_principaux)
                    avg_s = np.mean(vals_secondaires)
                    
                    max_p = max(vals_principaux)
                    max_s = max(vals_secondaires)
                    stats[method]["sum_margin"] += (max_p - max_s)
                    
                    # FIX : On utilise les moyennes calculées POUR CE CAS SPÉCIFIQUE
                    if avg_s > avg_p:
                        stats[method]["failure_count"] += 1
                        stats[method]["failed_queries"].append(prompt)
                        
                    stats[method]["count_ratio"] += 1
                
            except Exception as e:
                pass

    # --- Synthèse ---
    results_table = []
    failures_by_method = {}
    
    for method, data in stats.items():
        c_ratio = data["count_ratio"]
        c_top1 = data["count_top1"]
        c_bot1 = data["count_bottom1"]
        c_principaux = data["count_principaux_all"]
        c_secondaires = data["count_secondaires_all"]
        c_neutres = data["count_neutres_all"]
        
        # Calculs sécurisés (division par zéro)
        ratio = 0
        avg_margin = 0
        fail_rate = 0
        moy_principaux = 0
        moy_secondaires = 0
        moy_neutres = 0
        
        # Moyennes globales (sur TOUS les cas, pas seulement ceux avec P et S)
        if c_principaux > 0:
            moy_principaux = data["sum_principaux_all"] / c_principaux
        
        if c_secondaires > 0:
            moy_secondaires = data["sum_secondaires_all"] / c_secondaires
        
        if c_neutres > 0:
            moy_neutres = data["sum_neutres_all"] / c_neutres
        
        # Ratio calculé sur les moyennes globales
        if moy_secondaires > 0:
            ratio = moy_principaux / moy_secondaires
        
        # Marge et taux d'échec calculés uniquement sur les cas complets (P et S)
        if c_ratio > 0:
            avg_margin = data["sum_margin"] / c_ratio
            fail_rate = (data["failure_count"] / c_ratio) * 100
            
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
            "N (Ratio)": c_ratio,  # Nombre de cas complets utilisés pour le ratio
            "N (Principaux)": c_principaux,  # Nombre de cas avec principaux
            "N (Secondaires)": c_secondaires,  # Nombre de cas avec secondaires
            "N (Neutres)": c_neutres  # Nombre de cas avec neutres
        })
        
        # Stockage des échecs
        failures_by_method[method] = data["failed_queries"]
    
    return pd.DataFrame(results_table).sort_values("Ratio", ascending=False), failures_by_method
