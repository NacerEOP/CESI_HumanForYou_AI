# Comparaison XGBoost optimisé / Gradient Boosting SAM

> Publication : résultats agrégés sur SAM ; aucune fusion vers master ni modification des modèles. Les mentions de non-publication ci-dessous décrivent l’état historique de fin des calculs.

**Modèle par défaut recommandé pour l'intégration : Gradient Boosting SAM C.**
Meilleure AP moyenne observée : XGBoost optimisé. La recommandation applique les critères
écrits avant les fits, pas seulement le meilleur chiffre.

| Modèle | Accuracy | Précision | Recall / TPR | F1 | FPR |
| --- | --- | --- | --- | --- | --- |
| GB_SAM_C | 80.53 % | 42.07 % | 53.68 % | 46.71 % | 14.30 % |
| XGB_optimise | 82.57 % | 47.89 % | 50.00 % | 48.27 % | 11.16 % |

Mêmes 1 176 profils, mêmes cinq plis principaux, mêmes 22 variables et
prétraitement SAM, mêmes règles d'apprentissage des seuils F1 dans les trains
internes. Les seuils peuvent différer entre modèles/plis.

Différence AP XGB−GB : +0.0247, intervalle conditionnel
à 95 % [-0.0019 ; +0.0487].
Seconde partition de développement : différence +0.0310.
Ce n'est pas une nouvelle population indépendante.

80 fits en 18.0 secondes ; 29 tests unitaires et
20 contrôles d'intégration réussis. Les petits fits fictifs des tests
sont distincts du budget RH. Aucun nouvel accès aux fichiers de test, aucun
modèle historique remplacé, aucun fit final, aucun push GitHub.

[Rapport complet](RAPPORT.html) · [Notebook exécuté](Comparaison_XGB_GB.ipynb) · [Proposition pour la branche principale](PROPOSITION_MAIN.md)
