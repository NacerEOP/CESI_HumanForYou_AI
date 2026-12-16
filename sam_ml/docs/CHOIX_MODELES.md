# Modèles transmis et limites scientifiques

Point de livraison du 16 décembre 2026 : après l'essai LightGBM v2 (205 fits) et la
recherche élargie corrigée (1 346 fits), aucun gain fiable n'est établi. Pour cette
dernière, l'AP de la procédure est 0,46435 contre 0,46882 pour C sur les plis
historiques, et 0,46902 contre 0,46689 sur une autre partition du développement.
Les intervalles du gain incluent zéro. A/C restent donc les objets à intégrer ;
leurs poids et seuils sont inchangés. Le kit minimal est `POUR_NACER_COMPLET.zip` à la
racine du dépôt, accessible depuis `POUR_NACER.md`.

Cette livraison du 14 décembre 2026 prépare une intégration logicielle. Elle ne
relance pas l'optimisation, ne change pas les seuils et n'ouvre pas le test réservé.
Les scores ci-dessous proviennent des rapports de développement déjà obtenus.

Le candidat historique C est un Gradient Boosting régularisé non pondéré. Pour ce
candidat fixe, les moyennes sur les validations externes sont :

| Mesure | Entraînement | Validation |
|---|---:|---:|
| Average Precision | 0.77345 | 0.46882 |
| ROC-AUC | 0.91863 | 0.74162 |
| F1 au seuil 0.5 | 0.53945 | 0.34984 |
| Brier, plus bas préférable | 0.07766 | 0.11472 |
| Log Loss, plus bas préférable | 0.26800 | 0.38262 |

Ce sont des résultats de validation de développement, **pas du test final**. Ils
montrent une réduction du surapprentissage par rapport au candidat antérieur,
mais aussi un écart résiduel notable. Aucun underfitting important n'est démontré.
L'AP n'est pas l'accuracy et ne mesure pas une proportion de prédictions correctes.

La procédure logistique C a une ROC-AUC moyenne et des pertes probabilistes
légèrement meilleures ; la procédure Boosting C a une AP, une Precision et un F1
moyens meilleurs. Le choix principal suit l'AP préétablie et ne constitue pas une
supériorité sur toutes les métriques.

Une expérience avancée ultérieure, avec arbres de profondeur 1, obtient une AP de
validation moyenne de 0.47595, contre 0.46882 pour le candidat historique fixe.
Son écart train/validation d'AP descend à 0.10245 contre 0.30463. Toutefois, le gain
de 0.00713 est inférieur au gain minimal préétabli de 0.02 ; l'intervalle bootstrap
groupé du gain inclut zéro [-0.02379 ; 0.03871], seuls deux folds sur cinq sont
non inférieurs en AP, et la non-infériorité d'équité n'est pas établie.
**Ce modèle expérimental n'est donc pas adopté ni livré comme remplaçant.**

Le développement contient 3 528 observations correspondant à 1 176 groupes de
profils générés ; les 882 observations réservées n'ont pas été consultées pour
cette livraison. Les séparations par groupes évitent de répartir les répétitions
synthétiques identiques entre entraînement et validation. Cela ne remplace pas une
validation externe sur une population RH réelle.

Les seuils A et C, les colonnes et les empreintes exactes sont dans `../models.json`.
Ils proviennent des modèles et manifestes figés de l'étape 11. La livraison conserve
les deux modèles pour les comparer selon un protocole final distinct, soumis à une
autorisation explicite. Aucun score de test final ni garantie de 80 % n'est annoncé.

La présence et la non-réponse peuvent refléter des contraintes personnelles,
organisationnelles ou des différences de collecte. Une association prédictive ne
prouve pas une cause de départ. Les poids ne doivent pas servir à une surveillance
individuelle ou à une décision RH automatique.
