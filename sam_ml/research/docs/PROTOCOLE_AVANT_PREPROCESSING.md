# Protocole préparé avant l’étape 8

## Chargeur et ordre des observations

`load_development()` vérifie d’abord l’empreinte du schéma, puis celles des quatre fichiers de développement enregistrées dans le manifeste existant. Il n’interprète aucun fichier de test. Les types et l’ordre exact des colonnes sont contrôlés. Les valeurs communes A/B, dimensions, index, identifiants uniques/renseignés, groupes de trois cohérents et y appartenant exactement à {0,1} sont ensuite vérifiés. Les prédicteurs ne contiennent ni cible, identifiant, groupe ni partition.

Les CSV X/y ont une relation positionnelle figée avec le fichier de clés. Les empreintes protègent cet ordre contre une modification accidentelle. Les tests sémantiques seuls ne pourraient pas prouver l’identité d’une ligne y permutée avec un manifeste volontairement réécrit : il ne s’agit pas d’une signature cryptographique indépendante de son propriétaire. Cette limite ne justifie pas d’ajouter ou modifier des clés dans les exports déjà figés.

## Folds enregistrés

`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` est appliqué au développement. Aucun autre seed n’a été essayé. Affectations privées : `data/processed/development/cv/fold_assignments.csv`, verrou dans `cv/manifest.json`. Le manifeste référence l’empreinte du manifeste du split initial, qui n’est jamais remplacé.

| Fold de validation | Salariés | Groupes | Départs | Taux |
|---|---:|---:|---:|---:|
| 1 | 705 | 235 | 114 | 16,170 % |
| 2 | 705 | 235 | 114 | 16,170 % |
| 3 | 708 | 236 | 114 | 16,102 % |
| 4 | 705 | 235 | 114 | 16,170 % |
| 5 | 705 | 235 | 114 | 16,170 % |

Chaque salarié est validé une fois, chaque groupe reste entier, chaque entraînement et validation contient les deux classes. `cv_indices(folds)` retourne une liste commune d’indices positionnels à toutes les variantes. Recréer une validation par salarié laisserait fuiter les copies de profils. La tolérance descriptive de contrôle de proportion est de deux points, pas un critère optimisé ; les écarts observés sont bien inférieurs. Les nombres calculés restent dans `results/metrics/corrections/fold_summary.csv`.

## Sélections expérimentales professionnelles

Les anciens exports **X_A/X_B intégraux restent inchangés**, avec 27/38 colonnes. Les sélections ci-dessous sont appliquées en mémoire pour les essais futurs, sans réécrire le consolidé. La liste exacte est `experimental_features.json` et le code `feature_variants()`.

| Variante | Colonnes | Question future |
|---|---:|---|
| A | 21 | Référence professionnelle RH/managers/satisfaction, sans badgeage |
| B | 31 | A + dix indicateurs de badgeage non constants ; borne de comparaison, redondances présentes |
| C | 22 | A + AverageDailyHours |
| D | 24 | A + AverageDailyHours, StdDailyHours, LongDaysRatio |
| E | 3 | Ces trois seuls indicateurs de badgeage ; examiner la dépendance au signal horaire |
| D_coverage | 25 | Apport propre de ValidDaysCount |
| D_arrival | 25 | Apport propre d’AverageArrivalTime |
| D_coverage_arrival | 26 | Apport conjoint, potentielle redondance/proxy |
| C_median_alternative | 22 | Remplacer la moyenne par MedianDailyHours |

Quatre constantes sont exclues : employee_count, over_18, standard_hours, IncompletePunchCount. Genre, statut matrimonial et âge sont exclus initialement des X professionnels et conservés à part dans `cv/personal_audit_only.csv` pour un audit justifié ultérieur. Ces exclusions ne garantissent pas l’équité : métier, salaire, expérience et horaires peuvent servir de proxys. Aucune conclusion d’utilité définitive n’est tirée des corrélations.

ValidDaysCount représente une couverture, pas des absences injustifiées. Les groupes et la génération peuvent expliquer sa variation ; risque de profilage de non-réponse. AverageArrivalTime est très concentrée autour de 10 h dans le développement, mais une faible dispersion ne suffit pas à prouver son inutilité. Les variantes séparées permettront d’en examiner l’apport avec les mêmes folds et une analyse éthique.

## Pipelines construits, aucun ajustement réel

`make_preprocessor()` retourne un `ColumnTransformer` neuf et non ajusté. Quantités : médiane ; variables ordinales : mode (valeur existante) ou catégorie explicite manquante suivie d’un One-Hot. Une note 2,5 n’est jamais inventée pour une satisfaction 1–4. Les variables nominales sont imputées au mode puis encodées avec `handle_unknown='ignore'`. Une catégorie inconnue est représentée par des zéros sur son bloc encodé ; cela ne lui attribue pas le sens d’une catégorie connue.

Pour un modèle linéaire, StandardScaler suit les imputations ; RobustScaler est disponible en alternative. Pour les arbres, aucun scaler n’est ajouté. Le traitement des ordres préservés suppose un effet numérique de leurs niveaux : il reste à comparer à une représentation par indicatrices. Les indicateurs manquants sont des masques déterministes pour toutes les colonnes sélectionnées ; ils ne prétendent pas identifier le mécanisme MCAR/MAR/MNAR.

Les seules commandes `fit` exécutées dans les tests portent sur de minuscules exemples **fictifs**, jamais les 3 528 salariés. Exemple contrôlé : salaires [10,20,NA] donnent une médiane de 15, inchangée après transformation d’une validation contenant 9 999 ; le scaler reste appris avec un centre de 15. Les catégories inconnues et les deux stratégies ordinales ont été testées. Une incompatibilité pd.NA du premier indicateur mixte a été corrigée avec un masque `isna()` déterministe, sans imputation ni valeur apprise.

Le futur assemblage devra être un `Pipeline([('preprocess', ...), ('model', ...)])`, cloné et ajusté sur l’apprentissage de chaque fold, y compris lors d’une recherche d’hyperparamètres. Pour estimer les performances après sélection/optimisation, prévoir des plis externes groupés ou distinguer les scores de sélection des estimations sans réutilisation. Aucun modèle, budget d’essais, hyperparamètre ni seuil de décision n’est choisi ici. L’équilibrage via class_weight pourra être comparé plus tard, sans installation de SMOTE.

## Vérifications et arrêt

Tests du schéma modifié, hashes des matrices, données mal alignées, clés et cibles invalides, groupes contradictoires/incomplets, folds disjoints/reproductibles, variantes et apprentissage des seuls exemples fictifs. Voir `verification_corrections.json` pour les commandes et résultats réellement exécutés. Le test final, les affectations initiales et les sources originales sont vérifiés par empreintes sans lecture analytique. Aucune étape 8 complète ni expérience ML n’est commencée.
