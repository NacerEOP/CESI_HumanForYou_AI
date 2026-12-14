# Résultats de la campagne avancée 11ter v1

Campagne autorisée par « vasy essae dameliorer le model au max », limitée au développement. Aucun test final consulté. **450 fits achevés**, aucun candidat complet de remplacement ajusté et aucune adoption automatique.

## Comparaison des configurations fixes

| config_id | dataset | average_precision | roc_auc | accuracy | precision | recall | f1 | brier | log_loss | gap_ap |
|---|---|---|---|---|---|---|---|---|---|---|
| 11ter_v1_09 | C | 0.47595 | 0.76477 | 0.77408 | 0.37718 | 0.53860 | 0.43193 | 0.11321 | 0.37387 | 0.10245 |
| 11ter_v1_10 | C | 0.47316 | 0.74017 | 0.74738 | 0.35560 | 0.57719 | 0.41835 | 0.11443 | 0.38248 | 0.28548 |
| 11ter_v1_15 | C | 0.46882 | 0.74162 | 0.78116 | 0.37406 | 0.51404 | 0.42365 | 0.11472 | 0.38109 | 0.30463 |
| 11ter_v1_12 | G | 0.46515 | 0.74651 | 0.74427 | 0.33485 | 0.54211 | 0.39512 | 0.11484 | 0.38172 | 0.31714 |
| 11ter_v1_04 | C | 0.46220 | 0.74544 | 0.76188 | 0.35756 | 0.56842 | 0.43339 | 0.11407 | 0.38010 | 0.33057 |
| 11ter_v1_07 | C | 0.46165 | 0.73494 | 0.76925 | 0.36329 | 0.55614 | 0.43514 | 0.11485 | 0.38542 | 0.30793 |
| 11ter_v1_03 | C | 0.45302 | 0.73401 | 0.77157 | 0.36426 | 0.51053 | 0.41567 | 0.11561 | 0.38968 | 0.40521 |
| 11ter_v1_16 | C | 0.42547 | 0.73678 | 0.72755 | 0.32361 | 0.58246 | 0.40634 | 0.11637 | 0.41536 | 0.30276 |
| 11ter_v1_08 | C | 0.42147 | 0.71934 | 0.77947 | 0.36079 | 0.46140 | 0.39539 | 0.12017 | 0.40411 | 0.47441 |
| 11ter_v1_13 | A | 0.38018 | 0.66546 | 0.69920 | 0.27257 | 0.49825 | 0.34690 | 0.12407 | 0.40951 | 0.32948 |
| 11ter_v1_11 | F | 0.37928 | 0.67576 | 0.66097 | 0.26098 | 0.55263 | 0.34655 | 0.12372 | 0.41105 | 0.34479 |
| 11ter_v1_01 | A | 0.37220 | 0.66398 | 0.70343 | 0.30265 | 0.51053 | 0.35444 | 0.12382 | 0.41622 | 0.46100 |
| 11ter_v1_05 | A | 0.37207 | 0.65658 | 0.69466 | 0.28917 | 0.50702 | 0.35024 | 0.12411 | 0.41675 | 0.33320 |
| 11ter_v1_02 | A | 0.35862 | 0.66433 | 0.74656 | 0.32457 | 0.48421 | 0.37865 | 0.12412 | 0.41214 | 0.39337 |
| 11ter_v1_06 | A | 0.35826 | 0.65421 | 0.60563 | 0.23081 | 0.59123 | 0.32296 | 0.12725 | 0.42827 | 0.49297 |
| 11ter_v1_14 | A | 0.34143 | 0.66600 | 0.68161 | 0.28769 | 0.52982 | 0.35224 | 0.12503 | 0.44078 | 0.30886 |

Moyennes des cinq validations groupées ; seuils appris dans chaque train externe. AP/ROC-AUC indépendantes des seuils. Ces plis ont déjà été examinés et servent à la sélection : ce ne sont pas des scores de test indépendant.

Gagnant selon AP et départages préenregistrés : **11ter_v1_09** ; sélection professionnelle : **11ter_v1_13**. AP=0.475953 contre 0.468820 pour le GB C historique fixe, différence=+0.007133. Le vainqueur brut au maximum AP peut différer dans la bande académique0,005.

## Gardes et proposition d’adoption

{
  "winner": "11ter_v1_09",
  "professional_selection": "11ter_v1_13",
  "winner_parameters": {
    "id": "11ter_v1_09",
    "algorithm": "gradient_boosting",
    "dataset": "C",
    "features": [
      "business_travel",
      "department",
      "distance_from_home",
      "education",
      "education_field",
      "job_level",
      "job_role",
      "monthly_income",
      "num_companies_worked",
      "percent_salary_hike",
      "stock_option_level",
      "total_working_years",
      "training_times_last_year",
      "years_at_company",
      "years_since_last_promotion",
      "years_with_current_manager",
      "job_involvement",
      "performance_rating",
      "environment_satisfaction",
      "job_satisfaction",
      "work_life_balance",
      "AverageDailyHours"
    ],
    "params": {
      "loss": "log_loss",
      "n_estimators": 200,
      "learning_rate": 0.05,
      "max_depth": 1,
      "min_samples_leaf": 12,
      "subsample": 0.8,
      "random_state": 42,
      "min_samples_split": 2,
      "min_weight_fraction_leaf": 0.0,
      "max_features": null,
      "max_leaf_nodes": null,
      "min_impurity_decrease": 0.0,
      "ccp_alpha": 0.0,
      "n_iter_no_change": null,
      "validation_fraction": 0.1,
      "tol": 0.0001,
      "verbose": 0,
      "warm_start": false
    },
    "hypothesis": "Limiter les interactions à des souches",
    "comparison": "GB C historique, seule profondeur changée",
    "direct_fits": 20,
    "fit_kind": "base_models"
  },
  "selection_scores_not_independent": true,
  "threshold_proposal": 0.24275110562585583,
  "acceptance_evidence": {
    "delta_ap_mean": 0.007132618159021498,
    "delta_ap_bootstrap_lower": -0.023789357205502543,
    "folds_ap_nonnegative": 2,
    "delta_brier": -0.0015165713232651312,
    "delta_log_loss": -0.00874981177990758,
    "delta_f1": 0.005548933394585398,
    "delta_recall": 0.0035087719298246833,
    "delta_fpr": 0.0009656634022116306,
    "ap_fold_std": 0.07137973460103146,
    "gap_ap": 0.10245302035843268,
    "fairness_noninferiority_established": false
  },
  "ranking_route_passed": false,
  "calibration_route_passed": false,
  "calibration_evidence": null,
  "adoption_recommended": false,
  "adoption_authorized": false,
  "final_test_read": false,
  "full_development_fit_performed": false
}

Le verdict d’adoption applique les critères annoncés, pas seulement le meilleur score. Une réussite propose un changement à l’utilisateur ; un échec conserve le candidat historique sans parcourir les suivants jusqu’à obtenir une conclusion favorable. Aucun modèle A/C historique ni seuil modifié.

## Incertitude appariée et équité

| metric | lower | upper | valid | repeats |
|---|---|---|---|---|
| accuracy | -0.01788 | 0.01787 | 2000 | 2000 |
| balanced_accuracy | -0.02435 | 0.02893 | 2000 | 2000 |
| precision | -0.02485 | 0.04906 | 2000 | 2000 |
| recall | -0.04558 | 0.05509 | 2000 | 2000 |
| f1 | -0.03410 | 0.04593 | 2000 | 2000 |
| roc_auc | 0.00562 | 0.04236 | 2000 | 2000 |
| average_precision | -0.02379 | 0.03871 | 2000 | 2000 |
| brier | -0.00499 | 0.00191 | 2000 | 2000 |
| log_loss | -0.01965 | 0.00183 | 2000 | 2000 |
| fpr | -0.01734 | 0.01979 | 2000 | 2000 |
| fnr | -0.05509 | 0.04558 | 2000 | 2000 |
| alert_rate | -0.01594 | 0.01922 | 2000 | 2000 |

| attribute | valid | recall_gap_delta_upper | fpr_gap_delta_upper |
|---|---|---|---|
| gender | 2000 | 0.17256 | 0.03064 |
| age_band | 2000 | 0.19258 | 0.07104 |
| marital_status | 2000 | 0.16288 | 0.04315 |

Bootstrap2000, seed42, familles entières rééchantillonnées dans chaque pli, mêmes tirages pour la paire ; moyenne non pondérée des métriques des cinq plis. Catégories admissibles fixées sur les effectifs originaux (30 familles et10 par classe), pas redéfinies opportunément à chaque tirage. Les IC restent exploratoires après sélection et ne couvrent ni toute la sélection répétée ni l’incertitude des modèles réentraînés. Les attributs personnels ne sont jamais dans X.

## Figures

- `results/figures/amelioration_avancee_v1/comparison_ap.png` : AP des16 configurations avec dispersion ; comparer au repère historique. Un petit écart n’est pas une preuve de supériorité.
- `results/figures/amelioration_avancee_v1/roc_pr.png` : Classement des OOF regroupées ; distinct des AP moyennes des plis, particulièrement si les calibrations changent l’échelle des scores.
- `results/figures/amelioration_avancee_v1/calibration.png` : Fiabilité par10 bins ; les bins peu remplis sont instables et Brier seul ne prouve pas une meilleure calibration.
- `results/figures/amelioration_avancee_v1/generalization.png` : Scores train/validation ; l’éloignement de la diagonale indique un écart, pas à lui seul sa cause.
- `results/figures/amelioration_avancee_v1/learning_curves_exact.png` : Quantité de familles et généralisation des GB A/C exacts ;100 % réutilisé des journaux historiques, nouvelles tailles25/50/75 %.

Les ablations comparent les mêmes paramètres pour A/F, C/G et A/C de chaque moteur. Elles mesurent un bloc de caractéristiques ou un système de modélisation, pas une cause RH. Les variantes non incluses (H, SMOTE, réseaux, stacking, SHAP) n’ont pas été entraînées. Les recommandations RH attendent l’interprétation.

Accuracy native du gagnant=85.261%, Accuracy aux seuils internes=77.408%. Une précision globale≥80 % ne supprime pas les faux négatifs ; la référence majoritaire atteint≈83,84 % sans aucun départ détecté. Aucun seuil historique n’a été relevé pour satisfaire artificiellement cette demande.

## Ressources et limites

{
  "status": "complete",
  "fits": 450,
  "by_phase": {
    "core_inner": 180,
    "cal_inner_base": 90,
    "cal_inner": 60,
    "core_outer": 60,
    "cal_outer_base": 10,
    "cal_outer": 20,
    "learning": 30
  },
  "seconds": 663.6514959999986,
  "test_read": false,
  "historical_models_modified": false,
  "adoption_authorized": false
}

Les données sont générées, les familles répétées et le générateur de présence inconnu. Le test a connu une exposition exploratoire globale historique, puis est resté fermé. Les définitions CESI de carrière/formation restent ambiguës. CatBoost et les transformations n’établissent ni causalité ni validité sur de vrais salariés. Aucun gain de complexité n’efface ces limites.

## Explicabilité hors apprentissage et erreurs

Permutation des caractéristiques sources avec les objets de chaque train externe :5 plis,10 répétitions par variable, blocs de trois salariés par famille. Les caractéristiques dérivées sont recalculées sans réapprendre les médianes. Les valeurs sont des baisses d’AP, pas des effets causaux ; corrélations et combinaisons artificielles peuvent réduire leur interprétabilité. Aucune sélection supplémentaire de variable à partir de ce graphique.

Principales variables selon cette permutation : AverageDailyHours, total_working_years, environment_satisfaction, business_travel, num_companies_worked. Les cas individuels restent privés. Confusion et erreurs par groupes professionnels disponibles dans les exports ; aucune liste nominative publiée. SHAP/PDP/ICE non exécutés dans cette campagne, à considérer dans l’étape d’interprétation si pertinents.

## Procédures de sélection comparées séparément

| scope | metric | new_mean | historical_mean | difference |
|---|---|---|---|---|
| all | average_precision | 0.47609 | 0.47348 | 0.00261 |
| all | roc_auc | 0.75103 | 0.73964 | 0.01139 |
| all | precision | 0.33993 | 0.36122 | -0.02129 |
| all | recall | 0.58772 | 0.52632 | 0.06140 |
| all | f1 | 0.42201 | 0.42084 | 0.00118 |
| all | brier | 0.11329 | 0.12677 | -0.01348 |
| all | log_loss | 0.37770 | 0.41010 | -0.03240 |
| professional | average_precision | 0.35559 | 0.37441 | -0.01882 |
| professional | roc_auc | 0.65836 | 0.66375 | -0.00540 |
| professional | precision | 0.31683 | 0.27612 | 0.04071 |
| professional | recall | 0.45263 | 0.50351 | -0.05088 |
| professional | f1 | 0.36211 | 0.34973 | 0.01238 |
| professional | brier | 0.12459 | 0.12370 | 0.00090 |
| professional | log_loss | 0.41727 | 0.41243 | 0.00484 |
| attendance | average_precision | 0.47609 | 0.47348 | 0.00261 |
| attendance | roc_auc | 0.75103 | 0.73964 | 0.01139 |
| attendance | precision | 0.33993 | 0.36122 | -0.02129 |
| attendance | recall | 0.58772 | 0.52632 | 0.06140 |
| attendance | f1 | 0.42201 | 0.42084 | 0.00118 |
| attendance | brier | 0.11329 | 0.12677 | -0.01348 |
| attendance | log_loss | 0.37770 | 0.41010 | -0.03240 |

| metric | lower | upper | valid | repeats |
|---|---|---|---|---|
| accuracy | -0.04680 | -0.01275 | 2000 | 2000 |
| balanced_accuracy | -0.01688 | 0.03229 | 2000 | 2000 |
| precision | -0.05470 | 0.01154 | 2000 | 2000 |
| recall | 0.01641 | 0.10769 | 2000 | 2000 |
| f1 | -0.03452 | 0.03776 | 2000 | 2000 |
| roc_auc | -0.00323 | 0.02617 | 2000 | 2000 |
| average_precision | -0.02589 | 0.02909 | 2000 | 2000 |
| brier | -0.01867 | -0.00789 | 2000 | 2000 |
| log_loss | -0.04619 | -0.01744 | 2000 | 2000 |
| fpr | 0.02880 | 0.06574 | 2000 | 2000 |
| fnr | -0.10769 | -0.01641 | 2000 | 2000 |
| alert_rate | 0.03201 | 0.06687 | 2000 | 2000 |

Ces procédures choisissent configuration et seuil dans chaque train externe ; elles ne sont pas un seul modèle. La comparaison nouvelle/historique sur les mêmes plis a déjà été exposée au développement. Elle ne doit pas remplacer la comparaison fixe du gagnant09 au GB C non pondéré. La baisse des pertes de la procédure peut notamment refléter la disparition de choix pondérés dont les probabilités avaient une autre échelle ; ne pas l’attribuer à une calibration isolée. Aucun nouveau fit, aucun choix additionnel de modèle.

## Verdict opérationnel de cette étude académique

La variante09 diminue le gap AP de 0.304626 à 0.102453 (66.4 % de réduction observée) et améliore légèrement AP/AUC/pertes moyennes. Elle ne satisfait pas le gain minimal+0,02, l’IC AP contient zéro et seuls2 plis sur5 ont une différence AP non négative. Les gardes de non-aggravation des disparités ne sont pas établies ; cela ne prouve pas une aggravation certaine. Le candidat historique est donc conservé selon la règle, sans chercher après coup un autre seuil d’acceptation.

La campagne CatBoost/HGB et le bloc FE n’ont pas démontré un avantage sur la référence dans cette grille. Cela ne prouve pas que ces familles sont universellement moins bonnes ; les essais étaient délibérément limités. La calibration sigmoïde conserve ici l’AP, l’isotone la dégrade ; aucune nouvelle calibration n’est adoptée.

Attention aux seuils : la variante09 atteint 85.26 % d’Accuracy à0,5, mais son Recall n’est alors que 15.09 %. Aux seuils internes F1, Accuracy=77.41 %, Recall=53.86 %. Ces deux lignes ne doivent jamais être fusionnées pour présenter un résultat artificiellement favorable. L’historique atteint déjà 85.86 % d’Accuracy à0,5.

Un problème de rendu du tableau d’erreurs avec NA a été corrigé après les prédictions : les manquants sont une catégorie séparée et les1100 permutations déjà calculées ont été réutilisées. Aucun fit ou score de modèle n’a été recalculé pour cette correction. L’extension des tests de reporting de2 à3 cas a remplacé ce seul XML ; son ancienne empreinte et la nouvelle sont tracées dans `post_campaign_test_addendum.json`, sans réécrire le manifeste de fin d’entraînement.
