# Rapport d’optimisation — etape 11

Campagne pre-enregistree du 6 decembre 2026. Developpement uniquement ; test final non analyse.

## Budget et candidat

{
  "configurations": 24,
  "fits": 522,
  "fits_by_scope": {
    "external_refit": 40,
    "final_development_fit": 2,
    "final_selection": 120,
    "outer_1": 72,
    "outer_2": 72,
    "outer_3": 72,
    "outer_4": 72,
    "outer_5": 72
  },
  "total_fit_seconds": 276.62655249994714,
  "wall_seconds": 442.51314239995554,
  "warnings_count": 0,
  "candidate_config_id": "opt_v1_C_gradient_boosting_regular_None",
  "candidate_threshold": 0.17777829345748677,
  "reference_config_id": "opt_v1_A_gradient_boosting_regular_None",
  "reference_threshold": 0.23557583879360103,
  "historical_files_unchanged": true,
  "protected_files": 31,
  "external_oof_procedures": 11,
  "test_evaluated": false,
  "calibration_fitted": false,
  "seed": 42
}

Candidat : `opt_v1_C_gradient_boosting_regular_None`, seuil academique 0.17777829345748677. Reference professionnelle : `opt_v1_A_gradient_boosting_regular_None`. Selection AP avec bande de decision 0,005 et departages predeclares ; pas maximisation a posteriori du score externe.

## Evaluations externes de procedures

| procedure | validation_accuracy_mean | validation_balanced_accuracy_mean | validation_precision_mean | validation_recall_mean | validation_f1_mean | validation_roc_auc_mean | validation_average_precision_mean | validation_brier_mean | validation_log_loss_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selected_A | 0.7012 | 0.6214 | 0.2761 | 0.5035 | 0.3497 | 0.6638 | 0.3744 | 0.1237 | 0.4124 |
| selected_all | 0.7727 | 0.6732 | 0.3612 | 0.5263 | 0.4208 | 0.7396 | 0.4735 | 0.1268 | 0.4101 |
| selected_C | 0.7727 | 0.6732 | 0.3612 | 0.5263 | 0.4208 | 0.7396 | 0.4735 | 0.1268 | 0.4101 |

Ecarts-types et scores natifs 0,5 : external_summary.csv. Metriques OOF regroupees distinctes :

| procedure | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | brier | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selected_all | 0.7727 | 0.6732 | 0.3606 | 0.5263 | 0.428 | 0.7176 | 0.4065 | 0.1268 | 0.4101 |
| selected_A | 0.7012 | 0.6214 | 0.2713 | 0.5035 | 0.3526 | 0.6621 | 0.3673 | 0.1237 | 0.4125 |
| selected_C | 0.7727 | 0.6732 | 0.3606 | 0.5263 | 0.428 | 0.7176 | 0.4065 | 0.1268 | 0.4101 |

## Selections par fold externe

| outer_fold | config_id | threshold | internal_ap_mean | validation_recall | validation_f1 | validation_average_precision | gap_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | opt_v1_C_gradient_boosting_regular_balanced | 0.5184 | 0.4349 | 0.5526 | 0.4271 | 0.4757 | 0.2311 |
| 2 | opt_v1_C_gradient_boosting_regular_None | 0.2063 | 0.4386 | 0.4561 | 0.4094 | 0.5005 | 0.2448 |
| 3 | opt_v1_C_gradient_boosting_regular_None | 0.2327 | 0.4218 | 0.3596 | 0.3628 | 0.3725 | 0.2906 |
| 4 | opt_v1_C_gradient_boosting_regular_None | 0.2389 | 0.4859 | 0.4737 | 0.4075 | 0.4314 | 0.2762 |
| 5 | opt_v1_C_gradient_boosting_regular_None | 0.1742 | 0.3737 | 0.7895 | 0.4972 | 0.5873 | 0.1062 |

Ces configurations differentes evaluent une procedure ; elles ne sont pas un modele unique deja fige. Le candidat final est choisi ensuite par la meme regle sur les cinq folds du developpement entier ; ses scores de selection ne constituent pas une nouvelle evaluation independante.

## Selection finale, tous les essais conserves

| config_id | ap_mean | ap_std | threshold | f1_at_selected_threshold | brier | fair_recall_gap | fair_fpr_gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| opt_v1_A_logistic_l2_C0p01 | 0.3217 | 0.0477 | 0.2143 | 0.3974 | 0.1277 | 0.3843 | 0.2629 |
| opt_v1_A_logistic_l2_C0p1 | 0.3343 | 0.0616 | 0.1904 | 0.3739 | 0.1267 | 0.2361 | 0.2069 |
| opt_v1_A_logistic_l2_C1p0 | 0.3324 | 0.0695 | 0.1809 | 0.3757 | 0.1281 | 0.1713 | 0.2078 |
| opt_v1_A_logistic_l2_C10p0 | 0.3313 | 0.0707 | 0.1765 | 0.3746 | 0.1284 | 0.172 | 0.2091 |
| opt_v1_A_logistic_l2_balanced | 0.3181 | 0.0651 | 0.5168 | 0.3646 | 0.2172 | 0.1759 | 0.191 |
| opt_v1_A_logistic_l1_C1 | 0.3323 | 0.0667 | 0.1777 | 0.3705 | 0.128 | 0.1852 | 0.2276 |
| opt_v1_A_decision_tree_pruned | 0.2518 | 0.0659 | 0.1239 | 0.2904 | 0.1468 | 0.4583 | 0.1819 |
| opt_v1_A_random_forest_regular_None | 0.3315 | 0.033 | 0.2093 | 0.3708 | 0.1261 | 0.375 | 0.1402 |
| opt_v1_A_random_forest_regular_balanced | 0.3362 | 0.0604 | 0.468 | 0.3781 | 0.1758 | 0.4583 | 0.2349 |
| opt_v1_A_gradient_boosting_initial | 0.3616 | 0.0353 | 0.2378 | 0.374 | 0.127 | 0.3426 | 0.1074 |
| opt_v1_A_gradient_boosting_regular_None | 0.3802 | 0.0411 | 0.2356 | 0.3887 | 0.1238 | 0.3981 | 0.1162 |
| opt_v1_A_gradient_boosting_regular_balanced | 0.365 | 0.0476 | 0.5526 | 0.3853 | 0.1914 | 0.3472 | 0.1718 |
| opt_v1_C_logistic_l2_C0p01 | 0.3965 | 0.0583 | 0.2604 | 0.4191 | 0.1207 | 0.3241 | 0.0888 |
| opt_v1_C_logistic_l2_C0p1 | 0.3991 | 0.0759 | 0.1953 | 0.4227 | 0.1201 | 0.3935 | 0.1474 |
| opt_v1_C_logistic_l2_C1p0 | 0.3906 | 0.0805 | 0.1228 | 0.4111 | 0.1221 | 0.3565 | 0.2319 |
| opt_v1_C_logistic_l2_C10p0 | 0.3888 | 0.0808 | 0.1197 | 0.4097 | 0.1226 | 0.3611 | 0.2253 |
| opt_v1_C_logistic_l2_balanced | 0.3765 | 0.0916 | 0.421 | 0.4063 | 0.2013 | 0.3148 | 0.1626 |
| opt_v1_C_logistic_l1_C1 | 0.3916 | 0.0788 | 0.1205 | 0.4085 | 0.1219 | 0.3611 | 0.2125 |
| opt_v1_C_decision_tree_pruned | 0.2973 | 0.034 | 0.129 | 0.3901 | 0.1407 | 0.3565 | 0.098 |
| opt_v1_C_random_forest_regular_None | 0.4214 | 0.0621 | 0.2065 | 0.444 | 0.1185 | 0.25 | 0.104 |
| opt_v1_C_random_forest_regular_balanced | 0.4103 | 0.0547 | 0.4678 | 0.4195 | 0.1584 | 0.2731 | 0.1386 |
| opt_v1_C_gradient_boosting_initial | 0.4117 | 0.0792 | 0.2584 | 0.4117 | 0.1226 | 0.1528 | 0.1028 |
| opt_v1_C_gradient_boosting_regular_None | 0.4688 | 0.0806 | 0.1778 | 0.4463 | 0.1147 | 0.25 | 0.11 |
| opt_v1_C_gradient_boosting_regular_balanced | 0.4571 | 0.0784 | 0.6609 | 0.4295 | 0.1717 | 0.287 | 0.0794 |

## Probabilites

| procedure | brier | log_loss | mean_probability | observed_rate |
| --- | --- | --- | --- | --- |
| family_decision_tree_A | 0.1468 | 0.6795 | 0.1632 | 0.1616 |
| family_decision_tree_C | 0.1407 | 0.7391 | 0.1596 | 0.1616 |
| family_gradient_boosting_A | 0.1238 | 0.4128 | 0.1589 | 0.1616 |
| family_gradient_boosting_C | 0.1268 | 0.4101 | 0.2011 | 0.1616 |
| family_logistic_A | 0.1267 | 0.416 | 0.1637 | 0.1616 |
| family_logistic_C | 0.1198 | 0.3936 | 0.1702 | 0.1616 |
| family_random_forest_A | 0.1261 | 0.4139 | 0.162 | 0.1616 |
| family_random_forest_C | 0.1355 | 0.4335 | 0.24 | 0.1616 |
| selected_A | 0.1237 | 0.4125 | 0.1603 | 0.1616 |
| selected_all | 0.1268 | 0.4101 | 0.2011 | 0.1616 |
| selected_C | 0.1268 | 0.4101 | 0.2011 | 0.1616 |
| fold_train_prior | 0.1355 | 0.4423 | 0.1616 | 0.1616 |

Pas de recalibration apprise : aucun benefice de sigmoide/isotone n’est revendique sans essai. Elles demanderaient une nouvelle procedure interne groupee et un budget distinct ; ajouter un calibrateur selon les scores externes invaliderait la comparaison telle que preregistree.

## Incertitude appariee

| metric | lower | upper | valid_replicates | replicates | left | right | observed_difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f1 | 0.0426 | 0.167 | 400 | 400 | selected_all | initial_GB_C | 0.1065 |
| average_precision | -0.0287 | 0.0422 | 400 | 400 | selected_all | initial_GB_C | 0.0068 |
| brier | -0.0015 | 0.0103 | 400 | 400 | selected_all | initial_GB_C | 0.0041 |
| f1 | 0.0095 | 0.153 | 400 | 400 | selected_A | initial_GB_A | 0.077 |
| average_precision | -0.013 | 0.0507 | 400 | 400 | selected_A | initial_GB_A | 0.0203 |
| brier | -0.0069 | 0.0004 | 400 | 400 | selected_A | initial_GB_A | -0.0033 |
| f1 | 0.0426 | 0.167 | 400 | 400 | selected_C | initial_GB_C | 0.1065 |
| average_precision | -0.0287 | 0.0422 | 400 | 400 | selected_C | initial_GB_C | 0.0068 |
| brier | -0.0015 | 0.0103 | 400 | 400 | selected_C | initial_GB_C | 0.0041 |
| f1 | 0.0267 | 0.1275 | 400 | 400 | selected_C | selected_A | 0.0754 |
| average_precision | -0.0146 | 0.0921 | 400 | 400 | selected_C | selected_A | 0.0392 |
| brier | -0.0051 | 0.0098 | 400 | 400 | selected_C | selected_A | 0.0031 |

## Equite, procedure globale

| attribute | category | groups | positive_groups | eligible | observed_rate | precision | recall | fpr | fnr | alert_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gender | Female | 464 | 70 | True | 0.1509 | 0.3174 | 0.5048 | 0.1929 | 0.4952 | 0.2399 |
| gender | Male | 712 | 120 | True | 0.1685 | 0.3896 | 0.5389 | 0.1712 | 0.4611 | 0.2331 |
| marital_status | Married | 536 | 68 | True | 0.1269 | 0.3048 | 0.5588 | 0.1852 | 0.4412 | 0.2326 |
| marital_status | Single | 386 | 97 | True | 0.2513 | 0.5085 | 0.5155 | 0.1672 | 0.4845 | 0.2547 |
| marital_status | Divorced | 254 | 25 | True | 0.0984 | 0.2209 | 0.48 | 0.1849 | 0.52 | 0.2139 |
| age_band | 50+ | 138 | 18 | True | 0.1304 | 0.3134 | 0.3889 | 0.1278 | 0.6111 | 0.1618 |
| age_band | 30-39 | 511 | 73 | True | 0.1429 | 0.3447 | 0.5068 | 0.1606 | 0.4932 | 0.21 |
| age_band | 40-49 | 259 | 27 | True | 0.1042 | 0.234 | 0.4074 | 0.1552 | 0.5926 | 0.1815 |
| age_band | 18-29 | 268 | 72 | True | 0.2687 | 0.447 | 0.625 | 0.284 | 0.375 | 0.3756 |

Comparer les differences et intervalles avec les references historiques dans fairness_before_after.csv et fairness_contrasts.csv. Le seuil choisi pour F1 peut amplifier certains taux de fausses alertes ou disparites. Les mesures internes d’equite ne sont pas une garantie de legitimite, ni une preuve causale.

## Limites et arret

21 configurations historiques deja explorees, analyses globales avant split, donnees generees, generateur de badgeages et droits inconnus. Les plis externes reutilises ne creent pas une population externe ; le bootstrap sur OOF fixes n’inclut pas tous les reentrainements. AP, F1, pertes, temps, stabilite et complexite ne suffisent pas a autoriser un usage individuel. Pas de nouvelles donnees synthetiques, test final, push, recommandations RH definitives ou soutenance. Les tests, erreurs et revue visuelle figurent dans BILAN_ETAPE_11.md et verification_etape_11.json.
