# Protocole d’amélioration avancée — proposition 11 ter v1

14 décembre 2026. **Proposition à examiner, non autorisée à l’exécution.** L’utilisateur a explicitement rouvert la sélection, puis demandé un arrêt après préparation. Aucun apprentissage sur les données RH n’est lancé ici. Le test final reste fermé ; son autorisation ne découle ni de l’ancien audit réussi ni de cette proposition.

## 1. Justification, acquis et nouvelle exposition à la sélection

Les 105 fits initiaux, 30 diagnostics initiaux, 522 fits d’optimisation et 31 tests fictifs du verrou final sont déjà documentés. Ils ne seront pas relancés pour produire cette étude. Les trois annexes et les 12 fits housing restent préservés.

Le candidat C fixe régularisé a AP train≈0,773446 et validation≈0,468820, contre 0,931045/0,411690 initialement. L’écart est réduit mais reste notable. Les scores au seuil 0,5 et ceux aux seuils optimisés restent séparés. Le compromis logistique/boosting est conservé : la logistique externe a de meilleures pertes et une AUC légèrement meilleure, le boosting une meilleure AP/Precision/F1. Références : `AUDIT_PERFORMANCE_GENERALISATION.md` et `BILAN_VERIFICATIONS_AVANT_11BIS.md`.

Les validations externes de développement ont déjà été vues. Cette réouverture accroît le biais de sélection ; une CV imbriquée n’efface pas les choix motivés par ces résultats antérieurs. « Externe » signifie hors apprentissage dans la boucle, pas nouvelle évaluation aveugle. Les intervalles sont exploratoires et conditionnels aux prédictions obtenues ; aucune promesse de performance inconnue n’est faite.

## 2. Préservation et espace de travail

Code nouveau dans `experiments/etape11ter_v1/`, modèles futurs dans `models/amelioration_avancee_v1/`, sorties privées dans `results/metrics/amelioration_avancee_v1/`. Version et empreintes identifient la proposition ; aucun commit ou push n’est effectué. Les 58 sources figées, modèles A/C, manifestes, seuils, protocole final et son verrou ne sont pas modifiés. Les preuves et snapshots sont conservés dans le nouvel espace, pas à la place des anciens.

Les valeurs du test ne sont ni lues ni hachées à nouveau. Ses empreintes déjà consignées demeurent des preuves fournies. Les originaux bruts peuvent être hachés pour contrôler l’intégrité, jamais relus analytiquement pour extraire les observations réservées. Les tables de développement sont les seuls jeux analytiques autorisés. Une divergence d’empreinte arrête le travail.

## 3. Hypothèses et représentations

H1 : CatBoost peut exploiter des catégories et interactions sans One-Hot externe. H2 : HGB peut offrir un compromis utile par histogrammes et régularisation. H3 : une complexité GB réduite peut améliorer validation et écart train-validation. H4 : cinq caractéristiques professionnelles dérivées peuvent apporter une information utile. H5 : une calibration hors groupe peut améliorer les pertes sans dégrader le classement. Aucun gain n’est présumé.

A = 21 variables professionnelles historiques. C = A + AverageDailyHours, 22. F = A + cinq ajouts, **26**. G = C + cinq ajouts, **27**. Les colonnes ordonnées sont dans `manifests/proposal.json` et `configurations.csv`. Aucun ID, groupe, partition, cible, âge, genre ou statut matrimonial dans les prédicteurs. Les mêmes salariés et plis s’appliquent partout.

H n’est pas retenu dans cette première proposition : B/D et leurs badgeages existent déjà ; des variations mensuelles nécessiteraient une nouvelle procédure d’isolation. Pas de retour aux badgeages globaux. Soustraire 8 de AverageDailyHours est redondant et n’est pas présenté comme un nouveau signal. Présence ne signifie ni travail effectif ni heures supplémentaires.

## 4. Grille exacte de 16 configurations

Le tableau contient toutes les configurations nouvelles, sans produit cartésien. Les paramètres communs sont répétés dans le JSON pour lever les ambiguïtés. Les valeurs implicites non modifiées sont celles des versions figées ; `get_params`/`get_all_params` effectifs et leurs empreintes seront consignés lors de la future exécution. L’early stopping est interdit ici ; aucun eval_set externe, aucun GPU, une graine 42 et un thread par modèle.


| ID | Algorithme | Dataset | Colonnes | Hyperparamètres exacts proposés | Hypothèse | Comparaison | Fits directs | Intérêt |
|---|---|---|---|---|---|---|---|---|
| 11ter_v1_01 | catboost | A | 21 | {"allow_writing_files": false, "boosting_type": "Ordered", "bootstrap_type": "Bernoulli", "depth": 3, "eval_metric": "Logloss", "grow_policy": "SymmetricTree", "iterations": 300, "l2_leaf_reg": 5.0, "learning_rate": 0.05, "loss_function": "Logloss", "nan_mode": "Min", "one_hot_max_size": 1, "random_seed": 42, "random_strength": 1.0, "subsample": 0.8, "task_type": "CPU", "thread_count": 1, "use_best_model": false, "verbose": false} | Catégories natives et boosting ordonné régularisé | Hist. GB même représentation ; A/C mêmes réglages | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_02 | catboost | A | 21 | {"allow_writing_files": false, "boosting_type": "Ordered", "bootstrap_type": "Bernoulli", "depth": 4, "eval_metric": "Logloss", "grow_policy": "SymmetricTree", "iterations": 300, "l2_leaf_reg": 10.0, "learning_rate": 0.025, "loss_function": "Logloss", "nan_mode": "Min", "one_hot_max_size": 1, "random_seed": 42, "random_strength": 1.0, "subsample": 0.8, "task_type": "CPU", "thread_count": 1, "use_best_model": false, "verbose": false} | Bloc plus profond mais apprentissage ralenti et pénalisé | Bloc CB1, pas effet isolé de chaque paramètre | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_03 | catboost | C | 22 | {"allow_writing_files": false, "boosting_type": "Ordered", "bootstrap_type": "Bernoulli", "depth": 3, "eval_metric": "Logloss", "grow_policy": "SymmetricTree", "iterations": 300, "l2_leaf_reg": 5.0, "learning_rate": 0.05, "loss_function": "Logloss", "nan_mode": "Min", "one_hot_max_size": 1, "random_seed": 42, "random_strength": 1.0, "subsample": 0.8, "task_type": "CPU", "thread_count": 1, "use_best_model": false, "verbose": false} | Catégories natives et boosting ordonné régularisé | Hist. GB même représentation ; A/C mêmes réglages | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_04 | catboost | C | 22 | {"allow_writing_files": false, "boosting_type": "Ordered", "bootstrap_type": "Bernoulli", "depth": 4, "eval_metric": "Logloss", "grow_policy": "SymmetricTree", "iterations": 300, "l2_leaf_reg": 10.0, "learning_rate": 0.025, "loss_function": "Logloss", "nan_mode": "Min", "one_hot_max_size": 1, "random_seed": 42, "random_strength": 1.0, "subsample": 0.8, "task_type": "CPU", "thread_count": 1, "use_best_model": false, "verbose": false} | Bloc plus profond mais apprentissage ralenti et pénalisé | Bloc CB1, pas effet isolé de chaque paramètre | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_05 | hist_gradient_boosting | A | 21 | {"categorical_features": "from_dtype", "class_weight": null, "early_stopping": false, "interaction_cst": null, "l2_regularization": 1.0, "learning_rate": 0.05, "loss": "log_loss", "max_bins": 255, "max_depth": 2, "max_features": 1.0, "max_iter": 200, "max_leaf_nodes": 7, "min_samples_leaf": 24, "monotonic_cst": null, "random_state": 42, "verbose": 0, "warm_start": false} | Histogrammes et catégories natives, complexité bornée | GB historique ; A/C appariés | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_06 | hist_gradient_boosting | A | 21 | {"categorical_features": "from_dtype", "class_weight": null, "early_stopping": false, "interaction_cst": null, "l2_regularization": 5.0, "learning_rate": 0.05, "loss": "log_loss", "max_bins": 255, "max_depth": 3, "max_features": 1.0, "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 40, "monotonic_cst": null, "random_state": 42, "verbose": 0, "warm_start": false} | Bloc de régularisation/structure alternatif | HGB1, pas effet isolé de chaque paramètre | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_07 | hist_gradient_boosting | C | 22 | {"categorical_features": "from_dtype", "class_weight": null, "early_stopping": false, "interaction_cst": null, "l2_regularization": 1.0, "learning_rate": 0.05, "loss": "log_loss", "max_bins": 255, "max_depth": 2, "max_features": 1.0, "max_iter": 200, "max_leaf_nodes": 7, "min_samples_leaf": 24, "monotonic_cst": null, "random_state": 42, "verbose": 0, "warm_start": false} | Histogrammes et catégories natives, complexité bornée | GB historique ; A/C appariés | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_08 | hist_gradient_boosting | C | 22 | {"categorical_features": "from_dtype", "class_weight": null, "early_stopping": false, "interaction_cst": null, "l2_regularization": 5.0, "learning_rate": 0.05, "loss": "log_loss", "max_bins": 255, "max_depth": 3, "max_features": 1.0, "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 40, "monotonic_cst": null, "random_state": 42, "verbose": 0, "warm_start": false} | Bloc de régularisation/structure alternatif | HGB1, pas effet isolé de chaque paramètre | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_09 | gradient_boosting | C | 22 | {"ccp_alpha": 0.0, "learning_rate": 0.05, "loss": "log_loss", "max_depth": 1, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 12, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 200, "n_iter_no_change": null, "random_state": 42, "subsample": 0.8, "tol": 0.0001, "validation_fraction": 0.1, "verbose": 0, "warm_start": false} | Limiter les interactions à des souches | GB C historique, seule profondeur changée | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_10 | gradient_boosting | C | 22 | {"ccp_alpha": 0.0, "learning_rate": 0.05, "loss": "log_loss", "max_depth": 2, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 40, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 200, "n_iter_no_change": null, "random_state": 42, "subsample": 0.8, "tol": 0.0001, "validation_fraction": 0.1, "verbose": 0, "warm_start": false} | Réduire la mémorisation par feuilles plus grandes | GB C historique, seule taille minimale de feuille changée | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_11 | gradient_boosting | F | 26 | {"ccp_alpha": 0.0, "learning_rate": 0.05, "loss": "log_loss", "max_depth": 2, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 12, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 200, "n_iter_no_change": null, "random_state": 42, "subsample": 0.8, "tol": 0.0001, "validation_fraction": 0.1, "verbose": 0, "warm_start": false} | Ablation professionnelle : cinq variables dérivées | GB A historique, architecture identique | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_12 | gradient_boosting | G | 27 | {"ccp_alpha": 0.0, "learning_rate": 0.05, "loss": "log_loss", "max_depth": 2, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 12, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 200, "n_iter_no_change": null, "random_state": 42, "subsample": 0.8, "tol": 0.0001, "validation_fraction": 0.1, "verbose": 0, "warm_start": false} | Même FE en présence de AverageDailyHours | GB C historique ; F/G mêmes réglages | 15 internes + 5 externes = 20 | Classement/calibration sous validation groupée |
| 11ter_v1_13 | calibrated_gradient_boosting | A | 21 | {"base": {"ccp_alpha": 0.0, "learning_rate": 0.05, "loss": "log_loss", "max_depth": 2, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 12, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 200, "n_iter_no_change": null, "random_state": 42, "subsample": 0.8, "tol": 0.0001, "validation_fraction": 0.1, "verbose": 0, "warm_start": false}, "isotonic": {"increasing": true, "out_of_bounds": "clip", "y_max": 1.0, "y_min": 0.0}, "method": "sigmoid", "minimum_independent_groups_per_class": 20, "sigmoid": {"C": 1000000.0, "input": "logit(p), clipping=1e-12", "max_iter": 2000, "random_state": 42, "require_positive_slope": true, "solver": "lbfgs", "tol": 1e-08}} | Probabilités plus fiables à classement aussi préservé que possible | Même GB non calibré ; pas nouvelle recherche d’architecture | 20 calibrateurs + bases partagées | Classement/calibration sous validation groupée |
| 11ter_v1_14 | calibrated_gradient_boosting | A | 21 | {"base": {"ccp_alpha": 0.0, "learning_rate": 0.05, "loss": "log_loss", "max_depth": 2, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 12, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 200, "n_iter_no_change": null, "random_state": 42, "subsample": 0.8, "tol": 0.0001, "validation_fraction": 0.1, "verbose": 0, "warm_start": false}, "isotonic": {"increasing": true, "out_of_bounds": "clip", "y_max": 1.0, "y_min": 0.0}, "method": "isotonic", "minimum_independent_groups_per_class": 20, "sigmoid": {"C": 1000000.0, "input": "logit(p), clipping=1e-12", "max_iter": 2000, "random_state": 42, "require_positive_slope": true, "solver": "lbfgs", "tol": 1e-08}} | Probabilités plus fiables à classement aussi préservé que possible | Même GB non calibré ; pas nouvelle recherche d’architecture | 20 calibrateurs + bases partagées | Classement/calibration sous validation groupée |
| 11ter_v1_15 | calibrated_gradient_boosting | C | 22 | {"base": {"ccp_alpha": 0.0, "learning_rate": 0.05, "loss": "log_loss", "max_depth": 2, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 12, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 200, "n_iter_no_change": null, "random_state": 42, "subsample": 0.8, "tol": 0.0001, "validation_fraction": 0.1, "verbose": 0, "warm_start": false}, "isotonic": {"increasing": true, "out_of_bounds": "clip", "y_max": 1.0, "y_min": 0.0}, "method": "sigmoid", "minimum_independent_groups_per_class": 20, "sigmoid": {"C": 1000000.0, "input": "logit(p), clipping=1e-12", "max_iter": 2000, "random_state": 42, "require_positive_slope": true, "solver": "lbfgs", "tol": 1e-08}} | Probabilités plus fiables à classement aussi préservé que possible | Même GB non calibré ; pas nouvelle recherche d’architecture | 20 calibrateurs + bases partagées | Classement/calibration sous validation groupée |
| 11ter_v1_16 | calibrated_gradient_boosting | C | 22 | {"base": {"ccp_alpha": 0.0, "learning_rate": 0.05, "loss": "log_loss", "max_depth": 2, "max_features": null, "max_leaf_nodes": null, "min_impurity_decrease": 0.0, "min_samples_leaf": 12, "min_samples_split": 2, "min_weight_fraction_leaf": 0.0, "n_estimators": 200, "n_iter_no_change": null, "random_state": 42, "subsample": 0.8, "tol": 0.0001, "validation_fraction": 0.1, "verbose": 0, "warm_start": false}, "isotonic": {"increasing": true, "out_of_bounds": "clip", "y_max": 1.0, "y_min": 0.0}, "method": "isotonic", "minimum_independent_groups_per_class": 20, "sigmoid": {"C": 1000000.0, "input": "logit(p), clipping=1e-12", "max_iter": 2000, "random_state": 42, "require_positive_slope": true, "solver": "lbfgs", "tol": 1e-08}} | Probabilités plus fiables à classement aussi préservé que possible | Même GB non calibré ; pas nouvelle recherche d’architecture | 20 calibrateurs + bases partagées | Classement/calibration sous validation groupée |


**Répartition :** CatBoost 4, HGB 4, régularisation GB C 2, FE F/G 2, calibrations A/C×2 méthodes 4. Elle remplace la répartition indicative 4+4+4+4 pour réserver explicitement des places et un budget à la calibration. Il n’y a pas 16 configurations plus des variantes cachées. Profondeur GB=1 et feuille=40 isolent chacune un paramètre ; subsample=0,6 et 400×0,025 ne sont pas ajoutés. Les deux blocs CB/HGB changent plusieurs paramètres : ne pas leur attribuer un effet isolé.

Les références historiques A/C fixes non pondérées restent incluses dans les comparaisons mais ne sont pas de nouvelles configurations. Leur réutilisation exige même cohorte, variables, plis, bibliothèque, prétraitement, paramètres et convention de scores. Les prédictions OOF `inner_final` et métriques `fit_log` sont des résultats de configurations fixes. Les OOF `family_*`/`selected_*` sont des procédures, à analyser séparément.

## 5. Préparation des catégories, NA et ordinales

CatBoost : quatre catégories nominales explicites (business_travel, department, education_field, job_role), chaînes ; NA vers sentinelle réservée, contrôlée contre les collisions. Pas de One-Hot externe. Notes ordinales et niveaux restent numériques à domaines validés, NA numériques natifs `nan_mode=Min`. Aucune moyenne/médiane d’une validation ni target encoding externe. Les statistiques internes CatBoost n’utilisent que le train courant. Le mécanisme ordonné ne supprime ni la nécessité des groupes ni les effets de copies présentes dans le train ; il ne justifie pas une interprétation indépendante des scores train.

HGB : `categorical_features=from_dtype`, pandas Categorical appris sur le seul train ; catégories nouvelles explicitement converties en NA et traitées par le modèle. Au plus 255 modalités par colonne dans le train, sinon arrêt. NA numériques natifs, pas d’imputation ni scaler automatique. Notes ordinales numériques à domaines contrôlés. `early_stopping=False` évite un split interne non groupé.

GB et F/G : mêmes traitements historiques (médiane quantitative, mode ordinal/nominal, One-Hot, sans scaler arbre). `satisfaction_min` est ordinale et reçoit le **mode**, pas une moyenne. Les nouveaux comptages et ratios quantitatifs reçoivent la médiane du train ; toute valeur imputée reste une représentation estimée. Colonnes entièrement indéterminées dans train : arrêt selon les gardes existantes, pas un zéro silencieux.

## 6. Feature Engineering retenu et refusé

`manager_tenure_ratio` = années manager / ancienneté entreprise seulement si ancienneté>0, manager≥0 et manager≤ancienneté ; sinon NA dans la nouvelle variable, sans correction de la source. `relative_monthly_income` = salaire / médiane de train du couple métier+niveau, si au moins 10 familles indépendantes ; replis métier, niveau, puis médiane globale de train. Une famille compte une seule fois. Les clés et salaires doivent être cohérents dans une famille ; `groups` est métadonnée de fit séparée de X. Catégorie nouvelle : repli prévu, aucune statistique du lot prédit.

`satisfaction_min` = minimum disponible de EnvironmentSatisfaction et JobSatisfaction ; NA si aucune. `satisfaction_low_count` = nombre de réponses ≤2 parmi ces deux questions ; NA si toutes deux absentes, comptage partiel explicitement indiqué. WorkLifeBalance a d’autres libellés et n’entre pas dans cet agrégat. `survey_missing_count` = nombre de NA des trois questions avant toute imputation. Un manque n’est pas une note faible. Le comptage « questionnaire incomplet » est écarté comme redondant avec ce compte.

La moyenne/dispersion de notes et les produits de notes ne sont pas retenus : leurs distances ne sont pas validées psychométriquement. Le minimum commun est une convention de représentation, pas un diagnostic de bien-être. Le compte de notes≤2 est un seuil de représentation annoncé, pas une frontière médicale.

**Constructions écartées :** expérience extérieure = TotalWorkingYears−YearsAtCompany (périmètres non assurés : même type de poste contre ancienneté d’entreprise), ancienneté/expérience pour la même raison, ratio promotion/ancienneté (augmentation individuelle selon CESI, promotion selon le nom), jours de formation/expérience (fenêtres et unités incompatibles avec l’interprétation proposée). Aucun renommage ou résultat négatif arbitrairement corrigé. Salaire toujours brut INR/mois selon le sujet.

## 7. Ablations et comparaisons principales

1. Même GB régularisé : A→F, C→G, F↔G ; isole le bloc de cinq caractéristiques et l’ajout de présence, pas chacune des cinq séparément. Aucune revendication d’effet propre d’un ajout sans ablation supplémentaire, non budgétée.
2. Même représentation A/C : références GB contre CB/HGB ; l’effet est celui du système algorithme+préparation adaptée, pas d’un estimateur artificiellement isolé de son encodage.
3. GB C profondeur 1 ou feuille 40 contre GB C historique, mêmes autres paramètres.
4. Même base GB A/C : aucune calibration contre sigmoïde/isotone. Distinguer classement, qualité probabiliste et effet du seuil.

La sélection supervisée globale n’est pas exécutée. VarianceThreshold, corrélations et L1 ont déjà des éléments de diagnostic ; MI/SelectKBest/RFE ne sont pas ajoutés sans une hypothèse et une place dans la grille. La permutation servira à expliquer, pas à réoptimiser le jeu de variables dans cette campagne.

## 8. Validation groupée et calibration sans fuite

Réutiliser les cinq plis externes et les trois plis internes par train externe déjà figés. Aucun nouveau split de développement/test. Tous les traitements appris (dont salaires) sont refaits dans le train courant, avec des objets neufs. Les sources et clés des OOF sont hachées, alignées et contrôlées.

Pour chaque configuration non calibrée : trois fits internes par train externe, puis un fit sur tout ce train externe pour l’évaluation de la configuration fixe ; sauvegarder cet objet et les scores train/validation. Le choix de la procédure globale/A/C est fait **seulement sur les scores internes**, puis routé vers ces prédictions externes déjà obtenues. Ne pas choisir le seuil ou le modèle depuis le pli externe.

Pour calibrer dans une validation interne j : le train interne est subdivisé en **trois sous-plis stratifiés par groupes**. Entraîner les bases A/C sur les deux sous-plis restants, construire des scores OOF de calibration, ajuster le calibrateur sur ces scores, puis l’appliquer au score du modèle de base entraîné sur tout le train interne vers la validation j. Ces derniers scores de base sont réutilisés du cache historique strictement identique `inner_outer_k` ; s’ils ne sont pas réutilisables, arrêt avant la campagne, pas de budget caché.

Les sous-plis supplémentaires sont un troisième niveau réservé à la calibration, sans modifier les affectations principales. Seeds = 42+100×outer+10×inner ; leurs affectations de groupes sont préparées et hachées. Deux méthodes de calibration partagent les mêmes scores de base, mais jamais leurs ajustements. Seuil de support : 20 familles de chaque classe au minimum pour apprendre un calibrateur ; insuffisance = arrêt du bras, sans diminuer ce seuil.

Pour évaluer ensuite sur un pli externe : calibrateur appris sur les OOF des trois plis internes de tout le train externe, modèle de base entraîné sur tout le train externe, puis application à la validation externe qui n’a servi ni au modèle ni au calibrateur. Dix bases A/C sont refittées et conservées pour donner des objets hors entraînement inspectables, des scores train et des permutations ; elles sont comptées et ne constituent pas une relance des 522 fits. Vérifier la reproduction de leurs probabilités par rapport au cache historique.

Sigmoïde proposée : régression logistique sur logit des probabilités, clipping à 10⁻¹², C=10⁶, lbfgs, 2000 itérations max, tol=10⁻⁸. C’est une calibration **de type Platt**, pas une revendication d’identité à la méthode privée scikit-learn avec lissage de cibles. Pente positive exigée ; sinon arrêt, pas de retournement opportuniste. Isotone : croissante, bornes [0,1], clip hors du domaine des scores. Elle peut créer des égalités, surapprendre et produire 0/1 ; Log Loss utilise la convention numérique figée. Aucun résultat d’entraînement du calibrateur n’est présenté comme son évaluation indépendante.

## 9. Sélection et seuils

Dans chaque train externe : moyenne non pondérée d’AP des validations internes, tolérance de départage 0,005 du meilleur AP. Dans cette bande : moins de variables brutes ; absence de calibrateur ; moins d’arbres/feuilles maximales déclarés, puis Brier OOF interne inférieur, écart-type AP inférieur, identifiant lexical. Les limites de complexité entre familles sont des conventions académiques, pas une mesure universelle de complexité effective. Aucun départage appris sur l’externe.

Seuil de chaque configuration = maximum F1 sur ses scores OOF internes, égalité à 10⁻¹² : seuil le plus grand, règle `p>=t`. Pour les modèles calibrés, utiliser exclusivement les scores calibrés OOF internes. Montrer aussi le seuil natif 0,5 ; F2 reste descriptif et ne remplace pas F1. Aucune capacité ou coût RH inventé. Seuils historiques A/C inchangés.

Sélection finale : les 16 configurations fixes ont déjà chacune leurs cinq validations externes avec leurs paramètres fixes et objets conservés. Cette CV complète est exactement la CV cinq plis nécessaire pour choisir sur tout le développement : réutiliser ses scores, **zéro fit supplémentaire**, après contrôle strict de l’identité. Le choix final utilise AP moyenne et les départages ci-dessus. Les seuils proposés sont appris sur les OOF de cette phase de sélection uniquement. Ces scores sont exposés et sélectionnés ; ne jamais les annoncer comme une dernière validation indépendante.

## 10. Critères d’acceptation proposés, à valider avant campagne

**Voie 1 : nouveau classement/modèle.** Comparer le gagnant unique fixé par la règle finale au GB C fixe historique sur les mêmes observations/plis. Gain AP moyenne≥**0,02**, au moins 4/5 différences AP non négatives, borne basse bootstrap apparié de ΔAP>0. Aucun remplacement par le deuxième meilleur si le gagnant échoue aux gardes : conserver l’historique. La procédure sélectionnée imbriquée est comparée séparément à la procédure historique, sans la confondre avec cette configuration fixe.

Gardes secondaires, valeurs proposées académiques : ΔBrier≤+0,005 ; ΔLogLoss≤+0,02 ; ΔF1≥−0,02 ; ΔRecall≥−0,03 ; ΔFPR≤+0,02 ; écart-type AP des plis≤historique+0,02 ; écart AP train−validation au plus égal à celui de la référence fixe. Les écarts de classes sont évalués aux seuils propres et aussi à 0,5 pour interpréter l’effet du seuil. Une baisse des deux scores ne suffit pas. Ces marges ne sont pas des exigences métier validées.

Équité : garder 30 familles et 10 de chaque classe. Parmi catégories admissibles communes, bootstrap apparié des différences de disparités maximales par attribut. Borne supérieure de l’aggravation du gap Recall≤0,05 et du gap FPR≤0,03 ; si moins de 1 900 réplications exploitables ou pas deux catégories admissibles pour genre/âge/statut marital, verdict d’adoption insuffisamment étayé, pas seuil abaissé. Les autres taux et incertitudes restent visibles. Aucun critère ne vaut certification d’équité.

**Voie 2 : calibration seule d’une base historique.** Une transformation strictement croissante ne peut améliorer l’AP/AUC dans un même pli ; exiger +0,02 serait incohérent pour une simple sigmoïde. Ne pas prétendre à un gain de classement. Préserver AP moyenne et AUC à −0,005 près, borne basse bootstrap ΔAP≥−0,005 ; baisse Brier≥0,005 et Log Loss≥0,01, borne supérieure bootstrap ΔBrier<0, amélioration Brier dans au moins 4/5 plis, mêmes gardes de décision/équité. Choisir la méthode selon Brier interne sous garde AP, pas en triant le test. Cette voie doit être explicitement approuvée avec le plan ; si non acceptée, la calibration reste diagnostique. Elle ne change pas le critère principal des autres candidats.

Les contraintes sont volontairement exigeantes et peuvent ne retenir aucun changement. Les intervalles après sélection restent exploratoires et biaisés par l’exposition au développement ; il n’y a pas de preuve statistique universelle de gain, ni de contrôle complet des comparaisons multiples. Si résultats proches ou incertains, conserver la simplicité, la minimisation et les objets historiques. Toute proposition d’adoption reste soumise à autorisation, nouveaux manifestes et audit.

## 11. Métriques, incertitude, erreurs et stabilité

AP principale ; Precision, Recall, F1, F2 descriptif, ROC-AUC, Balanced Accuracy, confusion, FP/FN/alertes, Brier, Log Loss, courbes de fiabilité à dix bins fixes. Moyennes/écarts-types ddof=1/min/max des cinq plis, distributions et écarts train-validation. Les métriques OOF regroupées sont rapportées à part ; les échelles calibrées entre plis peuvent modifier ces métriques regroupées sans améliorer chaque pli.

Bootstrap 2 000 réplications, seed42, mêmes tirages pour toutes les paires. Échantillonner des familles entières **dans chaque pli de validation** pour conserver la définition de la moyenne non pondérée des cinq AP, puis moyenner les différences de plis. Recalculer séparément les métriques OOF regroupées avec leur propre libellé. IC percentiles95 %, méthode linéaire ; moins de1 900 réplications valides = fragile, aucun remplacement favorable des tirages. Les trains partagés et la sélection répétée ne sont pas couverts par ces intervalles.

Comparer les FP/FN historiques et nouveaux de façon agrégée par métier, satisfaction, ancienneté, déplacements, présence et manques. Taux et effectifs sont visibles ; aucune liste individuelle publique. Le temps inclut séparément fit, transformation, prédiction, calibration et explication ; pas d’énergie inventée.

## 12. Learning Curves exactes

Références exactes A/C régularisées historiques, seuil0,5 commun, AP/AUC/F1/Brier/LogLoss train-validation. Pour chaque train externe, sous-échantillons emboîtés de familles entières par classe, fractions25/50/75/100 %. RNG seed42+outer, ordre lexical des groupes avant permutation ; arrondi inférieur **par classe**. Les lignes de validation restent identiques. A/C partagent les mêmes sous-ensembles.

Les affectations préparées sont des sous-ensembles diagnostiques du train, jamais un changement du split principal. Les 100 % réutilisent les dix résultats historiques de sélection finale exacts, sous contrôles de versions/paramètres/plis ; pas les résultats d’une procédure qui change de configuration selon le pli.


| Pli | Fraction | Familles train | Lignes train | Familles positives |
|---|---|---|---|---|
| 1 | 0.25 | 235 | 705 | 38 |
| 1 | 0.5 | 470 | 1410 | 76 |
| 1 | 0.75 | 705 | 2115 | 114 |
| 1 | 1.0 | 941 | 2823 | 152 |
| 2 | 0.25 | 235 | 705 | 38 |
| 2 | 0.5 | 470 | 1410 | 76 |
| 2 | 0.75 | 705 | 2115 | 114 |
| 2 | 1.0 | 941 | 2823 | 152 |
| 3 | 0.25 | 235 | 705 | 38 |
| 3 | 0.5 | 470 | 1410 | 76 |
| 3 | 0.75 | 705 | 2115 | 114 |
| 3 | 1.0 | 940 | 2820 | 152 |
| 4 | 0.25 | 235 | 705 | 38 |
| 4 | 0.5 | 470 | 1410 | 76 |
| 4 | 0.75 | 705 | 2115 | 114 |
| 4 | 1.0 | 941 | 2823 | 152 |
| 5 | 0.25 | 235 | 705 | 38 |
| 5 | 0.5 | 470 | 1410 | 76 |
| 5 | 0.75 | 705 | 2115 | 114 |
| 5 | 1.0 | 941 | 2823 | 152 |


Les trois nouvelles tailles pour deux modèles et cinq plis représentent 30 fits diagnostiques. Les courbes sont des diagnostics, pas de nouveaux essais d’hyperparamètres. Si scores train/validation sont tous deux faibles, un biais important peut être envisagé ; un plateau ou un écart ne prouve pas à lui seul quel mécanisme génère les badgeages.

## 13. Budget maximal exact

| Objet | Nouveaux fits |
|---|---:|
| 12 configurations non calibrées ×5×3 internes | 180 modèles de base |
| Sous-CV calibration A/C ×5×3×3, partagée entre méthodes | 90 modèles de base |
| 4 calibrations ×5×3 internes | 60 calibrateurs |
| 12 configurations non calibrées ×5 refits externes | 60 modèles de base |
| Bases A/C externes inspectables ×5 | 10 modèles de base |
| 4 calibrations ×5 ajustements externes | 20 calibrateurs |
| Sélection finale : réutilisation exacte des objets/OOF cinq plis | 0 |
| **Campagne comparative** | **420 =340 bases+80 calibrateurs** |
| Learning Curves25/50/75 % | 30 bases |
| **Maximum avant toute adoption** | **450 fits** |
| Après autorisation d’adoption distincte : paire nouvelle A/C, ou deux calibrateurs sur bases historiques réutilisées | au plus2 |
| **Plafond total incluant cette adoption ultérieure** | **452 fits** |

Chaque configuration non calibrée a20 fits directs. Chaque variante calibrée a20 ajustements de calibrateur ; les100 modèles de base communs sont comptés une seule fois. Les30 diagnostics sont séparés des420. Les calibrateurs sont des fits, pas des opérations gratuites. Les tests fictifs ne sont pas des ajustements RH et sont comptés séparément dans les preuves.

Le budget n’autorise pas à entraîner maintenant les deux objets complets. Aucun candidat de remplacement n’est créé automatiquement. Un échec/tentative consomme le budget ; pas de répétition silencieuse, de grille complétée ni de références supplémentaires. Plafond mur90 minutes, CPU un thread ; dépassement, erreur, warning non résolu, mémoire insuffisante ou cache non réutilisable ⇒ arrêt et bilan d’incomplétude, sans interpréter les configurations non terminées comme mauvaises. Le plafond n’est pas une promesse de durée.

## 14. Explicabilité et robustesse préparées

Conserver les objets par pli pour les explications hors entraînement. Importances internes : expliquer les biais et rattacher les colonnes encodées à leurs variables métiers. Permutation : diminution AP sur validation de développement avec l’objet appris correspondant, dix répétitions seed42 ; permuter des **blocs de trois membres par famille**, dans l’ordre fixe des membres, jamais des lignes supposées indépendantes. Permutations conjointes prédéfinies pour les variables corrélées de carrière ou salaire/niveau ; aucune suppression décidée depuis le test.

PDP/ICE seulement sur supports plausibles du développement, avec vérification des combinaisons âge/ancienneté/niveau/salaire ; ne pas extrapoler des notes fractionnaires comme réponses réelles. SHAP est facultatif : compatibilité et échelle (raw/log-odds/probabilité) à établir, données de référence issues du train courant, exemples locaux privés ou fictifs. Bibliothèque non installée et aucune explication SHAP calculée ici. Les contributions et permutations ne démontrent pas la causalité et peuvent partager l’importance entre variables corrélées.

Robustesse : NA, catégories nouvelles, hauts salaires plausibles, ancienneté0, domaines invalides, schéma/types, reproductibilité et non-mutation. Les paramètres de prétraitement ne sont jamais réappris dans les perturbations de validation. Les perturbations restent des diagnostics artificiels, pas des interventions causales sur un salarié.

## 15. Graphiques et pédagogie

Prévoir au plus12 panneaux principaux : AP/familles, ablations, régularisation+gaps, Learning Curves, ROC/PR, confusion, calibration, dispersion, seuils, erreurs, importances, équité/temps. Fusionner les panneaux redondants. Pour chacun : modèle/dataset/partition/métrique/seuil, observations/familles, unités, observation réellement mesurée, hypothèse et limite. Aucun graphique de nouvelle performance n’est fabriqué pendant la préparation.

Les trois guides complémentaires renvoient aux40 fiches et aux annexes existantes. Ils couvrent les notions nouvelles, formules, exemples et code, avec statut préparé/exécuté/non retenu. L’étude n’est pas une obligation supplémentaire inventée du sujet CESI.

## 16. Dépendances et conditions de lancement

HGB est disponible dans scikit-learn1.9.1 et un test fictif vérifie ses catégories natives, NA, catégories inconnues et early stopping désactivé. CatBoost1.2.10 : licence Apache2.0 et wheel CPython3.12 Windows64 vérifiées. Exigences déclarées NumPy<3 et Pandas<4 compatibles au niveau des versions avec nos2.5.5/3.1.2 ; **cela ne prouve pas la compatibilité binaire**. CatBoost n’est pas installé ; aucun test import/fit/sérialisation de ce moteur n’a été effectué.

Avant toute campagne : créer `.venv-11ter` séparé, garder les versions communes identiques, résoudre et figer les transitives (dont Plotly/Graphviz/six requis par CatBoost), faire un smoke test fictif des deux moteurs et sérialisation, pip check et les tests nouveaux. Aucun paquet ajouté au venv principal. Si les versions communes doivent changer, suspendre et soumettre une révision du protocole ; ne pas substituer une version silencieusement. Les10 bases de calibration servent aussi de référence dans cet environnement ; divergence au cache au-delà rtol10⁻¹⁰/atol10⁻¹² ⇒ arrêt.

Le registre est une proposition, pas une campagne exécutable déjà autorisée : `CAMPAIGN_AUTHORIZATION.template.json` est false. L’orchestrateur et les tests de bout en bout de la future campagne devront être finalisés après acceptation du plan, sans modifier ses choix, puis réussir avant le premier fit RH. Le notebook préparatoire ne contient aucun appel de lancement.

## 17. Arrêt, adoption et verdict futur

Aujourd’hui : arrêt après documents, prototypes, affectations de diagnostics et tests fictifs. Les16 scores n’existent pas encore ; il est impossible de dire si CatBoost/HGB/FE améliorent le candidat. L’audit indépendant précédent reste valide pour les objets historiques ; l’ouverture du test est suspendue pendant cette réouverture.

Après la campagne autorisée unique : rapport de résultats positifs/négatifs, méthodes non exécutées et incertitudes, proposition éventuelle d’adoption. Sans gain crédible, conserver A/C historiques. Avec accord utilisateur : nouveaux objets/manifestes versionnés, nouveau protocole final préenregistré gardant l’ancien, audit complémentaire, puis autorisation distincte du test882 observations. Ni adoption ni campagne n’ouvrent automatiquement le test.

