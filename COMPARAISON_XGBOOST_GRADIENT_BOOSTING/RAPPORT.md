# Comparaison contrôlée XGBoost / Gradient Boosting SAM

> Publication : résultats agrégés sur SAM ; aucune fusion vers master ni modification des modèles. Les mentions de non-publication ci-dessous décrivent l’état historique de fin des calculs.

**Modèle par défaut à conserver/proposer : Gradient Boosting SAM C.**
Le meilleur candidat numérique selon l'AP moyenne est XGBoost optimisé ; cette distinction
doit rester visible dans la proposition d'intégration académique.

Les gardes pour remplacer le GB de SAM par XGB ne passent pas toutes. Conserver GB ne signifie pas démontrer sa supériorité sur toutes les métriques.

## Pourquoi refaire la comparaison ?

Les anciens scores XGB de validation au seuil0,5 et de test au seuil abaissé ne
se comparaient pas directement aux scores SAM. Ici, deux configurations fixes
sont réentraînées sur les mêmes profils avec le même prétraitement et la même
politique de seuil. Aucun fichier déjà appris sur tout le corpus n'est traité
comme un modèle neuf dans la validation.

Sources lues sur la branche SAM au commit `6c2214bc63e1bc2684cada4baa8e588b8b3c62d2` :
[contrat des modèles](https://github.com/NacerEOP/CESI_HumanForYou_AI/blob/6c2214bc63e1bc2684cada4baa8e588b8b3c62d2/sam_ml/models.json)
et [prétraitement SAM](https://github.com/NacerEOP/CESI_HumanForYou_AI/blob/6c2214bc63e1bc2684cada4baa8e588b8b3c62d2/sam_ml/research/src/development_protocol.py).
Les configurations sont consignées dans PLAN_FIGE.json avant les nouveaux fits.

## Population, prétraitement et portée

Les 1 176 représentants de développement du collègue, dont190 départs, sont
utilisés pour les deux modèles. Les lignes test du conteneur préparé sont
écartées avant décodage des autres champs ; aucun fichier du test réservé SAM
n'est ouvert. Cette population n'est pas celle des3 528 mesures de développement
SAM et ne doit pas lui être assimilée. Les découpages historiques ne sont pas
garantis identiques : cette étude ne crée pas rétroactivement un test SAM
indépendant. Le corpus a déjà été exploré et les données sont synthétiques.

Les22 variables C sont renommées selon le schéma SAM. BusinessTravel est décodé
en catégories textuelles ; c'est un changement par rapport au codage ordinal du
notebook XGB initial. Les deux modèles utilisent les définitions exactes du
prétraitement arbre SAM, extraites sans importer son lecteur de données :
médiane quantitative, mode ordinal validé, mode nominal et One-Hot avec catégories
inconnues ignorées, sans scaling et sans indicateur manquant. Chaque prétraitement
est appris dans son train. Les tests vérifient l'identité des définitions AST et
des matrices transformées entre familles.

Le GB a les paramètres du candidat C de SAM :200 arbres, profondeur2, feuille12,
learning_rate0,05, subsample0,8, non pondéré. XGB :400 arbres, profondeur2,
learning_rate0,02, min_child_weight1, subsample0,7, colsample1, lambda5,
scale_pos_weight1, hist. Seed modèles42, aucun réglage supplémentaire ni calibration.

Cette expérience compare les **configurations sur une représentation commune**,
pas les prédictions des anciens objets déjà sauvegardés. L'environnement commun
utilise sklearn1.10.0 et XGBoost3.4.1 ; le kit SAM sauvegardé mentionne sklearn1.9.1.
La présence est celle du même export pour les deux familles ; elle représente
du badgeage, pas du travail effectif. Aucun prédicteur sensible ou identifiant.

## Évaluation et seuils

Cinq plis externes groupés et stratifiés, partition principale seed42. Trois
plis internes communs apprennent les seuils F1/F2 pour chaque modèle, sans jamais
utiliser les étiquettes du pli externe. Seuil0,5 comme témoin. Le seuil est le
même pour train/validation d'un ajustement ; il peut différer entre familles et
plis. Il n'existe pas de coût métier validé permettant de le dire optimal pour
l'entreprise. Les configurations sont fixes : aucune recherche imbriquée de
paramètres n'est réalisée dans cette campagne.

Une seconde partition seed2026 suit exactement les mêmes règles et sert de
sensibilité. Elle est rapportée séparément ; les deux répétitions ne sont pas
deux cohortes indépendantes. 80 fits de base réalisés en 18.0s.

## Résultats principaux : moyennes des cinq plis, seuils F1 internes

| Modèle | Accuracy | Précision | Recall / TPR | F1 | FPR |
| --- | --- | --- | --- | --- | --- |
| GB_SAM_C | 80.53 % | 42.07 % | 53.68 % | 46.71 % | 14.30 % |
| XGB_optimise | 82.57 % | 47.89 % | 50.00 % | 48.27 % | 11.16 % |

| procedure | ap_mean | ap_std | roc_auc_mean | brier_mean | log_loss_mean |
| --- | --- | --- | --- | --- | --- |
| GB_SAM_C | 0.4651 | 0.0824 | 0.7708 | 0.1130 | 0.3730 |
| XGB_optimise | 0.4898 | 0.0721 | 0.7741 | 0.1112 | 0.3682 |

AP évalue le classement des départs ; ROC-AUC la séparation des classes.
Accuracy = réponses correctes ; précision = départs parmi les alertes ;
recall/TPR = départs repérés ; F1 combine précision et recall ; FPR = fausses
alertes parmi les non-départs. FPR, Brier et Log Loss plus petits sont préférables.

![Comparaison](figures/01_comparaison.png)

## Incertitude et recommandation

Meilleure AP moyenne observée : **XGBoost optimisé**. Différence XGB−GB :
**+0.0247**, intervalle conditionnel à95 %
**[-0.0019 ; +0.0487]**.

| metric | gb | xgb | delta_xgb_minus_gb | conditional_lower | conditional_upper |
| --- | --- | --- | --- | --- | --- |
| ap | 0.4651 | 0.4898 | 0.0247 | -0.0019 | 0.0487 |
| roc_auc | 0.7708 | 0.7741 | 0.0033 | -0.0106 | 0.0171 |
| accuracy | 0.8053 | 0.8257 | 0.0204 | 0.0051 | 0.0357 |
| precision | 0.4207 | 0.4789 | 0.0581 | 0.0172 | 0.0992 |
| recall | 0.5368 | 0.5000 | -0.0368 | -0.0822 | 0.0064 |
| f1 | 0.4671 | 0.4827 | 0.0157 | -0.0237 | 0.0540 |
| fpr | 0.1430 | 0.1116 | -0.0314 | -0.0463 | -0.0163 |
| brier | 0.1130 | 0.1112 | -0.0018 | -0.0046 | 0.0010 |
| log_loss | 0.3730 | 0.3682 | -0.0048 | — | — |

Le bootstrap utilise2 000 tirages appariés de familles dans les plis de la
partition42, sur prédictions fixées. Il ne refait pas l'historique de sélection
des configurations, ni tous les apprentissages. Les trains se chevauchent ;
ces intervalles ne démontrent pas une supériorité sur une nouvelle population.

| critere | satisfait |
| --- | --- |
| ap_gain_at_least_002 | True |
| conditional_ap_lower_positive | False |
| four_folds_nonnegative | False |
| second_partition_same_direction | True |
| brier_guard | True |
| f1_guard | True |
| recall_guard | False |
| fpr_guard | True |
| fairness_guard | False |

L'audit Gender/MaritalStatus/tranches d'âge exige30 familles et10 par classe.
Les gardes d'écarts de recall/FPR ne certifient pas l'équité. Le détail est dans
`results/fairness_intervals.csv` et `results/fairness_rates.csv`.

La règle préétablie privilégie le candidat GB déjà livré dans SAM si XGB ne
démontre pas un avantage assez important et stable avec des compromis acceptables.
Ce choix de continuité n'est pas une preuve que GB domine toutes les métriques.
La proposition d'intégration ne remplace pas une validation finale indépendante
et ne modifie pas le modèle retenu historiquement dans le livrable du collègue.

## Sensibilité : seconde partition de développement

| procedure | ap_mean | ap_std | accuracy_mean | precision_mean | recall_mean | f1_mean | fpr_mean | brier_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB_SAM_C | 0.4681 | 0.0865 | 0.7951 | 0.4024 | 0.5789 | 0.4709 | 0.1633 | 0.1129 |
| XGB_optimise | 0.4991 | 0.0862 | 0.7865 | 0.3996 | 0.6000 | 0.4757 | 0.1775 | 0.1104 |

Différence AP XGB−GB : +0.0310. Aucun choix de la
partition la plus favorable et aucune moyenne mêlant des métriques ou seuils
différents pour construire artificiellement un meilleur résultat.

## Effet du seuil et écarts train–validation

| procedure | policy | accuracy_mean | precision_mean | recall_mean | f1_mean | fpr_mean |
| --- | --- | --- | --- | --- | --- | --- |
| GB_SAM_C | f1 | 0.8053 | 0.4207 | 0.5368 | 0.4671 | 0.1430 |
| GB_SAM_C | f2 | 0.6514 | 0.2818 | 0.7158 | 0.3997 | 0.3611 |
| GB_SAM_C | native | 0.8512 | 0.6102 | 0.2211 | 0.3236 | 0.0274 |
| XGB_optimise | f1 | 0.8257 | 0.4789 | 0.5000 | 0.4827 | 0.1116 |
| XGB_optimise | f2 | 0.6267 | 0.2746 | 0.7895 | 0.4058 | 0.4047 |
| XGB_optimise | native | 0.8469 | 0.6064 | 0.1632 | 0.2563 | 0.0213 |

| procedure | scope | ap_mean | ap_std | accuracy_mean | f1_mean |
| --- | --- | --- | --- | --- | --- |
| GB_SAM_C | train | 0.7648 | 0.0168 | 0.8869 | 0.6866 |
| GB_SAM_C | validation | 0.4651 | 0.0824 | 0.8053 | 0.4671 |
| XGB_optimise | train | 0.6842 | 0.0152 | 0.8684 | 0.6192 |
| XGB_optimise | validation | 0.4898 | 0.0721 | 0.8257 | 0.4827 |

![Courbes et écarts](figures/03_pr_ecart.png)

Un écart train–validation est un signal de surapprentissage, pas une mesure de
causalité ni une preuve de son élimination. Les courbes PR regroupent les prédictions
externes : l'AP regroupée est une autre agrégation que la moyenne des AP par pli.
Les matrices ci-dessous utilisent les seuils F1 appris dans chaque train externe.

![Confusions](figures/02_confusions.png)

## Tests et limites

29 tests unitaires exécutés, 0 échec et 0 erreur.
20 contrôles d'intégration passent : population commune, partitions,
métriques recalculées, seuils cohérents, schéma, provenance et préservation.
Les probabilités XGB sont initialement en float32 : leur type d'origine est
reconstitué pour vérifier les métriques sources après export CSV, sans changer
les probabilités ni les classes. Le bootstrap travaille sur les probabilités
exportées en double précision ; les différences d'arrondi sont négligeables aux
précisions présentées et ne représentent pas un nouvel apprentissage.
0 avertissement(s) enregistré(s) pendant les fits. Le notebook de
lecture est exécuté dans un noyau neuf, sans entraînement ni lecture des sources
individuelles. Les anciens fichiers et les trois études précédentes sont inchangés.

La limite principale reste une population synthétique déjà explorée, peu de
départs, une chronologie par profil non certifiée dans l'export, et aucun nouveau
jeu indépendant. Les nouveaux scores ne sont pas les métriques test des anciens
artefacts. Les probabilités ne doivent déterminer aucune décision individuelle RH.

## Proposition pour la branche principale

Le dépôt utilise actuellement `master` comme branche principale. La proposition
est détaillée dans PROPOSITION_MAIN.md ; aucun push ni merge n'est effectué.
Les poids/seuils SAM et le registre historique du livrable ne sont pas remplacés.
Les prédictions et logs individuels du développement restent dans `private/`.
L'environnement est celui de `../requirements-study-lock.txt`. `compare.py`
refuse une relance silencieuse ; `report.py` ne relance pas les fits RH et exécute
seulement de petits modèles fictifs dans les tests. Les fichiers de protocole et
de provenance permettent de distinguer les sources et l'expérience réalisée.
