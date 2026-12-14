# Audit de performance et de généralisation

14 décembre 2026. Les nombres ci-dessous sont recalculés depuis les journaux **existants de développement**, sans nouveau fit. Le test final n’est pas consulté. Les deux modèles, hyperparamètres et seuils restent figés.

## 1. Configurations fixes avant/après régularisation

Source : `results/metrics/optimisation/fit_log.csv`, scope `final_selection`, cinq fits par configuration. Les scores sont les **moyennes arithmétiques des cinq plis**, pas les métriques OOF regroupées ni des performances indépendantes sur test. F1 est ici calculé au **seuil natif 0,5** dans les deux configurations (`all_scores` dans `src/model_optimization.py`). Il ne s’agit pas du F1 au seuil final C=0,17777829345748677. Les mêmes cinq plis groupés sont réutilisés.

Initial : `opt_v1_C_gradient_boosting_initial` ; régularisé : `opt_v1_C_gradient_boosting_regular_None`, sans pondération. Initial : 100 arbres, taux 0,1, profondeur 3, feuille 1 ; régularisé : 200 arbres, taux 0,05, profondeur 2, feuille 12, sous-échantillonnage 0,8.

| Métrique | Initial train | Initial validation | Régularisé train | Régularisé validation | Écart initial train−validation | Écart régularisé train−validation |
|---|---|---|---|---|---|---|
| f1 | 0.76682503 | 0.30809290 | 0.53945414 | 0.34983956 | 0.45873213 | 0.18961458 |
| average_precision | 0.93104511 | 0.41169022 | 0.77344584 | 0.46882014 | 0.51935490 | 0.30462570 |
| roc_auc | 0.97742063 | 0.72294778 | 0.91863355 | 0.74161894 | 0.25447285 | 0.17701462 |
| brier | 0.04932860 | 0.12262431 | 0.07766448 | 0.11472254 | -0.07329571 | -0.03705806 |
| log_loss | 0.18765228 | 0.40627130 | 0.26799710 | 0.38261668 | -0.21861902 | -0.11461959 |

Pour F1/AP/AUC, un grand avantage train sur validation signale une généralisation imparfaite. Pour Brier/Log Loss, le signe est inversé : une perte train plus faible que validation produit ici un écart négatif. Les amplitudes se comparent entre configurations pour une même métrique, pas entre métriques différentes.

Le F1 train baisse de 0,76683 à 0,53945 et celui de validation augmente de 0,30809 à 0,34984 ; l’écart baisse de 0,45873 à 0,18961. AP train baisse de 0,93105 à 0,77345, AP validation augmente de 0,41169 à 0,46882 ; l’écart baisse d’environ 0,51935 à 0,30463. ROC-AUC validation progresse de 0,72295 à 0,74162. Les pertes de validation diminuent également pour ces configurations fixes.

**Conclusion : le surapprentissage est réduit, pas éliminé.** Le candidat conserve notamment AP train≈0,77345 contre validation≈0,46882 et ROC-AUC train≈0,91863 contre validation≈0,74162. Ces écarts restent notables. Une baisse du score train accompagnée d’une hausse du score validation est cohérente avec une régularisation utile. Elle ne démontre pas un underfitting important ; elle ne prouve pas non plus son absence dans toutes les situations. Ces comparaisons ne constituent pas un test statistique causal de la régularisation, ni une validation sur de vrais salariés.

## 2. Compromis entre procédures de familles en validation imbriquée

Source : `results/metrics/optimisation/external_summary.csv`, procédures `family_logistic_C` et `family_gradient_boosting_C`. Chaque procédure choisit ses hyperparamètres et son seuil dans les données internes, puis est évaluée sur le pli externe. Les métriques Precision/Recall/F1 utilisent les seuils propres appris dans chaque train externe. Les métriques probabilistes utilisent les scores continus.

| Métrique externe moyenne | Procédure logistique C | Procédure boosting C | Sens favorable |
|---|---|---|---|
| average_precision | 0.39947293 | 0.47347873 | élevé |
| roc_auc | 0.74313389 | 0.73963895 | élevé |
| brier | 0.11976849 | 0.12676590 | faible |
| log_loss | 0.39354884 | 0.41010425 | faible |
| precision | 0.32511054 | 0.36121708 | élevé |
| recall | 0.53333333 | 0.52631579 | élevé |
| f1 | 0.40314770 | 0.42083681 | élevé |

La logistique présente une ROC-AUC légèrement plus élevée et des pertes Brier/Log Loss plus faibles. Le boosting a une AP, une Precision et un F1 moyens plus élevés ; son Recall moyen est légèrement inférieur. **Le boosting n’est donc pas supérieur sur toutes les métriques.** AP était la règle principale préenregistrée ; ces compromis sont conservés, sans changer le critère après observation. Les écarts ponctuels ne suffisent pas à démontrer une supériorité statistique ou opérationnelle.

La procédure boosting C externe choisissait une pondération balanced dans un pli et aucune dans les autres : elle n’est pas l’évaluation d’un unique modèle non pondéré. Ses probabilités regroupées peuvent donc avoir des échelles différentes. Ne pas confondre ces valeurs externes avec les scores des configurations fixes au §1 ni l’AP OOF regroupée. La dégradation Brier de la procédure OOF regroupée, déjà documentée, reste une limite malgré l’amélioration du candidat fixe régularisé.

## 3. Sélection figée et suite

La sélection finale sur développement donne AP moyenne : boosting C régularisé non pondéré 0,468820 ; pondéré 0,457133 ; forêt C régularisée non pondérée 0,421439 ; meilleure logistique C≈0,399050. Ces scores de sélection ne sont pas indépendants du choix. A et C sont conservés. Aucune nouvelle recherche, calibration apprise, modification de variables ou de seuils n’est effectuée. Le futur test comparera AP en priorité, les probabilités et les décisions à leurs seuils figés, selon `PROTOCOLE_TEST_FINAL.md` inchangé.

## 4. Limites scientifiques

Les observations sont générées, avec familles de trois profils ; les plis partagent des trains et ne sont pas cinq expériences indépendantes. L’exploration globale antérieure à la réservation du test reste déclarée. Le générateur de badgeages n’est pas établi ; présence ne signifie pas travail effectif. Les résultats n’établissent pas de causalité, de validité en population RH réelle ou de bénéfice d’une intervention. Aucun choix ne sera révisé en réaction aux résultats du test final.

## Suite11ter proposée, sans nouveaux résultats

Préparation seulement : 16 configurations, 450 fits RH au maximum avant adoption (420 comparatifs, dont 80 calibrateurs, +30 Learning Curves) ; jusqu’à2 fits complets additionnels après accord distinct, plafond452. Aucun fit RH ni accès au test. 28 nouveaux tests fictifs réussis ; un HGB fictif et deux calibrateurs fictifs dans la suite finale, pas des résultats de performance. Les31 tests du verrou final déjà réussis sont référencés, pas relancés ni additionnés à cette suite. CatBoost reste non installé et non testé binairement.

Prochaine action : examiner `docs/PROTOCOLE_AMELIORATION_AVANCEE.md`. L’utilisateur a explicitement rouvert la sélection ; les validations de développement déjà vues ne sont pas une nouvelle évaluation indépendante. Le test11bis reste suspendu. Préserver tous les objets historiques et ne pas ouvrir le test après cette seule préparation.

## Résultats exécutés11ter — sans changement historique

Campagne autorisée et terminée :450 fits (420 comparatifs+30 diagnostics), sans réentraînement des campagnes historiques. Gagnant de sélection `11ter_v1_09` : AP moyenne 0.475953, contre 0.468820 pour le GB C fixe, gain +0.007133. Verdict des gardes d’adoption : False. Les scores restent de développement exposé à la sélection. Aucun nouveau modèle complet adopté, aucun seuil historique modifié ni test final consulté. Rapport : `docs/RAPPORT_AMELIORATION_AVANCEE.md` ; proposition : `results/metrics/amelioration_avancee_v1/candidate_proposal.json`.

Le bootstrap est conditionnel aux prédictions et ne corrige pas la sélection répétée. Les proxys et les limites synthétiques restent documentés. Aucun échange d’équipe non tenu, aucune causalité ni publication inventés.
