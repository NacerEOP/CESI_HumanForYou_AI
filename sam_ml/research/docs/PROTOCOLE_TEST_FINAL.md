# Protocole prévu pour le test final — HumanForYou, étape 11 bis

**Préparé le 8 décembre 2026. Statut : non exécuté.** Ce document ne constitue pas une autorisation d’ouverture du test. L’audit indépendant de l’optimisation doit être examiné, puis l’utilisateur doit autoriser séparément l’évaluation finale. Aucun entraînement, recalibrage, choix de seuil ou calcul de métrique de test n’est réalisé pour préparer ce document.

## 1. Objets et règles figés

Deux pipelines ajustés sur les mêmes **3 528 observations et 1 176 groupes de développement** seront évalués sur les mêmes **882 observations et 294 groupes réservés**, après autorisation. A est la référence professionnelle ; C est le candidat académique sélectionné avant ouverture du test. Cette comparaison ne constitue pas une nouvelle sélection de modèle à partir du test.

| Élément | Référence A | Candidat C |
|---|---|---|
| Configuration | `opt_v1_A_gradient_boosting_regular_None` | `opt_v1_C_gradient_boosting_regular_None` |
| Objet appris | `models/optimisation_private/professional_reference.joblib` | `models/optimisation_private/candidate.joblib` |
| Manifeste figé | `models/optimisation_private/professional_reference_manifest.json` | `models/optimisation_private/candidate_manifest.json` |
| Caractéristiques originales | 21 professionnelles | Les mêmes 21 + `AverageDailyHours` |
| Seuil exact | **0.23557583879360103** | **0.17777829345748677** |
| Décision | `p(Attrition=1) >= seuil_A` | `p(Attrition=1) >= seuil_C` |
| Pondération | Aucune | Aucune |
| Recalibration apprise | Aucune | Aucune |

**Paramètres communs enregistrés :** `GradientBoostingClassifier`, `loss="log_loss"`, `n_estimators=200`, `learning_rate=0.05`, `max_depth=2`, `min_samples_leaf=12`, `subsample=0.8`, `random_state=42`. Les autres paramètres du classifieur sérialisé sont également conservés : `min_samples_split=2`, `min_weight_fraction_leaf=0.0`, `max_features=None`, `max_leaf_nodes=None`, `min_impurity_decrease=0.0`, `init=None`, `ccp_alpha=0.0`, `n_iter_no_change=None`, `validation_fraction=0.1`, `tol=0.0001`, `verbose=0`, `warm_start=False`. Dans cette version, `get_params()` contient la sentinelle API `criterion="deprecated"` ; les arbres enregistrés ont effectivement `criterion="squared_error"`. Cette inspection décrit les objets existants, sans demander de changer leur critère. Charger les Joblib figés, sans reconstruire des classifieurs à partir des valeurs par défaut d’une nouvelle version.

Préprocessing déjà appris : médiane des quantitatifs, mode des ordinaux et catégories nominales, validation des domaines ordinaux et encodages existants. **Aucun scaler dans ces pipelines d’arbres.** Le champ commun `scaler="standard"` du manifeste désigne l’option du factory pour la famille linéaire ; il n’implique pas son application à la famille tree. L’objet sérialisé fait foi. Pas d’indicateurs de manque supplémentaires, de nouvelle variable, ni de réapprentissage des statistiques ou catégories.

Ordre exact des 21 colonnes A :

```text
business_travel
department
distance_from_home
education
education_field
job_level
job_role
monthly_income
num_companies_worked
percent_salary_hike
stock_option_level
total_working_years
training_times_last_year
years_at_company
years_since_last_promotion
years_with_current_manager
job_involvement
performance_rating
environment_satisfaction
job_satisfaction
work_life_balance
```

C reprend cet ordre et ajoute `AverageDailyHours` en dernière position. Age, Gender, MaritalStatus, EmployeeID, GroupID, Partition et Attrition ne sont pas des prédicteurs. La cible positive reste **Yes=1**, No=0. Les identifiants et groupes servent uniquement aux contrôles et au rééchantillonnage.

Le `predict()` natif du classifieur ne remplace pas la décision académique. Utiliser les probabilités de la classe 1 puis les seuils ci-dessus, notamment via `src/predict_candidate.py`, qui vérifie le schéma et le hash. Aucun seuil commun supplémentaire, seuil optimal sur test ou calibration ne sera sélectionné.

## 2. Empreintes de référence et environnement

Les objets locaux et ceux du ZIP ont été comparés le 8 décembre, sans modification.

| Fichier | SHA-256 |
|---|---|
| Modèle A | `fd4de985e00694d4e1c651d54ce1a2e862d63e52a5f93eb4d486081d3c467c50` |
| Manifeste A | `c143578c7dffca5995312b38ba85d0ef13decc5946726ab4721c579875e99c05` |
| Modèle C | `517deb3d19ebef995f7a68432deec2cf2865da94c3194ba42a26981c317873f1` |
| Manifeste C | `b9724ceb943994f342eb8e90e0a3321fa7703aa82377013790ed56379e588207` |

Environnement de référence : Python **3.12.10**, scikit-learn **1.9.1**, Pandas **3.1.2**, NumPy **2.5.5**, SciPy **1.18.1**, Joblib **1.6.0**. Dépendances complètes dans `requirements-lock.txt`. Consigner les versions de l’exécution ; une incompatibilité doit être résolue sans réentraîner ou modifier les objets à partir du test.

Empreintes **attendues** des CSV réservés, recopiées des manifestes existants. Leurs fichiers et leurs valeurs n’ont pas été ouverts pour rédiger ce protocole ; ces empreintes ne sont pas recalculées ici.

| Chemin sous `data/processed/final_test/` | SHA-256 attendu |
|---|---|
| `ids_and_groups.csv` | `654f4e29d12035b0d2529cd21955d643521485651db4313a34d023529d5a59b1` |
| `X_A.csv` | `9b19be66f6d9fbc8580c4e478fbe9611250c70574cb8739bff0a1fda27c41eab` |
| `X_B.csv` | `27a41d5c15e42e919e0e25e8dd675d25c79db1c5b385cf89f9a5cbbe9711a3fe` |
| `y.csv` | `5519674193fd19a17f9add9a640420811205a427628efdcd3a8b2b598f30a894` |

Les autres contrôles de partition, schéma et sources s’appuieront sur les empreintes déjà enregistrées, sans recréer ou changer les partitions. Les empreintes du test fournies dans l’archive sont des preuves déclarées : un auditeur ne disposant pas du contenu ne peut pas les recalculer.

## 3. Déroulement autorisé ultérieurement

1. Enregistrer la validation de l’audit et l’autorisation explicite de l’utilisateur. Consigner ce protocole et son empreinte avant la première lecture analytique du test.
2. Vérifier les hashes des objets, manifestes, partitions, schéma et fichiers du test. Interdire toute méthode `fit`, `fit_transform`, `partial_fit`, recherche de paramètres, calibration apprise ou choix de seuil pendant l’évaluation.
3. Lire les exports réservés uniquement dans cette exécution autorisée. Contrôler 882 lignes, 882 identifiants uniques et renseignés, 294 groupes de trois, absence de groupe commun avec le développement, alignement des clés, cibles et matrices figées. Contrôler les valeurs communes de A/C et les types attendus ; conserver l’ordre des lignes protégé par les manifestes. Ne pas fusionner arbitrairement selon un nouvel ordre.
4. Vérifier la cible binaire connue et la présence des deux classes pour les métriques de classement. Aucune imputation de cible, suppression silencieuse ou reconstruction de salariés manquants. Les NA et catégories inconnues admissibles suivent exclusivement les traitements déjà appris ; une catégorie inconnue gérée par l’encodeur n’entraîne pas de nouveau fit.
5. Charger les deux objets figés, appliquer seulement leurs transformations et `predict_proba`, vérifier les classes et sélectionner la colonne de probabilité de la classe 1. Contrôler longueur, alignement, finitude et domaine [0,1]. Appliquer chaque seuil exact avec `>=`.
6. Calculer les métriques, courbes et intervalles prévus ci-dessous. Vérifier les comptes et résultats par un recalcul depuis les prédictions privées. Comparer les paramètres et hashes avant/après pour confirmer l’absence d’apprentissage ou de modification.
7. Enregistrer les résultats et leurs limites, même défavorables. Aucun nouvel essai de modèle ou seuil ne découle de ces résultats. Une reproduction technique doit conserver exactement objets, données et règles, sans recherche d’amélioration.

## 4. Métriques finales, comptes et courbes

Pour chaque modèle, à **son propre seuil figé** : Accuracy, Balanced Accuracy, Precision, Recall/sensibilité, F1 de la classe 1, spécificité, FPR, FNR, nombre et proportion d’alertes. Matrice brute dans l’ordre `[[TN, FP], [FN, TP]]`, puis normalisation par classe réelle : ligne No divisée par TN+FP, ligne Yes par TP+FN. Afficher les dénominateurs et effectifs, notamment départs détectés, départs manqués et fausses alertes.

Sur les **probabilités non seuillées** :

- **Average Precision (AP)**, métrique principale de comparaison prédictive ; calcul non interpolé, distinct de l’aire Precision–Recall trapézoïdale.
- **ROC-AUC**, pour compléter l’analyse de classement.
- **Brier Score binaire** : moyenne de `(p-y)^2`, sans facteur deux.
- **Log Loss** : logarithme naturel, labels [0,1], probabilités float64 et convention numérique de l’API figée à epsilon machine ≈2,22×10⁻¹⁶. Les probabilités sources ne sont pas écrêtées ou réécrites ; seuls les calculs de perte utilisent cette convention.
- Probabilité moyenne prédite, prévalence réellement observée lors de l’exécution autorisée et leur différence. Compter aussi les probabilités exactement nulles ou égales à un.

Courbes ROC et Precision–Recall depuis ces probabilités, A/C sur les mêmes axes, avec point des seuils figés identifié. Diagonale aléatoire sur ROC ; ligne de prévalence effectivement observée dans le test sur PR, à calculer seulement après autorisation. Les seuils parcourus pour tracer les courbes ne deviennent pas des candidats à sélectionner. Aucune recherche de meilleur point, matrice de coûts ou capacité d’intervention RH inventée.

**Ratios indéfinis :** afficher ND et le dénominateur nul. Pour compatibilité avec les tableaux historiques, une valeur conventionnelle zéro de Precision/Recall/F1 pourra être conservée dans une colonne technique avec son indicateur, mais ne devra pas être présentée comme une estimation définie. F1 est défini par son propre dénominateur `2TP+FP+FN`. Une classe réelle absente rend certaines métriques de classement ou de sensibilité non définies ; cela n’autorise pas une cible inventée ou une nouvelle partition.

## 5. Calibration descriptive

Diagrammes de fiabilité sur **dix intervalles fixes** de largeur 0,1 : [0;0,1[, …, [0,9;1]. Pour chaque modèle : probabilité moyenne, proportion réelle de départs, effectif en observations et nombre de groupes représentés dans chaque intervalle. Les intervalles vides ont des statistiques ND, sans taux zéro inventé. Afficher la diagonale d’accord et la distribution des scores ; signaler la fragilité des intervalles peu peuplés. Ne pas déplacer les bornes pour rendre la courbe plus favorable.

Brier et Log Loss complètent ce diagramme mais combinent fiabilité, pouvoir de discrimination et incertitude : leur baisse ne démontre pas à elle seule une meilleure calibration. Aucun apprentissage sigmoïde/isotone, réajustement de prévalence ou nouvelle transformation n’est réalisé sur le test. Une probabilité moyenne proche de la prévalence ne prouve pas une calibration locale correcte.

## 6. Comparaison préspécifiée entre A et C

**Deux lectures distinctes doivent être rapportées.**

1. **Apport prédictif et probabiliste :** différences appariées `C−A` d’AP (principale), ROC-AUC, Brier et Log Loss, calculées sur les mêmes observations. Ces métriques ne dépendent pas des seuils de décision ; elles permettent d’examiner l’ajout d’AverageDailyHours sans confondre son classement avec le changement de seuil. Les deux familles et hyperparamètres sont identiques, mais les fonctions apprises diffèrent.
2. **Conséquences de la décision académique :** différences `C−A` de Precision, Recall, F1, Balanced Accuracy, spécificité et nombres/proportions d’alertes, chacun avec son seuil enregistré. Ces différences combinent l’effet du modèle et du seuil ; elles ne doivent pas être attribuées uniquement aux badgeages.

Pour AP/AUC/F1/Recall, une différence positive est favorable selon cette métrique ; pour Brier/Log Loss, une différence négative indique une perte plus faible. Les compromis Precision/Recall et faux positifs/négatifs restent visibles : aucun agrégat de coûts, seuil minimal de performance, poids multicritère ou budget d’alertes non fourni par HumanForYou n’est inventé.

L’intervalle de différence d’AP est le repère principal : inclusion de zéro → résultat incertain ; intervalle entièrement positif/négatif → indication de gain/régression conditionnelle au protocole et à cet échantillon, avec les limites ci-dessous. Ce n’est pas une preuve d’utilité opérationnelle ou de causalité. Les autres intervalles restent descriptifs ; pas de recherche du seul indicateur significatif parmi plusieurs. La tolérance AP=0,005 utilisée pendant la sélection interne ne devient pas un seuil d’équivalence sur le test.

**Aucun changement de candidat ou de seuil après lecture de ces résultats.** Si C ne confirme pas l’apport attendu ou présente des pertes/alertes préoccupantes, le constater. Une nouvelle optimisation demanderait un nouveau cycle et une stratégie de validation adaptée ; ce même test ne redeviendrait pas un jeu de sélection.

## 7. Incertitude : bootstrap apparié par groupes entiers

Prévoir **2 000 réplications**, seed **42**, générateur NumPy `default_rng` de la version figée. À chaque réplication, tirer 294 groupes avec remise, conserver tous les membres de chaque groupe et leur multiplicité. Utiliser **exactement les mêmes tirages pour A et C**. Ne pas tirer les salariés séparément, stratifier après observation pour favoriser les résultats, déplacer les groupes ou entraîner un modèle pendant le bootstrap.

Calculer sur chaque réplication les métriques définies ci-dessus et leurs différences appariées C−A. Intervalles percentiles exploratoires à **95 %**, quantiles 2,5 et 97,5 %, interpolation linéaire fixée. Conserver graine, nombre de réplications, nombre valide par métrique et règle de calcul. Les multiplicités de bootstrap sont des poids de comptage statistique, pas de nouveaux poids d’apprentissage.

Les réplications sans dénominateur/classe nécessaires donnent ND pour les métriques concernées ; ne pas les transformer artificiellement en scores zéro ou les remplacer par des tirages favorables. Les pertes probabilistes restent calculables lorsque leur définition le permet. Si moins de 1 900 réplications sont valides pour une métrique, signaler une estimation d’intervalle fragile et s’abstenir d’une conclusion de supériorité fondée sur elle. Il s’agit d’un critère de validité du calcul, pas d’un nouveau seuil de classification.

Ces intervalles conditionnent sur **deux modèles et seuils déjà fixés**. Ils ne capturent pas toute l’incertitude du réentraînement, des configurations historiquement explorées, de la sélection des variables, du générateur ou d’une autre entreprise. Les groupes constituent l’unité de rééchantillonnage supposée pertinente ; leur indépendance et leur représentativité réelles ne sont pas démontrées. Aucun calcul bootstrap n’est exécuté lors de la préparation de ce protocole.

## 8. Confidentialité et traçabilité

Les sources et fichiers du test sont conservés en lecture seule, jamais réécrits. Prédictions individuelles, identifiants, groupes, cibles et probabilités resteront privés, dans un dossier dédié exclu de Git, par exemple `results/metrics/test_final_private/`. Les tableaux/figures agrégés, logs, hashes, versions, autorisation et durée seront conservés séparément pour revue avant toute diffusion. Aucun nouveau push ou publication automatique, ni sortie nominative dans un notebook diffusé.

Le calcul autorisé pourra utiliser les identifiants pour contrôler l’alignement, sans les donner aux classifieurs. Les résultats ne justifient ni liste publique de salariés à risque, ni sanction ou décision individuelle défavorable. Les éventuelles petites cellules de calibration demandent prudence et revue de confidentialité. Les droits CESI restent à clarifier ; une transmission privée pour audit n’accorde aucun droit de redistribution.

## 9. Limites à rappeler dans le rapport final

- Les 4 410 lignes proviennent de données générées et de 1 470 familles de trois profils RH répétés ; 882 lignes réservées ne représentent pas 882 profils indépendants.
- Les groupes disjoints réduisent la contamination par répétition sans créer une validation sur une population réelle indépendante.
- L’exposition exploratoire globale historique avant séparation doit être déclarée : le test n’est pas présenté comme totalement inconnu à toutes les étapes du projet.
- Le générateur des badgeages reste inconnu et leur indépendance vis-à-vis de la cible n’est pas démontrée. La présence ne mesure pas exactement le travail effectif ou les heures supplémentaires.
- Des modèles peuvent améliorer classement ou Recall tout en dégradant les probabilités, faux positifs ou disparités. Exclusion des attributs personnels ne garantit pas l’équité.
- Le test de deux objets uniques diffère des OOF imbriquées mélangeant des modèles par fold ; ses résultats ne doivent pas être assimilés aux scores internes de sélection ou à l’AP moyenne de la procédure.
- Aucune causalité, validité opérationnelle ou recommandation RH définitive n’est déduite automatiquement de cette évaluation académique.

## 10. Conditions d’arrêt

**Avant toute lecture analytique :** arrêter si l’audit n’est pas validé, si l’autorisation séparée manque, si un modèle/manifeste/hash de partition diffère, si une version est incompatible ou si la chaîne d’alignement ne peut pas être démontrée. Ne pas substituer une autre copie des données ou un autre modèle.

**Pendant l’exécution autorisée :** arrêter et documenter si effectifs/groupes incorrects, identifiants manquants/répétés, groupes communs au développement, cible inconnue/invalide, schéma/domaines incompatibles, probabilités invalides ou classe 1 non identifiée, désaccord de métriques avec les comptes, paramètres appris modifiés, appel de fit/calibration/recherche de seuil, ou échec d’une protection de confidentialité. Une absence de classe empêchant l’évaluation prévue impose un bilan d’incident, pas une nouvelle séparation.

Ne pas corriger silencieusement les données du test, supprimer des lignes, imputer la cible, réentraîner ou changer un seuil pour faire passer un contrôle. Toute anomalie exige examen, conservation des preuves et décision explicite avant une éventuelle reprise. Un résultat simplement défavorable doit être rapporté, sans relancer des essais pour le rendre favorable.

## 11. Références naïves définies depuis le développement seulement

Deux références complémentaires sont figées avant toute ouverture du test, sans entraîner de nouveau DummyClassifier :

- **Classe majoritaire du développement :** prédire systématiquement **No=0**, classe comptant 2 958 observations contre 570 Yes dans les 3 528 lignes de développement. Pour ses métriques probabilistes, cette décision constante correspond à p(Yes)=0 ; sa Log Loss peut donc être très élevée et suit la convention numérique déjà décrite.
- **Référence probabiliste prior :** prédire une probabilité constante **570/3528 = 0.16156462585034015**, issue du développement. Sa décision complémentaire reste la classe majoritaire No, sans choisir un seuil depuis le test.

Ces constantes sont issues des effectifs de développement déjà enregistrés dans les manifestes d’apprentissage, et non d’une estimation sur le test. Elles servent à comparer décisions, AP/ROC-AUC, Brier et Log Loss aux deux modèles ; elles ne remplacent ni le candidat C, ni la référence A. La prévalence qui sera observée dans le test peut être affichée comme référence descriptive sur la courbe PR, mais ne remplace jamais le prior de développement pour ces prédictions. Aucun réajustement de prévalence ou de paramètre n’est permis.

## 12. Audit d’équité final conditionnel et agrégé

Après autorisation seulement, vérifier si les exports figés contiennent les attributs personnels et permettent de démontrer leur alignement avec les identifiants, groupes et prédictions. Si disponibles, les extraire dans une table d’audit distincte, sans transmettre ces colonnes aux pipelines. Ne pas reconstruire le test depuis des fichiers globaux pour obtenir un attribut absent.

Analyser **genre**, **statut matrimonial** et **âges 18–29 / 30–39 / 40–49 / 50+**, selon les mêmes bandes qu’au développement. Afficher les effectifs en observations, en groupes et en groupes positifs/négatifs, le taux de départ et les Recall, Precision, FPR, FNR et taux d’alerte aux seuils A/C déjà fixés.

**Conditions inchangées : au moins 30 groupes et au moins 10 groupes de chaque classe dans une catégorie.** Trois copies d’un profil ne comptent pas comme trois profils indépendants. Si un minimum manque, laisser les métriques de cette catégorie **ND**, en précisant le minimum non atteint. Ne pas abaisser les seuils, regrouper des catégories a posteriori ou supprimer des observations du calcul global pour obtenir plus de résultats.

Attribut absent : audit correspondant ND avec motif « attribut indisponible ». Valeur personnelle manquante : indiquer « Non renseigné », sans imputation démographique ni métrique prétendue définie pour cette catégorie. Alignement douteux, identifiant répété ou contradiction d’attribut dans une famille : arrêter ce contrôle et documenter l’incident, sans publier une analyse mal alignée. Une Precision sans alerte est ND, même dans une catégorie suffisamment grande. Les sorties sont des agrégats ; les petites catégories ne donnent pas lieu à des listes de personnes.

Ces écarts restent exploratoires, sans preuve automatique de discrimination ou d’absence de discrimination. Ne modifier ni modèle, ni seuil, ni traitement en réaction à l’audit d’équité du test. Si l’effectif indépendant empêche certaines comparaisons, cette limite est un résultat à conserver.

## 13. Mesure des ressources

Mesurer séparément pour A et C, avec `time.perf_counter`, le temps de **transformation par le preprocessor déjà appris** et le temps de **prédiction des probabilités avec leurs contrôles de validité**, sur la même cohorte et dans le même environnement. Mesurer le chargement des modèles séparément ; les hashes, lectures de fichiers, bootstrap, graphiques et métriques ne sont pas assimilés au temps de prédiction. Consigner effectif, versions, méthode et contexte d’exécution.

Il s’agit de temps mur observés sur ce PC, sans répétition destinée à choisir une configuration plus favorable. Aucune énergie, émission CO₂ ou économie environnementale ne sera inventée à partir de ces temps. Le seuillage reste une opération déterministe, sans nouvel apprentissage.

L’ordre prévu est A puis C, sur un passage chacun. Les caches, la charge du PC et les frais de contrôle peuvent influencer ces durées : elles ne constituent pas un benchmark indépendant permettant de conclure à une supériorité de calcul.

## 14. Exécuteur préparé, verrou et tests fictifs

`src/final_evaluation.py` est préparé pour une exécution ultérieure ; `notebooks/10_Evaluation_Finale.ipynb` fournit l’entrée correspondante, fermée par défaut. `docs/FINAL_EVALUATION_LOCK.json` fige les hashes des deux modèles/manifeste, des partitions attendues et sources d’exécution, leurs caractéristiques/seuils, l’environnement et les constantes naïves. Les hashes de partition sont recopiés des preuves existantes, sans lecture des données du test pendant cette préparation.

Le modèle de fichier `docs/AUTORISATION_TEST_FINAL.template.json` a **approved=false et audit_validated=false**. Il n’est pas une autorisation active. Après validation indépendante et autorisation explicite séparée de l’utilisateur, un fichier distinct dans `authorizations_private/` devra identifier l’audit, la demande utilisateur, son auteur/date, le périmètre `evaluate_frozen_final_test_once`, un identifiant d’exécution et les hashes exacts du protocole, du verrou et de l’exécuteur. Sans ces éléments concordants, le script s’arrête **avant tout chargement de modèle ou lecture CSV**. Ce verrou assure une traçabilité technique ; il ne constitue pas une signature cryptographique de l’identité humaine.

Après ce premier verrou, vérifier l’environnement, les deux manifestes et objets puis les fichiers attendus **avant leur chargement/interprétation**. Une modification de manifeste est détectée par un hash de référence indépendant de son contenu, pas simplement par le hash du modèle qu’il déclare. Pendant l’inférence, bloquer `fit`, `fit_transform` et `partial_fit` sur les classes des composants chargés, et vérifier que l’objet appris n’a pas changé après prédiction. Une exécution déjà commencée n’est pas écrasée silencieusement.

Tests préparatoires : uniquement des données générées dans le test logiciel et des modèles fictifs, en dossiers temporaires. Les accès aux véritables données du projet sont interdits par les tests eux-mêmes. Couverture prévue : verrou fermé, versions et hashes, manifests/partitions modifiés, groupes disjoints/complets, alignement, colonne correspondant à la classe 1 y compris classes inversées, seuil exact et égalités, catégories inconnues et NA admissibles, formules de métriques/ND, références naïves, bootstrap apparié de groupes entiers, minima d’équité et protection des chemins/colonnes individuels. Le bilan et les XML identifient les tests réellement exécutés, sans les confondre avec une évaluation du vrai test final.

Les résultats individuels et agrégés préparés pour l’évaluation restent dans `results/metrics/test_final_private/`, sans publication automatique. Le notebook n’ouvre pas ces résultats tant qu’une exécution n’a pas été explicitement autorisée. Aucun des 522 fits n’est relancé et aucun paramètre des modèles A/C n’est modifié.

**Arrêt actuel : protocole complété et tests préparatoires fictifs seulement, test non exécuté.** L’archive d’optimisation existante reste conservée à l’identique ; le présent protocole et les fichiers préparatoires créés après elle sont fournis séparément, sans prétendre les avoir ajoutés au ZIP ancien.
