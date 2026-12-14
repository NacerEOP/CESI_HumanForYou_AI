"""Documents de préparation uniquement : aucune campagne exécutée."""
from pathlib import Path
import json
from prepare_protocol import ROOT,HERE,DOCS,OUT,write,dump,table

def build(proposal,counts,protected,dependencies):
    rows=[]
    for r in proposal['configurations']:
        rows.append([r['id'],r['algorithm'],r['dataset'],len(r['features']),
            json.dumps(r['params'],ensure_ascii=False,sort_keys=True),r['hypothesis'],r['comparison'],
            '20 calibrateurs + bases partagées' if r['fit_kind']=='calibrators' else '15 internes + 5 externes = 20',
            'Classement/calibration sous validation groupée'])
    sections=[
'''# Protocole d’amélioration avancée — proposition 11 ter v1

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
''',
table(['ID','Algorithme','Dataset','Colonnes','Hyperparamètres exacts proposés','Hypothèse','Comparaison','Fits directs','Intérêt'],rows),
'''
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
''',
table(['Pli','Fraction','Familles train','Lignes train','Familles positives'],[[r.outer_fold,r.fraction,r.groups,r.rows,r.positive_groups] for r in counts.itertuples()]),
'''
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
''']
    write(DOCS/'PROTOCOLE_AMELIORATION_AVANCEE.md','\n\n'.join(sections)+'\n')
    write(DOCS/'GUIDE_FEATURE_ENGINEERING_AVANCE.md', '''# Guide Feature Engineering avancé — complément des fiches3,9,14–15,21–22

Statut : prototypes testés sur exemples fictifs ; aucune médiane salariale apprise sur tout le développement et aucune nouvelle performance mesurée.

## Les cinq ajouts

| Variable | Définition/formule | Unité/type | NA et limites |
|---|---|---|---|
| manager_tenure_ratio | années manager / ancienneté | sans unité, ratio | dénominateur0/manque/incohérence ⇒ NA ; pas mesure de qualité managériale |
| relative_monthly_income | salaire / médiane de train métier+niveau | sans unité, ratio | support10 familles ; repli métier→niveau→global ; manque du salaire conservé |
| satisfaction_min | min des deux notes de satisfaction disponibles | score ordinal1–4 | aucune note ⇒ NA ; minimum partiel, pas diagnostic psychologique |
| satisfaction_low_count | nombre de ces deux notes observées ≤2 | compte0–2 | toutes deux absentes ⇒ NA ; non-réponse jamais assimilée à une note faible |
| survey_missing_count | somme des trois indicatrices de NA | compte0–3 | calcul avant imputation ; risque d’autocensure, collecte ou effets synthétiques |

Exemple : ancienneté4 ans et manager2 ans donnent0,5. Salaire60 000 INR et médiane de train50 000 donnent1,2 (20 % au-dessus de cette référence, pas une preuve de sous-paiement/justice). Notes environnement2, travail4 et équilibre NA donnent minimum2, compte≤2 égal1 et compte NA égal1. Le salaire brut est toujours selon CESI ; aucune correction d’unité inventée.

Code testé : `AdvancedProfessionalFeatures.fit(X_train, groups=groupes_train)` construit les références. `.transform(X_validation)` les réutilise sans les modifier. Les groupes sont une métadonnée de support, jamais un prédicteur. `drop_duplicates(_group)` empêche les trois copies de tripler le support ; des salaires contradictoires dans une famille font échouer le contrat. Chaque ratio vérifie son dénominateur ; les sources restent inchangées. Le mode conserve le domaine ordinal de la note minimale dans le pipeline GB.

L’ablation compare A/F et C/G avec le **même** GB : seule la représentation change. F/G comparent l’ajout de présence avec le même bloc FE. Cinq variables ajoutées ensemble permettent d’évaluer le bloc, pas leur effet individuel causal. Une médiane de salaire relative construite sur toutes les lignes avant CV serait une fuite, même sans Attrition.

Moyennes/écarts de notes non retenus : hypothèse d’intervalles égaux non validée. Interactions manuelles non ajoutées : les arbres peuvent déjà en apprendre. Expérience extérieure et ratios de carrière écartés à cause des définitions CESI ambiguës, plutôt que corrigés arbitrairement. Les badgeages B/D existent ; H et agrégations temporelles ne sont pas reconstruits ici.

Avantages : ratios interprétables et manque rendu visible. Inconvénients : nouvelles redondances, sens métier conditionnel, support limité et effets de collecte. Risques éthiques : salaire relatif peut reproduire des inégalités, manque de questionnaire peut être un proxy de vulnérabilité ; aucune recommandation individuelle n’en découle.

Jury : pourquoi ne pas calculer toutes les interactions ? Le nombre de choix multiplie le biais de sélection et le coût ; seules des hypothèses préenregistrées entrent dans la grille. Pourquoi ne pas soustraire les expériences ? Les deux variables ne couvrent pas avec certitude le même périmètre. Une différence numérique valide ne garantit pas un concept métier valide.

Le journal de campagne devra compléter cette fiche avec résultats, graphique d’ablation, code d’orchestration expliqué et limites observées. Ces éléments ne sont pas inventés pendant la préparation.
''')
    write(DOCS/'GUIDE_MODELES_AVANCES.md', '''# Guide des modèles avancés — complément aux40 fiches existantes

Les fiches25–34 traitent déjà biais/variance, logistique, Perceptron/SVM/KNN/Naive Bayes et ensembles. Ne pas refaire les workshops. Statut présent : documentation, objets non ajustés et un test HGB fictif ; aucun résultat RH de la nouvelle grille.

## Boosting, CatBoost et HGB

Un boosting ajoute des arbres à un score : F_m(x)=F_(m−1)(x)+ηh_m(x). m est l’itération, η le pas, h un petit arbre ; pour une classe binaire on convertit le score par sigmoïde. Exemple : score1 +0,05×0,4 =1,02 ; ce n’est pas encore une probabilité. Plus d’arbres peut accroître la capacité ; profondeur, feuilles et pénalisation règlent le compromis biais-variance. GB supplémentaire : une souche n’exprime que des effets additifs à chaque étape ; les feuilles40 lissent davantage. Un gap réduit avec train/validation tous deux dégradés n’est pas un succès.

CatBoost propose notamment des arbres symétriques (même coupure pour les nœuds d’un niveau), des statistiques catégorielles ordonnées et un boosting ordonné. Les statistiques de cible utilisent un préfixe d’une permutation plutôt que la propre cible de l’exemple pour former sa représentation. Illustration conceptuelle : avec prior0,2 de poids1 et deux cibles précédentes1,0, une statistique lissée illustrative vaut(1+0+0,2)/(2+1)=0,4. Ce calcul explique une idée, pas la reproduction exacte des CTR par défaut de CatBoost. Des permutations et ordres réduisent certains biais d’apprentissage ; des copies d’un même profil dans le train restent un risque. Le train externe/interne demeure groupé et GroupID n’entre pas dans X.

Hyperparamètres proposés :300 itérations fixées, profondeur3 ou4, pas0,05/0,025 et l2_leaf_reg5/10, random_strength1, Bernoulli subsample0,8. L2 pénalise l’amplitude des feuilles, le sous-échantillonnage diversifie ; ces blocs changent plusieurs paramètres. CatBoost1.2.10/CPU et les catégories sont déclarés explicitement dans le registre. Avantages potentiels : catégories natives et interactions ; limites : coût, sensibilité aux réglages, opacité des statistiques et aucune garantie de gain. Les catégories NA sont des chaînes sentinelles, les notes restent numériques ordonnées.

HGB utilise des intervalles de valeurs pour rechercher les coupures plus efficacement. Exemple : des valeurs1,2,3,10 peuvent être agrégées en quelques bins plutôt que tester chaque valeur brute ; max_bins borne cette granularité. Les catégories sont un autre domaine que les quantités ; leur codage appris sur train ne doit pas injecter les catégories de validation. HGB1.9.1 est testé localement avec pandas Categorical, NA et catégorie nouvelle→NA. Les paramètres limitent le nombre de feuilles, la profondeur et les petits groupes ; early_stopping=False protège des splits internes non groupés. Histogrammes n’impliquent pas automatiquement meilleure calibration ni moindre biais.

## Alternatives étudiées, non exécutées

| Méthode | Principe et intérêt possible | Coût, risque et décision |
|---|---|---|
| XGBoost | boosting régularisé à gradients, capacités tabulaires | moteur et grille supplémentaires ; ni gain garanti ni place justifiée dans16 ; non installé/non exécuté |
| LightGBM | boosting par histogrammes, croissance de feuilles flexible | efficace sur grands tableaux mais profondeur locale peut surapprendre petits groupes ; non retenu pour limiter les familles |
| SVM RBF | marge avec similarité exp(−γ distance²) | scaler train-only, choix C/gamma, probabilités/calibration supplémentaires ; théorie déjà couverte, pas nouvelle recherche |
| Explainable Boosting Machine | somme de fonctions simples par variable et interactions bornées | interprétation séduisante, dépendance/réglages supplémentaires et risque sur interactions ; option théorique, non installée |
| Perceptron | frontière linéaire et correction d’erreurs | rapide, pas probabilité native ; annexe WS3 suffisante pour l’apprentissage, pas nouveau bras |
| KNN | voisinage, vote et distance | copies synthétiques et grande dimension peuvent fausser les voisinages ; prédiction coûteuse ; non retenu |
| Naive Bayes | produit de vraisemblances conditionnelles | rapide mais corrélations RH et variables mixtes ; pas de forte hypothèse nouvelle justifiant un bras |
| Réseaux de neurones | transformations non linéaires à nombreux poids |1176 familles seulement, risque de variance et réglages/coût ; pas de Deep Learning |
| Stacking | méta-modèle sur prédictions OOF | niveaux groupés supplémentaires et nombreux fits ; risque de fuite et coût, non retenu |
| Voting | moyenne/vote de plusieurs modèles | erreurs complémentaires parfois utiles mais poids ajoutent des choix ; pas sans hypothèse précise et budget |

## Calibration et sélection des variables

Voir fiches36–39 pour les métriques, seuils et bootstrap. Une sigmoïde croissante conserve l’ordre des scores : elle n’apporte pas mécaniquement+0,02 AP. La voie calibration du protocole exige donc une baisse crédible des pertes sous garde AP/AUC, pas un gain de classement inventé. L’isotone est une fonction croissante par paliers ; elle peut créer des égalités et surapprendre. Tous les calibrateurs sont appris sur scores hors entraînement groupés et évalués au-delà de leur propre apprentissage.

VarianceThreshold mesure une dispersion, pas l’utilité ; corrélation décrit une relation marginale ; MI/SelectKBest utilisent y et doivent être dans le train ; L1 régularise des coefficients ; RFE réentraîne plusieurs fois ; la permutation examine une perte de score. Aucun filtre supervisé global n’est ajouté à cette grille. Les corrélations seules ne suppriment pas une variable.

Code : `candidate_factory.make_candidate` instancie des objets non appris ; `NativeFrameAdapter.fit` mémorise le vocabulaire du train, transform le conserve ; `OOFProbabilityCalibrator.fit` exige provenance et groupes. Le futur orchestrateur devra transmettre les métadonnées et les plis à ces composants. Il n’existe ici aucun appel de campagne autorisé.

Jury : pourquoi tester ces deux moteurs ? Hypothèses ciblées sur catégories et complexité, budget limité. Pourquoi pas tous les modèles ? Un algorithme supplémentaire est aussi une occasion de sélectionner le bruit. Le meilleur AP suffit-il ? Non, pertes, erreurs, stabilité, équité et limites comptent selon des gardes définies avant exécution. Les résultats et graphes seront ajoutés après la campagne ; ils ne sont pas présumés.

Sources réellement consultées le14 décembre2026 : [CatBoost paramètres](https://catboost.ai/docs/en/references/training-parameters/common), [publication sur le boosting ordonné](https://papers.neurips.cc/paper/7898-catboost-unbiased-boosting-with-categorical-features.pdf), [HGB1.9](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html), [version/wheel CatBoost](https://pypi.org/project/catboost/1.2.10/), [licence Apache2.0](https://github.com/catboost/catboost/blob/master/LICENSE). Les pages des autres moteurs ne sont pas prétendument auditées ou testées pour une compatibilité locale.
''')
    write(DOCS/'GUIDE_EXPLAINABLE_AI.md', r'''# Guide d’explicabilité — protocole préparé, pas de résultat calculé

Complément des fiches12–13,33–34,39–40. L’explicabilité vient au service du besoin RH ; elle ne doit pas rouvrir la sélection après le test.

## Importance interne et permutation

Une importance d’impureté additionne des gains de coupure pondérés ; elle favorise parfois les variables nombreuses en valeurs possibles et répartit mal une information corrélée. Toujours identifier la définition propre au moteur, plutôt que traiter toutes les feature_importances comme une même mesure.

Permutation : I_j=AP_validation−moyenne_r AP_validation(après permutation de j). j est une caractéristique originale et r une répétition. Exemple : AP initiale0,45 et après mélange0,40/0,42 donnent importance0,04. Une importance négative peut signaler bruit/variabilité ; ce n’est pas une preuve causale d’effet négatif. Des variables substituables peuvent chacune sembler peu importantes. Permuter conjointement un bloc corrélé mesure son information commune, sans isoler chaque cause.

Le modèle doit être appris sans la validation concernée. Les objets sur tout le développement ne fournissent pas une importance hors apprentissage de ce développement. Les objets externes conservés par la future campagne évitent de nouveaux fits. Mélanger les blocs de trois membres de familles, alignés dans un ordre fixe, respecte la structure synthétique. Dix permutations seed42 proposées ; expliciter effectifs et dispersion. Ne jamais publier les lignes individuelles.

Code conceptuel non exécuté : `base=average_precision_score(y_val, p_val)` ; construire `X_permute` à partir des blocs de familles ; `p_perm=objet_du_pli.predict_proba(X_permute)[:,classe_1]` ; stocker `base-average_precision_score(y_val,p_perm)`. Le pipeline transforme les variables originales après mélange. Les statistiques d’imputation/salaire ne sont jamais réapprises dans ce calcul.

## SHAP

Une valeur de Shapley partage une différence de sortie entre caractéristiques selon leurs contributions marginales sur des coalitions :

$$\phi_j=\sum_{S\subseteq F\setminus\{j\}}\frac{|S|!(p-|S|-1)!}{p!}\,[v(S\cup\{j\})-v(S)].$$

F est l’ensemble des p variables, S une coalition, v une valeur attendue avec certaines variables disponibles. La référence et la définition des valeurs manquantes de coalition changent l’interprétation. Illustration additive : sortie de référence−1, contributions salaire+0,4 et satisfaction−0,2 ⇒ sortie brute−0,8. Il faut appliquer la sigmoïde pour parler de probabilité si le modèle utilise des log-odds. Contributions positives/négatives ne sont pas des causes ni des jugements sur les salariés.

Si compatible et utile : summary/beeswarm, importance globale, dépendance et exemples locaux privés/fictifs, sur un fond issu du train du pli. Budget de prédiction et taille du fond à annoncer avant calcul. Aucun SHAP installé, calculé ou exigé officiellement ici ; un échec de compatibilité conduit à conserver les autres méthodes, pas à changer le modèle.

## PDP et ICE

PDP_j(z)=moyenne_i f(z,x_(i,−j)) décrit une moyenne de réponses du modèle quand on remplace j. ICE montre chaque courbe i. Exemple : deux prédictions0,2 et0,4 pour un même z donnent PDP0,3 ; cette moyenne n’est pas la probabilité d’un salarié particulier. Modifier ancienneté sans manager/expérience peut créer un profil impossible. Limiter aux supports observés et expliquer les dépendances ; envisager une analyse conditionnelle plutôt que forcer des courbes trompeuses.

Prévoir salaire, satisfaction, ancienneté, présence, déplacements ou continuité managériale seulement si la question l’exige. Les notes restent aux niveaux autorisés. Les variations artificielles ne sont pas des effets d’une intervention RH.

Jury : permutation et SHAP donnent-ils la même importance ? Non, leur question et leur référence diffèrent. Une variable fortement importante est-elle une cible d’action ? Pas sans argument causal et validation métier. Comment expliquer un effet de badgeage ? Comme une association du modèle dans des données générées, avec un générateur inconnu et une mesure de présence incomplète.

Après campagne/interprétation : compléter résultats mesurés, graphiques commentés, code exact et limites. Aucune importance n’est simulée dans ce guide.
''')
    write(DOCS/'RAPPORT_AMELIORATION_AVANCEE.md','''# Amélioration avancée — rapport de préparation

Statut : proposition11ter_v1. Les nouvelles performances n’ont pas été calculées. CatBoost/HGB/FE ne peuvent pas encore être déclarés meilleurs, plus équitables ou mieux calibrés. L’historique documente une réduction du surapprentissage ; cette étape ne l’efface pas.

Prêt : grille16, ablations A/C/F/G, prototypes FE et adaptateurs natifs, contrôle de provenance OOF, règles d’adoption proposées, calibration à trois niveaux, sous-ensembles de Learning Curves et budget450 avant adoption/452 plafond final. Protocole à examiner : `PROTOCOLE_AMELIORATION_AVANCEE.md`.

Manquant avant premier fit RH : accord sur les choix et marges, environnement CatBoost isolé/import/sérialisation, orchestrateur complet et tests de campagne. Les tests fictifs préparatoires ne prouvent ni gain prédictif ni compatibilité binaire CatBoost. Le futur rapport devra répondre à chaque question scientifique avec faits, mesures, hypothèses, incertitudes et méthodes non exécutées.
''')
    write(HERE/'README.md','# Étape11ter — proposition v1\n\n'
        'Aucun lancement autorisé. Lire `../../docs/PROTOCOLE_AMELIORATION_AVANCEE.md`. Les configurations et colonnes sont versionnées dans `manifests/proposal.json`. '
        'Les scripts ne modifient aucune source historique. `prepare_protocol.py` ne fit aucun modèle RH ; les seuls fits actuels sont fictifs dans les tests. '
        'CatBoost : import et environnement distinct encore à valider. Aucun nouveau candidat final sauvegardé.\n')
    # Notebook purement documentaire : lecture du registre et du rapport de tests, pas de données RH.
    import nbformat
    nb=nbformat.v4.new_notebook(cells=[nbformat.v4.new_markdown_cell(
        '# Étape11ter — préparation de l’amélioration avancée\n\nProposition non autorisée. Aucun lancement de campagne dans ce notebook. '
        'Voir protocole, guides et bilan ; les résultats prédictifs n’existent pas encore.'),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\nROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'docs/FINAL_EVALUATION_LOCK.json').exists())\nproposal=json.loads((ROOT/'experiments/etape11ter_v1/manifests/proposal.json').read_text(encoding='utf-8'))\nassert proposal['campaign_authorized'] is False\ndisplay(pd.DataFrame([{k:c[k] for k in ['id','algorithm','dataset','direct_fits','hypothesis']} for c in proposal['configurations']]))"),
        nbformat.v4.new_markdown_cell('## Budget\n\n420 fits comparatifs+30 diagnostics=450 maximum avant adoption. Deux ajustements complets au plus ne sont réservés qu’après adoption séparément autorisée. '
            'Les calibrateurs et modèles partagés sont comptés distinctement. Aucun score nouveau ne doit être présenté à ce stade.'),
        nbformat.v4.new_code_cell("print(proposal['budget'])\nprint('Test final fermé ; campagne non autorisée.')")],
        metadata={'kernelspec':{'name':'humanforyou','display_name':'Python (HumanForYou)','language':'python'}})
    nbformat.validate(nb)
    nbformat.write(nb,ROOT/'notebooks/11_Amelioration_Avancee.ipynb')
