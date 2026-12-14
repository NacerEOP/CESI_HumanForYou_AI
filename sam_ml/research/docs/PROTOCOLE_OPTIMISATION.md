# Étape 11 — protocole enregistré avant les évaluations externes

Le 6 décembre 2026. Les propositions de l’étape 10 sont remplacées, pour cette campagne autorisée, par ce protocole borné. Les 21 configurations, 105 fits initiaux, 30 fits diagnostiques, OOF et quinze structures internes existantes sont préservés. Aucun accès analytique au test final. Les analyses globales historiques et les familles déjà explorées restent une limite : la validation imbriquée ne les efface pas rétroactivement.

## Grille cohérente de vingt-quatre configurations complètes

Grille **symétrique** sur A (21 variables professionnelles) et C (A+AverageDailyHours, 22 variables). B/D/E restent des références historiques, sans nouvelle optimisation. Les deux variantes reçoivent chacune les douze configurations suivantes ; aucune combinaison cartésienne exhaustive.

| Famille | Configurations par variante | Question |
|---|---|---|
| Logistique | L2, C=0,01/0,1/1/10 sans pondération ; L2 C=1 balanced ; L1 C=1 sans pondération | Effets isolés de C, de la pénalisation et de la pondération ; solver liblinear commun, max_iter=2000, tol=0,0001 |
| Arbre | profondeur 5, feuille minimale 12, séparation minimale 24, Gini, ccp_alpha=0,001, sans pondération | Bloc de régularisation annoncé face à la mémorisation historique ; pas d’attribution séparée de chacun des paramètres combinés |
| Forêt | 100 arbres, profondeur 8, feuille minimale 6, séparation minimale 12, sqrt, max_samples=0,8, bootstrap ; None/balanced | Régularisation commune et comparaison isolée de pondération ; n_jobs=1, aucun OOB |
| Boosting | initial : 100×0,1, profondeur 3, feuille 1, subsample=1 ; régularisé : 200×0,05, profondeur 2, feuille 12, subsample=0,8 ; même régularisé pondéré | Commencer par référence, bloc moins complexe et pondération de ce même bloc ; budget limité |

L’implémentation utilise `l1_ratio=0/1` au lieu de l’argument penalty déprécié. Le changement de solver par rapport à la logistique historique lbfgs est déclaré ; à l’intérieur de la campagne, le solver commun permet une comparaison L1/L2 cohérente. Les valeurs facultatives plus nombreuses de profondeur, taux, nombre d’arbres ou critère ne sont pas toutes croisées : priorité à des hypothèses défendables dans 24 configurations. L’arbre a un seul bloc régularisé par variante ; son optimisation n’est donc pas prétendue exhaustive. Les trois familles avec comparaisons de pondération fournissent les ablations dédiées.

Imputation médiane quantitative, mode ordinal/nominal, encodages existants et StandardScaler quantitatif pour la logistique seulement ; aucune stratégie globale apprise. Nouveau Pipeline à chaque fit ; paramètres du preprocessor vérifiés depuis le train, puis empreintes stables après prédiction. Age/Gender/MaritalStatus, identifiants, groupes, partition et cible exclus de X.

## Poids et absence de rééchantillonnage

Poids d’une classe k : w_k=N_train/(2×n_k), où n_k est l’effectif de la classe dans le **train courant**. Les classifieurs compatibles utilisent class_weight=balanced ; GradientBoostingClassifier reçoit model__sample_weight calculé sur son y_train, sans pondération supplémentaire du preprocessor. Les deux méthodes ne sont pas multipliées ensemble. La validation garde sa distribution et ses métriques non pondérées.

Ni oversampling, undersampling, SMOTE ou SMOTENC : ces données contiennent déjà des répétitions artificielles et aucune nécessité démontrée ne justifie d’en fabriquer davantage à cette étape. Le guide explique leurs possibilités et limites, sans prétendre les avoir exécutées.

## Sélection enregistrée et seuil

Métrique principale : **moyenne non pondérée des Average Precision des folds internes**. Conserver aussi Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC, Brier, Log Loss, écarts-types, temps et écarts train/validation. Les métriques OOF regroupées sont distinctes.

Parmi les candidats à au plus **0,005 d’AP moyenne** du maximum interne, départager dans cet ordre : moins de caractéristiques originales ; famille plus simple selon l’ordre déclaré logistique/arbre/boosting/forêt ; plus faible Brier OOF interne ; plus faible écart-type d’AP ; plus faible écart exploratoire maximal de Recall entre catégories personnelles suffisamment représentées ; plus faible écart FPR ; F1 puis Recall puis Precision au seuil interne plus élevés ; identifiant lexical. La bande 0,005 est une tolérance académique de décision, **pas une preuve d’équivalence statistique**. Elle peut préférer un candidat légèrement sous le maximum brut. Les critères tardifs départagent surtout des égalités ; ils ne garantissent pas que l’équité a été optimisée. Complexité et temps sont bornés par la grille et audités, sans coût RH inventé.

Le seuil de chaque configuration maximise F1 sur ses **OOF internes seulement**. Comparateur p≥t ; tester les seuils distincts réellement disponibles, sans arrondir les probabilités. En cas de F1 égaux à 10⁻¹² près, choisir le plus grand seuil, produisant moins d’alertes. Les poids et seuils ne sont jamais appris depuis la validation externe. Un test modifie ses étiquettes et vérifie l’invariance du choix interne.

Les attributs personnels servent exclusivement à des critères exploratoires internes et audits agrégés ; ils ne deviennent pas des caractéristiques prédictives. Les seuils minimaux antérieurs (30 groupes et 10 de chaque classe) restent appliqués. Cette politique ne constitue pas une certification d’équité ou une autorisation d’usage individuel.

## Boucles externes et références

Cinq validations externes figées ; pour chacune, les trois plis internes préexistants sont reconstruits identiquement depuis les mêmes groupes et la seed 42, puis comparés aux quinze contrôles de tailles/proportions de l’étape 10. Les affectations individuelles dérivées sont sauvegardées en privé et hachées. Elles ne remplacent pas les partitions initiales.

Dans chaque train externe : 24×3 fits internes ; choix de configuration et seuil depuis leurs résultats seulement. Pour comparer honnêtement chaque famille avant/après, réapprendre le meilleur candidat interne de chacune des quatre familles dans A et C : **huit refits externes**. Les procédures « sélection globale », « sélection A » et « sélection C » réutilisent les prédictions de ces huit objets, sans fit supplémentaire. Leurs choix peuvent varier selon le fold : ce sont des **procédures**, pas un modèle final unique.

Une fois ces procédures évaluées, la règle reste inchangée. Sur le développement entier, les mêmes cinq folds groupés fournissent 24×5 fits pour la sélection finale. Ces scores sont des **scores de sélection**, pas une nouvelle évaluation indépendante. Choisir le candidat global et une référence sans badgeages par la même règle, puis ajuster au maximum deux pipelines sur le développement complet. S’ils correspondent à la même configuration, partager l’objet et ne pas compter un deuxième fit.

## Budget, arrêt et calibration

| Étape | Maximum de fits |
|---|---:|
| Sélections internes : 24×3×5 | 360 |
| Comparaisons externes par famille/variante : 8×5 | 40 |
| Sélection finale sur développement : 24×5 | 120 |
| Candidat et référence professionnelle | 2 |
| **Total maximal** | **522** |

L’extension par rapport aux cinq seuls refits d’une procédure globale est prévue **avant toute évaluation externe** pour rendre possibles les comparaisons par famille. Tests sur données fictives exclus de ce compte scientifique, et comptés séparément comme vérifications logicielles. Aucun réentraînement historique inutile ; les nouveaux refits correspondent aux procédures autorisées. Mesurer les nombres et temps réels, sans prétendre mesurer énergie ou CO₂.

Conditions d’arrêt : empreinte historique différente, groupe partagé ou couverture incorrecte, schéma/cible invalide, probabilités non finies/hors domaine, avertissement de convergence non résolu, incohérence de métriques, budget dépassé. Une campagne interrompue ne se relance pas silencieusement : garder ses preuves et décider explicitement d’une nouvelle version. Une campagne terminée est réutilisée uniquement après contrôle des empreintes du code, données, paramètres, versions et résultats.

**Calibration enregistrée : aucune transformation apprise dans cette première grille.** Brier, Log Loss, diagrammes de fiabilité et moyenne prédite sont étudiés après optimisation. La pondération peut dégrader la signification probabiliste ; une sigmoïde/isotone imposerait une procédure supplémentaire de séparation groupée et un budget propre. Aucun bénéfice de recalibration n’est déclaré démontré sans essai. Il n’est pas permis d’ajouter un calibrateur en réaction à des résultats externes puis de réutiliser ces résultats comme évaluation indépendante. Le candidat reste explicitement non recalibré, à auditer avant toute utilisation de ses probabilités.

Toutes les sorties individuelles et objets appris restent privés. Aucun accès au test final, nouveau push, changement de visibilité, recommandation RH finale ou soutenance. L’archive d’audit sera préparée sans venv, secrets ou données du test : seuls leurs contrôles d’intégrité seront transmis. Le test final attend une autorisation séparée après l’audit de ce candidat.
