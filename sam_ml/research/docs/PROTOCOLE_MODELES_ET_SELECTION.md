# Protocole préparé pour l’étape 9 — aucun modèle entraîné

## Comparaison commune et métriques

Toutes les comparaisons utiliseront les mêmes salariés, la cible y déjà encodée et les cinq folds groupés figés. A professionnelle sera la référence ; B/C/D/E et sensibilités serviront à examiner l’apport de variables de badgeage générées dont le mécanisme reste inconnu. Les anciens exports A/B complets restent distincts de ces sélections expérimentales. Une différence de performance future ne démontrera pas la causalité ou l’intérêt réel d’une intervention RH.

La classe positive est **Attrition=Yes=1**. Avec TP/FP/FN/TN définis relativement à cette classe :

| Mesure future | Définition / lecture | Attention |
|---|---|---|
| Precision | TP/(TP+FP) | Parmi les départs signalés, combien sont observés ? Faux positifs potentiellement stigmatisants. |
| Recall | TP/(TP+FN) | Parmi les départs observés, combien sont détectés ? Un faux négatif manque une opportunité de compréhension/rétention. |
| F1 | 2×Precision×Recall/(Precision+Recall) | Compromis harmonique, sans représenter à lui seul les coûts RH. |
| Balanced Accuracy | (rappel de Yes + rappel de No)/2 | Ne pas être dominé par les nombreux restants. |
| ROC-AUC | Classement des scores entre classes | Peut masquer une faible précision quand la classe positive est minoritaire. |
| Average Precision | Somme des gains de rappel pondérés par la précision correspondante | Utilise les scores continus ; ne pas la confondre avec une aire PR trapézoïdale ou une accuracy. |
| Temps | Temps mur du fit du Pipeline, imputation/encodage inclus | Distinguer temps d’estimateur seul et temps de préparation ; matériel, nombre de fits et mémoire à préciser. |
| Stabilité | Valeurs par fold, moyenne/écart-type, écart entre variantes sur les mêmes folds | Les cinq scores de CV ne sont pas cinq expériences indépendantes ; un écart-type ne constitue pas un intervalle de confiance naïf. |

Les définitions sont cohérentes avec les [métriques de classification scikit-learn](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics). Lorsqu’aucun positif n’est prédit, documenter le dénominateur nul ; la convention de calcul proposée est `zero_division=0`, sans faire passer ce zéro pour une information substantielle sur tous les usages. Les folds contiennent les deux classes pour ROC-AUC ; si un futur changement de cohorte ne le permet pas, signaler la mesure comme indéfinie, pas comme zéro.

`comparison_scorers()` prépare les scorers avec classe positive 1 et cette convention explicite pour Precision/Recall/F1 ; les scores de rang restent des métriques sur scores continus. Cette fonction prépare des objets, sans calculer de performances à l’étape 8.

Precision/Recall pour Yes seront examinés ensemble, avec effectifs et matrice de confusion. Aucun objectif arbitraire de score n’est fixé. Le seuil de classification ne sera pas choisi sur le test ; le défaut d’un algorithme peut servir de repère initial, sans le déclarer optimal pour les RH. Les coûts des erreurs et la légitimité d’un usage doivent être discutés avant une politique de décision.

## Pipelines préparés et pondération

`src/model_templates.py` construit, sans fit : DummyClassifier `prior`, LogisticRegression, DecisionTreeClassifier, RandomForestClassifier et GradientBoostingClassifier. Une instance neuve de `make_preprocessor()` est incluse à l’intérieur de chaque Pipeline. Les valeurs initiales sont explicites dans le code, pas optimisées : graine 42 ; max_iter=1000 pour logistique, 100 arbres et n_jobs=1 pour Random Forest. Ce sont des points de départ reproductibles, sans résultat de classement.

Les trois estimateurs logistique/arbre/forêt acceptent None ou `class_weight='balanced'`. Gradient Boosting sklearn ne possède pas ce paramètre : une alternative éventuelle fournit des `model__sample_weight` calculés **uniquement à partir de y_train**, via `training_sample_weights()`. La pondération ne doit pas être calculée depuis validation/test et ne transforme pas les métriques de validation en métriques pondérées par défaut. Aucun SMOTE n’est effectué ; une éventuelle technique de rééchantillonnage exigerait un pipeline adapté au train seulement et une justification préalable.

L’objet non ajusté est le livrable de l’étape 8, pas un modèle sauvegardé. Les tests contrôlent qu’aucune classe apprise n’existe. Le notebook a aussi été exécuté avec une barrière temporaire qui interdit le fit des cinq classifieurs.

## Biais de sélection et optimisation limitée

Comparer beaucoup de variantes sur les mêmes cinq folds et retenir la meilleure tend à surestimer sa qualité. La [documentation officielle de validation imbriquée](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) illustre cette différence entre sélection et estimation. L’adaptation groupée ci-dessous est propre à ce projet ; son exemple Iris n’est pas présenté comme une solution RH ou comme un support de groupes dans tous les outils.

1. Établir un registre avant essais : variantes professionnelles et hypothèses, métriques, configuration, budget, temps, résultats complets, décision. Les essais non favorables sont conservés.
2. Comparer quelques références sur les folds existants, en appelant toujours `Pipeline.fit(X_train, y_train)`. Ne pas utiliser les matrices déjà transformées de l’étape 8 comme une base globale de CV. Ces comparaisons initiales servent à l’exploration, pas à une estimation sans biais après sélection.
3. Si les décisions de sélection deviennent nombreuses, étudier une CV imbriquée **groupée** : garder les cinq folds figés comme plis externes ; à l’intérieur du train de chacun, construire trois plis `StratifiedGroupKFold(shuffle=True, random_state=42)`. Aucun groupe de validation externe ne participe aux statistiques, choix de variables, stratégies d’imputation, pondérations ou hyperparamètres internes.
4. Les choix de variantes A–E, d’indicateurs de manque et de preprocessing font partie des configurations internes, au même titre que les hyperparamètres. Ne pas choisir une variable sur le développement global puis prétendre que la seule optimisation d’hyperparamètres est imbriquée.
5. Proposition de budget à valider : deux familles candidates, au plus six configurations complètes chacune, trois plis internes, cinq externes, soit **au plus 180 fits internes + 10 refits externes**. Les entraînements exploratoires initiaux seraient comptés en plus. Ce budget n’est pas un objectif de performance ; aucun de ces entraînements n’a été exécuté.
6. Rapporter les scores externes, les configurations choisies par fold et la stabilité ; ne pas sélectionner encore le gagnant en optimisant ces mêmes résultats sans reconnaître une nouvelle sélection. Les analyses antérieures du jeu limitent toujours la prétention à une estimation totalement indépendante.
7. Après accord et procédure entièrement figée, ajuster la procédure retenue sur le développement puis utiliser le test final réservé une seule fois pour l’évaluation finale. Aucun appel au test à l’étape 8 ou lors des recherches.

La CV imbriquée ne recrée pas un dataset réel ni un test historiquement inconnu, et son coût n’est justifié que si elle améliore l’estimation de la procédure choisie. Une cohorte indépendante et une vérification du générateur resteraient nécessaires avant un usage réel.

## Équité et conséquences RH

Âge, genre et statut matrimonial restent dans leur tableau privé d’audit ; pas dans les premiers X professionnels. Prévoir des comparaisons d’erreurs et de couverture par groupes, avec tailles et incertitude, sans produire des listes individuelles pour des décisions défavorables. L’absence de ces variables dans X ne protège pas contre des proxys ou biais de mesure. La sélection d’un seuil et les arbitrages Precision/Recall devront intégrer les conséquences pour les personnes et des possibilités de contestation humaine.
