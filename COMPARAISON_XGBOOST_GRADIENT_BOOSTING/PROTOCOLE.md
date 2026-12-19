# Comparaison contrôlée XGBoost / Gradient Boosting SAM

## Question et périmètre

Comparer les configurations XGBoost optimisé du livFinalV2 et Gradient Boosting C
livré par SAM, pour recommander un candidat académique à intégrer à la branche
principale. Aucun push n'est effectué dans cette étude. Le candidat de référence
du kit SAM est GB C ; les modèles historiques du livrable restent conservés.

Les scores précédemment montrés reposaient sur des populations/seuils différents.
Les deux familles sont ici réentraînées sur **les mêmes 1 176 représentants de
développement du collègue**, dont 190 départs, avec le même prétraitement et les
mêmes règles de seuil. Aucun fichier sauvegardé déjà appris sur tout le corpus
n'est évalué comme s'il était neuf. Aucun test historique ou test réservé SAM
n'est utilisé. Le lecteur existant écarte les lignes test avant décodage de leurs
autres champs. Ce corpus a déjà été exploré : comparaison exploratoire, pas une
nouvelle validation indépendante. Les profils sont synthétiques.

## Provenance et prétraitement identique

Sources lues directement sur origin/SAM au commit consigné dans PROVENANCE_SAM.json.
GB C : 200 arbres, learning_rate=0,05, profondeur 2, feuille minimale 12,
subsample=0,8, seed42, non pondéré. XGB : 400 arbres, learning_rate=0,02,
profondeur 2, min_child_weight=1, subsample=0,7, colsample_bytree=1,
reg_lambda=5, scale_pos_weight=1, seed42, n_jobs=1, hist, eval_metric=logloss.
Aucune nouvelle recherche de paramètres et aucune calibration supplémentaire.

Les 22 variables C sont renommées selon le contrat SAM ; BusinessTravel 0/1/2
devient Non-Travel/Travel_Rarely/Travel_Frequently. Les variables nominales sont
des chaînes selon le schéma SAM. Le prétraitement arbre de SAM est extrait
fidèlement de ses définitions : médiane quantitative, mode ordinal avec validation
du domaine, mode nominal et One-Hot avec catégories inconnues ignorées, pas de
scaling, pas d'indicateur manquant. Il est réappris dans chaque train.
Les variables sensibles et identifiants sont exclus des prédicteurs.

La représentation commune traite les déplacements comme nominal, contrairement
à leur codage ordinal dans le notebook XGB initial. Le résultat compare donc les
configurations avec ce prétraitement commun ; il ne recertifie pas à l'identique
les anciens objets. La présence C vient du même export préparé pour les deux
familles, pas des trois mesures distinctes par famille utilisées dans SAM.
SAM sauvegardé mentionne sklearn1.9.1 ; l'expérience commune emploie sklearn1.10.0.
Cette différence d'environnement et de population est documentée.

## Évaluation fixée avant les fits

Partition principale : cinq plis externes stratifiés/groupés, seed42, mêmes
familles que les études précédentes. Pour chaque modèle et chaque train externe,
trois plis internes communs apprennent les seuils F1 et F2 sur prédictions hors pli.
Le plus grand seuil départage les ex æquo. Le seuil0,5 reste un témoin séparé.
Le train et la validation d'un ajustement sont mesurés au même seuil. Les seuils
peuvent différer entre modèles/plis ; même politique de choix, pas seuil identique.

Une seconde partition externe seed2026 suit exactement les mêmes règles et est
rapportée séparément comme sensibilité. Les deux répétitions ne sont ni deux
cohortes indépendantes ni 2 352 profils différents. La seed des modèles reste42,
sans recherche de seed gagnante. Budget : exactement80 fits de base, vingt minutes.
Aucun fit final sur tout le développement dans cette campagne.

Principal : AP moyenne par pli externe ; secondaires ROC-AUC, Brier, Log Loss,
accuracy, précision, recall/TPR, F1, FPR et matrices de confusion. Moyennes et
écarts-types descriptifs des cinq plis, avec séparation des métriques regroupées.
2 000 bootstrap appariés de familles au sein des plis de la partition42, mêmes
tirages pour les deux modèles, prédictions fixées. Incertitude conditionnelle,
qui ne couvre pas l'historique de sélection ni toute la dépendance des trains.

## Règle de recommandation pour la branche principale

Pour recommander de remplacer le candidat GB SAM par XGB : gain AP >=0,02,
borne inférieure du gain >0, >=4/5 plis non négatifs, gain non négatif sur la
partition2026 ; hausse Brier <=0,005, baisse F1 <=0,01, baisse recall <=0,02,
hausse FPR <=0,01. Audit Gender/MaritalStatus/tranches d'âge avec >=30 groupes et
>=10 par classe ; borne supérieure d'augmentation des écarts de recall/FPR <=0,10.
Ces gardes ne constituent pas une certification d'équité ou une validation RH.

Si ces gardes ne passent pas, conserver GB SAM comme proposition d'intégration,
en signalant explicitement l'absence de gagnant démontré si les résultats restent
incertains. Une meilleure moyenne seule ne suffit pas à prétendre une supériorité
fiable. Aucun critère n'est relâché après observation des scores.

Le rapport doit donner le gagnant numérique par métrique et la recommandation,
qui peuvent différer. Les anciens seuils/poids et registres ne sont pas écrasés.
Les résultats nouveaux ne deviennent pas les scores test des artefacts sauvegardés.
La proposition pour main/master est préparée localement, sans fusion ni publication.
