# Comprendre l’évaluation HumanForYou

Étape 10, 6 décembre 2026. Une observation désigne ici un salarié synthétique, mais trois profils RH appartiennent à une famille répétée : l’unité de rééchantillonnage est donc le **groupe**. Toutes les illustrations numériques identifiées comme réelles viennent des OOF de développement ; les exemples simplifiés sont annoncés. Aucun résultat de test final.

## 1. Matrice de confusion, sensibilité, spécificité et F1

**Définition et objectif.** Une matrice croise la classe réelle et la décision. Yes=1 représente un départ. TP : départ détecté ; FN : départ manqué ; FP : alerte pour un salarié restant ; TN : salarié restant correctement classé. Les colonnes sont les prédictions et les lignes les classes réelles.

**Formules et symboles.** Avec N=TP+TN+FP+FN : Accuracy=(TP+TN)/N ; Precision=TP/(TP+FP) ; Recall ou sensibilité=TP/(TP+FN) ; spécificité=TN/(TN+FP) ; FPR=FP/(TN+FP)=1−spécificité ; FNR=FN/(TP+FN)=1−Recall ; F1=2TP/(2TP+FP+FN) ; Balanced Accuracy=(Recall+spécificité)/2. TP/TN/FP/FN sont des nombres, pas des probabilités. F1 est une moyenne harmonique de Precision et Recall, sans tenir compte directement de TN.

**Exemple simple fictif.** Sur dix départs réels, six détectés et quatre manqués : Recall=6/10=60 %. Si les dix alertes incluent quatre faux positifs, Precision=6/10=60 % aussi ; l’égalité n’est pas une propriété générale.

**HumanForYou réel.** Boosting B : TN=2843, FP=115, FN=437, TP=133. Il détecte 133/570=23,33 % des départs, Precision=133/248=53,63 %, F1=266/818≈32,52 %. Les 248 alertes représentent environ 7,03 % du développement. Le Dummy atteint Accuracy≈83,84 % sans détecter un départ : la majorité masque la faiblesse métier.

**Code et explication.**

```python
m = decision_metrics(oof.y_true, oof.y_pred)
matrix = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
normalized = matrix / matrix.sum(axis=1, keepdims=True)
```

Les comparaisons booléennes comptent chaque combinaison vraie/prédite. La division par somme de ligne donne des proportions conditionnelles à la classe réelle, pas à l’alerte. Une normalisation globale répondrait à une autre question. `decision_metrics` conserve NaN pour un ratio indéfini ; pour comparer à la campagne 9, `independent_metrics` reprend explicitement sa convention Precision/Recall/F1=0 en cas de dénominateur nul, avec indicateurs.

**Interprétation, avantages et limites.** Les comptes rendent le coût humain concret. Un FP peut entraîner sollicitation inutile, inquiétude ou stigmatisation ; un FN peut manquer un besoin d’accompagnement. Ces conséquences sont hypothétiques, sans coûts RH mesurés. Aucune prédiction ne justifie une sanction. Precision dépend de la prévalence ; F1 ne code pas à lui seul les coûts ni les TN. Un rappel élevé obtenu en alertant tout le monde n’est pas forcément utile.

**Jury.** « Pourquoi pas seulement Accuracy ? » Parce que le Dummy majoritaire dépasse 83 % avec Recall nul. « Precision et Recall sont-ils synonymes ? » Non : leur dénominateur correspond respectivement aux alertes et aux départs réels.

## 2. ROC et ROC-AUC : classer les probabilités

**Définition.** La ROC décrit Recall en fonction de FPR en faisant varier le seuil. AUC résume cette courbe ; elle peut se lire comme la probabilité qu’un départ tiré au hasard ait un score supérieur à un non-départ, avec demi-crédit pour les ex æquo.

**Formule.** ROC-AUC = P(s⁺>s⁻)+0,5P(s⁺=s⁻), où s⁺/s⁻ sont les scores des classes positive/négative. Abscisse FP/(FP+TN), ordonnée TP/(TP+FN). Un point correspond à une décision à un seuil ; la courbe balaie des décisions. Le point (0,0) peut correspondre à un seuil supérieur au maximum.

**Exemple fictif.** Un seul départ score 0,8 et un restant score 0,2 : AUC=1. Si les deux scores valent 0,5 : AUC=0,5. Cela ne dit pas si 0,8 signifie réellement 80 % de départs.

**Exemple réel.** Dummy OOF AUC=0,5. Les AUC des 21 configurations sont recalculées dans `oof_metrics_verified.csv`, comparées aux cinq AUC par fold dans `fold_metrics_verified.csv`. Les graphiques `curves_*` montrent chaque fold et le regroupement, sans les confondre.

**Code.**

```python
fpr, tpr, thresholds = roc_curve(y, p_yes, drop_intermediate=False)
auc = roc_auc_score(y, p_yes)
```

`p_yes` est le score continu, non une classe 0/1. Le premier appel calcule tous les points ; le second calcule l’AUC. Les seuils ordonnent les scores et font varier les comptes. Deux classes réelles sont nécessaires : sinon notre rapport conserve NaN.

**Lecture, avantages et limites.** Utile pour le classement sans fixer un seuil et comparer discrimination. Une transformation strictement croissante peut conserver AUC tout en changeant les probabilités et les décisions à 0,5. Dans une classe rare, un FPR apparemment faible peut représenter beaucoup d’alertes ; la courbe PR et les effectifs complètent la ROC. Les OOF regroupent cinq modèles : leurs scores ne sont pas forcément comparables comme ceux d’un modèle unique.

**Jury.** « AUC élevée garantit-elle de bons choix RH ? » Non : ni seuil adapté, ni calibration, coûts, équité ou validité externe ne sont établis.

## 3. Precision–Recall et Average Precision

**Définition.** La courbe PR relie Precision (ordonnée) et Recall (abscisse) aux seuils successifs. Elle montre le compromis entre couverture des départs et proportion d’alertes correctes. La référence de classement sans information est la prévalence, ici 570/3528≈16,16 %.

**Formule.** AP=Σₙ(Rₙ−Rₙ₋₁)Pₙ : R est le rappel, P la précision, l’indice n suit les gains de rappel. Les précisions sont pondérées par les gains de couverture. Ce n’est pas une interpolation linéaire entre les points : **AP n’est pas l’aire PR calculée par trapèzes**. Une intégration trapézoïdale peut donner une valeur différente.

**Exemple fictif et code expliqué.**

```python
y = np.array([1, 0, 1, 0])
p = np.array([.8, .8, .6, .1])
precision, recall, thresholds = precision_recall_curve(y, p)
ap = average_precision_score(y, p)
check = -np.sum(np.diff(recall) * precision[:-1])
```

sklearn renvoie le rappel décroissant ; le signe moins rétablit les gains positifs. Le dernier point de précision/rappel n’a pas de seuil correspondant. Les scores égaux sont traités ensemble. Cet exemple est testé contre l’API et contre la différence avec le trapèze.

**HumanForYou.** Dummy AP OOF≈0,161565, égale à la prévalence. Boosting A AP moyenne par fold≈0,361604 ; B≈0,411150 ; C≈0,411690 ; D≈0,412552. Ce sont des moyennes, à distinguer de leurs AP OOF regroupées dans le tableau dédié.

**Interprétation et limites.** PR est informative pour la classe rare et les alertes. AP reste dépendante de la prévalence et ne fixe pas de seuil opérationnel. Les petites différences B/C/D ne prouvent pas une supériorité ; regarder comparaisons appariées, calibration, coûts et minimisation. Une courbe PR de scores constants comporte des segments de présentation : elle ne signifie pas que toutes les décisions intermédiaires sont disponibles sans départager les ex æquo.

**Jury.** « AP et ROC-AUC peuvent-elles raconter des choses différentes ? » Oui : PR s’intéresse directement à la qualité des alertes et dépend de la fréquence des départs, ROC exprime la couverture en fonction du taux de faux positifs parmi les restants.

## 4. Calibration : les nombres prédits ont-ils un sens probabiliste ?

**Définition et formule.** Un modèle est calibré si P(Y=1 | p≈q)≈q : parmi les salariés ayant un score voisin de q, le taux de départ devrait être voisin de q. Y est la cible, p le score probabiliste prédit, q un niveau de probabilité.

**Exemple fictif.** Cent observations à p=0,20 et environ vingt départs sont compatibles avec une bonne calibration à ce niveau ; vingt départs dans un petit échantillon ne prouvent pas une calibration générale.

**Code et mécanisme.**

```python
bins = reliability_bins(y, p_yes, bins=10)
plt.plot(bins.mean_probability, bins.observed_rate, 'o-')
```

Les probabilités sont réparties en dix intervalles fixes [0;0,1[, …, [0,9;1]. Chaque point compare moyenne prédite et proportion réelle ; les intervalles vides portent un compte nul et des statistiques NaN, non des zéros inventés. Le diagramme montre la diagonale d’accord et un histogramme des effectifs ; le CSV conserve ces effectifs pour juger la précision des points.

**Exemple réel.** `calibration_bins.csv` contient les 21 modèles et la référence prior des trains. `probability_quality.csv` met à côté moyenne prédite et taux réel, sans considérer leur seule égalité comme calibration locale. Les sept candidats principaux sont illustrés dans le notebook.

**Avantages et limites.** Le diagramme vérifie un aspect que l’AUC ne mesure pas. Ses résultats dépendent du découpage et des tailles d’intervalles ; courbe OOF groupée, pas estimation externe indépendante. Une bonne calibration moyenne peut cacher des sous-groupes mal calibrés. Les pertes Brier/Log Loss mélangent fiabilité et pouvoir de discrimination.

**Possibilités futures, non exécutées.** Une transformation sigmoïde apprend une relation paramétrique entre score et fréquence ; l’isotone apprend une fonction monotone plus souple, avec risque de surajustement sur peu de données. Il faudra apprendre ces transformations dans des séparations internes groupées, jamais sur le test ni sur les prédictions externes qui servent à les évaluer.

**Jury.** « AUC correcte implique-t-elle calibration ? » Non : le rang peut rester inchangé après modification importante des probabilités.

## 5. Brier Score

**Définition, formule et symboles.** Brier=(1/N)Σᵢ(pᵢ−yᵢ)² : N observations, probabilité pᵢ de départ et cible yᵢ∈{0,1}. Plus petit est préférable. Il s’agit ici de la définition binaire non doublée, intervalle [0;1].

**Exemple fictif.** y=[0,1], p=[0,2;0,8] : les deux erreurs sont 0,2 en valeur absolue ; Brier=(0,04+0,04)/2=0,04.

**Code expliqué.** `np.mean((p - y)**2)` soustrait la cible, élève au carré et moyenne les pénalités de toutes les observations. Notre fonction vérifie d’abord forme, finitude et domaine [0;1], sans écrêter un score invalide pour le faire accepter.

**Exemples réels vérifiés.** Prior des trains≈0,13546 ; logistique A≈0,12807 ; boosting A≈0,12698 ; logistique C≈0,12217 ; boosting B≈0,12305 ; forêt D≈0,11953. Le prior est calculé depuis les cibles du complément de chaque validation et ne nécessite aucun nouveau fit. Le Dummy most_frequent initial est conservé : son score constant zéro n’est pas cette référence probabiliste prior.

**Interprétation, avantages et limites.** La forêt D améliore la perte quadratique par rapport au prior, sans prouver qu’elle est mieux calibrée que tous les autres modèles. Brier combine incertitude, résolution et fiabilité : sa baisse peut refléter le classement. Le score dépend de la prévalence et ne remplace ni Recall, ni analyse des groupes, ni justification du seuil.

**Jury.** « Pourquoi une seconde baseline ? » Le Dummy initial teste la décision majoritaire ; le prior fournit une comparaison probabiliste plus pertinente, sans altérer l’expérience initiale.

## 6. Log Loss

**Définition et formule.** LL=−(1/N)Σᵢ[yᵢ ln(pᵢ)+(1−yᵢ)ln(1−pᵢ)]. ln est le logarithme naturel ; N, y et p ont les mêmes sens que pour Brier. Une prédiction très confiante et fausse coûte beaucoup.

**Exemple fictif.** Pour y=[0,1] et p=[0,2;0,8], LL=−ln(0,8)≈0,22314. Un départ à probabilité zéro aurait une perte mathématique infinie.

**Code et choix numérique.**

```python
p = np.asarray(p, dtype=np.float64)
loss = log_loss(y, p, labels=[0, 1])
epsilon = np.finfo(np.float64).eps
```

L’API installée remplace 0/1 dans son calcul par ε/1−ε, ε≈2,22×10⁻¹⁶. Cela rend le résultat fini, pas correct : une erreur certaine coûte environ 36,04. Les probabilités sources ne sont pas modifiées. `labels=[0,1]` fixe le cadre binaire même si un rééchantillonnage ne contient qu’une classe. Zéros et uns sont comptés dans les tableaux ; le traitement est testé sur des cas connus.

**Exemple réel.** L’arbre initial possède des feuilles donnant des scores extrêmes et les pénalités correspondantes figurent dans `oof_metrics_verified.csv`. Le Dummy zéro est nettement pénalisé sur les 570 départs. Les pertes des 21 configurations et du prior sont affichées, sans remplacer les décisions initiales.

**Avantages, interprétation et limites.** LL est sensible à la confiance et aux erreurs extrêmes, ce qui complète Brier. Elle peut être dominée par quelques scores presque certains ; dépendance à la précision numérique documentée. Une faible perte ne garantit pas un seuil utile ou l’absence de biais RH.

**Jury.** « Pourquoi ne pas simplement remplacer les probabilités zéro ? » Les modifier changerait les sorties ; seule la convention numérique de calcul de perte est appliquée, avec les sources intactes.

## 7. Seuils, capacités hypothétiques et ex æquo

**Définition et formule.** Une analyse de seuil produit ŷᵢ(t)=1 si pᵢ≥t, sinon 0. t est un scénario, pas un paramètre définitivement choisi. Les effectifs et ratios sont ensuite recalculés. Le modèle n’est pas réentraîné.

**Code.** `threshold_table(y, p, [.5, .3, .2])` applique exactement ce comparateur pour chaque seuil, puis `decision_metrics`. sklearn peut préférer la première classe à l’égalité p=0,5 ; le contrôle des décisions initiales est fait hors égalité numérique, sans réécriture de leurs prédictions.

**Exemple réel.** Boosting B : seuil 0,5 → TP=133, FP=115, FN=437, F1≈0,3252 ; 0,3 → TP=223, FP=347, FN=347, F1≈0,3912 ; 0,2 → TP=288, FP=550, FN=282, F1≈0,4091. La hausse du rappel s’accompagne de davantage de sollicitations erronées. Une recherche du meilleur seuil sur ces OOF serait de la sélection, pas une nouvelle mesure indépendante.

**Capacités.** Pour une fraction hypothétique c, k=⌊cN⌋ alertes. On prend les scores strictement supérieurs au score de rang k, puis il reste s places parmi T ex æquo. Si P de ces T sont des départs, leur contribution TP est entre max(0,s−(T−P)) et min(s,P), et sP/T en espérance pour un tirage uniforme. Ces bornes utilisent y seulement pour évaluer les scénarios, jamais pour choisir les personnes. Notre code n’émet aucune liste nominative et ne tranche pas par EmployeeID.

**Exemple fictif.** Scores [0,9;0,8;0,8;0,1], classes [1,0,1,0], quota de deux : une place certaine et une parmi deux ex æquo. TP entre un et deux ; espérance 1,5. Garder tous les ex æquo produirait trois alertes et dépasserait le quota : les deux politiques sont distinguées.

**Exemple réel.** `capacity_tie_bounds.csv` rapporte les scénarios 10/20 %, leur quota, seuil frontière, nombre d’ex æquo et bornes de détection. Aucune capacité n’est prétendue contractuellement imposée par HumanForYou.

**Avantages et limites ; jury.** Les scénarios matérialisent le compromis RH. Aucun seuil choisi sans coûts, capacités et validation internes groupées. « Pourquoi le meilleur F1 OOF ne suffit pas ? » Parce qu’on aurait choisi ce maximum sur les observations servant à le mesurer.

## 8. Folds, OOF et deux agrégations

**Définition.** Une prédiction train vient du modèle qui a vu la ligne ; une prédiction de validation vient d’un modèle ne l’ayant pas vue, ni son groupe ici. Les OOF réunissent les cinq validations, une prédiction par salarié. Le test final appartient à une phase ultérieure et reste fermé.

**Formules.** Moyenne de fold : m̄=(1/5)Σₖmₖ ; écart-type descriptif s=√[Σₖ(mₖ−m̄)²/(5−1)]. Score OOF=m(y concaténés,p concaténés). Pour une métrique non linéaire, m de la concaténation n’est pas la moyenne des m. Même Accuracy diffère légèrement si les folds n’ont pas les mêmes tailles et qu’on ne les pondère pas.

**Exemple réel.** Logistique A F1 moyen≈0,159731, F1 OOF≈0,160584 ; AP moyenne≈0,332913, AP OOF≈0,312129. Les scores regroupés comparent aussi les probabilités de cinq modèles distincts. Boosting D a F1 par fold d’environ 0,136 à 0,513 : une moyenne masque cette dispersion.

**Code expliqué.** `frame.groupby('fold')` calcule séparément les métriques ; la même fonction appliquée à `frame` les recalcule sur toutes les OOF. Comparer directement les nombres avant de les arrondir, avec tolérance numérique documentée. Les 735 métriques de validation et 147 OOF ont été retrouvées.

**Interprétation et limites.** La CV groupée évite la mémorisation entre familles réparties, sans fabriquer une population réelle. Les trains se recouvrent : cinq folds ne sont pas cinq expériences indépendantes. Les performances train conservées sont agrégées de nouveau ; leurs prédictions individuelles n’étant pas stockées, nous ne prétendons pas les avoir recalculées indépendamment sans fit.

**Jury.** « Pourquoi ne pas afficher seulement le meilleur fold ? » Ce serait une sélection favorable ; les cinq plis communs et leur dispersion sont nécessaires.

## 9. Bootstrap groupé et comparaison appariée

**Définition.** On tire avec remise G groupes parmi les G groupes de développement, en conservant toutes leurs lignes à chaque occurrence. Si un groupe est tiré deux fois, ses trois lignes sont présentes deux fois. Cela reproduit la structure de répétition ; tirer les salariés séparément supposerait une indépendance injustifiée.

**Formule.** Pour b=1…B, mᵦ=m(y[Iᵦ],p[Iᵦ]), où Iᵦ est la concaténation des indices des groupes tirés. Intervalle percentile exploratoire [Q₀,₀₂₅(mᵦ),Q₀,₉₇₅(mᵦ)]. Pour deux candidats sur les mêmes tirages : Δᵦ=mᵦ(A)−mᵦ(B). L’appariement conserve la difficulté commune des groupes rééchantillonnés.

**Exemple fictif.** Trois groupes a,b,c de trois observations ; tirage a,a,c → neuf lignes, aucune ligne de b, deux copies complètes de a. Le test vérifie les multiplicités identiques des trois membres.

**Code et exemple réel.**

```python
draws = group_draws(controls.group_id, repeats=400, seed=42)
values_a = bootstrap_values(oof_a, draws)
values_c = bootstrap_values(oof_c, draws)
differences = values_c - values_a
summary = intervals(differences)
```

Les **mêmes indices** sont utilisés pour les deux configurations. Les 400 tirages couvrent les 1 176 groupes de développement ; ils ne donnent pas 400 nouveaux entraînements. Les intervalles A/C, B/C et D/C réellement calculés sont exportés et interprétés dans le bilan. Pour Brier, une différence négative est favorable au premier modèle, contrairement à AP/F1.

**Avantages et limites.** Technique utile sans fits coûteux ; intervalle conditionnel aux prédictions et aux groupes observés. Elle ne mesure pas toute l’incertitude due au réentraînement, à la sélection, au générateur ou au changement de population. Les intervalles sont exploratoires, non corrigés pour les comparaisons multiples. Les répétitions sans dénominateur valide restent NaN et leur nombre est conservé. Un intervalle incluant zéro n’établit pas une équivalence.

**Jury.** « Pourquoi pas un test t sur cinq scores ? » Les folds ne sont pas indépendants et cinq valeurs rendent l’inférence fragile ; une comparaison appariée par groupes apporte un diagnostic, sans résoudre toute l’incertitude.

## 10. Validation croisée imbriquée groupée

**Définition.** La boucle interne choisit une procédure ; la boucle externe l’évalue. Une configuration complète comprend algorithme, caractéristiques, preprocessing, pondération, hyperparamètres, calibration et seuil lorsqu’ils varient.

**Notation et formule.** Pour le train externe Tₖ et sa validation Vₖ, choisir θ̂ₖ=argmaxθ ScoreCV_interne(θ,Tₖ), puis rapporter Score(fit(Tₖ,θ̂ₖ),Vₖ). θ désigne toute la procédure candidate, pas seulement la profondeur ou C. L’argmax illustre un objectif à définir ; aucun choix réel effectué ici.

**Exemple fictif.** Si l’on essaie deux profondeurs, il faut les comparer dans Tₖ ; regarder Vₖ pour choisir la profondeur puis annoncer le score de Vₖ comme indépendant serait une fuite de sélection.

**Code et réalité HumanForYou.**

```python
for train_inner, validation_inner in inner_splits(y, groups, train_outer, validation_outer):
    # Futur : nouveau pipeline fit sur train_inner, évaluation validation_inner.
    # À l'étape 10 : contrôle des indices seulement, aucun fit.
    assert not set(groups[train_inner]) & set(groups[validation_inner])
```

Les trois plis internes stratifiés/groupés sont construits dans chacun des cinq trains externes enregistrés, seed 42 ; quinze structures vérifiées. Calibration et seuil nécessiteront une séparation interne adaptée, sans prendre les OOF externes comme données d’apprentissage du choix. Le plan détaille le budget proposé, qui n’est pas lancé.

**Avantages et limites.** La boucle externe estime une procédure de sélection annoncée. Elle ne supprime pas rétroactivement l’exploration des 21 configurations ou les analyses globales antérieures ; tester sans cesse de nouvelles procédures sur les scores externes réintroduirait une sélection. Coût supérieur, données synthétiques et absence de population externe inchangés.

**Jury.** « Le test final remplace-t-il la boucle interne ? » Non : son rôle est l’évaluation finale d’une procédure figée, pas le choix répété de paramètres.

## 11. Courbes d’apprentissage et équité exploratoire

**Définitions et formules.** Une courbe d’apprentissage compare m_train(n) et m_validation(n) lorsque le nombre n de groupes d’apprentissage augmente. Une disparité entre catégories peut se décrire par ΔRecall=Recall_g−Recall_ref, mais ne constitue pas un effet causal de l’attribut. Les mêmes dénominateurs de confusion s’appliquent par catégorie.

**Exemple simple.** Un arbre qui mémorise le train (F1=1) mais obtient F1=0,27 hors famille ne démontre pas une généralisation correcte. Deux catégories avec Recall différent peuvent différer de métiers, effectifs, nombres de départs ou conditions de mesure : l’attribut seul n’est pas une explication.

**Code et cas réel.** `nested_group_subset()` choisit des préfixes de groupes de chaque classe, seed fixe, à 25/50 %, emboîtés, sans consulter les validations. Logistique/forêt/boosting A : 30 fits nouveaux ; 15 résultats initiaux à 100 % réutilisés. Nouveau Pipeline par fit, statistiques du preprocessor vérifiées depuis train, paramètres initiaux conservés. Les mesures de profondeur/feuilles correspondent aux objets effectivement inspectés, pas aux modèles complets non sauvegardés.

`align_personal()` réordonne une table personnelle par clé après contrôle un-à-un ; un groupe ne peut pas recevoir des attributs personnels contradictoires. `fairness_table()` calcule des agrégats et 300 bootstraps de groupes dans chaque catégorie. Age/Gender/MaritalStatus restent hors X. Âges 18–29, 30–39, 40–49, 50+ : bandes larges, lisibles, pas optimisées sur la cible. Seuil minimal de 30 groupes et 10 groupes par classe pour publier les métriques ; pas d’intersections fragiles.

**Interprétation, avantages et limites.** Distinguer observations, familles et départs indépendants. Afficher tailles, taux réels, Recall, FPR, FNR, alertes, Precision et intervalles. Plusieurs critères d’équité peuvent être incompatibles lorsque les prévalences diffèrent ; pas d’exigence d’égalité mécanique inventée. Les écarts décrits ne prouvent ni discrimination, ni absence de discrimination. Les sorties sont agrégées ; aucune liste de personnes à risque.

**Jury.** « Enlever le genre suffit-il à garantir l’équité ? » Non : les variables professionnelles peuvent être des proxys. « Pourquoi des groupes entiers dans les courbes et intervalles ? » Pour préserver les répétitions artificielles et éviter une information partagée entre entraînement et validation.

## Sources et travail à poursuivre

Sources réellement consultées : documentation officielle scikit-learn sur calibration, Log Loss, Average Precision et validation imbriquée, enregistrée dans BIBLIOGRAPHIE.md. Les scores, figures et exemples réels sont calculés localement ; aucune solution externe copiée. Le workshop officiel n’est toujours pas fourni. Ce guide et le notebook 08 prépareront le notebook final ; calibration, seuil, optimisation et recommandations finales restent à autoriser et valider plus tard.
