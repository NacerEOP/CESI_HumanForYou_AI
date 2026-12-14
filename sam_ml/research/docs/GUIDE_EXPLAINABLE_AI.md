# Guide d’explicabilité — protocole préparé, pas de résultat calculé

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

## Permutations effectivement exécutées

Modèle 11ter_v1_09 : 1100 permutations de blocs, cinq objets appris sans les validations correspondantes, zéro fit supplémentaire. Voir `permutation_importance_summary.csv` et la figure correspondante. SHAP, PDP et ICE restent non exécutés ; aucune contribution n’est présentée comme une cause.
