# Proposition d'intégration dans la branche principale

> Publication : résultats agrégés sur SAM ; aucune fusion vers master ni modification des modèles. Les mentions de non-publication ci-dessous décrivent l’état historique de fin des calculs.

**Modèle par défaut recommandé : Gradient Boosting SAM C.** La branche principale distante est `master`.
**Meilleur candidat numérique selon l'AP : XGBoost optimisé.** Il peut être présenté comme
alternative expérimentale dans le comparatif, sans remplacer automatiquement le
modèle par défaut lorsque les gardes de remplacement ne sont pas satisfaites.

Les gardes pour remplacer le GB de SAM par XGB ne passent pas toutes. Conserver GB ne signifie pas démontrer sa supériorité sur toutes les métriques.

Le meilleur AP moyen numérique est celui de XGBoost optimisé. L'écart XGB−GB vaut
+0.0247 avec intervalle conditionnel
[-0.0019 ; +0.0487].

## Contenu concret à proposer

1. Ajouter le bilan, le protocole, les tableaux agrégés, les figures et le notebook
   exécuté dans un dossier visible de comparaison ; exclure `private/`.
2. Conserver la provenance SAM `6c2214bc63e1bc2684cada4baa8e588b8b3c62d2`, les schémas et avertissements de portée.
3. Intégrer le kit SAM existant avec GB C et le comparateur professionnel A, en conservant leurs poids, seuils et manifestes.
4. Ne pas remplacer les anciennes métriques test du livrable par ces scores de
   validation et ne pas déclarer les artefacts sauvegardés validés sur ces nouveaux plis.
5. Conserver le choix historique de forêt dans le notebook d'origine ; présenter
   la recommandation GB/XGB comme une comparaison distincte et traçable.

## État

Comparaison et documents prêts localement. Aucun poids final réentraîné ou exporté,
aucun modèle/registre existant modifié, aucun push/merge/déploiement. Cette note
est une proposition reviewable, pas une publication réalisée. Une confirmation
indépendante pertinente reste nécessaire avant toute affirmation de validation RH.
