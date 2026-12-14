# CESI HumanForYou AI

La contribution ML de Sam se trouve dans **[sam_ml/](sam_ml/README.md)**, sur la branche **SAM**.
Elle fournit une API locale de prédiction, les contrats des deux modèles figés A et C,
des exemples fictifs et des tests pour connecter le modèle au backend du chatbot.

**L'intégration avec un LLM local est possible.** Le backend appelle le service ML pour
les prédictions et le LLM pour la conversation. Le README de `sam_ml` explique le
démarrage, le format des requêtes et les limites de cette démonstration académique.

Les dossiers `CompanyDATA`, `English` et `Français`, ainsi que les dépendances racine,
proviennent du travail déjà présent dans ce dépôt et sont conservés. Le service ML
utilise son propre environnement : les modèles sauvegardés nécessitent
**scikit-learn 1.9.1**, contrairement au fichier de dépendances racine.

Les poids privés, les données individuelles du travail de Sam, le jeu de test réservé,
les archives d'audit et les environnements virtuels ne font pas partie de cet ajout.
Les poids doivent être transmis séparément à une personne autorisée pour rendre la
prédiction disponible. Aucun test final n'a été ouvert pour cette intégration.
