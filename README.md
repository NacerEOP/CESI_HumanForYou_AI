# CESI HumanForYou AI

**Nouveau : [comparaison XGBoost optimisé / Gradient Boosting SAM — résultats, graphiques et notebook](COMPARAISON_XGBOOST_GRADIENT_BOOSTING/README.md).**
Mêmes profils et protocole ; XGBoost obtient les meilleures moyennes d'AP/F1,
avec des limites de stabilité documentées. Les modèles existants restent inchangés.

**Partie 14 : [démonstration des 12 modèles et métriques](livrableFinal/README.md)**
avec TPR, FPR, F1-Score, précision et recall, et affichage HTML sans widgets.
Cette démonstration reprend les résultats historiques du livrable du groupe ;
elle ne remplace pas les deux modèles SAM A/C figés.

**Nacer : le kit modèles + backend Ollama est dans [POUR_NACER_COMPLET.zip](https://github.com/NacerEOP/CESI_HumanForYou_AI/blob/SAM/POUR_NACER_COMPLET.zip), sur `SAM` (bouton Download raw).**
Commencer par [POUR_NACER.md](POUR_NACER.md) et le [guide de démarrage](sam_ml/docs/DEMARRAGE_NACER.md).
L'[architecture pour Nacer](sam_ml/docs/ARCHITECTURE_NACER.md) décrit les composants et leur raccordement.

La contribution ML de Sam se trouve dans **[sam_ml/](sam_ml/README.md)**, sur la branche **SAM**.
Elle fournit le code, **les deux modèles entraînés A et C avec leurs manifestes**,
une API locale de prédiction, un connecteur LLM, une démonstration et les tests.
La partie [recherche](sam_ml/research/README.md) rassemble le code actuel de toutes
les étapes, les notebooks sans sorties individuelles et les résultats agrégés utiles.

**L'intégration avec un LLM local est possible.** Le backend appelle le service ML pour
les prédictions et le LLM pour la conversation. Le README de `sam_ml` explique le
démarrage, le format des requêtes et les limites de cette démonstration académique.

Les dossiers `CompanyDATA`, `English` et `Français`, ainsi que les dépendances racine,
proviennent du travail déjà présent dans ce dépôt et sont conservés. Le service ML
utilise son propre environnement : les modèles sauvegardés nécessitent
**scikit-learn 1.9.1**, contrairement au fichier de dépendances racine.

Les modèles sont directement utilisables après installation des dépendances de
`sam_ml`. Le dossier de Sam n'ajoute ni données individuelles, ni jeu de test réservé,
ni archive d'audit, ni environnement virtuel. Aucun test final n'a été ouvert.
