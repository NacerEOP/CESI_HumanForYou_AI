# Environnement 11 ter distinct, installation différée

Cible : Python 3.12.10, `.venv-11ter` distinct du venv principal. Recréer les versions communes de `requirements-proposed.txt` sans les relâcher ; installer les dépendances transitives CatBoost dans ce seul environnement, puis figer leur résolution. CatBoost requiert notamment Plotly et Graphviz : ces dépendances ne seront pas ajoutées au venv principal. Aucun système GPU ni binaire Graphviz système requis pour la campagne sans dessin d’arbres.

Statut : métadonnées et wheel Windows vérifiées ; aucun paquet installé ici et aucun test binaire CatBoost revendiqué. Avant lancement autorisé : import et fit fictif CatBoost, pip check, test de sérialisation, tests natifs/FE, puis comparaison des références A/C dans le même environnement via les dix refits de calibration déjà budgétés. Toute incompatibilité ou divergence bloque la campagne, sans modifier le venv historique.
