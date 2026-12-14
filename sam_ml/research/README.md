# Travail de recherche HumanForYou conservé pour l'équipe

Ce dossier contient la version actuelle du code du projet local de Sam, avec une
seule copie de chaque étape. Il complète le service prêt à prédire situé dans le
dossier parent. Les **poids retenus sont dans `../artifacts/`**.

## Ce qui est présent

- 58 modules dans `src/` : collecte, audit, dictionnaire, nettoyage, badgeages,
  fusion, séparation par groupes, EDA de développement, prétraitement, modèles,
  évaluation, sélection imbriquée, optimisation, équité, calibration et garde-fous
  de l'évaluation finale. Les générateurs de notebooks sont conservés car ils font
  partie des sources figées et de leurs contrôles d'intégrité.
- 11 notebooks, de l'audit aux derniers essais avancés. Leurs cellules de code
  sont conservées ; sorties, compteurs d'exécution, pièces jointes et métadonnées
  accessoires sont retirés. Les versions exécutées originales restent locales.
- Les tests de recherche et les dépendances directes et complètes de référence.
- Les protocoles d'optimisation et de test final, ainsi que les rapports récents
  sur le compromis performances/généralisation. Le modèle expérimental de
  profondeur 1 n'a pas satisfait les critères d'adoption : A et C restent figés.
- Le code de l'expérience avancée `experiments/etape11ter_v1/`. CatBoost reste
  une dépendance optionnelle de cet environnement expérimental séparé ; il n'est
  pas nécessaire pour utiliser les deux modèles retenus.
- 20 graphiques et 19 tableaux/résumés agrégés actuels dans `results/`.
- `EXPORT_MANIFEST.json` : chemins, tailles, empreintes et transformations d'export.

## Comment utiliser ce dossier

Pour relier le chatbot au modèle, utiliser **le README parent et son API**. Aucun
fichier CSV n'est nécessaire pour faire une prédiction sur un profil fourni.
La compatibilité de désérialisation du service est dans `../development_protocol.py` ;
le module `src/development_protocol.py` est la version complète de recherche.
Ne pas mélanger leurs imports dans un même processus. Utiliser l'appel HTTP depuis
le backend, qui peut avoir ses propres versions de dépendances.

Pour lire la méthode, ouvrir les notebooks sans exécution. **Ne pas lancer
automatiquement « Run All »** : certains notebooks historiques auditent les sources
complètes ou construisent des partitions, et les artefacts individuels ne sont pas
inclus dans ce dépôt. `10_Evaluation_Finale.ipynb` est préparé, pas exécuté ; son
script exige une autorisation privée explicite liée aux empreintes.

Pour vérifier le code sur des données fictives, dans un environnement Python
3.12.10 conforme aux dépendances de ce dossier :

```powershell
python -m pip install -r requirements.txt
python -m pytest -m unit -q
```

**206 tests unitaires réussis** dans l'environnement de référence lors de cette
livraison ; 30 intégrations non exécutées. Les tests unitaires peuvent ajuster de
petits estimateurs fictifs, sans réentraîner les objets A et C ni les campagnes.
Le rapport réel est `../docs/tests_research.xml`.

Une reproduction complète des entraînements nécessite les fichiers de
développement, les affectations de groupes/folds, les métadonnées de prétraitement
et les caches d'expérience d'origine. Ils ne sont pas nécessaires à l'inférence et
ne sont pas publiés ici. Les empreintes du verrou historique décrivent le projet
original ; elles ne rendent pas disponibles les fichiers absents. Les scripts
d'audit d'archive exigent l'archive privée d'origine, et ne doivent pas être présentés
comme un audit intégral exécutable sur cette édition publique seule.

## Périmètre exclu

Pas de nouvelle copie des CSV RH ou badgeages, pas de partitions réservées, pas de
prédictions OOF individuelles, pas d'affectations nominatives aux folds, pas de
secrets, de venv, d'autorisation active de test final, de supports de cours tiers,
ni d'anciens modèles intermédiaires. Les dossiers de données sont des emplacements
vides. Les fichiers de l'équipe déjà présents à la racine du dépôt sont inchangés.

Le test final reste fermé. Toute reprise d'entraînement ou d'évaluation finale
constitue une action distincte : copier ce code dans Git ne lance aucune campagne.
