# Vérifications de livraison — 14 décembre 2026

## Exécuté localement

- **27 tests réussis, zéro échec, zéro test ignoré** dans l'environnement Python de
  référence. Rapport : [tests_integration.xml](tests_integration.xml).
- Environnement vérifié : Python 3.12.10 ; scikit-learn 1.9.1 ; Pandas 3.1.2 ;
  NumPy 2.5.5 ; SciPy 1.18.1 ; Joblib 1.6.0 ; Pytest 9.2.0.
- Les SHA-256 des deux poids et des deux manifestes d'origine ont été vérifiés
  avant copie locale. Les originaux n'ont pas été modifiés.
- Les deux pipelines ont été chargés, avec contrôle des classes, des paramètres
  effectifs et de l'ordre des caractéristiques. Les transformations produisent
  respectivement 38 et 39 caractéristiques encodées pour A et C.
- Les probabilités obtenues par le module de compatibilité de cette livraison
  sont **strictement identiques** à celles obtenues avec le module original, dans
  deux processus séparés, sur les seuls exemples fictifs fournis.
- Le hash des objets en mémoire est inchangé après prédiction ; le hash des
  fichiers de modèles est également inchangé. Aucun entraînement exécuté.
- Appel HTTP réel testé sur un port local temporaire ; absence de journalisation
  des requêtes et réponses vérifiée. Erreurs d'entrée, absence de poids, poids
  corrompu, contrat modifié, version incompatible, seuil inclusif exact et bonne
  colonne de probabilité vérifiés.
- Une exportation propre des seuls fichiers préparés pour Git a été testée dans
  un dossier temporaire sans poids privés : **24 tests réussis et 3 ignorés**, comme
  prévu. Le contrat conserve exactement ses octets après normalisation LF.
- Les catégories nominales inconnues et les notes manquantes ont été testées sur
  des profils fictifs. Les tests d'intégration interdisent `Pipeline.fit`,
  `Pipeline.fit_transform` et `GradientBoostingClassifier.fit`.

Le SHA-256 du contrat `models.json` est :

```text
1817f75e33a4d2e363abe41ccf71d1e527ada03a027de8102b257858911a1a1d
```

Le fichier `.gitattributes` impose LF afin de préserver ses octets après clonage
sous Windows ou Linux. Cette empreinte et les empreintes des poids protègent contre
une divergence accidentelle ; ce ne sont pas des signatures cryptographiques.

## Restant à réaliser par l'équipe

Le backend, le frontend et le LLM de l'ami ne sont pas présents dans la branche de
base. Leur raccordement et la validation de la conversation complète restent donc
à effectuer avec le contrat fourni. Le service testé concerne la partie ML.

Les poids sont disponibles localement sur le PC de Sam, mais absents de Git.
Le destinataire doit les obtenir séparément et vérifier `/health` avant d'utiliser
la prédiction. Sans eux, trois tests d'intégration sont ignorés et l'API refuse de
produire un score. Les 24 autres tests restent exécutables.

Aucune donnée réelle du test réservé n'a été lue, aucune métrique de test final
n'a été calculée, aucun seuil et aucun modèle retenu n'ont été changés. Les scores
de développement ne valent pas validation de production.
