# Contribution SAM — interface des modèles HumanForYou

**Nacer utilise Ollama : [guide de démarrage complet](docs/DEMARRAGE_NACER.md).**
`POUR_NACER_COMPLET.zip` à la racine contient les modèles, le backend Ollama,
le client TypeScript, la page de démonstration et la configuration d'intégration.

Oui, le frontend du chatbot, son backend, un LLM local et nos modèles peuvent
fonctionner ensemble. Cette contribution fournit le service ML et un backend
Ollama prêt à lancer. Nacer peut y raccorder son frontend via le client TypeScript.

```mermaid
flowchart LR
    F[Frontend chatbot] --> B[Backend de votre équipe]
    B <--> L[LLM local : conversation]
    B --> M[API ML locale : POST /predict]
    M --> P[Pipeline figé A ou C]
    P --> B
    B --> F
```

Le LLM formule une réponse à partir du résultat structuré. Il ne remplace pas le
classifieur et ne doit inventer ni valeurs d'entrée, ni probabilités, ni explications
causales. Une question générale ne nécessite pas d'appel au modèle. Pour une
simulation chiffrée, le backend recueille et valide toutes les caractéristiques du
contrat. Un champ inconnu doit rester `null` lorsqu'il est admis.

## Contenu retenu

- `runtime/` : validation, contrôle des poids et API HTTP sans réentraînement.
- `models.json` : caractéristiques ordonnées, types, paramètres, seuils et hashes.
- `artifacts/` : **poids entraînés A et C et leurs manifestes d'origine**, vérifiés.
- `development_protocol.py` : transformations personnalisées nécessaires à la
  désérialisation des pipelines historiques, extraites du code original de Sam.
- `tools/provision_models.py` : copie locale des poids après vérification des
  modèles **et** des manifestes d'origine, sans les modifier.
- `examples/` : deux profils entièrement fictifs et un client Python.
- `tests/` : contrat, erreurs HTTP, intégrité et inférence fictive.
- `docs/` : choix scientifiques et bilan des vérifications de cette livraison.
- `chatbot/` : schémas d'outils et adaptateur pour le backend du LLM local.
- `notebooks/00_Demo_Integration.ipynb` : démonstration sur profils fictifs.
- `research/` : 58 modules de recherche, 11 notebooks sans sorties, tests,
  protocoles, graphiques et tableaux agrégés sélectionnés.

Les anciens poids intermédiaires, résultats individuels, notebooks répétés et
supports pédagogiques tiers ne sont pas recopiés. Le code de l'expérience avancée
est conservé pour comprendre le dernier essai ; ses modèles non adoptés ne remplacent
pas les poids livrés. Le dossier de recherche original reste intact localement.
Les données héritées du dépôt de l'équipe ne sont pas utilisées par ce service.

## Installation sous Windows

Depuis la racine du dépôt, dans PowerShell :

```powershell
cd sam_ml
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Utiliser **Python 3.12.10** et les versions exactes de `requirements.txt`.
Le service refuse un environnement différent. Ne pas charger les Joblib avec
scikit-learn 1.10 depuis l'environnement racine du dépôt.

**Les poids et les manifestes sont inclus dans cette branche**, conformément à la
demande de Sam. Il n'y a aucun entraînement à lancer ni transfert supplémentaire
à demander pour utiliser l'API. Vérifier les fichiers avant lancement :

```powershell
.\.venv\Scripts\python.exe tools/verify_distribution.py
```

Pour restaurer ultérieurement ces quatre fichiers depuis un projet original local
de confiance, le script de copie reste disponible (étape facultative) :

```powershell
.\.venv\Scripts\python.exe tools/provision_models.py --source-root "CHEMIN_VERS_HumanForYou"
```

Le dossier fourni doit contenir `models/optimisation_private/` et les noms indiqués
dans `models.json`. Le script vérifie les quatre empreintes avant copie. On peut
aussi déposer les poids déjà vérifiés dans `artifacts/A.joblib` et `artifacts/C.joblib`.
L'API contrôle systématiquement les SHA-256 des poids **et des manifestes** avant désérialisation.
Un Joblib arbitraire est du code exécutable : ne jamais accepter un poids téléversé
par un utilisateur. Seuls ces quatre artefacts vérifiés sont autorisés dans Git ;
les autres poids restent ignorés. Leur inclusion ne vaut pas licence sur les données
CESI, qui ne sont pas ajoutées à cette contribution.

```powershell
.\.venv\Scripts\python.exe -m runtime.server
```

Dans un deuxième terminal, depuis `sam_ml` :

```powershell
curl.exe http://127.0.0.1:8081/health
curl.exe http://127.0.0.1:8081/schema
curl.exe -H "Content-Type: application/json" --data-binary "@examples/request_A.json" http://127.0.0.1:8081/predict
```

`GET /health` indique séparément si A et C sont disponibles. Le clone complet doit
indiquer `true` pour les deux. Si un poids est retiré, le service
démarre, signale `false` et `/predict` répond 503 : aucune probabilité factice.
Un contrat ou un environnement non conforme empêche le démarrage.

## Contrat pour le backend du chatbot

`POST /predict`, JSON contenant exactement `model` (`A` ou `C`) et `features`.
Les clés et les types figurent dans `/schema` et les deux fichiers d'exemple.
Tous les champs doivent être présents ; `null` est admis sauf pour la présence de C.
Les imputeurs déjà appris dans le pipeline traitent les valeurs inconnues. Aucun
nouvel ajustement n'est fait. Les catégories nominales nouvelles sont acceptées
par l'encodeur figé avec `handle_unknown=ignore`, ce qui limite leur interprétation.
Les codes ordinaux hors domaine et les valeurs numériques invalides sont refusés.

Le revenu mensuel est exprimé dans l'unité du jeu CESI (INR/mois), les distances
dans l'unité source et les anciennetés en années ; conserver les conventions du
jeu, sans convertir un salaire en euros comme s'il s'agissait d'INR. Pour les notes,
utiliser les codes du questionnaire, pas du texte libre. Le nom
`training_times_last_year` conserve l'ambiguïté du sujet entre nombre de formations
et jours : ne pas inventer une conversion. Même réserve pour
`years_since_last_promotion` : le nom suggère une promotion alors que le libellé
CESI évoque une augmentation. Cette ambiguïté reste documentée.

La réponse contient `probability_attrition` (entre 0 et 1), le `threshold` exact,
`prediction` (0 ou 1), la version et le hash du modèle. Une alerte correspond à
`probability_attrition >= threshold`. C'est un score académique, pas une certitude.
Les entrées, identifiants et observations individuelles ne sont pas retournés.
Le service n'enregistre ni requête ni prédiction. Le backend doit appliquer les
mêmes règles et éviter d'envoyer des informations nominatives au LLM.

Pour ouvrir la démonstration dans Jupyter, les dépendances sont facultatives :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name humanforyou-sam --display-name "HumanForYou SAM"
.\.venv\Scripts\python.exe -m notebook notebooks/00_Demo_Integration.ipynb
```

Choisir le kernel **HumanForYou SAM**. Dans VS Code, ouvrir le même notebook et
sélectionner l'interpréteur `sam_ml/.venv/Scripts/python.exe`.

Le client `examples/client.py` peut être repris dans n'importe quel backend Python :

```python
from examples.client import predict
result = predict(features=formulaire_valide, model="A")
```

Pour un backend JavaScript, utiliser un `fetch` côté serveur vers la même URL, avec
`Content-Type: application/json` et le même JSON. Traiter les erreurs 422 (entrée),
503 (poids/intégrité) et les délais d'attente avant de solliciter le LLM. Ne pas lui
demander de produire une prédiction de remplacement en cas d'erreur.

Pour le dialogue avec le LLM, utiliser [le guide de raccordement](docs/INTEGRATION_CHATBOT.md)
et `chatbot.bridge.tool_definitions()` / `dispatch_tool_call()`. Le connecteur fournit
les fonctions autorisées et leurs schémas ; il n'impose aucun fournisseur de LLM.

## Deux modèles conservés

| Modèle | Usage | Variables | Seuil figé |
|---|---|---:|---:|
| A | Référence professionnelle par défaut | 21 | 0.23557583879360103 |
| C | Candidat académique avec présence observée | 22 | 0.17777829345748677 |

Les deux sont des `GradientBoostingClassifier` : 200 arbres, profondeur 2,
learning rate 0.05, feuille minimale 12, subsample 0.8, graine 42, non pondérés.
C ajoute uniquement `AverageDailyHours` en heures décimales. Cette valeur doit
provenir de journées avec entrée et sortie valides ; ce n'est ni un temps de travail
effectif exact ni une mesure d'heures supplémentaires. Si elle est inconnue,
utiliser A. Âge, genre, statut matrimonial et identifiant sont exclus des prédicteurs.

Les modèles historiques restent les modèles retenus. L'expérience avancée a réduit
l'écart train/validation, mais son gain prédictif n'a pas satisfait les critères
d'adoption fixés avant expérimentation. Elle ne remplace donc pas ces objets.
Voir [les limites scientifiques](docs/CHOIX_MODELES.md).

## Tests et limites de déploiement

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

Les tests d'inférence réelle utilisent exclusivement les profils fictifs. Le clone
complet doit réussir les **50 tests** dans l'environnement de référence. Des contrôles explicites
échouent si les poids ou manifestes de distribution manquent ou sont modifiés.
Aucun entraînement ni lecture du jeu de test final pour ces tests d'intégration.

Le contrôle du client TypeScript dans pytest requiert Node.js (vérifié avec
24.14.1). Le backend Python et la page HTML de démonstration fonctionnent sans Node.
Les tests Ollama utilisent un serveur simulé : [périmètre vérifié](docs/VERIFICATIONS_OLLAMA.md).

Les tests unitaires de recherche se lancent séparément depuis `research/`, après
installation de ses dépendances : `python -m pytest -m unit -q`. Ils utilisent des
données fictives et peuvent ajuster de minuscules modèles de test ; ils ne relancent
pas les campagnes sur les données du projet. Les intégrations historiques réelles
restent exclues de cette commande. Voir [research/README.md](research/README.md).

L'API ML (8081) écoute uniquement sur `127.0.0.1`, sans CORS, pour un appel backend vers backend
sur le même poste. Elle constitue un prototype local, pas un serveur Internet.
Sur plusieurs machines ou pour une mise en production, l'équipe devra fournir un
serveur adapté, authentification, TLS, contrôle d'accès, limites de requêtes et une
gestion explicite de la confidentialité. Le backend Ollama (8080) autorise les
origines Vite définies dans sa configuration. Le kit a été testé avec un Ollama
simulé ; un vrai LLM et le frontend complet de Nacer restent à valider sur son PC.

Le jeu de test final demeure fermé. La validation de développement sur des données
artificiellement répétées ne démontre pas une validité RH réelle. Ne pas utiliser
ce prototype pour prendre des décisions individuelles sur des salariés.
