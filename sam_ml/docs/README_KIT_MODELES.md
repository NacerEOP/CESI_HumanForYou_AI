# Modèles de Sam — kit minimal pour Nacer

**Pour relier ton chatbot à Ollama et aux modèles, commence par
[docs/DEMARRAGE_NACER.md](DEMARRAGE_NACER.md).** Le kit contient le backend
local, le client TypeScript à copier dans React/Vite, une page de démonstration,
la configuration Ollama, le contrat OpenAPI et les exemples de requêtes.

Ce dossier contient les deux pipelines entraînés, leurs manifestes et le code
nécessaire pour les charger. Les prétraitements sont déjà appris dans les objets
Joblib. Aucun entraînement n'est nécessaire pour faire une prédiction.

| Modèle | Fichier | Quand l'utiliser |
|---|---|---|
| **C** | `artifacts/C.joblib` | Candidat académique retenu : 22 caractéristiques, dont la présence moyenne observée `AverageDailyHours` |
| **A** | `artifacts/A.joblib` | Référence professionnelle : 21 caractéristiques, sans badgeages ; utiliser A lorsque la présence n'est pas disponible |

Les deux sont des Gradient Boosting régularisés : 200 arbres, profondeur 2,
learning rate 0,05, minimum 12 observations par feuille, subsample 0,8, graine 42.
Seuil A : `0.23557583879360103`. Seuil C : `0.17777829345748677`.
Le chargeur applique ces seuils exactement ; ne pas revenir silencieusement à 0,5.

## Lancer un exemple

Depuis ce dossier, dans PowerShell, avec **Python 3.12.10** :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe utiliser_modele.py examples/request_C.json
.\.venv\Scripts\python.exe utiliser_modele.py examples/request_A.json
```

Les exemples sont entièrement fictifs. Les caractéristiques doivent avoir les
noms exacts et types de `models.json`. Le revenu suit l'unité CESI (INR/mois).
`AverageDailyHours` correspond à une présence moyenne en heures décimales, jamais
inventée à partir d'un message au chatbot. Elle ne mesure pas exactement le temps
de travail effectif. Pour utiliser A, fournir les 21 champs de l'exemple A.

La réponse contient `probability_attrition`, le seuil exact et `prediction` :
0 = pas d'alerte, 1 = alerte du modèle. Il s'agit d'une démonstration académique sur
données synthétiques ; ce n'est pas une décision RH individuelle.

## Appeler depuis le backend

Dans le même environnement Python de référence et avec ce dossier importable :

```python
from utiliser_modele import predire

resultat = predire(features=formulaire_valide, modele="C")
```

Si le backend utilise un autre environnement, lancer ce service dans son propre
venv et l'appeler en HTTP :

```powershell
.\.venv\Scripts\python.exe -m runtime.server
```

Puis appeler `GET http://127.0.0.1:8081/health` et
`POST http://127.0.0.1:8081/predict` avec le JSON complet d'un exemple.
Le frontend passe par le backend ; l'API ML écoute sur le même poste uniquement.
Le serveur local du LLM et le frontend ne sont pas inclus dans ce kit de modèles.
Le backend transmet au LLM le résultat structuré, sans lui demander d'inventer les
caractéristiques, le score ou une explication causale du départ.

Le dossier `chatbot/` fournit les schémas d'outils, les instructions système et
l'adaptateur d'appel pour le backend du LLM. `examples/client.py` fournit un client
HTTP. Le guide complet de raccordement est dans `docs/INTEGRATION_CHATBOT.md`.

Le backend prêt à lancer est `python -m integration.backend` (port 8080) ; il
appelle le ML sur 8081 puis Ollama sur 11434. Renseigner le LLM déjà installé dans
`integration/.env`, à partir de `.env.example`. Le LLM n'est pas inclus dans le ZIP.
Les modèles RH A/C sont inclus et prêts à charger.

Les vérifications et leurs limites sont dans `docs/VERIFICATIONS_OLLAMA.md` : la
chaîne a été testée avec un Ollama simulé, pas avec un vrai LLM sur ce PC. Nacer
dispose d'une commande `--chat` pour vérifier son installation réelle.

**scikit-learn doit rester en 1.9.1**, avec les versions de `requirements.txt`.
Le requirements racine du dépôt utilise une autre version : conserver ce venv
séparé. Garder `development_protocol.py` : les Joblib référencent ses classes de
prétraitement personnalisées. Conserver également `runtime/`, `models.json` et les
manifestes ; les hashes sont contrôlés avant le chargement.

## Dernières optimisations

Les essais supplémentaires (LightGBM v2, puis recherche élargie de 1 346 fits) n'ont
pas démontré de gain prédictif fiable permettant de remplacer A/C. Ces deux objets
restent donc les modèles retenus. Le candidat simplifié expérimental n'est pas
présenté comme un meilleur modèle validé et n'est pas inclus dans ce kit.
Le test final réservé reste fermé ; aucune promesse de 90 % n'est faite.

`KIT_MANIFEST_SHA256.json` répertorie les fichiers et leurs empreintes. Le kit ne
contient aucune donnée de salariés, partition de test, OOF ou environnement virtuel.
