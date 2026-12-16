# Nacer — relier le frontend, Ollama et les modèles

Vue d'ensemble et rôle de chacun : **[ARCHITECTURE_NACER.md](ARCHITECTURE_NACER.md)**.

Le kit est prévu pour le frontend **React + TypeScript + Vite** observé dans
`HumanForYouAssistant/` sur ta branche `Nacer`, et pour **Ollama**, confirmé par Sam.
Il contient un backend local fonctionnel, un client TypeScript à copier, une page
de démonstration sans npm et les vrais pipelines A/C. Aucun fichier de ta branche
Nacer n'a été modifié automatiquement.

```mermaid
flowchart LR
    F[Frontend Vite :5173] --> B[Backend Python :8080]
    B --> M[Service ML :8081]
    M --> B
    B --> O[Ollama :11434]
    O --> B
    B --> F
```

Un profil structuré confirmé déclenche le ML, puis Ollama explique le résultat.
Une conversation sans profil reste générale et ne calcule aucun score. La réponse
JSON sépare le texte du LLM et les nombres officiels du modèle. Afficher ces nombres
depuis `prediction`, jamais en analysant le texte du LLM.

## 1. Installer le kit

Extraire `POUR_NACER_COMPLET.zip`, puis ouvrir PowerShell dans le dossier extrait :

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

La référence est **Python 3.12.10**, scikit-learn **1.9.1** et les autres versions
du fichier. Le service ML refuse une version différente. Le requirements racine de
ton dépôt n'est pas celui du kit : garder ce venv séparé. Aucun paquet de serveur
web ou SDK Ollama supplémentaire n'est requis.

## 2. Choisir ton LLM déjà installé dans Ollama

```powershell
ollama list
```

Copier le **nom exact** d'un modèle installé. Le kit ne télécharge aucun LLM et ne
choisit pas un modèle à ta place. S'assurer qu'Ollama tourne ; s'il n'est pas déjà
lancé par l'application, démarrer `ollama serve` dans un terminal séparé.

Créer le fichier local de configuration seulement s'il est absent :

```powershell
if (-not (Test-Path integration/.env)) {
    Copy-Item integration/.env.example integration/.env
}
```

Éditer `integration/.env` et renseigner `OLLAMA_MODEL=` avec le nom affiché par
`ollama list`. Laisser les URL par défaut si tout tourne sur le même PC. `.env`
reste local ; seul `.env.example` est livré.

## 3. Lancer trois terminaux

Dans chacun, se placer à la racine du kit et conserver le processus ouvert.

**Terminal ML :**

```powershell
.\.venv\Scripts\python.exe -m runtime.server
```

**Terminal backend :**

```powershell
.\.venv\Scripts\python.exe -m integration.backend
```

**Terminal démonstration, seulement pour tester sans ton frontend :**

```powershell
.\.venv\Scripts\python.exe -m http.server 5173 --bind 127.0.0.1 --directory frontend
```

Ouvrir **http://127.0.0.1:5173/demo.html**. Charger un exemple fictif A ou C,
vérifier le JSON, cocher la confirmation, puis calculer le score ou demander son
explication à Ollama. Le bouton d'état indique les services disponibles.

Raccourcis équivalents : `./integration/demarrer.ps1 ml`, `backend` ou `demo`.
Arrêter les services par Ctrl+C dans leurs terminaux. Le kit ne crée aucun service
Windows permanent. Si Vite utilise déjà 5173, utiliser ton frontend avec le guide
React, ou servir la démo sur un autre port et l'ajouter à `FRONTEND_ORIGINS`.

## 4. Vérifier sur ton PC

```powershell
.\.venv\Scripts\python.exe integration/verifier_services.py
# Un véritable appel à TON Ollama, avec un profil fictif :
.\.venv\Scripts\python.exe integration/verifier_services.py --chat
```

Ces commandes ne lancent aucun entraînement. Le deuxième appel peut prendre le
temps du chargement de ton LLM. La page et le client attendent jusqu'à 120 secondes ;
le backend impose son propre délai configurable dans `.env`.

## 5. Brancher ton frontend existant

Suivre **[FRONTEND_REACT_NACER.md](FRONTEND_REACT_NACER.md)** : copier `frontend/api.ts`,
ajouter le proxy `/api` dans Vite et connecter l'envoi du formulaire. Cela remplace
la page de démonstration ; le backend et le service ML restent les mêmes.

Le contrat lisible et importable dans un client API est **`integration/openapi.json`**.
Les libellés, unités, catégories connues et domaines sont dans
**`integration/feature_schema.json`**, également renvoyés par `/api/schema`.

| Route backend | Usage |
|---|---|
| `GET /api/health` | État des deux modèles, du serveur Ollama et du modèle LLM configuré |
| `GET /api/schema` | Champs exacts, types, unités, catégories et seuils |
| `GET /api/examples/A` ou `/C` | Profil entièrement fictif, sans confirmation automatique |
| `POST /api/predict` | Profil avec `confirmed:true`, score ML sans LLM |
| `POST /api/chat` | Message, historique optionnel, profil confirmé optionnel |

Exemples :

```powershell
curl.exe http://127.0.0.1:8080/api/health
curl.exe -H "Content-Type: application/json" --data-binary "@examples/profile_A.json" http://127.0.0.1:8080/api/predict
curl.exe -H "Content-Type: application/json" --data-binary "@examples/chat_general.json" http://127.0.0.1:8080/api/chat
curl.exe -H "Content-Type: application/json" --data-binary "@examples/chat_simulation_C.json" http://127.0.0.1:8080/api/chat
```

## Erreurs courantes

| Symptôme | Vérification |
|---|---|
| Ollama non configuré | Renseigner `OLLAMA_MODEL` avec un nom de `ollama list` |
| Ollama inaccessible | Application Ollama/serveur sur 11434 et modèle déjà installé |
| ML indisponible | Service 8081, venv correct, poids et manifestes présents et intacts |
| 422 | Champs exacts, types, notes dans leur domaine, confirmation strictement `true` |
| C refuse la présence | Fournir une moyenne réellement observée, sinon utiliser A et son schéma |
| 403/CORS | Origine exacte dans `FRONTEND_ORIGINS`, ou proxy Vite `/api` |
| Port occupé | Ne pas lancer deux services sur le même port ; arrêter l'autre instance |
| Délai dépassé | Vérifier la taille/charge du LLM et les délais ; aucun score n'est inventé |

Si Ollama tombe après le calcul ML, l'erreur 503 contient encore le résultat ML
validé dans `prediction`. Le frontend peut l'afficher avec l'explication « LLM
indisponible ». Ne pas remplacer une panne par une probabilité inventée.

## Périmètre et vérifications

Les services écoutent uniquement sur le PC local, sans authentification de
production. Une installation sur plusieurs machines ou un accès public demandera
un déploiement et des contrôles d'accès adaptés. Le kit n'est pas un serveur Internet.

La chaîne HTTP a été testée avec les **vrais modèles A/C** et un **Ollama simulé**,
ainsi que depuis le client TypeScript. Ollama n'était pas joignable sur le PC de
vérification : le chargement d'un vrai LLM, sa qualité de réponse et le raccordement
à ton interface restent à vérifier sur ton poste avec `--chat`.

Les 90 % ne sont pas une performance annoncée par ce kit. Les poids A/C et leurs
seuils restent figés ; les dernières recherches n'ont pas validé de meilleur
remplacement. Le test final réservé reste fermé.

API Ollama utilisée : [POST /api/chat, sans streaming](https://docs.ollama.com/api/chat).
