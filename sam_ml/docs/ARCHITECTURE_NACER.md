# Nacer — architecture à suivre pour HumanForYou

**Point d'entrée pour ton intégration React/Vite + Ollama.** Le kit fournit les
modèles, le service ML, un backend local et le client TypeScript. Tu conserves ton
interface `HumanForYouAssistant/` et tu raccordes son bouton d'envoi au client.

Télécharger [MODELES_POUR_NACER.zip](https://github.com/NacerEOP/CESI_HumanForYou_AI/blob/SAM/MODELES_POUR_NACER.zip)
sur la branche **SAM**, connecté à ton compte GitHub, puis cliquer **Download raw**.
Le même document est inclus dans `docs/ARCHITECTURE_NACER.md` dans le ZIP.

## 1. Les quatre composants

```mermaid
flowchart LR
    U[Utilisateur] --> F[Frontend React + Vite<br/>localhost:5173]
    F -->|JSON /api/chat ou /api/predict| B[Backend Python<br/>127.0.0.1:8080]
    B -->|Profil confirmé : POST /predict| M[Service ML figé<br/>127.0.0.1:8081]
    M --> A[Pipeline A ou C\nprétraitements + Gradient Boosting]
    A --> M
    M -->|Score + seuil + classe| B
    B -->|Messages + résultat de référence| O[Ollama + ton LLM local<br/>127.0.0.1:11434]
    O -->|Explication en français| B
    B -->|answer + prediction structurée| F
    F --> U
```

| Composant | Ce qu'il fait | Fichiers du kit |
|---|---|---|
| Frontend | Conversation, saisie/confirmation du profil, affichage du résultat et des erreurs | `frontend/api.ts`, exemple `frontend/demo.html` |
| Backend | Valide la requête, appelle le ML si un profil est confirmé, puis demande une explication à Ollama | `integration/backend.py`, `integration/services.py`, `integration/config.py` |
| Service ML | Contrôle les modèles, transforme les caractéristiques avec les prétraitements appris, calcule le score et applique le seuil exact | `runtime/server.py`, `runtime/predictor.py`, `development_protocol.py`, `models.json` |
| Ollama | Génère le texte de conversation ou l'explication du résultat calculé | Ton serveur Ollama et un LLM déjà installé, configuré dans `integration/.env` |

Le ML calcule la probabilité. Ollama produit le texte. Le frontend affiche les
nombres du champ structuré **`prediction`** et le texte du champ **`answer`**.

## 2. Parcours d'une simulation

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant F as Frontend React
    participant B as Backend :8080
    participant M as ML :8081
    participant O as Ollama :11434
    U->>F: Saisit puis confirme le profil
    F->>B: POST /api/chat (message, history, profile)
    B->>B: Vérifie confirmed=true et le schéma A/C
    B->>M: POST /predict (model, features)
    M->>M: Vérifie hashes, prétraitements, classes et seuil
    M-->>B: Probabilité, seuil exact, prediction 0/1
    B->>B: Vérifie la cohérence du résultat ML
    B->>O: POST /api/chat, stream=false, résultat de référence
    O-->>B: Texte d'explication
    B-->>F: answer + prediction + response_source
    F-->>U: Texte et score officiel affichés séparément
```

Pour une conversation générale, le frontend transmet seulement `message` et
éventuellement `history`. Le backend appelle Ollama et renvoie `prediction: null`.
Il ne calcule aucun score à partir d'un texte libre.

Pour un calcul sans explication LLM, utiliser **`POST /api/predict`** : le même
profil confirmé déclenche uniquement le ML. Cela permet de tester les modèles
même lorsqu'Ollama est indisponible.

## 3. Contrats à respecter

### Frontend vers backend

Exemple complet dans `examples/chat_simulation_A.json` ou `_C.json`. Structure :

```json
{
  "message": "Explique le résultat de cette simulation.",
  "history": [],
  "profile": {
    "model": "A",
    "confirmed": true,
    "features": { "...": "les 21 caractéristiques exactes de A" }
  }
}
```

Ce bloc illustre la structure ; utiliser les fichiers d'exemple pour une requête
exécutable. Dans le formulaire, les clés, types, domaines et unités proviennent de
**`GET /api/schema`**. La réponse inclut `field_metadata` pour les libellés et les
catégories connues. Le contrat OpenAPI est `integration/openapi.json`.

La confirmation correspond aux valeurs que l'utilisateur a réellement vérifiées.
Une modification du formulaire annule cette confirmation. Une valeur inconnue
peut rester `null` lorsque le schéma l'autorise ; elle n'est pas devinée par le LLM.

### Backend vers frontend

La réponse à `/api/chat` contient :

- `answer` : texte généré par Ollama ;
- `prediction` : résultat officiel du ML, ou `null` sans simulation ;
- `response_source: "ollama"` et une notice de démonstration académique.

`prediction.probability_attrition` est une probabilité entre 0 et 1.
`prediction.prediction` est la classe 0/1 après application de
`prediction.threshold`. Le backend vérifie aussi le hash et la version du modèle.
La probabilité n'est pas une mesure d'accuracy.

## 4. Quel modèle utiliser ?

| Modèle | Entrées | Usage |
|---|---:|---|
| **A** | 21 caractéristiques professionnelles | Sans badgeages disponibles |
| **C** | Les mêmes 21 + `AverageDailyHours` | Avec une durée moyenne de présence réellement observée, en heures décimales |

Les pipelines complets sont dans `artifacts/A.joblib` et `artifacts/C.joblib`.
Ils incluent les prétraitements déjà appris. Le service applique les seuils figés
de `models.json`. Aucun réentraînement ou choix de seuil n'a lieu pendant le chat.

Si la présence est inconnue, choisir A avec son schéma de 21 champs. Les notes
sont des codes numériques ; le revenu suit l'unité CESI (INR/mois). Les ambiguïtés
du sujet sur formation/promotion sont conservées dans les métadonnées des champs.
Identifiant, cible, âge, genre et statut matrimonial ne font pas partie des entrées.

## 5. Raccordement à ton frontend existant

1. Copier `frontend/api.ts` dans
   `HumanForYouAssistant/src/lib/humanforyou-api.ts`.
2. Ajouter le proxy Vite `/api` vers `http://127.0.0.1:8080` en conservant tes
   plugins et alias existants.
3. Relier le bouton d'envoi à `api.chat({message, history, profile})`.
4. Conserver l'historique côté frontend (vingt messages maximum), prévoir un état
   de chargement, un bouton d'effacement et l'affichage des erreurs.
5. Afficher la probabilité et le seuil depuis `prediction`. Rendre `answer` en
   tant que texte React, sans exécuter du HTML généré.

L'exemple de code est dans [FRONTEND_REACT_NACER.md](FRONTEND_REACT_NACER.md).
Tes composants `Layout`, `Navbar`, `PrePrompt` et ton style peuvent être conservés.
Le composant de saisie doit exposer `value` et `onChange` pour transmettre le message.

Le backend fourni orchestre les appels avant la reformulation. Le dossier
`chatbot/` contient aussi un adaptateur et des schémas d'outils pour une éventuelle
autre orchestration ; ils ne sont pas nécessaires pour lancer ce parcours simple.

## 6. Installation et lancement

Suivre [DEMARRAGE_NACER.md](DEMARRAGE_NACER.md). Résumé, depuis le kit extrait :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Créer integration/.env depuis .env.example si absent,
# puis y renseigner le nom exact d'un LLM local affiché par ollama list.
```

Référence Python **3.12.10**, scikit-learn **1.9.1**. Le kit a son environnement
séparé des dépendances racine de ton dépôt.

| Terminal | Commande, depuis le kit |
|---|---|
| ML | `.\.venv\Scripts\python.exe -m runtime.server` |
| Backend | `.\.venv\Scripts\python.exe -m integration.backend` |
| Frontend | Ton `npm run dev`, depuis `HumanForYouAssistant/` |
| Ollama | Application déjà active, ou `ollama serve` s'il n'est pas lancé |

Pour essayer avant ton frontend : servir `frontend/` comme indiqué dans le guide,
puis ouvrir `demo.html`. Un seul frontend doit occuper 5173 à la fois.

## 7. Ordre de vérification

1. `GET http://127.0.0.1:8080/api/health` : A/C disponibles, Ollama joignable et
   modèle LLM configuré disponible.
2. `/api/predict` avec `examples/profile_A.json` puis `_C.json` : score ML reçu.
3. `/api/chat` avec `examples/chat_general.json` : réponse Ollama, aucune prédiction.
4. `/api/chat` avec un exemple de simulation : réponse et résultat ML séparés.
5. Modifier un champ du formulaire : la confirmation doit être annulée.
6. Vérifier la gestion d'une entrée invalide (422) et d'un service indisponible (503).

Le vérificateur est `python integration/verifier_services.py --chat`, à lancer
avec le Python du venv. Si Ollama tombe après un calcul ML, le backend conserve
le résultat officiel dans le corps de l'erreur ; le frontend peut encore l'afficher.

## 8. Ce qui est livré et ce qui reste sur ton poste

Le kit contient le code et les poids RH. Ollama et les poids du LLM sont gérés
sur ton poste ; leur nom est à renseigner dans la configuration. Ton interface
complète reste à raccorder avec le client fourni.

Les 50 tests et l'essai du ZIP extrait utilisent les vrais modèles A/C et un
Ollama simulé. Le vrai LLM et le build/visuel complet de ton frontend restent à
vérifier sur ton PC. Détails : [VERIFICATIONS_OLLAMA.md](VERIFICATIONS_OLLAMA.md).

Tout est prévu pour un même PC, sur les interfaces locales. Aucun entraînement,
jeu de test réservé, donnée individuelle ou service Internet de production n'est
nécessaire à cette démonstration. Les réponses du LLM peuvent contenir des erreurs ;
le score reste académique et ne constitue pas une décision RH individuelle.
