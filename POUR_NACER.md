# Nacer : kit complet des modèles et du raccordement Ollama

**Commencer par [l'architecture à suivre](sam_ml/docs/ARCHITECTURE_NACER.md)** :
schémas des composants et des échanges, responsabilités, fichiers, ports et ordre
de raccordement à ton frontend React/Vite. Elle est aussi incluse dans le ZIP.

**Branche : `SAM`.** Les modèles étaient déjà dans `sam_ml/artifacts/` ; ils
n'apparaissent pas lorsque tu regardes `master` ou ta branche `Nacer`.

## Téléchargement conseillé

➡️ **[Ouvrir POUR_NACER_COMPLET.zip](https://github.com/NacerEOP/CESI_HumanForYou_AI/blob/SAM/POUR_NACER_COMPLET.zip)** puis cliquer **Download raw**.

Ouvre le lien en étant connecté à ton compte ayant accès au dépôt. L'accès anonyme
renvoie actuellement 404. Depuis ton clone, tu peux aussi récupérer seulement le
ZIP sans changer ta branche :

```powershell
git fetch origin
git restore --source=origin/SAM --worktree -- POUR_NACER_COMPLET.zip
```

Extrais le ZIP et ouvre son `README.md`. Il contient les deux pipelines entraînés,
leurs manifestes, les dépendances, le backend Ollama, le client frontend et les
exemples fictifs. Tu n'as pas besoin du dossier `research/`.

Pour ton frontend React/Vite et Ollama, commencer par **`docs/DEMARRAGE_NACER.md`**
dans le ZIP, également [lisible ici](sam_ml/docs/DEMARRAGE_NACER.md). Il explique :

- le backend prêt à lancer sur 8080, le ML sur 8081 et Ollama sur 11434 ;
- la configuration `.env.example` et le choix de ton modèle déjà installé dans Ollama ;
- le client `frontend/api.ts` à copier dans ton frontend et le proxy Vite ;
- la page `frontend/demo.html` pour essayer la chaîne avant d'adapter ton interface ;
- les requêtes JSON, le contrat OpenAPI, les libellés/unités/catégories des champs ;
- les profils confirmés, erreurs, délais, historique et contrôle des services.

| Ce qu'il faut prendre | Lien direct dans SAM |
|---|---|
| **Modèle C**, avec présence moyenne disponible | [C.joblib](sam_ml/artifacts/C.joblib) |
| **Modèle A**, sans badgeages | [A.joblib](sam_ml/artifacts/A.joblib) |
| Colonnes, types et seuils exacts | [models.json](sam_ml/models.json) |
| Instructions minimales | [README du kit](sam_ml/docs/README_KIT_MODELES.md) |

Les fichiers `.joblib` sont de vrais modèles entraînés, avec leur prétraitement.
Garde le petit kit complet : `development_protocol.py` est nécessaire à leur
chargement. Utilise Python 3.12.10 et scikit-learn 1.9.1 dans un environnement séparé.

Pour ton chatbot : le backend appelle la prédiction et fournit son résultat au
LLM local. Le kit propose aussi un petit serveur HTTP si ton backend utilise un
autre environnement. Le LLM reformule le score ; il ne le calcule pas lui-même.

Les dernières recherches n'ont pas validé de meilleur remplacement : A/C restent
les modèles retenus. Le test final reste fermé et les poids sont inchangés.

Kit vérifié le 16 décembre 2026 depuis une extraction isolée : chargement A/C,
prédictions identiques aux originaux, script Python et disponibilité HTTP des deux
modèles contrôlés. Le kit est complété par le backend et le client Ollama :
50 tests réussis avec les vrais A/C et un Ollama simulé. Le vrai LLM et ton frontend
complet restent à tester sur ton PC ; la commande `verifier_services.py --chat`
est fournie pour cela. L'archive contient 41 fichiers.
