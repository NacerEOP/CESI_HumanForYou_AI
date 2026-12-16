# Nacer : prends uniquement le kit des modèles

**Branche : `SAM`.** Les modèles étaient déjà dans `sam_ml/artifacts/` ; ils
n'apparaissent pas lorsque tu regardes `master` ou ta branche `Nacer`.

## Téléchargement conseillé

➡️ **[Ouvrir MODELES_POUR_NACER.zip](https://github.com/NacerEOP/CESI_HumanForYou_AI/blob/SAM/MODELES_POUR_NACER.zip)** puis cliquer **Download raw**.

Ouvre le lien en étant connecté à ton compte ayant accès au dépôt. L'accès anonyme
renvoie actuellement 404. Depuis ton clone, tu peux aussi récupérer seulement le
ZIP sans changer ta branche :

```powershell
git fetch origin
git restore --source=origin/SAM --worktree -- MODELES_POUR_NACER.zip
```

Extrais le ZIP et ouvre son `README.md`. Il contient seulement les deux pipelines
entraînés, leurs manifestes, les dépendances et le code indispensable pour les
charger, avec deux exemples fictifs. Tu n'as pas besoin du dossier `research/`.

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
modèles contrôlés. L'archive contient 21 fichiers et pèse environ 116 Kio.
