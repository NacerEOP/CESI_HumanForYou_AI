# Partie 14 — démonstration et métriques des modèles

Cette contribution ajoute l'affichage **TPR, FPR, F1-Score, précision et recall**
pour chacun des douze modèles du livrable du groupe. AUC ROC et AP sont conservées.
TPR et recall désignent la même mesure.

## Voir la démonstration

Ouvrir **`14_Demo_Sans_Widgets.html` dans un navigateur**. Cette page est autonome :
aucune installation, connexion réseau ou extension Jupyter n'est nécessaire.
Sur GitHub, télécharger le fichier avant de l'ouvrir ; l'aperçu de code GitHub
n'exécute pas la page.

Les menus permettent de choisir un modèle, de comparer tous les modèles et de
sélectionner l'un de trois profils entièrement fictifs. Les 36 prédictions sont
pré-calculées ; la page ne lance pas d'inférence sur de nouveaux profils.

Pour une adresse locale, depuis ce dossier :

```powershell
python servir_demo14_html.py
```

Puis ouvrir **http://127.0.0.1:8867/**. Le serveur utilise uniquement la bibliothèque
standard Python, écoute sur la boucle locale et sert cette seule page. Il ne lit
ni données RH, ni partitions, ni poids de modèles.

Dans VS Code, `14_Demo_Interactive.ipynb` affiche le tableau des métriques en HTML
standard. Il évite le message « Could not render content for
application/vnd.jupyter.widget-view+json ». Sa cellule lit `demo14_apercu.html` ;
les menus interactifs sont dans la page HTML autonome. Pour réexécuter cette
cellule, utiliser un noyau Python disposant d'IPython.

## Origine et portée des résultats

Les métriques sont celles déjà enregistrées au §10 du notebook
`HumanForYou_Livrable_Final.ipynb` du collègue, identique à la version master
`207600d28d14562603839116f2a27d74dee26c5c` : évaluation historique sur 294 profils,
au seuil propre à chaque version évaluée. Ce sont des résultats agrégés, pas une
nouvelle évaluation indépendante. Ils ne changent pas avec le profil fictif.

Les prédictions fictives proviennent des douze poids réentraînés au §13 de ce
livrable. Les poids ont été vérifiés par empreinte contre l'archive fournie, puis
utilisés localement pour l'inférence sur les seuls scénarios inventés. Leurs seuils
de démonstration peuvent différer des seuils d'évaluation historiques. Les métriques
du §10 ne valident donc pas à nouveau ces objets réentraînés.

**Les deux Gradient Boosting A/C historiques de `sam_ml/artifacts/` restent
inchangés.** Cette démonstration des douze autres versions ne remplace ni leur
protocole, ni leurs seuils, ni leurs manifestes.

## Notebook complet et fichiers

- `HumanForYou_Final.ipynb` : copie modifiée du livrable, avec ajout des métriques
  en partie 14 et affichage HTML de secours. Les sorties et compteurs ont été
  retirés pour la diffusion ; les expériences historiques n'ont pas été réexécutées.
- `14_Demo_Interactive.ipynb` et `demo14_apercu.html` : aperçu HTML des métriques.
- `14_Demo_Sans_Widgets.html` : démonstration autonome avec menus HTML classiques.
- `demo14_resultats_fictifs.json` : métriques agrégées et prédictions des trois
  profils inventés, également intégrées dans la page autonome.
- `servir_demo14_html.py` : serveur local facultatif.
- `verifier_demo14_html.cjs` : vérification de la logique des menus et tableaux
  avec un DOM minimal, sans navigateur ni dépendance Node externe.

Le notebook complet conserve des cellules d'entraînement, d'export et d'évaluation
historiques. **Ne pas utiliser son « Exécuter tout » pour voir cette démonstration.**
Il nécessite les sources et modèles de son projet d'origine ; ils ne sont pas
ajoutés ici. Le schéma de fusion, le protocole et les limites scientifiques de
ces expériences restent à réconcilier avec SAM.

## Vérification

```powershell
node verifier_demo14_html.cjs
```

Vérifie les 36 choix modèle/profil, trois comparaisons complètes, les cinq métriques
demandées et l'association de chaque F1 au bon modèle. Ce test vérifie la logique
de présentation ; il ne constitue pas une inspection visuelle dans chaque éditeur.

L'inférence fictive a été vérifiée localement sous Python 3.12.8, scikit-learn
1.10.0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, joblib 1.6.0 et xgboost 3.4.1.
Les poids du collègue ont été créés sous Python 3.14.4. Cet environnement d'inférence
reste distinct de celui des poids SAM, qui requièrent scikit-learn 1.9.1.

Aucun entraînement, ouverture du test réservé, export individuel ou ajout de poids
n'a été réalisé pour cette contribution. Les métriques historiques et scores
simulés ne démontrent ni causalité ni validité RH réelle. Usage académique sur
profils fictifs uniquement.
