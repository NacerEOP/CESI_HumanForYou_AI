# Comparaison XGBoost optimisé / Gradient Boosting SAM

**Résultats de la comparaison du 19 décembre 2026, publiés sur la branche SAM.**

👉 **[Lire le bilan court](BILAN_COMPARAISON.md)** · **[Ouvrir le notebook avec ses résultats](Comparaison_XGB_GB.ipynb)**

Les deux configurations sont réentraînées sur les mêmes 1 176 profils de
développement, les mêmes plis, 22 variables et le même prétraitement SAM.
Les seuils F1 sont appris dans les trains internes, sans le pli externe.

| Métrique, partition principale | Gradient Boosting SAM | XGBoost optimisé |
|---|---:|---:|
| Accuracy | 80,53 % | **82,57 %** |
| Précision | 42,07 % | **47,89 %** |
| Recall / TPR | **53,68 %** | 50,00 % |
| F1 | 46,71 % | **48,27 %** |
| FPR, plus bas préférable | 14,30 % | **11,16 %** |
| AP moyenne | 0,4651 | **0,4898** |

**XGBoost a les meilleures moyennes d'AP et de F1 dans les deux partitions.**
L'intervalle conditionnel du gain d'AP reste toutefois compatible avec zéro
[-0,0019 ; +0,0487]. Les gardes préétablies ne justifient pas de remplacer le GB
déjà livré par défaut. Ce choix de continuité ne prouve pas que GB domine toutes
les métriques. Sur la seconde partition, l'avantage d'accuracy de XGB s'inverse.

## Documents et preuves

- [Rapport complet en Markdown](RAPPORT.md) ; [version HTML](RAPPORT.html) à télécharger avec `figures/` pour une lecture locale.
- [Protocole antérieur aux entraînements](PROTOCOLE.md) et [plan figé](PLAN_FIGE.json).
- [Recommandation et critères](results/RECOMMANDATION.json).
- [Métriques et intervalles appariés](results/scorecard.csv).
- [Moyennes et variabilité par partition](results/summary.csv).
- [Proposition pour la branche principale](PROPOSITION_MAIN.md).
- [29 tests unitaires exécutés](TESTS_EXECUTES.json), [20 contrôles d'intégration](CHECKS_INTEGRATION.json) et [vérification du notebook](NOTEBOOK_VERIFIE.json).

La campagne a réalisé 80 fits, sans nouvel apprentissage final sur tout le
développement. Le notebook contient les sorties et trois figures déjà intégrées ;
sa lecture sur GitHub ne demande aucun entraînement. Les fichiers CSV donnent des
résultats agrégés, jamais des prédictions individuelles.

## Portée de cette publication

Cet export contient les résultats et preuves de la comparaison ; ce n'est pas une
archive complète de reproduction des calculs. Les scripts, entrées de données,
prédictions individuelles et poids restent dans l'environnement de travail local.
Certaines références aux scripts ou à cet environnement dans le rapport décrivent
la campagne d'origine. Les mentions « aucun push » dans le protocole et les sorties
du notebook décrivent son état à la fin des calculs, avant le présent export.

Les sources SAM utilisées sont tracées dans [PROVENANCE_SAM.json](PROVENANCE_SAM.json).
Il s'agit de configurations réentraînées sur un export commun, pas d'une nouvelle
validation des anciens artefacts. Le corpus synthétique a déjà été exploré ; aucune
nouvelle population indépendante n'est disponible. Aucun test réservé n'a été
ouvert dans cette campagne. Aucune décision individuelle RH ne doit reposer sur
ces scores.

**Cette publication ne modifie aucun modèle, seuil, registre historique ou runtime,
et ne fusionne rien dans `master`, la branche principale actuelle.**
