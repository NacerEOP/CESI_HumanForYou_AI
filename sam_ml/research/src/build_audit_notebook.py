"""Générer le notebook pédagogique d'audit (ne l'exécute pas)."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def main():
    cells = []

    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md("""
# HumanForYou — Audit complet et qualité des données

**Étape 3 : lecture seule.** Aucun original n'est réécrit, aucune valeur n'est imputée, aucun salarié n'est supprimé et aucun modèle n'est entraîné. Les dates converties et les tables jointes sont des vues de diagnostic en mémoire. Les sorties sont dans `results/metrics/audit/`, `results/figures/audit/` et `docs/`.

Les sources sont les fichiers fournis et confirmés CESI par l'utilisateur. La collecte et les SHA-256 sont documentés à l'étape 2. L'audit porte sur tout le jeu : il faut le déclarer dans le futur protocole de validation, en plus de l'exploration globale déjà réalisée.

Choisir **Python (HumanForYou)**, redémarrer le kernel et exécuter toutes les cellules. Le dossier de travail peut être la racine `HumanForYou` ou `notebooks/`. Les exports de valeurs uniques peuvent être volumineux : ils restent locaux et sont compressés, sans restriction des calculs.

Le code des traitements réutilisables est dans `src/audit_data.py`. Des blocs repliables ci-dessous montrent son contenu ; `docs/ETAPE_03_PEDAGOGIE.md` explique les notions, les méthodes, le code, les limites et les questions du jury.
""")
    md("""
## 1. Environnement, chemins et intégrité

`Path.cwd()` désigne le dossier courant et `.parents` ses parents. Nous recherchons la racine contenant l'inventaire, sans chemin personnel. `sys.prefix` doit correspondre au venv de ce projet. `Audit(ROOT)` charge les cinq tables et vérifie leurs empreintes avant le début du travail.

La fonction `timed()` appelle une étape, mesure son temps et garde son résultat dans la variable `result`. L'affichage du code avec `inspect.getsource()` n'exécute pas une seconde fois le traitement. Le SHA-256 avant/après porte sur les fichiers physiques, pas seulement sur les DataFrames.
""")
    code("""
from pathlib import Path
import sys
import time
import json
import inspect
import html
import pandas as pd
from IPython.display import display, HTML, Image

ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / 'docs' / 'inventaire_donnees.json').is_file()), None)
if ROOT is None:
    raise FileNotFoundError('Ouvrir ce notebook depuis HumanForYou ou notebooks.')
assert Path(sys.prefix).resolve() == (ROOT / '.venv').resolve(), 'Sélectionner Python (HumanForYou).'
sys.path.insert(0, str(ROOT / 'src'))
from audit_data import Audit, md_table

audit = Audit(ROOT)
stage_times = {}

def timed(name, function):
    started = time.monotonic()
    result = function()
    stage_times[name] = round(time.monotonic() - started, 2)
    print(f'{name} : {stage_times[name]} secondes')
    return result

def source_of(function):
    display(HTML('<details><summary>Voir le code commenté de cette étape</summary><pre>'
                 + html.escape(inspect.getsource(function)) + '</pre></details>'))

print('Python :', sys.version.split()[0])
print('Sources vérifiées :', len(audit.before), 'fichiers physiques pour cinq tables')
""")
    md("""
## 2. Structure exhaustive et valeurs uniques

Une **ligne** représente un salarié, une **colonne** une variable (ou une date de badgeage). `.shape` renvoie les dimensions ; `.head()` montre cinq exemples ; `.info()` détaille types et comptes renseignés ; `.dtypes` donne les types informatiques ; `.nunique()` compte les valeurs distinctes renseignées ; `.value_counts(dropna=False)` compte aussi les manquants.

`.describe(include='all')` choisit des statistiques adaptées au type informatique : effectif, moyenne, écart-type, quartiles pour les nombres ; nombre de valeurs distinctes, modalité dominante et sa fréquence pour les textes. Il ne transforme pas les codes de satisfaction en mesures continues et ne convertit pas automatiquement les chaînes d'horaires.

Les aperçus de valeurs uniques affichent au plus vingt modalités par colonne. **Toutes** les valeurs et fréquences sont dans les cinq fichiers `*_value_counts.csv.gz`. La compression réduit l'espace disque, pas le nombre de lignes analysées. `memory_usage(deep=True)` estime la mémoire du tableau et de ses chaînes ; ce n'est pas la consommation totale du processus Python.
""")
    code("""
display(timed('structure', audit.structure))
for name, frame in audit.tables.items():
    print('\\nFICHIER :', name, '| shape =', frame.shape)
    display(HTML('<details><summary>Premières observations — toutes les colonnes</summary>'
                 + frame.head().to_html(max_cols=None) + '</details>'))
    print('Noms exacts des colonnes :', frame.columns.tolist())
    frame.info(verbose=True, show_counts=True, memory_usage='deep')
    detail = audit.outputs['structure_colonnes'].query('fichier == @name')
    display(HTML('<details><summary>Types, renseignés, manquants, uniques, mémoire — chaque colonne</summary>'
                 + detail.to_html(index=False, max_rows=None) + '</details>'))
    describe = audit.outputs[Path(name).stem + '_describe']
    display(HTML('<details><summary>Statistiques descriptives complètes</summary>'
                 + describe.to_html(index=False, max_rows=None) + '</details>'))
    # Exemple lisible ; les value_counts de chaque colonne sont déjà exportés.
    if name == 'general_data.csv':
        display(frame['Attrition'].value_counts(dropna=False).rename('effectif').to_frame())
source_of(Audit.structure)
""")
    md("""
## 3. Dictionnaire des données

Un **type informatique** (`int64`, `float64`, `string`) explique comment Python stocke la valeur. Le **type statistique** explique ce qu'elle signifie : un score entier peut être ordinal ; un identifiant entier n'est pas une quantité. Le dictionnaire distingue quantitatif discret, continu, nominal, ordinal, binaire, temporel et identifiant. `Gender` est nominal avec deux modalités observées, sans prétendre limiter la diversité réelle à ces modalités.

Le dictionnaire contient une ligne pour chacune des **555 occurrences de colonnes**, y compris chaque date d'entrée et de sortie. Les domaines non fournis restent « à confirmer » ; une modalité observée n'est pas automatiquement une valeur officiellement autorisée. Les unités et ambiguïtés du sujet sont conservées : promotion/augmentation pour `YearsSinceLastPromotion`, occurrences/jours pour `TrainingTimesLastYear`, nom abrégé `YearsWithCurrManager`, et définition inférée de `Department`.
""")
    code("""
dictionary = audit.outputs['dictionnaire_complet']
print('Nombre de lignes du dictionnaire :', len(dictionary))
display(HTML('<details open><summary>Variables RH et enquêtes</summary>'
             + dictionary[~dictionary.fichier_origine.isin(['in_time.csv', 'out_time.csv'])].to_html(index=False, max_rows=None)
             + '</details>'))
display(HTML('<details><summary>Toutes les variables de badgeage, date par date</summary>'
             + dictionary[dictionary.fichier_origine.isin(['in_time.csv', 'out_time.csv'])].to_html(index=False, max_rows=None)
             + '</details>'))
print('Version consultable : docs/DICTIONNAIRE_DONNEES.html')
""")
    md("""
## 4. Identifiants, doublons et profils presque identiques

Une **clé** est manquante si elle n'identifie personne ; elle est répétée si plusieurs lignes utilisent le même identifiant. Un **doublon complet** répète toutes les colonnes, identifiant compris. Un **profil répété** peut avoir un autre identifiant : il ne prouve pas que les deux lignes représentent la même personne.

La jointure de diagnostic vérifie `validate='one_to_one'`. Pour rechercher les répétitions artificielles, on exclut **EmployeeID et Attrition**. Un profil strict compare toutes les autres variables et les positions de manque. Le noyau compare seulement les caractéristiques entièrement renseignées ; il n'impute pas les autres. On examine ensuite, dans chaque groupe, les valeurs renseignées restantes et les différences de manque. La cible est contrôlée **après** groupage, jamais utilisée pour fabriquer les groupes.

La distance de **Hamming** compte les champs différents. La recherche par blocs compare tous les noyaux distincts et signale les paires différant sur au plus un champ ; elle n'utilise ni distance euclidienne arbitraire sur les codes, ni seuil salarial prétendument universel. Elle ne couvre pas tous les sens possibles de « presque identique ».
""")
    code("""
display(timed('identifiants_profils', audit.identifiers_and_profiles))
display(audit.outputs['identifiants_inter_fichiers'])
display(audit.outputs['profils_par_fichier'])
display(audit.outputs['multiplicites_profils_stricts'])
display(audit.outputs['profils_proches_noyaux_distincts'])
print(json.dumps(audit.summary['profiles'], indent=2, ensure_ascii=False))
source_of(Audit.identifiers_and_profiles)
""")
    md("""
### Risque de fuite entre apprentissage et test

Avec un groupe de taille `k`, si chaque ligne est affectée indépendamment au test avec probabilité `t`, la probabilité que le groupe soit partagé est `1 − t**k − (1−t)**k`. Pour une ligne déjà au test, la probabilité qu'un autre membre soit dans l'apprentissage est `1 − t**(k−1)`.

Pour trois copies et un test illustratif de 20 %, ces risques sont 48 % et 96 %. Il ne s'agit ni d'un score de modèle, ni d'un découpage choisi pour le projet. Un split à taille fixée est légèrement différent de cette hypothèse indépendante. La recommandation est de préserver les groupes dans les futurs découpages et d'étudier les dépendances, sans supprimer automatiquement des salariés distincts.
""")
    code("""
display(audit.outputs['risque_fuite_theorique'])
""")
    md("""
## 5. Valeurs manquantes et mécanismes possibles

Une cellule `NA` dans le CSV est une chaîne avant lecture ; pandas la reconnaît comme manquante. `NaN`, `pd.NA`, `NaT` sont des représentations en mémoire qui dépendent du type. Une seconde lecture avec `na_filter=False` conserve les chaînes brutes : elle permet de distinguer le texte `NA`, une cellule vide et une éventuelle autre convention.

Le pourcentage est `nombre manquant / nombre de lignes × 100`, calculé **pour chaque colonne**. Les matrices Missingno montrent toutes les lignes : blanc = manquant. Pour les badgeages, toutes les dates sont présentes graphiquement et seuls les repères mensuels sont étiquetés.

La corrélation **phi** est la corrélation de deux indicatrices 0/1 de manque. Les cooccurrences comptent les lignes où deux champs manquent simultanément. Une corrélation indéfinie pour une colonne constante ne vaut pas zéro. Ces outils décrivent les liens de manque, pas les liens causaux entre les valeurs. Les taux par département, genre et fréquence de déplacement sont descriptifs ; les répétitions et petits effectifs rendent des tests naïfs trompeurs.

**MCAR** : manque indépendant des valeurs. **MAR** : après prise en compte des valeurs observées, le manque ne dépend plus des valeurs non observées. **MNAR** : une dépendance aux valeurs non observées subsiste. Une enquête volontaire peut être compatible avec plusieurs de ces mécanismes. Les graphiques ne permettent pas de connaître la vraie raison ; aucune hypothèse n'est déclarée certaine et aucune imputation n'est exécutée.
""")
    code("""
display(timed('manquants', audit.missingness))
missing = audit.outputs['structure_colonnes'].query('manquants > 0')
display(HTML('<details><summary>Manquants et représentations brutes — chaque colonne concernée</summary>'
             + missing.to_html(index=False, max_rows=None) + '</details>'))
display(audit.outputs['representations_manquantes'].groupby('representation_brute_repr')[['nombre', 'non_reconnus_a_examiner']].sum())
display(audit.outputs['manquants_rh_cooccurrences'])
display(audit.outputs['manquants_rh_correlation_phi'])
display(audit.outputs['manquants_selon_variables_observees'])
for path in sorted(audit.figures.glob('*missingno*.png')):
    print(path.name)
    display(Image(filename=str(path), width=1100))
source_of(Audit.missingness)
""")
    md("""
## 6. Règles métier et ambiguïtés

Une règle **de domaine** vérifie une liste ou un intervalle annoncé : Attrition doit valoir No/Yes, les scores 1 à 4 et les niveaux hiérarchiques 1 à 5. Une règle **de plausibilité** vérifie une relation : durée avec le manager <= ancienneté, salaire positif, expérience <= âge. Les bornes sont documentées ; elles ne sont pas présentées comme des règles juridiques.

Une expérience impliquant un début avant 18 ans n'est pas automatiquement une erreur. `Over18` pose la question « strictement plus de 18 » contre « au moins 18 ». Une colonne **constante** n'aide pas à distinguer les salariés ; elle peut néanmoins rester utile pour la traçabilité ou comme référence contractuelle.

Le tableau des contrôles affiche aussi les règles sans cas signalé : zéro signifie qu'aucune observation ne les viole dans ces sources, pas que toute la qualité métier est garantie. Les cas individuels signalés sont enregistrés localement et ne sont pas diffusés.
""")
    code("""
rules = timed('regles_metier', audit.business_rules)
display(HTML(rules.to_html(index=False, max_rows=None)))
display(audit.outputs['constantes'])
display(audit.outputs['observations_signalees_regles'].head())
source_of(Audit.business_rules)
""")
    md("""
## 7. Statistiques et valeurs atypiques

La **moyenne** est la somme divisée par l'effectif renseigné ; la **médiane** partage les valeurs triées en deux. L'**écart-type** mesure la dispersion autour de la moyenne ; pandas utilise par défaut la correction d'échantillon `ddof=1`. Les **quartiles** Q1 et Q3 sont les quantiles à 25 % et 75 %, ici avec interpolation linéaire.

`IQR = Q3 − Q1`. Les bornes de signalement sont `Q1 − 1,5 × IQR` et `Q3 + 1,5 × IQR`. Les valeurs strictement au-delà sont atypiques au sens de cette convention. Un **boxplot** montre médiane, quartiles, moustaches et points au-delà. Les valeurs de codes ordinaux et les identifiants ne sont pas automatiquement soumis à cette méthode.

Un salaire élevé peut être réel. Une carrière longue peut être réelle. IQR ne justifie ni suppression, ni remplacement par une borne (**winsorisation**) sans analyse. Les valeurs manquantes sont exclues du calcul des quartiles, pas remplacées.
""")
    code("""
display(timed('iqr', audit.outliers).round(3))
display(Image(filename=str(audit.figures / 'boxplots_rh_iqr.png'), width=1100))
source_of(Audit.outliers)
""")
    md("""
## 8. Audit exhaustif des badgeages

Les fichiers sont **larges** : une ligne par identifiant, 261 colonnes de dates. L'en-tête brut de la clé est vide, lu `Unnamed: 0`. Les colonnes-dates et les timestamps sont contrôlés séparément : format, validité, cohérence de leur date, ordre, année et calendrier.

Les deux tables sont alignées par identifiant avant comparaison. `pd.to_datetime(..., errors='coerce')` sert uniquement à repérer les chaînes invalides : on compte les chaînes renseignées devenant `NaT`, sans les corriger dans la source. Une entrée sans sortie, une sortie sans entrée et une paire absente sont trois situations différentes. `sortie − entrée` donne une **amplitude de présence** en heures après division des secondes par 3 600, pas un temps de travail effectif.

Les contrôles cherchent durées négatives, nulles, supérieures à 24 h et entrée antérieure à la sortie du précédent jour renseigné. Ils recensent les journées globalement manquantes et séparent leurs cellules des autres paires absentes. Les dates de week-end non présentes dans une grille lundi-vendredi ne sont pas comptées comme des cellules manquantes.
""")
    code("""
daily = timed('badgeages', audit.time_audit)
display(audit.outputs['badgeages_controles_temporaux'])
display(HTML('<details><summary>Contrôle des 261 dates — tableau intégral</summary>'
             + daily.to_html(index=False, max_rows=None) + '</details>'))
display(audit.outputs['badgeages_distributions_salaries'])
display(audit.outputs['badgeages_amplitudes_iqr'])
print(json.dumps(audit.summary['time'], indent=2, ensure_ascii=False))
display(audit.outputs['repetitions_badgeages_dans_groupes_rh'].head())
print('Diagnostic des répétitions temporelles :')
for name, value in audit.summary['profiles'].items():
    if name.startswith('groups_with_identical'):
        print(name, '=', value)
for filename in ['badgeages_manquants_calendrier.png', 'badgeages_correlation_manquants_dates.png', 'badgeages_amplitudes.png']:
    display(Image(filename=str(audit.figures / filename), width=1100))
source_of(Audit.time_audit)
""")
    md("""
## 9. Registre final et intégrité après audit

Chaque anomalie indique description, fichier, compte réel, unité de comptage, gravité, impact, options et recommandation justifiée. Les unités diffèrent : salariés, cellules, paires salarié-date, dates et en-têtes. **Ne pas additionner ces comptes**, qui se recouvrent.

Le registre ne contient pas de faux positifs présentés comme des erreurs certaines : les ambiguïtés du dictionnaire et les atypiques sont distingués. Les contrôles de zéro cas restent dans leurs tableaux dédiés. Le rapport complet est dans `docs/RAPPORT_AUDIT.md`, le dictionnaire dans `docs/DICTIONNAIRE_DONNEES.html`.
""")
    code("""
audit.summary['stage_times_seconds'] = stage_times
audit.summary['duration_seconds'] = round(sum(stage_times.values()), 2)
findings = audit.finalize()
display(HTML(findings.to_html(index=False, max_rows=None)))
print('SHA-256 avant/après identiques :', audit.summary['raw_files_unchanged'])
print('Rapport : docs/RAPPORT_AUDIT.md')
print('Dictionnaire : docs/DICTIONNAIRE_DONNEES.html')
display(pd.Series(stage_times, name='secondes').to_frame())
""")
    md("""
## 10. Interpréter, défendre et s'arrêter

- Un profil répété ne prouve pas qu'il faut supprimer une personne. Il impose de traiter la dépendance avant l'évaluation.
- Une corrélation de manque ne prouve pas MAR ; l'absence de corrélation ne prouve pas MCAR. MNAR ne peut pas être éliminé sans information supplémentaire ou analyse de sensibilité.
- Une journée sans badgeage pour tout le monde peut avoir une cause calendaire ou technique ; nous ne la déclarons pas « jour férié » sans calendrier officiel.
- Un point hors des bornes IQR n'est pas automatiquement une erreur.
- Le sens promotion/augmentation de `YearsSinceLastPromotion` reste ouvert.

**Questions du jury :** Pourquoi deux lecteurs CSV ? Pour distinguer les chaînes brutes des valeurs interprétées. Pourquoi exclure Attrition du groupage ? Pour ne pas construire les groupes à partir de la réponse à prédire. Pourquoi des exports compressés ? Pour conserver tous les uniques sans rendre le notebook inutilisable. Pourquoi pas de p-values naïves ? Les profils sont répétés et les manquants rares ; les hypothèses d'indépendance seraient douteuses. Peut-on déjà imputer ? Pas à cette étape ; plus tard, les paramètres d'imputation seront appris uniquement dans les partitions d'apprentissage.

Les erreurs et leurs résolutions, ainsi que la vérification finale du notebook et des figures, sont documentées dans `docs/ETAPE_03_PEDAGOGIE.md` et `docs/verification_etape_03.json`.

**Arrêt :** audit documenté, sans nettoyage définitif, sans partition enregistrée et sans entraînement.

Références : documentation officielle [pandas](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.describe.html), [Missingno](https://github.com/ResidentMario/missingno), [NIST](https://www.itl.nist.gov/div898/handbook/prc/section1/prc16.htm), ouvrage de [S. van Buuren](https://stefvanbuuren.name/fimd/sec-MCAR.html), documentation [scikit-learn](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage). Voir la bibliographie annotée du projet.
""")
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python (HumanForYou)", "language": "python", "name": "humanforyou"}
    notebook.metadata.language_info = {"name": "python", "version": "3.12.10"}
    for index, cell in enumerate(notebook.cells):
        cell.id = f"audit-{index:02d}"
    path = ROOT / "notebooks" / "01_Audit_Donnees.ipynb"
    nbf.validate(notebook)
    nbf.write(notebook, path)
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
