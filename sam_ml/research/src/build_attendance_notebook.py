"""Construire le notebook pédagogique de feature engineering des badgeages."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def main():
    cells=[]
    def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip()))
    def code(text): cells.append(nbf.v4.new_code_cell(text.strip()))
    md("""
# HumanForYou — 03 : Feature engineering des badgeages

Objectif : passer des entrées/sorties de 2015 à des indicateurs annuels de **présence** par salarié. Les pauses, le travail à distance et le travail effectif ne sont pas mesurés. Aucune cible Attrition n'est consultée pour construire les variables ; aucun modèle ni imputeur n'est entraîné.

Sources : les deux CSV nettoyés de l'étape 4, dont les empreintes sont vérifiées. Les originaux et tables nettoyées restent intacts. Sélectionner **Python (HumanForYou)**, redémarrer et exécuter toutes les cellules. Les chemins restent relatifs à la racine du projet.
""")
    code("""
from pathlib import Path
import sys, inspect, html, json
import numpy as np
import pandas as pd
from IPython.display import display, HTML, Image

ROOT=next((p for p in [Path.cwd(), *Path.cwd().parents]
           if (p/'docs/inventaire_donnees.json').is_file()), None)
if ROOT is None: raise FileNotFoundError('Ouvrir depuis HumanForYou ou notebooks.')
assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(), 'Choisir Python (HumanForYou)'
sys.path.insert(0,str(ROOT/'src'))
from attendance_features import AttendanceEngineering, wide_to_long, match_and_compute, aggregate_attendance, feature_dictionary

engineering=AttendanceEngineering(ROOT)
def source_of(function):
    display(HTML('<details><summary>Voir le code commenté</summary><pre>'+html.escape(inspect.getsource(function))+'</pre></details>'))
for name,frame in engineering.wide.items():
    print(name, frame.shape, '| clé : employee_id | dates :',len(frame.columns)-1)
    display(frame.iloc[:3,:4])
""")
    md("""
## 1. Wide et Long : comprendre melt()

En **wide**, chaque date occupe une colonne et chaque salarié une ligne. En **long**, chaque ligne représente un couple salarié-date. `melt(id_vars='employee_id')` conserve la clé, transforme les noms des colonnes-dates en valeurs d'une colonne `date`, et rassemble les horaires dans une seule colonne. Le nombre de lignes devient salariés × dates.

Exemple réel ci-dessous : deux salariés et trois dates donnent six lignes, y compris les NA du 1er janvier. On ne fait pas de `dropna()` avant de rapprocher les événements : cela ferait disparaître des situations à contrôler. Les en-têtes de date et horodatages sont convertis séparément avec Pandas et des formats explicites.
""")
    code("""
sample=engineering.wide['in_time.csv'].iloc[:2,:4]
display(sample)
display(sample.melt(id_vars='employee_id',var_name='date',value_name='arrival'))
display(engineering.reshape_and_match().head())
print('Taille long entrée / sortie / jointure :',len(engineering.arrivals),len(engineering.departures),len(engineering.daily))
source_of(wide_to_long)
""")
    md("""
## 2. Clé composée et jointure externe

Une clé `employee_id` identifie une personne, pas sa journée. Une entrée du 2 janvier ne doit pas être rapprochée d'une sortie du 5 janvier. Avant jointure, on contrôle l'absence de clé nulle et l'unicité de `(employee_id, date)` dans chaque table.

`merge(..., how='outer', on=['employee_id','date'], validate='one_to_one', indicator=True)` conserve les clés d'un seul côté et interdit la multiplication des lignes. L'indicateur `both` signifie que la clé existe des deux côtés, même si les deux horaires sont NA. Des indicateurs de présence des valeurs complètent donc le contrôle.

La démonstration suivante utilise uniquement un salarié et deux dates réelles. Une jointure sur le salarié seul produit quatre combinaisons, dont deux entre dates différentes, contre deux appariements corrects. Le produit croisé n'est jamais créé sur la grille complète.
""")
    code("""
employee=engineering.wide['in_time.csv'].employee_id.iloc[0]
chosen_dates=pd.to_datetime(['2015-01-02','2015-01-05'])
a=engineering.arrivals.loc[engineering.arrivals.employee_id.eq(employee)&engineering.arrivals.date.isin(chosen_dates),['employee_id','date','arrival']]
b=engineering.departures.loc[engineering.departures.employee_id.eq(employee)&engineering.departures.date.isin(chosen_dates),['employee_id','date','departure']]
wrong=a.merge(b,on='employee_id')
right=a.merge(b,on=['employee_id','date'],validate='one_to_one')
print('Mauvais rapprochement sur le seul salarié :')
display(wrong)
print('Rapprochement correct salarié + date :')
display(right)
print('Indicateur de jointure complète :',engineering.summary['merge_key_counts'])
""")
    md("""
## 3. Durées décimales et qualité

`departure - arrival` produit un timedelta. `.dt.total_seconds()/3600` transforme 8 h 30 en 8,5 heures, et non 8,30. On conserve une durée brute pour diagnostic puis `daily_hours` uniquement pour les paires valides : deux horodatages valides, même journée, durée strictement positive et au plus 24 h, convention de nuit non ambiguë.

Une paire sans événement ne devient pas une durée nulle ; un seul événement est un badgeage incomplet. Les horaires renseignés invalides ont leur propre drapeau. Les durées négatives, nulles, >24 h, dates incohérentes et postes de nuit potentiels sont signalés. Une sortie à 06 h après une entrée à 22 h n'est pas réparée automatiquement par +24 h ; sans convention de shift, elle reste hors agrégats initiaux. Aucun cas de nuit n'est présent dans ces fichiers.

Une date sans badgeage pour tout le monde peut relever du calendrier ou de la collecte ; elle n'est pas qualifiée d'absence injustifiée. Les durées valides restent des amplitudes de présence, sans calcul d'heures supplémentaires.
""")
    code("""
quality=pd.DataFrame([{'controle':k,'nombre':v} for k,v in engineering.summary.items() if k.endswith('_count')])
display(quality)
display(engineering.daily.loc[engineering.daily.valid_day,['employee_id','date','arrival','departure','raw_duration_hours','daily_hours']].head())
display(engineering.daily.loc[engineering.daily.no_punch,['employee_id','date','arrival','departure','daily_hours']].head())
source_of(match_and_compute)
""")
    md("""
## 4. groupby() et agg() : une ligne par salarié

`groupby('employee_id')` rassemble les journées d'une personne ; `agg()` calcule plusieurs résumés dans chaque groupe. Moyenne = somme des durées valides divisée par leur nombre ; médiane = valeur centrale ; écart-type échantillon = racine de la somme des écarts à la moyenne au carré divisée par `n−1`. Si n<2, l'écart-type reste inconnu. Minimum et maximum ne portent que sur les journées valides.

Le seuil **strictement >9 h** est descriptif, choisi sans consulter Attrition. `LongDaysRatio = LongDaysCount / ValidDaysCount`, et non /261. Sans jour valide, le ratio et les statistiques restent NA. Les comptes zéro restent des dénombrements, jamais une durée inventée.

Les heures moyennes d'arrivée/départ sont numériques, en heures décimales depuis minuit, calculées sur les mêmes journées valides. Une étendue >12 h rend la moyenne linéaire trop ambiguë : elle est laissée inconnue plutôt que de moyenner 23 h et 1 h en 12 h. Un traitement circulaire ou par shift serait nécessaire dans un autre contexte.
""")
    code("""
features=engineering.aggregate()
display(features.head())
display(feature_dictionary())
print('Table annuelle :',features.shape,'; identifiant unique :',features.employee_id.is_unique)
source_of(aggregate_attendance)
""")
    md("""
## 5. Exemples réels, du timestamp à l'année

Pour les trois premiers salariés, on montre trois journées valides et le calcul à la main de leur moyenne d'exemple. Celle-ci n'est pas la moyenne annuelle : l'agrégat final utilise toutes les journées valides de 2015. Un second calcul directement depuis les tableaux wide vérifie indépendamment les statistiques annuelles.
""")
    code("""
display(engineering.examples())
for employee in engineering.wide['in_time.csv'].employee_id.iloc[:3]:
    sample=engineering.daily.loc[engineering.daily.employee_id.eq(employee)&engineering.daily.valid_day].sort_values('date').head(3)
    display(sample[['employee_id','date','arrival','departure','daily_hours','long_day']])
    values=sample.daily_hours.to_numpy(dtype=float)
    print('Moyenne de ces trois jours seulement :',values.sum()/len(values))
    print('Écart-type de ces trois jours :',np.sqrt(((values-values.mean())**2).sum()/(len(values)-1)))
    display(features.loc[features.employee_id.eq(employee)])
""")
    md("""
## 6. Export, distributions et redondance

Les onze indicateurs sont exportés pour inspection, mais ils ne seront pas tous injectés automatiquement dans un modèle. Le point de départ compact à comparer est AverageDailyHours, StdDailyHours, LongDaysRatio ; les autres colonnes décrivent la couverture ou des résumés alternatifs.

Il existe des dépendances exactes : compte long = ratio × jours valides ; durée moyenne = départ moyen − arrivée moyenne sur les mêmes jours valides. Moyenne/médiane et min/max peuvent aussi être fortement corrélés. Les corrélations suivantes concernent uniquement les variables de présence, jamais la cible. Les constantes sont exclues du calcul, pas présentées comme des corrélations nulles.

Les seuils 8 et 10 h sont examinés pour la sensibilité du choix 9 h ; ils ne créent pas des dizaines de prédicteurs. Une corrélation avec Attrition et une amélioration prédictive ne sont pas inférées ici : elles feront l'objet d'expériences avec/sans badgeages sous le même protocole ultérieur.
""")
    code("""
summary=engineering.export_and_report()
display(pd.read_csv(engineering.metrics/'sensibilite_seuil.csv'))
display(pd.read_csv(engineering.metrics/'statistiques_features.csv'))
print('Variables constantes :',summary['constant_features'])
for name in ['distributions_features.png','correlations_features.png']:
    display(Image(filename=str(engineering.figures/name),width=1100))
print('Export :',summary['export']['path'])
print('Originaux inchangés :',summary['originals_unchanged'])
""")
    md("""
## 7. Limites éthiques, tests et reprise

Les comptes de badgeage sont des mesures de qualité et de couverture, pas des fautes individuelles ni une preuve de non-réponse volontaire. Congés, déplacements, périodes de fonctionnement ou défaillance technique peuvent jouer. Les moyennes peuvent être biaisées si les journées non observées diffèrent des journées renseignées. Aucun classement disciplinaire n'est justifié.

Les tests couvrent journée normale, événements manquants, durée négative/nulle/>24 h, format invalide, date incohérente, poste de nuit, salarié sans journée valide, clés non appariées ou répétées, seuil strict, écart-type sur une seule journée et absence de duplication annuelle. Les cas artificiels des tests ne sont jamais mélangés aux exemples réels.

**Questions du jury :** Pourquoi outer ? Pour garder les clés d'un seul côté. Pourquoi l'indicateur both ne suffit-il pas ? Il porte sur la clé, pas le renseignement du timestamp. Pourquoi pas zéro heure pour une paire absente ? La durée est inconnue. Pourquoi ddof=1 ? C'est une convention explicite d'écart-type échantillon ; un seul jour ne permet pas ce calcul. Pourquoi 9 h ? Convention descriptive, avec sensibilité 8/10 h, sans optimisation sur la cible. Pourquoi ne pas garder les onze variables dans le modèle ? Plusieurs sont redondantes ou décrivent la collecte ; leur utilité et leurs risques seront évalués plus tard.

Rapport : `docs/RAPPORT_BADGEAGES.md`. Pédagogie : `docs/ETAPE_05_PEDAGOGIE.md`. Validation : `docs/verification_etape_05.json`. Données annuelles : `data/intermediate/employee_attendance_features.csv`. Aucun modèle entraîné à cette étape.

Références : documentations officielles [pandas.melt](https://pandas.pydata.org/docs/reference/api/pandas.melt.html) et [pandas.merge](https://pandas.pydata.org/docs/reference/api/pandas.merge.html), bibliographie du projet.
""")
    notebook=nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={"display_name":"Python (HumanForYou)","language":"python","name":"humanforyou"}
    notebook.metadata.language_info={"name":"python","version":"3.12.10"}
    for i,c in enumerate(notebook.cells): c.id=f"attendance-{i:02d}"
    nbf.validate(notebook)
    nbf.write(notebook,ROOT/'notebooks/03_Feature_Engineering_Badgeages.ipynb')


if __name__=="__main__": main()
