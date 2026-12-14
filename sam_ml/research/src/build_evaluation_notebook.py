"""Notebook pédagogique complet, construction sans entraînement."""
import re
import nbformat as nbf
from merge_datasets import ROOT

def build():
    guide=(ROOT/'docs/GUIDE_METRIQUES_ML.md').read_text(encoding='utf-8')
    sections=re.split(r'(?m)(?=^## \d+\.)',guide)
    cells=[]
    def md(t):cells.append(nbf.v4.new_markdown_cell(t.strip()))
    def code(t):cells.append(nbf.v4.new_code_cell(t.strip()))
    md('''# HumanForYou — 08 : évaluation approfondie des modèles

Étape utilisateur 10, 6 décembre 2026. Réutilisation des 21 OOF privées et des 105 résultats de fit initiaux. Pas de choix final, seuil figé, calibrateur appris, recherche massive ou accès analytique au test. Les analyses globales historiques avant séparation demeurent une limite.

Les 30 fits diagnostiques autorisés à 25/50 % ont été réalisés dans un processus neuf ; leur cache est réutilisé après contrôle des données, code, paramètres et résultats. Les quinze mesures à 100 % sont les résultats initiaux inchangés. Les calculs OOF, bootstraps et figures sont réellement refaits ci-dessous ; ils ne sont pas des entraînements. Kernel : **Python (HumanForYou)**.''')
    code('''from pathlib import Path
import sys,json,inspect,html
import numpy as np
import pandas as pd
from IPython.display import display,Markdown,HTML,Image
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/evaluation_approfondie.py').is_file())
assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(),'Choisir Python (HumanForYou)'
sys.path.insert(0,str(ROOT/'src'))
from evaluation_approfondie import DeepEvaluation,CANDIDATES
from evaluation_diagnostics import learning_diagnostics
from evaluation_reporting import EvaluationReport
from calibration_analysis import probability_metrics,reliability_bins,fold_prior
from threshold_analysis import decision_metrics,threshold_table,capacity_bounds
from grouped_evaluation import group_draws,bootstrap_values,inner_splits
from fairness_analysis import align_personal,fairness_table
e=DeepEvaluation(ROOT)
e.verify()
display(pd.Series(e.audit))
def source_of(f):
    display(HTML('<details><summary>Lire le code réellement utilisé</summary><pre>'+html.escape(inspect.getsource(f))+'</pre></details>'))
source_of(DeepEvaluation.verify)''')
    md('''## Calculs reproductibles et budget

400 tirages des 1 176 groupes pour les comparaisons appariées, seed 42 ; 300 pour l’audit d’équité. Le tableau personnel est joint par identifiant contrôlé, jamais ajouté aux prédicteurs. Trois plis internes sont construits dans chaque train externe sans fit. Les cache et points de courbe exacts restent privés. Aucun fichier OOF initial n’est réécrit.''')
    code('''e.thresholds()
e.robustness(repeats=400)
e.fairness(repeats=300)
nested=e.prepare_nested()
learning,complexity,diagnostic_cache_reused=learning_diagnostics(e)
report=EvaluationReport(e)
report.all()
print('Cache des 30 fits diagnostiques réutilisé :',diagnostic_cache_reused)
print('Figures :',len(report.catalog))
def table(name):
    f=pd.read_csv(e.metrics/name)
    display(HTML('<div style="overflow-x:auto">'+f.round(5).to_html(index=False)+'</div>'))
def figure(key):
    item=next(x for x in report.catalog if x['id']==key)
    display(Image(filename=str(ROOT/item['image']),width=1250))
    display(Markdown('**Représentation :** '+item['description']+chr(10)*2+'**Observation :** '+item['observation']+chr(10)*2+'**Hypothèse :** '+item['hypothesis']+chr(10)*2+'**Limites :** '+item['limits']+chr(10)*2+'**Utilité :** '+item['utility']))''')
    md(sections[0]);md(sections[1])
    code('''table('business_errors.csv')
for model in ['dummy','logistic','decision_tree','random_forest','gradient_boosting']:figure('confusion_'+model)
source_of(decision_metrics)''')
    md(sections[2]);md(sections[3])
    code('''# Une figure ROC/PR par configuration : les cinq folds et les OOF regroupées.
for key in e.oof:figure('curves_'+key)
print('Points exacts privés : results/metrics/evaluation_private/curve_points.csv')''')
    md(sections[4])
    code('''figure('calibration')
table('calibration_bins.csv')
source_of(reliability_bins)''')
    md(sections[5]);md(sections[6])
    code('''table('probability_quality.csv')
figure('probability_losses')
source_of(probability_metrics)
source_of(fold_prior)''')
    md(sections[7])
    code('''display(e.thresholds_table.loc[e.thresholds_table.candidate.eq('B_gradient_boosting') & e.thresholds_table.threshold.isin([.5,.3,.2])])
figure('threshold_sensitivity');figure('threshold_business')
table('capacity_tie_bounds.csv')
source_of(threshold_table);source_of(capacity_bounds)''')
    md(sections[8])
    code('''# OOF recalculées et métriques par fold sont deux agrégations distinctes.
table('oof_metrics_verified.csv')
table('fold_metrics_verified.csv')
figure('fold_dispersion')''')
    md(sections[9])
    code('''table('bootstrap_intervals.csv')
table('paired_bootstrap_differences.csv')
table('paired_fold_differences.csv')
figure('bootstrap');figure('paired_bootstrap')
source_of(group_draws)''')
    md(sections[10])
    code('''display(nested)
source_of(inner_splits)
print('Aucun modèle ajusté par cette préparation de validation imbriquée.')''')
    md(sections[11])
    code('''figure('learning_curves');figure('tree_complexity')
display(learning)
display(complexity)
table('fairness_aggregated.csv')
table('fairness_paired_contrasts.csv')
for attr in ['gender','marital_status','age_band']:figure('fairness_'+attr)
source_of(align_personal)
figure('attendance_variants')''')
    md('''## Conclusion et arrêt

Les résultats transmis par l’audit sont retrouvés. Les faux négatifs, fausses alertes, différences de calibration et instabilités demandent des arbitrages ; ils ne justifient aucune décision individuelle. A reste référence, C est une piste compacte et la forêt D mérite un examen probabiliste, sans modèle final retenu. Les écarts B/C/D doivent être jugés avec les intervalles appariés et les limites du générateur.

Le plan d’optimisation dans `docs/PLAN_OPTIMISATION.md` propose une campagne interne groupée limitée, non exécutée. Le test final n’a pas été analysé. Les droits CESI, le workshop officiel non fourni, l’exposition historique et les données synthétiques restent des limites. Aucun push, modification de visibilité ou d’historique.''')
    code('''display(pd.Series(e.finalize()))
print('Bilan : docs/BILAN_ETAPE_10.md')
print('Rapport : docs/RAPPORT_EVALUATION_MODELES.md')
print('Guide : docs/GUIDE_METRIQUES_ML.md')
print('Arrêt avant optimisation, calibration apprise, seuil définitif et test final.')''')
    for i,c in enumerate(cells):c.id=f'evaluation-{i:02d}'
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'humanforyou','display_name':'Python (HumanForYou)','language':'python'},'language_info':{'name':'python','version':'3.12.10'}})
    path=ROOT/'notebooks/08_Evaluation_Modeles.ipynb';nbf.write(nb,path);return path

if __name__=='__main__':print(build().name)
