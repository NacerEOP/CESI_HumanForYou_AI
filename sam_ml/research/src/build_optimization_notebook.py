"""Assemble le notebook de l'etape11 ; aucun fit pendant la construction."""
import re
import nbformat as nbf
from merge_datasets import ROOT

def build():
    guide=(ROOT/'docs/GUIDE_HYPERPARAMETRES.md').read_text(encoding='utf-8')
    sections=re.findall(r'<!-- TOPIC:(.*?) -->\s*(.*?)(?=<!-- TOPIC:|$)',guide,re.S)
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
    md('''# HumanForYou — 09 : optimisation et candidat final

Étape utilisateur 11. **24 configurations** préenregistrées, cinq validations externes groupées et trois plis internes. Préprocessing et poids appris exclusivement dans chaque train ; seuil F1 choisi dans les OOF internes. Les 522 fits réels ont été réalisés une fois dans un processus neuf ; le notebook en noyau neuf vérifie et réutilise leur cache, sans les refaire.

Les scores externes évaluent des procédures pouvant changer de configuration par fold. Le candidat unique est sélectionné ensuite par la même règle sur les cinq folds du développement entier : ses scores de sélection ne sont pas indépendants. Les 105 fits initiaux, 30 diagnostics et leurs OOF sont préservés. Aucun accès analytique au test final, push ou recommandation RH définitive.

Dans l’archive sans test, ce notebook détecte son contexte et passe en **audit en lecture seule**, sans exiger les fichiers volontairement absents. Les sorties historiques des notebooks globaux ont été retirées seulement dans l’export, sans modifier les originaux locaux.''')
    code('''from pathlib import Path
import sys,json,inspect,html
import pandas as pd
from IPython.display import display,Markdown,HTML,Image
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/nested_validation.py').is_file())
sys.path.insert(0,str(ROOT/'src'))
AUDIT_MODE=(ROOT/'AUDIT_CONTEXT.json').is_file()
from nested_validation import NestedOptimization,inner_search
from model_optimization import configuration_grid,fit_training_pipeline
from model_selection import choose_configuration,academic_threshold,class_balance
from predict_candidate import predict_candidate
from optimization_reporting import OptimizationReport
if AUDIT_MODE:
    from audit_optimization_bundle import audit_bundle,archived_view
    receipt=audit_bundle(ROOT);display(pd.Series(receipt));e=archived_view(ROOT)
else:
    assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(),'Choisir Python (HumanForYou)'
    e=NestedOptimization(ROOT);e.run()
display(pd.Series(e.summary))
print('Mode audit sans entraînement :',AUDIT_MODE)
print('Interpréteur :',sys.executable)
def source_of(f):
    display(HTML('<details><summary>Lire le code réellement utilisé</summary><pre>'+html.escape(inspect.getsource(f))+'</pre></details>'))''')
    md('''## Protocole, paramètres et budget

La règle AP et ses départages, la maximisation F1 interne, les 24 configurations et les conditions d’arrêt sont figés avant la campagne. Le manifeste est affiché ci-dessous. Tous les scores externes sont conservés, y compris les régressions. La calibration reste non apprise selon le protocole ; aucun essai de sampling ou recherche aléatoire n’est inventé.''')
    code('''manifest=json.loads((e.private/'preregistration.json').read_text(encoding='utf-8'))
display(pd.DataFrame(manifest['signature']['configs'])[['config_id','model','variant','params','weight_policy','hypothesis']])
display(pd.Series(manifest['budget']))
display(pd.Series(manifest['selection_rule']))
report=OptimizationReport(e)
if AUDIT_MODE:
    report.catalog=json.loads((e.metrics/'catalogue_figures.json').read_text(encoding='utf-8'))
    report.means=pd.read_csv(e.metrics/'external_summary.csv')
    report.fairness_results=pd.read_csv(e.metrics/'fairness_aggregated.csv')
else:
    report.all()
def table(name):
    frame=pd.read_csv(e.metrics/name)
    display(HTML('<div style="overflow-x:auto">'+frame.round(6).to_html(index=False)+'</div>'))
def figure(key):
    item=next(x for x in report.catalog if x['id']==key)
    display(Image(filename=str(ROOT/item['image']),width=1250))
    display(Markdown('**Représentation :** '+item['description']+chr(10)*2+'**Observation :** '+item['observation']+chr(10)*2+'**Limites :** '+item['limits']+chr(10)*2+'**Utilité :** '+item['utility']))
figure('nested_protocol')''')
    for name,text in sections:
        md(text)
        if name=='hyperparameters':code('''source_of(configuration_grid)
figure('internal_grid')
table('final_selection_results.csv')''')
        elif name=='regularization':code('''source_of(fit_training_pipeline)
table('before_after.csv')''')
        elif name=='classweight':code('''source_of(class_balance)
log=pd.read_csv(e.metrics/'fit_log.csv')
display(log.groupby(['scope','sample_weight_passed'])[['class0_weight','class1_weight','fit_seconds']].agg(['count','mean']))''')
        elif name=='biasvariance':code('''figure('overfitting')
figure('before_after_A');figure('before_after_C')
table('external_summary.csv')''')
        elif name=='nested':code('''source_of(inner_search)
figure('outer_variability')
table('external_selections.csv')''')
        elif name=='calibration':code('''figure('calibration')
table('probability_quality.csv')
table('calibration_bins.csv')''')
        elif name=='threshold':code('''source_of(academic_threshold)
figure('thresholds')
table('external_fold_results.csv')''')
        elif name=='final':code('''source_of(choose_configuration)
source_of(predict_candidate)
display(pd.Series(report.candidate))
display(pd.Series(report.reference))
table('external_oof_metrics.csv')
table('paired_bootstrap.csv')
figure('paired_bootstrap')
table('fairness_aggregated.csv');table('fairness_before_after.csv');table('fairness_contrasts.csv')
for attr in ['gender','marital_status','age_band']:figure('fairness_'+attr)''')
    md('''## Lecture critique des résultats et arrêt

La procédure sélectionne C/boosting dans les cinq folds, mais la pondération varie : un fold utilise balanced, les autres None. Cela peut rendre les échelles de probabilités peu comparables entre folds. Lire **AP moyenne par fold et AP OOF regroupée séparément**, et ne pas présenter leur différence comme un bug à corriger en ajustant a posteriori les règles.

Les gains de Recall/F1 coûtent davantage de fausses alertes ; certaines disparités peuvent s’amplifier malgré d’autres écarts réduits. Le candidat final est un unique boosting C non pondéré, non recalibré, avec un seuil académique issu de la sélection sur développement ; sa performance finale n’est pas encore mesurée. La référence A reste disponible sans badgeages.

Le bootstrap garde des groupes entiers mais conditionne sur les OOF déjà calculées : il ne couvre pas tout le réentraînement et la sélection. Données synthétiques, générateur inconnu, exposition historique, proxys et droits sont des limites persistantes. Les archives d’audit excluent les données du test et ne contiennent que leurs preuves d’intégrité.

Arrêt avant évaluation finale, recommandations RH définitives ou soutenance. Aucun push GitHub. Le notebook final HumanForYou_Final.ipynb sera consolidé lors d’une étape ultérieure autorisée.''')
    code('''if not AUDIT_MODE:e.assert_history()
print('24 configurations ; fits réels conservés :',e.summary['fits'])
print('Candidat :',report.candidate['config']['config_id'])
print('Seuil académique :',report.candidate['threshold'])
print('Test final évalué :',report.candidate['test_evaluated'])
print('Rapport : docs/RAPPORT_OPTIMISATION.md ; bilan : docs/BILAN_ETAPE_11.md')''')
    for i,c in enumerate(cells):c.id=f'optimization-{i:02d}'
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'humanforyou','display_name':'Python (HumanForYou)','language':'python'},'language_info':{'name':'python','version':'3.12.10'}})
    path=ROOT/'notebooks/09_Optimisation_Modeles.ipynb';nbf.write(notebook,path);return path

if __name__=='__main__':print(build().name)
