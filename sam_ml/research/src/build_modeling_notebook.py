"""Assembler cours, protocole, code et résultats sans entraîner à la construction."""
import re
import nbformat as nbf
from merge_datasets import ROOT

def build():
    guide=(ROOT/'docs/GUIDE_ALGORITHMES_ML.md').read_text(encoding='utf-8').split('<!-- RESULTS -->')[0]
    sections={name:body.strip() for name,body in re.findall(r'<!-- ALGORITHM:(.*?) -->\s*(.*?)(?=<!-- ALGORITHM:|<!-- COMMON:|$)',guide,re.S)}
    introduction=guide.split('<!-- ALGORITHM:')[0]
    conclusion=guide.split('<!-- COMMON:continuation -->')[1]
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
    md('''# HumanForYou — 07 : modélisation initiale

Étape utilisateur 9. Campagne exploratoire à paramètres fixes : Dummy A + quatre algorithmes sur A/B/C/D/E, soit 21 configurations et 105 fits. Aucune optimisation approfondie, pondération, sampler ou recherche de seuil. Test final réservé ; données générées et exposition exploratoire globale historique explicitement reconnues.

La campagne initiale a été exécutée dans un processus Python neuf. Lors d’une ouverture ultérieure, ce notebook réutilise ses artefacts **uniquement après vérification** des sources, données, paramètres, versions et fichiers de résultats. Sans cache initial, il exécute l’entraînement ; avec cache identique, il évite de répéter les 105 fits. Le noyau neuf ne dépend donc ni de variables d’une session précédente ni d’un objet appris en mémoire.

Kernel : **Python (HumanForYou)**. OOF individuels et modèle d’illustration restent privés. Les tableaux/figures du notebook sont des agrégats ou des illustrations explicitement étiquetées.''')
    code('''from pathlib import Path
import sys,json,inspect,html
import pandas as pd
from IPython.display import display,Markdown,HTML,Image
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/model_training.py').is_file())
assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(),'Choisir Python (HumanForYou)'
sys.path.insert(0,str(ROOT/'src'))
from model_training import InitialTraining
from model_reporting import InitialModelReport
from model_registry import build_initial_pipeline
from model_evaluation import binary_metrics,positive_probability
campaign=InitialTraining(ROOT)
display(pd.Series(json.loads((campaign.metrics/'preflight.json').read_text(encoding='utf-8'))))
def source_of(function):
    display(HTML('<details><summary>Lire le code utilisé</summary><pre>'+html.escape(inspect.getsource(function))+'</pre></details>'))
def show_figure(slug):
    item=next(r for r in report.catalog if r['id']==slug)
    display(Image(filename=str(ROOT/item['image']),width=1200))
    display(Markdown('**Nature : '+item['kind']+'**'+chr(10)*2+item['description']+chr(10)*2+'**Observation / illustration :** '+item['observation']+chr(10)*2+'**Limites :** '+item['limits']))''')
    md('''## Préflight, registre et campagne

Étape 8 : 270 prétraitements vérifiés, huit cellules exécutées, 105 tests autonomes et sept intégrations réussis dans sa vérification historique. Nous relisons les preuves sans recommencer ces traitements. Sources, partitions et folds sont vérifiés par empreintes ; aucune valeur du test n’est analysée.

Référence commune : médiane quantitative, mode ordinal, One-Hot nominal, StandardScaler pour logistique, aucun scaling pour arbres ; pas de masques supplémentaires. Tous les paramètres des algorithmes restent constants entre A–E. Dummy n’est entraîné que sur A puisque ses décisions seraient les mêmes pour les autres sélections de la même cohorte.

Les indices de validation sont les folds déjà enregistrés ; chaque train est leur complément. Une nouvelle instance du Pipeline complet est créée par configuration/fold. Paramètres d’imputation, catégories et scaling sont contrôlés depuis le train ; les avertissements de convergence bloqueraient la campagne. Les scores train et validation sont distincts.''')
    code('''display(pd.DataFrame(campaign.plan)[['experiment_id','model','variant','fixed_parameters','preprocessing','seed']])
comparison=campaign.train()
campaign_summary=campaign.finalize()
report=InitialModelReport(campaign)
report.pedagogy();report.comparisons()
readable=report.finalize()
display(pd.Series(campaign_summary))
source_of(InitialTraining.train)''')
    md(introduction)
    code('''source_of(binary_metrics)
source_of(positive_probability)
print('OOF individuels privés : results/metrics/modelisation_initiale_private/oof/')
print('Chaque configuration : 3 528 prédictions OOF, une par salarié, groupes entièrement hors train.')''')
    for model,figures in [
        ('dummy',['dummy_schema']),('logistic',['sigmoid']),
        ('decision_tree',['tree_fiction','tree_real_A_fold1']),('random_forest',['forest_schema']),('gradient_boosting',['boosting_schema'])]:
        md(sections[model])
        code(f'''display(Markdown(report.algorithm_results({model!r})))
display(campaign.fold_results[campaign.fold_results.model.eq({model!r})][['variant','fold','features_before','features_after','train_f1','validation_accuracy','validation_balanced_accuracy','validation_precision','validation_recall','validation_f1','validation_roc_auc','validation_average_precision','fit_seconds','validation_prediction_seconds']])
for figure_id in {figures!r}:show_figure(figure_id)
display(pd.DataFrame(campaign.plan)[lambda t:t.model.eq({model!r})][['variant','fixed_parameters']])''')
    md('''## Comparer sans confondre les questions

Le premier graphique compare les algorithmes sur A. Les heatmaps comparent des ensembles de caractéristiques au sein de chaque algorithme, à réglages inchangés. Les écarts train/validation décrivent une capacité de généralisation sur profils exclus du train, sans constituer une validation externe.

Les barres d’erreur sont des écarts-types descriptifs des cinq folds, pas des intervalles de confiance indépendants. Les tableaux complets gardent Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC et AP, avec train/validation, moyennes/écarts-types et durées.''')
    code('''display(HTML('<div style="overflow-x:auto">'+readable.round(5).to_html(index=False)+'</div>'))
show_figure('comparison_A')
show_figure('variants_AP_F1')
show_figure('train_validation_gap_A')
show_figure('times_A')
display(campaign.pooled[['model','variant','accuracy','balanced_accuracy','precision','recall','f1','roc_auc','average_precision','tn','fp','fn','tp']])''')
    md(conclusion)
    md('''## Conclusions initiales et arrêt

La campagne n’a pas produit de score quasi parfait avec E ; cela ne prouve pas l’indépendance du générateur. Les contrôles documentés concernent groupes, identifiants, cible hors X, alignement, paramètres appris dans train et OOF complets. Les associations d’horaires et les gains B/C/D restent académiques et exploratoires.

La logistique E ne prédit pas de Yes au seuil par défaut malgré une AP supérieure au Dummy. L’arbre/forêt sur A montrent de forts écarts train/validation. Gradient Boosting B/C/D donne des AP proches ; aucun gagnant final ni seuil RH n’est choisi. Ce sont des pistes pour les matrices de confusion, ROC/PR, erreurs et stabilité groupée de l’étape 10.

Les timings ne sont ni énergie ni CO₂. Le workshop officiel, les droits et le procédé de génération restent des limites documentaires. Aucun nouveau push, classement public de salariés, changement de visibilité ou d’historique. Résultats à examiner avec l’utilisateur avant l’étape 10.''')
    code('''display(pd.Series(campaign.finalize()))
print('Rapport : docs/RAPPORT_MODELISATION_INITIALE.md')
print('Guide : docs/GUIDE_ALGORITHMES_ML.md')
print('Vérification : docs/verification_etape_09.json')
print('Arrêt après entraînements initiaux : pas d’optimisation, pas de test final.')''')
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'humanforyou','display_name':'Python (HumanForYou)','language':'python'},'language_info':{'name':'python','version':'3.12.10'}})
    for i,c in enumerate(cells):c.id=f'initial-model-{i:02d}'
    path=ROOT/'notebooks/07_Modelisation_Initiale.ipynb';nbf.write(notebook,path);return path

if __name__=='__main__':print(build().name)
