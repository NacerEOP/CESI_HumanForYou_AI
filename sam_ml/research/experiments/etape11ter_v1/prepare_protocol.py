"""Prépare la proposition versionnée 11 ter ; ne lance aucun apprentissage RH."""
from pathlib import Path
from importlib.metadata import version
from importlib.util import find_spec
from urllib.request import urlopen
import hashlib
import inspect
import json
import sys
import re
import csv

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DOCS=ROOT/'docs'
OUT=ROOT/'results/metrics/amelioration_avancee_v1'
MODELS=ROOT/'models/amelioration_avancee_v1'
sys.path.insert(0,str(ROOT/'src'))
from merge_datasets import load_development
from controls import project_budget,count_learning_groups
from advanced_features import ADDED,NOMINAL
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8')
def dump(path,value):write(path,json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n')
def table(headers,rows):
    clean=lambda v:str(v).replace('|','&#124;').replace('\n','<br>')
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(clean(x) for x in r)+' |' for r in rows])

def registry(a,c):
    gb=dict(loss='log_loss',n_estimators=200,learning_rate=.05,max_depth=2,min_samples_leaf=12,
        subsample=.8,random_state=42,min_samples_split=2,min_weight_fraction_leaf=0.,max_features=None,
        max_leaf_nodes=None,min_impurity_decrease=0.,ccp_alpha=0.,n_iter_no_change=None,
        validation_fraction=.1,tol=.0001,verbose=0,warm_start=False)
    cb=dict(loss_function='Logloss',eval_metric='Logloss',iterations=300,learning_rate=.05,
        depth=3,l2_leaf_reg=5.,random_strength=1.,random_seed=42,thread_count=1,task_type='CPU',
        boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='Bernoulli',subsample=.8,
        one_hot_max_size=1,nan_mode='Min',use_best_model=False,allow_writing_files=False,verbose=False)
    hg=dict(loss='log_loss',max_iter=200,learning_rate=.05,max_depth=2,max_leaf_nodes=7,
        min_samples_leaf=24,l2_regularization=1.,max_bins=255,categorical_features='from_dtype',
        early_stopping=False,random_state=42,class_weight=None,warm_start=False,max_features=1.,
        monotonic_cst=None,interaction_cst=None,verbose=0)
    cases=[]
    def add(engine,dataset,params,hypothesis,comparison):
        cases.append(dict(id=f'11ter_v1_{len(cases)+1:02d}',algorithm=engine,dataset=dataset,
            features=(a if dataset in ['A','F'] else c)+(ADDED if dataset in ['F','G'] else []),
            params=params,hypothesis=hypothesis,comparison=comparison,
            direct_fits=20,fit_kind='calibrators' if engine=='calibrated_gradient_boosting' else 'base_models'))
    for dataset in ['A','C']:
        add('catboost',dataset,dict(cb),'Catégories natives et boosting ordonné régularisé','Hist. GB même représentation ; A/C mêmes réglages')
        add('catboost',dataset,{**cb,'depth':4,'learning_rate':.025,'l2_leaf_reg':10.},'Bloc plus profond mais apprentissage ralenti et pénalisé','Bloc CB1, pas effet isolé de chaque paramètre')
    for dataset in ['A','C']:
        add('hist_gradient_boosting',dataset,dict(hg),'Histogrammes et catégories natives, complexité bornée','GB historique ; A/C appariés')
        add('hist_gradient_boosting',dataset,{**hg,'max_depth':3,'max_leaf_nodes':15,'min_samples_leaf':40,'l2_regularization':5.},'Bloc de régularisation/structure alternatif','HGB1, pas effet isolé de chaque paramètre')
    add('gradient_boosting','C',{**gb,'max_depth':1},'Limiter les interactions à des souches','GB C historique, seule profondeur changée')
    add('gradient_boosting','C',{**gb,'min_samples_leaf':40},'Réduire la mémorisation par feuilles plus grandes','GB C historique, seule taille minimale de feuille changée')
    add('gradient_boosting','F',dict(gb),'Ablation professionnelle : cinq variables dérivées','GB A historique, architecture identique')
    add('gradient_boosting','G',dict(gb),'Même FE en présence de AverageDailyHours','GB C historique ; F/G mêmes réglages')
    for dataset in ['A','C']:
        for method in ['sigmoid','isotonic']:
            add('calibrated_gradient_boosting',dataset,{'base':dict(gb),'method':method,
                'sigmoid':{'input':'logit(p), clipping=1e-12','C':1e6,'solver':'lbfgs','max_iter':2000,'tol':1e-8,'random_state':42,'require_positive_slope':True},
                'isotonic':{'y_min':0.,'y_max':1.,'increasing':True,'out_of_bounds':'clip'},
                'minimum_independent_groups_per_class':20},
                'Probabilités plus fiables à classement aussi préservé que possible','Même GB non calibré ; pas nouvelle recherche d’architecture')
    assert len(cases)==16
    return cases

def main():
    OUT.mkdir(parents=True,exist_ok=True);MODELS.mkdir(parents=True,exist_ok=True)
    lock=json.loads((DOCS/'FINAL_EVALUATION_LOCK.json').read_text(encoding='utf-8'))
    # Contrôle à partir des preuves historiques, sans hachage/lecture du test final.
    expected=dict(lock['source_sha256'])
    expected.update({e[k+'_path']:e[k+'_sha256'] for e in lock['models'].values() for k in ['model','manifest']})
    for p,h in expected.items():assert sha(ROOT/p)==h,p
    collect=json.loads((DOCS/'inventaire_donnees.json').read_text(encoding='utf-8'))
    # Le snapshot antérieur couvre les six originaux sans les interpréter.
    historical=json.loads((ROOT/'results/metrics/pedagogie/integrite_avant.json').read_text(encoding='utf-8'))
    for p,h in historical.items():assert sha(ROOT/p)==h,p
    # Les partitions de test ne sont présentes dans aucun snapshot effectivement relu.
    assert not any('/final_test/' in p for p in historical)
    protected={**historical,**expected,**{f'docs/{n}':sha(DOCS/n) for n in ['FINAL_EVALUATION_LOCK.json','PROTOCOLE_TEST_FINAL.md','AUTORISATION_TEST_FINAL.template.json']}}
    for folder in ['results/metrics/optimisation_private','results/metrics/modelisation_initiale_private',
                   'results/metrics/evaluation_private','notebooks/annexes']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    dump(OUT/'protected_snapshot.json',protected)
    a,b,y,controls=load_development(ROOT)
    A=lock['models']['A']['features'];C=lock['models']['C']['features']
    folds=pd.read_csv(ROOT/'data/processed/development/cv/fold_assignments.csv',dtype={'employee_id':'string','group_id':'string'})
    assignments,counts=count_learning_groups(folds,controls,y)
    assignments.to_csv(OUT/'learning_curve_group_assignments_private.csv',index=False)
    counts.to_csv(OUT/'learning_curve_counts.csv',index=False)
    inner=pd.read_csv(ROOT/'results/metrics/optimisation_private/inner_assignments.csv',dtype={'employee_id':'string','group_id':'string'})
    third=[]
    for outer in range(1,6):
        mapping=inner.loc[inner.outer_fold.eq(outer)].set_index('employee_id').inner_validation_fold
        for j in range(1,4):
            mask=folds.validation_fold.ne(outer)&controls.employee_id.map(mapping).ne(j)
            indices=np.flatnonzero(mask)
            seed=42+100*outer+10*j
            for k,(_,val) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(
                np.zeros((len(indices),1)),y.iloc[indices].to_numpy(dtype=int),controls.iloc[indices].group_id),1):
                for group in sorted(controls.iloc[indices[val]].group_id.unique()):
                    third.append(dict(outer_fold=outer,inner_fold=j,group_id=group,calibration_subfold=k,seed=seed))
    third=pd.DataFrame(third)
    assert third.groupby(['outer_fold','inner_fold','group_id']).calibration_subfold.nunique().eq(1).all()
    third.to_csv(OUT/'calibration_level3_groups_private.csv',index=False)
    configs=registry(A,C)
    try:
        with urlopen('https://pypi.org/pypi/catboost/1.2.10/json',timeout=20) as response:meta=json.load(response)
        wheel=next(f for f in meta['urls'] if f['filename'].endswith('cp312-cp312-win_amd64.whl'))
        dependencies={'catboost_version':'1.2.10','license':meta['info']['license'],
            'requires_dist':meta['info']['requires_dist'],'wheel':wheel['filename'],'wheel_sha256':wheel['digests']['sha256'],
            'metadata_verified':True,'binary_import_tested':False,'catboost_installed_in_main':find_spec('catboost') is not None}
    except Exception as exc:
        dependencies={'metadata_verified':False,'binary_import_tested':False,'error':str(exc)}
    dependencies['hist_signature']=str(inspect.signature(HistGradientBoostingClassifier))
    dependencies['common_versions']={p:version(p) for p in lock['environment']['packages']}
    dependencies['python']=sys.version.split()[0]
    dump(OUT/'dependencies.json',dependencies)
    selections={'A':A,'C':C,'F':A+ADDED,'G':C+ADDED}
    proposal=dict(version='11ter_v1',status='proposed_not_authorized',created='2026-12-14',
        campaign_authorized=False,real_model_fits=0,configurations=configs,feature_sets=selections,
        categorical_features=NOMINAL,ordinal_missing_strategy_GB='mode; satisfaction_min also mode',
        new_features=ADDED,primary='mean unweighted fold Average Precision',
        frozen_outer_folds='data/processed/development/cv/fold_assignments.csv',
        frozen_inner_folds='results/metrics/optimisation_private/inner_assignments.csv',
        third_level_folds='results/metrics/amelioration_avancee_v1/calibration_level3_groups_private.csv',
        budget=project_budget(),max_campaign_before_adoption=450,max_total_after_separate_adoption=452,
        final_selection_reuses_complete_fixed_outer_cv=True,wall_minutes_max=90,threads=1,
        bootstrap_replicates=2000,bootstrap_seed=42,permutation_repeats=10,
        proposed_delta_AP=.02,minimum_fairness_groups=30,minimum_fairness_each_class=10,
        historical_test_protocol_unchanged=True,test_data_read=False,dependency_checks=dependencies)
    dump(HERE/'manifests/proposal.json',proposal)
    pd.DataFrame([{**{k:v for k,v in r.items() if k not in ['features','params']},'n_features':len(r['features']),
        'params_json':json.dumps(r['params'],sort_keys=True),'columns_json':json.dumps(r['features'])} for r in configs]).to_csv(OUT/'configurations.csv',index=False)
    dump(HERE/'manifests/CAMPAIGN_AUTHORIZATION.template.json',dict(approved=False,
        scope='development_only_11ter_v1',proposal_sha256=sha(HERE/'manifests/proposal.json'),
        note='Proposition a examiner ; aucune autorisation de campagne ou de test final.'))
    write(HERE/'environment/requirements-proposed.txt','\n'.join(f'{p}=={v}' for p,v in dependencies['common_versions'].items())+'\ncatboost==1.2.10\n')
    write(HERE/'environment/README.md','# Environnement 11 ter distinct, installation différée\n\n'
        'Cible : Python 3.12.10, `.venv-11ter` distinct du venv principal. Recréer les versions communes de `requirements-proposed.txt` sans les relâcher ; '
        'installer les dépendances transitives CatBoost dans ce seul environnement, puis figer leur résolution. CatBoost requiert notamment Plotly et Graphviz : '
        'ces dépendances ne seront pas ajoutées au venv principal. Aucun système GPU ni binaire Graphviz système requis pour la campagne sans dessin d’arbres.\n\n'
        'Statut : métadonnées et wheel Windows vérifiées ; aucun paquet installé ici et aucun test binaire CatBoost revendiqué. '
        'Avant lancement autorisé : import et fit fictif CatBoost, pip check, test de sérialisation, tests natifs/FE, puis comparaison des références A/C '
        'dans le même environnement via les dix refits de calibration déjà budgétés. Toute incompatibilité ou divergence bloque la campagne, sans modifier le venv historique.\n')
    # Les documents sont construits ensuite à partir de cette proposition, sans fit réel.
    from write_documents import build
    build(proposal,counts,protected,dependencies)
    assert all(sha(ROOT/p)==h for p,h in protected.items())
    print(json.dumps({'status':'prepared_not_authorized','configurations':len(configs),'budget_campaign':450,
        'max_after_adoption':452,'learning_curve_assignments':len(assignments),'calibration_subfold_assignments':len(third),
        'protected_files':len(protected),'real_model_fits':0,'test_opened':False},ensure_ascii=True))

if __name__=='__main__':main()
