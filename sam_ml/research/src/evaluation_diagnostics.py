"""Courbes d'apprentissage groupees : 30 fits supplementaires, sans optimisation."""
import json,time,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.exceptions import ConvergenceWarning
from model_registry import build_initial_pipeline,FIXED_PARAMS
from model_evaluation import binary_metrics,positive_probability
from grouped_evaluation import nested_group_subset
from development_protocol import cv_indices
from preprocess_validation import assert_training_statistics,parameter_hash
from merge_datasets import digest

def model_complexity(estimator):
    if hasattr(estimator,'tree_'):trees=[estimator]
    elif hasattr(estimator,'estimators_'):trees=np.asarray(estimator.estimators_,dtype=object).ravel().tolist()
    else:return {'trees':0}
    depths=[t.get_depth() for t in trees];leaves=[t.get_n_leaves() for t in trees]
    counts=np.concatenate([t.tree_.n_node_samples[t.tree_.children_left==-1] for t in trees])
    weighted=np.concatenate([t.tree_.weighted_n_node_samples[t.tree_.children_left==-1] for t in trees])
    return {'trees':len(trees),'depth_mean':float(np.mean(depths)),'depth_max':int(max(depths)),
            'leaves_mean':float(np.mean(leaves)),'leaves_total':int(sum(leaves)),
            'leaf_observations_min':int(counts.min()),'leaf_observations_median':float(np.median(counts)),
            'leaf_observations_max':int(counts.max()),'leaf_weighted_median':float(np.median(weighted))}

def learning_diagnostics(evaluation):
    e=evaluation;folder=e.private/'learning';folder.mkdir(exist_ok=True)
    lock=folder/'completed.json'
    files=['evaluation_diagnostics.py','grouped_evaluation.py','model_registry.py','model_templates.py','development_protocol.py','preprocess_validation.py']
    signature={'code':{p:digest(e.root/'src'/p) for p in files},'inputs':e.before,
               'initial_manifest':digest(e.initial_lock),'models':['logistic','random_forest','gradient_boosting'],
               'fractions':[.25,.5],'variant':'A','seed':42,'params':FIXED_PARAMS}
    if lock.exists():
        m=json.loads(lock.read_text(encoding='utf-8'))
        if m['signature']!=signature:raise ValueError('Diagnostics existants differents : nouvelle version explicite requise')
        if any(digest(e.root/p)!=sha for p,sha in m['artifacts'].items()):raise ValueError('Diagnostic modifie')
        return pd.read_csv(e.metrics/'learning_curves.csv'),pd.read_csv(e.metrics/'complexity.csv'),True
    rows=[];complexity=[];fits=0
    for fold,(train,val) in enumerate(cv_indices(e.folds),1):
        for fraction in [.25,.5]:
            subset=nested_group_subset(e.y,e.controls.group_id,train,fraction,seed=42+fold)
            assert not set(e.controls.iloc[subset].group_id)&set(e.controls.iloc[val].group_id)
            for model in ['logistic','random_forest','gradient_boosting']:
                print('Diagnostic',model,'fold',fold,'fraction',fraction,flush=True)
                x=e.b[e.selections['A']];pipe=build_initial_pipeline(x.iloc[subset],model)
                start=time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always');pipe.fit(x.iloc[subset],e.y.iloc[subset])
                if any(issubclass(w.category,ConvergenceWarning) for w in caught):raise RuntimeError('Convergence diagnostique non resolue')
                fits+=1;seconds=time.perf_counter()-start
                prep=pipe.named_steps['preprocess'];assert_training_statistics(prep,x.iloc[subset],{'ordinal_strategy':'mode','indicators':False,'scaler':'standard' if model=='logistic' else None})
                before=parameter_hash(prep)
                row={'model':model,'variant':'A','fold':fold,'fraction':fraction,'train_rows':len(subset),
                     'train_groups':e.controls.iloc[subset].group_id.nunique(),'validation_rows':len(val),
                     'shared_groups':0,'new_fit':True,'fit_seconds':seconds,'warnings_count':len(caught),
                     'warnings':' | '.join(str(w.message) for w in caught),'seed':42,'subset_seed':42+fold}
                for name,ix in [('train',subset),('validation',val)]:
                    m=binary_metrics(e.y.iloc[ix],pipe.predict(x.iloc[ix]),positive_probability(pipe,x.iloc[ix]))
                    row.update({name+'_'+k:m[k] for k in ['f1','average_precision','recall']})
                assert parameter_hash(prep)==before
                rows.append(row);complexity.append({'model':model,'variant':'A','fold':fold,'fraction':fraction,
                                                   **model_complexity(pipe.named_steps['model'])})
    # Pas de second fit a 100 % : reutilisation des 15 mesures initiales.
    for _,original in e.fold_results.query("variant == 'A' and model in ['logistic','random_forest','gradient_boosting']").iterrows():
        row={k:original[k] for k in ['model','variant','fold','train_rows','train_groups','validation_rows','shared_groups','fit_seconds','warnings_count']}
        row.update({'fraction':1.,'new_fit':False,'seed':42,'subset_seed':np.nan,'warnings':''})
        for name in ['train','validation']:
            for k in ['f1','average_precision','recall']:row[name+'_'+k]=original[name+'_'+k]
        rows.append(row)
    # Arbre complet initial conserve : complexite reelle sans nouvel entrainement.
    tree=joblib.load(e.root/'models/modelisation_initiale_private/decision_tree_A_fold1.joblib')
    complexity.append({'model':'decision_tree','variant':'A','fold':1,'fraction':1.,**model_complexity(tree.named_steps['model'])})
    curve=pd.DataFrame(rows);comp=pd.DataFrame(complexity)
    curve.to_csv(e.metrics/'learning_curves.csv',index=False);comp.to_csv(e.metrics/'complexity.csv',index=False)
    artifacts={p.relative_to(e.root).as_posix():digest(p) for p in [e.metrics/'learning_curves.csv',e.metrics/'complexity.csv']}
    lock.write_text(json.dumps({'signature':signature,'fits_executed':fits,'reused_full_training_results':15,
                               'artifacts':artifacts},indent=2)+'\n',encoding='utf-8')
    assert fits==30
    return curve,comp,False
