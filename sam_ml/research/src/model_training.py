"""Campagne CV initiale, sans test, sans optimisation, OOF privés."""
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime,timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning,NotFittedError
from sklearn.utils.validation import check_is_fitted

from merge_datasets import ROOT,load_development,digest
from development_protocol import frozen_folds,cv_indices,feature_variants
from preprocess_validation import assert_training_statistics,parameter_hash,source_for_feature
from protected_integrity import protected_snapshot
from model_registry import initial_plan,build_initial_pipeline
from model_evaluation import binary_metrics,positive_probability,OOFAccumulator,aggregate_folds

def dump(path,payload):path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

class InitialTraining:
    def __init__(self,root=ROOT):
        self.root=Path(root);self.metrics=self.root/'results/metrics/modelisation_initiale'
        self.private=self.root/'results/metrics/modelisation_initiale_private'
        self.models=self.root/'models/modelisation_initiale_private'
        for folder in (self.metrics,self.private/'oof',self.models):folder.mkdir(parents=True,exist_ok=True)
        self.before=protected_snapshot(self.root);self.tree_example=None
        baseline=self.private/'protected_before.json'
        if baseline.exists() and json.loads(baseline.read_text())!=self.before:raise ValueError('Fichiers protégés différents depuis le début de campagne')
        if not baseline.exists():dump(baseline,self.before)
        self.a,self.b,self.y,self.controls=load_development(self.root);self.folds=frozen_folds(self.root)
        selection=json.loads((self.root/'results/metrics/corrections/experimental_features.json').read_text(encoding='utf-8'))['selections']
        if selection!=feature_variants(self.a,self.b):raise ValueError('Sélections différentes du protocole validé')
        self.variants={name:selection[name] for name in ['A','B','C','D','E']};self.plan=initial_plan(self.variants)
        self.preflight()
        sources=['model_training.py','model_evaluation.py','model_registry.py','model_templates.py','development_protocol.py','merge_datasets.py','preprocess_validation.py']
        self.fingerprint={'protected_inputs':self.before,'plan':self.plan,'sources':{name:digest(self.root/'src'/name) for name in sources},
            'python':sys.version.split()[0],'libraries':{name:version(name) for name in ['scikit-learn','pandas','numpy','scipy','joblib']}}
        self.started=time.perf_counter()

    def preflight(self):
        report=json.loads((self.root/'docs/verification_etape_08.json').read_text(encoding='utf-8'))
        notebook=json.loads((self.root/'notebooks/06_Preprocessing.ipynb').read_text(encoding='utf-8'))
        if report['status']!='passed' or not report['initial_and_cv_splits_unchanged']:raise ValueError('Étape 8 non validée')
        if any(o.get('output_type')=='error' for c in notebook['cells'] for o in c.get('outputs',[])):raise ValueError('Erreur enregistrée dans étape 8')
        previous=json.loads((self.root/'results/metrics/preprocessing_local/protected_before.json').read_text())
        if previous!=self.before:raise ValueError('Données changées depuis le preprocessing')
        dims=pd.read_csv(self.root/'results/metrics/preprocessing/dimensions_par_fold_variante.csv')
        if len(dims)!=270 or not dims.nonfinite_after.eq(0).all() or not dims.shared_groups.eq(0).all():raise ValueError('Contrôles réels étape 8 incomplets')
        if not dims.train_only_statistics_verified.all() or not dims.same_schema_within_fold.all():raise ValueError('Prétraitements non conformes')
        dump(self.metrics/'preflight.json',{'step8_passed':True,'preprocessing_fits_previously_verified':270,
            'protected_files_unchanged_since_step8':True,'protected_files_checked':len(self.before),'no_blocking_issue_found':True,
            'development_employees':len(self.y),'development_groups':self.controls.group_id.nunique(),'positive_class':1,
            'same_folds_sha256':digest(self.root/'data/processed/development/cv/fold_assignments.csv')})

    def train(self):
        completed=self.private/'completed_manifest.json'
        if completed.exists():
            manifest=json.loads(completed.read_text(encoding='utf-8'))
            if manifest['fingerprint']!=self.fingerprint:raise ValueError('Campagne existante différente : examiner une nouvelle version explicite, pas de remplacement silencieux')
            if any(digest(self.root/path)!=sha for path,sha in manifest['artifacts'].items()):raise ValueError('Résultat de campagne modifié')
            self.fold_results=pd.read_csv(self.metrics/'fold_results.csv');self.comparison=pd.read_csv(self.metrics/'comparison.csv')
            self.pooled=pd.read_csv(self.metrics/'oof_pooled_metrics.csv')
            self.tree_example=joblib.load(self.models/'decision_tree_A_fold1.joblib')
            self.cache_reused=True;print('Campagne identique vérifiée : résultats réutilisés sans réentraînement',flush=True)
            return self.comparison
        self.cache_reused=False;fold_rows=[];pooled=[];registry=[];warning_rows=[]
        dump(self.metrics/'planned_campaign.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),'planned_configurations':21,'planned_fold_fits':105,
            'order':'A all algorithms first, then B/C/D/E at unchanged algorithm settings','experiments':self.plan,'libraries':self.fingerprint['libraries'],
            'sampling':'none; original validation distribution unchanged','class_weight':None,'seed':42,'threshold_tuning':False,
            'source_sha256':self.fingerprint['sources']})
        for experiment in self.plan:
            identifier=experiment['experiment_id'];columns=experiment['features'];data=self.b[columns]
            oof=OOFAccumulator(self.y,self.controls,self.folds.validation_fold)
            print('Entraînement',identifier,flush=True)
            for fold,(train_index,val_index) in enumerate(cv_indices(self.folds),1):
                train=data.iloc[train_index];validation=data.iloc[val_index]
                if not train.index.equals(self.y.iloc[train_index].index) or not validation.index.equals(self.y.iloc[val_index].index):raise ValueError('X/y désalignés')
                if set(self.y.iloc[train_index])!={0,1} or set(self.y.iloc[val_index])!={0,1}:raise ValueError('Classe absente du fold')
                pipe=build_initial_pipeline(train,experiment['model'])
                try:check_is_fitted(pipe)
                except NotFittedError:pass
                else:raise ValueError('Pipeline déjà ajusté')
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    t=time.perf_counter();pipe.fit(train,self.y.iloc[train_index].to_numpy(dtype=int));fit_seconds=time.perf_counter()-t
                    if any(issubclass(w.category,ConvergenceWarning) for w in caught):raise RuntimeError('Convergence non résolue : '+identifier+f' fold {fold}')
                    config={'ordinal_strategy':'mode','scaler':'standard'}
                    prep=pipe.named_steps['preprocess'];assert_training_statistics(prep,train,config)
                    before=parameter_hash(prep)
                    t=time.perf_counter();train_pred=pipe.predict(train);train_prob=positive_probability(pipe,train);train_seconds=time.perf_counter()-t
                    t=time.perf_counter();val_pred=pipe.predict(validation);val_prob=positive_probability(pipe,validation);val_seconds=time.perf_counter()-t
                if parameter_hash(prep)!=before:raise ValueError('Paramètres changés pendant prédiction')
                names=prep.get_feature_names_out()
                if len(set(names))!=len(names) or any(source_for_feature(name,columns) not in columns for name in names):raise ValueError('Noms transformés incohérents')
                train_metrics=binary_metrics(self.y.iloc[train_index],train_pred,train_prob)
                val_metrics=binary_metrics(self.y.iloc[val_index],val_pred,val_prob)
                oof.add(train_index,val_index,fold,val_pred,val_prob)
                model=pipe.named_steps['model']
                row={'experiment_id':identifier,'model':experiment['model'],'variant':experiment['variant'],'fold':fold,
                    'features_before':len(columns),'features_after':len(names),'train_rows':len(train),'validation_rows':len(validation),
                    'train_groups':self.controls.iloc[train_index].group_id.nunique(),'validation_groups':self.controls.iloc[val_index].group_id.nunique(),
                    'shared_groups':0,'fit_seconds':fit_seconds,'train_prediction_seconds':train_seconds,'validation_prediction_seconds':val_seconds,
                    'warnings_count':len(caught),'error':None,'preprocessing_train_only_verified':True,
                    'preprocessor_unchanged_after_prediction':True,'n_iter':int(np.max(model.n_iter_)) if hasattr(model,'n_iter_') else None,
                    'tree_depth':model.get_depth() if hasattr(model,'get_depth') else None,
                    **{'train_'+k:v for k,v in train_metrics.items()},**{'validation_'+k:v for k,v in val_metrics.items()}}
                fold_rows.append(row)
                for w in caught:warning_rows.append({'experiment_id':identifier,'fold':fold,'category':w.category.__name__,'message':str(w.message)})
                if experiment['variant']=='A' and fold==1:
                    registry.append({'experiment_id':identifier,'effective_model_parameters':model.get_params(deep=False),
                        'transformed_features':names.tolist(),'preprocessing_family':'linear' if experiment['model']=='logistic' else 'tree',
                        'effective_regularization':'L2 via l1_ratio=0, C=1' if experiment['model']=='logistic' else None})
                    if experiment['model']=='decision_tree':
                        self.tree_example=pipe;joblib.dump(pipe,self.models/'decision_tree_A_fold1.joblib')
            prediction=oof.frame()
            prediction.to_csv(self.private/'oof'/(identifier+'.csv'),index=False,encoding='utf-8-sig')
            pooled.append({'experiment_id':identifier,'model':experiment['model'],'variant':experiment['variant'],
                           'oof_observations':len(prediction),**binary_metrics(prediction.y_true,prediction.y_pred,prediction.p_yes)})
            pd.DataFrame(fold_rows).to_csv(self.metrics/'fold_results.csv',index=False)
        self.fold_results=pd.DataFrame(fold_rows);self.comparison=aggregate_folds(self.fold_results);self.pooled=pd.DataFrame(pooled)
        self.comparison.to_csv(self.metrics/'comparison.csv',index=False);self.pooled.to_csv(self.metrics/'oof_pooled_metrics.csv',index=False)
        pd.DataFrame(warning_rows,columns=['experiment_id','fold','category','message']).to_csv(self.metrics/'warnings.csv',index=False)
        dump(self.metrics/'effective_parameters_A.json',registry)
        if protected_snapshot(self.root)!=self.before:raise ValueError('Fichier protégé changé')
        artifacts=[self.metrics/name for name in ['planned_campaign.json','fold_results.csv','comparison.csv','oof_pooled_metrics.csv','warnings.csv','effective_parameters_A.json']]
        artifacts+=list((self.private/'oof').glob('*.csv'))+[self.models/'decision_tree_A_fold1.joblib']
        dump(completed,{'fingerprint':self.fingerprint,'artifacts':{p.relative_to(self.root).as_posix():digest(p) for p in artifacts},
            'fold_fits_executed':len(self.fold_results),'private_oof_files':len(pooled),'protected_files_unchanged':True,
            'wall_seconds':round(time.perf_counter()-self.started,2)})
        return self.comparison

    def finalize(self):
        if protected_snapshot(self.root)!=self.before:raise ValueError('Fichier protégé changé')
        summary={'created_at_utc':datetime.now(timezone.utc).isoformat(),'configurations':len(self.plan),'cv_model_fits':105,
            'same_five_grouped_folds':True,'preprocessing_fitted_within_each_training_fold':True,'holdout_read_for_analysis':False,
            'protected_files_unchanged':True,'protected_files_checked':len(self.before),'resampling':False,'class_weight':None,
            'hyperparameter_search':False,'threshold_tuning':False,'final_model_selected':False,
            'oof_predictions_private':True,'oof_predictions_per_configuration':len(self.y),'cache_reused':self.cache_reused,
            'warnings_count':int(self.fold_results.warnings_count.sum()),'unresolved_convergence_warnings':0,
            'total_fit_seconds':float(self.fold_results.fit_seconds.sum()),'total_validation_prediction_seconds':float(self.fold_results.validation_prediction_seconds.sum()),
            'libraries':self.fingerprint['libraries']}
        dump(self.root/'docs/modelisation_initiale_summary.json',summary)
        return summary
