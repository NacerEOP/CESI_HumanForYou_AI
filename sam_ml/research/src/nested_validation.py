"""Campagne imbriquee pre-enregistree, test final ferme, caches verifies."""
import json,time,sys
from pathlib import Path
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
import joblib
from merge_datasets import ROOT,digest,load_development
from protected_integrity import protected_snapshot
from development_protocol import frozen_folds,cv_indices,feature_variants
from grouped_evaluation import inner_splits
from fairness_analysis import align_personal
from model_optimization import configuration_grid,fit_training_pipeline,probabilities_without_fit,all_scores
from model_selection import academic_threshold,choose_configuration,exploratory_disparities,AP_TOLERANCE

METRICS=['accuracy','balanced_accuracy','precision','recall','f1','roc_auc','average_precision','brier','log_loss']
SOURCES=['model_optimization.py','model_selection.py','nested_validation.py','model_templates.py','development_protocol.py',
         'grouped_evaluation.py','merge_datasets.py','preprocess_validation.py','calibration_analysis.py','fairness_analysis.py','evaluation_diagnostics.py']

def dump(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n',encoding='utf-8')

def history_snapshot(root):
    result=protected_snapshot(root)
    for folder in ['results/metrics/modelisation_initiale','results/metrics/modelisation_initiale_private',
                   'results/metrics/evaluation','results/metrics/evaluation_private','models/modelisation_initiale_private']:
        result.update({p.relative_to(root).as_posix():digest(p) for p in (root/folder).rglob('*') if p.is_file()})
    for name in ['06_Preprocessing.ipynb','07_Modelisation_Initiale.ipynb','08_Evaluation_Modeles.ipynb']:
        p=root/'notebooks'/name;result[p.relative_to(root).as_posix()]=digest(p)
    return result

def inner_search(data,y,controls,personal,train_ids,splits,configs,scope,record_fit,folder=None):
    """Aucun score, cible ou choix provenant des lignes hors train_ids."""
    train_ids=np.asarray(train_ids,dtype=int);mapping={int(ix):i for i,ix in enumerate(train_ids)}
    if len(mapping)!=len(train_ids):raise ValueError('Train repete')
    allowed=set(train_ids);coverage=np.zeros(len(train_ids),dtype=int)
    for tr,va in splits:
        if set(tr)&set(va) or set(tr)|set(va)!=allowed:raise ValueError('Indices internes invalides')
        if set(controls.iloc[tr].group_id)&set(controls.iloc[va].group_id):raise ValueError('Groupe interne partage')
        coverage[[mapping[int(i)] for i in va]]+=1
    if not (coverage==1).all():raise ValueError('Couverture interne incorrecte')
    summaries=[];records=[];frames={}
    for config in configs:
        p=np.full(len(train_ids),np.nan);foldid=np.zeros(len(train_ids),dtype=int);aps=[]
        for fold,(tr,va) in enumerate(splits,1):
            xtr=data.iloc[tr][config['features']];xva=data.iloc[va][config['features']]
            pipe,meta=fit_training_pipeline(xtr,y.iloc[tr],config)
            ptr,train_seconds=probabilities_without_fit(pipe,xtr);pv,predict_seconds=probabilities_without_fit(pipe,xva)
            train_metrics=all_scores(y.iloc[tr],ptr);valid=all_scores(y.iloc[va],pv)
            row={'scope':scope,'config_id':config['config_id'],'model':config['model'],'variant':config['variant'],
                 'inner_fold':fold,'train_groups':controls.iloc[tr].group_id.nunique(),'validation_groups':controls.iloc[va].group_id.nunique(),
                 'shared_groups':0,'validation_rows':len(va),'train_prediction_seconds':train_seconds,'validation_prediction_seconds':predict_seconds,**meta,
                 **{'train_'+k:train_metrics[k] for k in METRICS},**{'validation_'+k:valid[k] for k in METRICS}}
            record_fit(row);records.append(row);aps.append(valid['average_precision'])
            positions=[mapping[int(i)] for i in va];p[positions]=pv;foldid[positions]=fold
        threshold=academic_threshold(y.iloc[train_ids],p)
        metrics=all_scores(y.iloc[train_ids],p,threshold['threshold'])
        fairness=exploratory_disparities(y.iloc[train_ids],p>=threshold['threshold'],personal.iloc[train_ids])
        summaries.append({'scope':scope,'config_id':config['config_id'],'model':config['model'],'variant':config['variant'],
                          'features_before':len(config['features']),'ap_mean':float(np.mean(aps)),'ap_std':float(np.std(aps,ddof=1)),
                          **threshold,**{k:metrics[k] for k in METRICS},**fairness,
                          'f1_at_selected_threshold':metrics['f1'],'recall_at_selected_threshold':metrics['recall'],
                          'precision_at_selected_threshold':metrics['precision']})
        frame=controls.iloc[train_ids].reset_index(drop=True).copy();frame['inner_fold']=foldid
        frame['y_true']=y.iloc[train_ids].to_numpy();frame['p_yes']=p;frame['y_pred']=(p>=threshold['threshold']).astype(int)
        frames[config['config_id']]=frame
        if folder is not None:frame.to_csv(folder/(config['config_id']+'.csv'),index=False)
    return pd.DataFrame(summaries),pd.DataFrame(records),frames

class NestedOptimization:
    def __init__(self,root=ROOT):
        self.root=Path(root);self.metrics=self.root/'results/metrics/optimisation';self.private=self.root/'results/metrics/optimisation_private'
        self.models=self.root/'models/optimisation_private'
        for folder in [self.metrics,self.private,self.models]:folder.mkdir(exist_ok=True,parents=True)
        self.history=history_snapshot(self.root);self.before=protected_snapshot(self.root)
        self.a,self.b,self.y,self.controls=load_development(self.root);self.folds=frozen_folds(self.root)
        personal=pd.read_csv(self.root/'data/processed/development/cv/personal_audit_only.csv',dtype={'employee_id':'string'})
        self.personal=align_personal(personal,self.controls);self.variants=feature_variants(self.a,self.b)
        self.configs=configuration_grid()
        for c in self.configs:c['features']=self.variants[c['variant']]
        self.config_by_id={c['config_id']:c for c in self.configs};self.versions={n:version(n) for n in ['scikit-learn','pandas','numpy','scipy','joblib']}
        self.signature={'sources':{n:digest(self.root/'src'/n) for n in SOURCES},'history':self.history,
                        'configs':self.configs,'versions':self.versions,'python':sys.version.split()[0]}
        self.fit_records=[];self.cache_reused=False

    def preregister(self):
        lock=self.private/'preregistration.json'
        prepared=pd.read_csv(self.root/'results/metrics/evaluation/nested_cv_structure.csv')
        self.splits={};assignments=[]
        for k,(tr,va) in enumerate(cv_indices(self.folds),1):
            self.splits[k]=inner_splits(self.y,self.controls.group_id,tr,va)
            for j,(itr,iva) in enumerate(self.splits[k],1):
                old=prepared.loc[prepared.outer_fold.eq(k)&prepared.inner_fold.eq(j)].iloc[0]
                if old.train_rows!=len(itr) or old.validation_rows!=len(iva):raise ValueError('Plis internes differents de etape10')
                if not np.isclose(old.train_positive_rate,self.y.iloc[itr].mean()) or not np.isclose(old.validation_positive_rate,self.y.iloc[iva].mean()):raise ValueError('Proportions internes differentes')
                assignments.append(self.controls.iloc[iva].assign(outer_fold=k,inner_validation_fold=j))
        manifest={'registered_at_utc':datetime.now(timezone.utc).isoformat(),'signature':self.signature,
                  'primary_selection_metric':'unweighted mean inner-fold Average Precision',
                  'selection_rule':{'ap_band':AP_TOLERANCE,'academic_not_statistical_equivalence':True,
                    'order':['fewer original features','family simplicity logistic/tree/boosting/forest','lower inner OOF Brier',
                             'lower AP fold std','lower exploratory recall disparity','lower exploratory FPR disparity',
                             'higher internal threshold F1','higher Recall','higher Precision','config_id lexical']},
                  'threshold_rule':'maximize F1 on inner OOF; tie within 1e-12: largest threshold; comparator p>=t',
                  'calibration':'none; evaluate probability quality; no unplanned recalibration selected from outer scores',
                  'budget':{'configurations':24,'nested_internal_fits':360,'external_family_variant_refits':40,
                            'final_selection_fits':120,'final_development_fits_max':2,'total_max':522},
                  'stop_conditions':['historical hash mismatch','group/target/schema violation','nonfinite scores',
                                     'unresolved convergence warning','budget exceeded','failed metric verification'],
                  'seed':42,'resampling':False,'heldout_test_analytical_reads':False,'external_folds':5,'inner_folds':3,
                  'final_selection_cv':'same frozen five folds on all development; scores are selection scores, not independent',
                  'procedures_evaluated':'8 family/variant procedures and overall/A/C selection routed from same fits',
                  'historical_selection_exposure_remains':True}
        if lock.exists():
            old=json.loads(lock.read_text(encoding='utf-8'))
            if old['signature']!=self.signature:raise ValueError('Campagne preregistree differente, nouvelle version explicite requise')
        else:
            dump(lock,manifest);dump(self.metrics/'manifest_experimental.json',manifest)
            pd.concat(assignments).to_csv(self.private/'inner_assignments.csv',index=False)
        self.manifest=json.loads(lock.read_text(encoding='utf-8'))
        return self.manifest

    def record(self,row):
        self.fit_records.append(row)
        if len(self.fit_records)>522:raise RuntimeError('Budget depasse')
        if len(self.fit_records)%24==0:print('Fits cumules',len(self.fit_records),flush=True)

    def assert_history(self):
        if history_snapshot(self.root)!=self.history:raise ValueError('Historique ou donnees modifies')

    def run(self):
        self.preregister();completed=self.private/'completed.json'
        if completed.exists():
            m=json.loads(completed.read_text(encoding='utf-8'))
            if m['signature']!=self.signature:raise ValueError('Signature de cache differente')
            if any(digest(self.root/p)!=sha for p,sha in m['artifacts'].items()):raise ValueError('Artefact optimisation modifie')
            self.assert_history();self.cache_reused=True
            self.summary=m['summary'];return self.summary
        if (self.private/'started.json').exists():raise ValueError('Campagne incomplete : ne pas relancer silencieusement les fits')
        dump(self.private/'started.json',{'started_at_utc':datetime.now(timezone.utc).isoformat()});started=time.perf_counter()
        summaries=[];outer_records=[];selections=[];oofs={}
        procedures=['selected_all','selected_A','selected_C']+[f'family_{model}_{v}' for v in ['A','C'] for model in ['logistic','decision_tree','random_forest','gradient_boosting']]
        for key in procedures:
            f=self.controls.copy();f['fold']=self.folds.validation_fold;f['y_true']=self.y.to_numpy();f['p_yes']=np.nan
            f['y_pred']=-1;f['native_pred']=-1;f['threshold']=np.nan;f['config_id']='';oofs[key]=f
        for outer,(train,val) in enumerate(cv_indices(self.folds),1):
            print('Debut fold externe',outer,flush=True)
            folder=self.private/f'inner_outer_{outer}';folder.mkdir(exist_ok=True)
            table,_,_=inner_search(self.b,self.y,self.controls,self.personal,train,self.splits[outer],self.configs,
                                   f'outer_{outer}',self.record,folder)
            summaries.append(table)
            chosen={key:choose_configuration(table,variant=key[-1] if key!='selected_all' else None) for key in ['selected_all','selected_A','selected_C']}
            for v in ['A','C']:
                for model in ['logistic','decision_tree','random_forest','gradient_boosting']:
                    key=f'family_{model}_{v}';choice=choose_configuration(table,variant=v,model=model)
                    config=self.config_by_id[choice['config_id']];x=self.b[config['features']]
                    pipe,meta=fit_training_pipeline(x.iloc[train],self.y.iloc[train],config)
                    self.record({'scope':'external_refit','outer_fold':outer,'config_id':config['config_id'],**meta})
                    ptr,ttr=probabilities_without_fit(pipe,x.iloc[train]);pv,tv=probabilities_without_fit(pipe,x.iloc[val])
                    threshold=float(choice['threshold']);training=all_scores(self.y.iloc[train],ptr,threshold)
                    scores=all_scores(self.y.iloc[val],pv,threshold);native=all_scores(self.y.iloc[val],pv,.5)
                    row={'procedure':key,'outer_fold':outer,'config_id':config['config_id'],'model':model,'variant':v,
                         'threshold':threshold,'internal_ap_mean':choice['ap_mean'],'shared_groups':0,**meta,
                         'train_prediction_seconds':ttr,'validation_prediction_seconds':tv,
                         **{'train_'+k:training[k] for k in METRICS},**{'validation_'+k:scores[k] for k in METRICS},
                         **{'native_'+k:native[k] for k in METRICS},'gap_f1':training['f1']-scores['f1']}
                    routes=[key]+[p for p,c in chosen.items() if c['config_id']==config['config_id']]
                    for route in routes:
                        f=oofs[route];f.loc[val,'p_yes']=pv;f.loc[val,'y_pred']=(pv>=threshold).astype(int)
                        f.loc[val,'native_pred']=(pv>=.5).astype(int);f.loc[val,'threshold']=threshold;f.loc[val,'config_id']=config['config_id']
                        outer_records.append({**row,'procedure':route})
                    selections.append({'outer_fold':outer,'procedure':key,**choice})
            for key,choice in chosen.items():selections.append({'outer_fold':outer,'procedure':key,**choice})
            self.assert_history()
            pd.DataFrame(self.fit_records).to_csv(self.private/'fit_log_partial.csv',index=False)
        self.outer=pd.DataFrame(outer_records)
        pooled=[]
        for key,f in oofs.items():
            if f.isna().any().any() or (f.y_pred==-1).any() or not f.employee_id.is_unique:raise ValueError('Couverture OOF externe invalide')
            if not f.groupby('group_id').fold.nunique().eq(1).all():raise ValueError('OOF externe partagee')
            folder=self.private/'external_oof';folder.mkdir(exist_ok=True);f.to_csv(folder/(key+'.csv'),index=False)
            scores=all_scores(f.y_true,f.p_yes,.5)
            from model_evaluation import binary_metrics
            scores={**binary_metrics(f.y_true,f.y_pred,f.p_yes),**{k:v for k,v in scores.items() if k in ['brier','log_loss','mean_probability','observed_rate']}}
            pooled.append({'procedure':key,**scores})
        self.outer.to_csv(self.metrics/'external_fold_results.csv',index=False)
        pd.DataFrame(pooled).to_csv(self.metrics/'external_oof_metrics.csv',index=False)
        pd.DataFrame(selections).to_csv(self.metrics/'external_selections.csv',index=False)
        # Selection finale : cinq folds figes, sans score du test ni modification de regle.
        print('Selection finale sur developpement : 120 fits',flush=True)
        folder=self.private/'inner_final';folder.mkdir(exist_ok=True)
        final,_,_=inner_search(self.b,self.y,self.controls,self.personal,np.arange(len(self.y)),cv_indices(self.folds),
                               self.configs,'final_selection',self.record,folder)
        summaries.append(final);self.final_selection=final
        selected=choose_configuration(final);reference=choose_configuration(final,variant='A')
        manifests={};saved={}
        for role,choice in [('candidate',selected),('professional_reference',reference)]:
            config=self.config_by_id[choice['config_id']]
            if config['config_id'] not in saved:
                x=self.b[config['features']];pipe,meta=fit_training_pipeline(x,self.y,config)
                self.record({'scope':'final_development_fit','role':role,'config_id':config['config_id'],**meta})
                path=self.models/(role+'.joblib');joblib.dump(pipe,path);saved[config['config_id']]=(path,meta)
            path,meta=saved[config['config_id']]
            manifest={'role':role,'config':config,'threshold':choice['threshold'],'calibration':None,'versions':self.versions,
                      'python':sys.version.split()[0],'training_rows':len(self.y),'training_groups':self.controls.group_id.nunique(),
                      'selection_results':choice,'selection_scores_not_independent':True,'nested_procedure_not_single_final_model':True,
                      'model_path':path.relative_to(self.root).as_posix(),'model_sha256':digest(path),'preprocessing':config['preprocessing'],
                      'training_metadata':meta,'protected_file_hashes':self.before,'preregistered_protocol_sha256':digest(self.private/'preregistration.json'),
                      'test_evaluated':False,'usage':'Academic candidate awaiting independent audit and separately authorized test evaluation',
                      'risks':['synthetic repeated profiles','historical global exposure','badgeage generator unknown','demographic proxies and disparities',
                               'no operational RH costs or individual-use authorization','uncalibrated probabilities','data redistribution rights unresolved']}
            dump(self.models/(role+'_manifest.json'),manifest);manifests[role]=manifest
        pd.concat(summaries,ignore_index=True).to_csv(self.metrics/'inner_configuration_results.csv',index=False)
        self.final_selection.to_csv(self.metrics/'final_selection_results.csv',index=False)
        logs=pd.DataFrame(self.fit_records);logs.to_csv(self.metrics/'fit_log.csv',index=False)
        self.assert_history()
        summary={'configurations':len(self.configs),'fits':len(logs),'fits_by_scope':logs.groupby('scope').size().to_dict(),
                 'total_fit_seconds':float(logs.fit_seconds.sum()),'wall_seconds':time.perf_counter()-started,
                 'warnings_count':int(logs.warnings_count.sum()),'candidate_config_id':selected['config_id'],'candidate_threshold':selected['threshold'],
                 'reference_config_id':reference['config_id'],'reference_threshold':reference['threshold'],
                 'historical_files_unchanged':True,'protected_files':len(self.before),'external_oof_procedures':len(oofs),
                 'test_evaluated':False,'calibration_fitted':False,'seed':42}
        dump(self.metrics/'summary.json',summary)
        paths=[p for folder in [self.metrics,self.private,self.models] for p in folder.rglob('*') if p.is_file() and p.name not in ['completed.json','started.json']]
        artifacts={p.relative_to(self.root).as_posix():digest(p) for p in paths}
        dump(completed,{'signature':self.signature,'summary':summary,'artifacts':artifacts})
        self.summary=summary;return summary

if __name__=='__main__':print(NestedOptimization().run())
