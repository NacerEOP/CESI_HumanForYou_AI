"""Audit OOF independant, diagnostics agreges, sans acces analytique au test."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve,precision_recall_curve
from merge_datasets import ROOT,digest,load_development
from protected_integrity import protected_snapshot
from development_protocol import frozen_folds,feature_variants,cv_indices
from model_evaluation import METRIC_NAMES
from calibration_analysis import probability_metrics,reliability_bins,fold_prior,validate_scores
from threshold_analysis import decision_metrics,threshold_table,capacity_bounds
from grouped_evaluation import group_draws,bootstrap_values,intervals,inner_splits
from fairness_analysis import align_personal,fairness_table,fairness_contrasts

CANDIDATES=['A_logistic','C_logistic','A_gradient_boosting','B_gradient_boosting',
            'C_gradient_boosting','D_gradient_boosting','D_random_forest']

def dump(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def independent_metrics(frame):
    y,p=validate_scores(frame.y_true,frame.p_yes)
    pred=frame.y_pred.to_numpy()
    if not np.isin(pred,[0,1]).all():raise ValueError('Classe predite invalide')
    m=decision_metrics(y,pred);both=len(np.unique(y))==2
    return {**m,'accuracy':(m['tp']+m['tn'])/len(y),
            'precision':0. if m['alerts']==0 else m['precision'],
            'recall':0. if y.sum()==0 else m['recall'],
            'f1':0. if (m['tp']*2+m['fp']+m['fn'])==0 else m['f1'],
            'roc_auc':roc_auc_score(y,p) if both else np.nan,
            'average_precision':average_precision_score(y,p) if y.sum() else np.nan,
            'precision_denominator_nonzero':bool(m['alerts']),
            'recall_denominator_nonzero':bool(y.sum()),
            'f1_denominator_nonzero':bool(2*m['tp']+m['fp']+m['fn']),
            'roc_auc_defined':both,'average_precision_defined':bool(y.sum())}

def compare_values(actual,expected,keys):
    for key in keys:
        if not np.isclose(actual[key],expected[key],rtol=1e-10,atol=1e-12,equal_nan=True):
            raise ValueError('Metrique divergente : '+key)

class DeepEvaluation:
    def __init__(self,root=ROOT):
        self.root=Path(root);self.metrics=self.root/'results/metrics/evaluation'
        self.private=self.root/'results/metrics/evaluation_private'
        for p in [self.metrics,self.private]:p.mkdir(exist_ok=True,parents=True)
        self.before=protected_snapshot(self.root)
        self.initial_lock=self.root/'results/metrics/modelisation_initiale_private/completed_manifest.json'
        self.initial=json.loads(self.initial_lock.read_text(encoding='utf-8'))
        if self.before!=self.initial['fingerprint']['protected_inputs']:raise ValueError('Les 31 fichiers ont change')
        self.initial_hash=digest(self.initial_lock)
        self.check_integrity()
        self.a,self.b,self.y,self.controls=load_development(self.root);self.folds=frozen_folds(self.root)
        self.selections=feature_variants(self.a,self.b)
        self.folder=self.root/'results/metrics/modelisation_initiale'
        self.fold_results=pd.read_csv(self.folder/'fold_results.csv')
        self.comparison=pd.read_csv(self.folder/'comparison.csv')
        self.original_pooled=pd.read_csv(self.folder/'oof_pooled_metrics.csv')
        self.oof={};self.catalog=[]

    def check_integrity(self):
        if hasattr(self,'initial_hash') and digest(self.initial_lock)!=self.initial_hash:raise ValueError('Manifeste initial modifie')
        for p,sha in self.initial['artifacts'].items():
            if digest(self.root/p)!=sha:raise ValueError('Artefact initial modifie : '+p)
        if protected_snapshot(self.root)!=self.before:raise ValueError('Donnees modifiees')

    def verify(self):
        result=[];by_fold=[];flags=['precision_denominator_nonzero','recall_denominator_nonzero','f1_denominator_nonzero','roc_auc_defined','average_precision_defined']
        expected_columns=['employee_id','group_id','fold','y_true','y_pred','p_yes']
        for _,record in self.original_pooled.iterrows():
            identifier=record.experiment_id;key=identifier.removeprefix('initial_v1_')
            path=self.root/'results/metrics/modelisation_initiale_private/oof'/f'{identifier}.csv'
            f=pd.read_csv(path,dtype={'employee_id':'string','group_id':'string'})
            if list(f)!=expected_columns or len(f)!=len(self.y):raise ValueError('Schema OOF invalide')
            if f.isna().any().any() or not f.employee_id.is_unique:raise ValueError('NA ou doublon OOF')
            if not f[['employee_id','group_id']].equals(self.controls):raise ValueError('Identifiants/groupes non alignes')
            if not np.array_equal(f.y_true,self.y) or not np.array_equal(f.fold,self.folds.validation_fold):raise ValueError('Cibles/folds non alignes')
            if not f.groupby('group_id').fold.nunique().eq(1).all():raise ValueError('Groupe partage')
            # sklearn predict choisit la premiere classe a l'egalite ; comparer hors egalite seulement.
            mask=~np.isclose(f.p_yes,.5,rtol=0,atol=1e-12)
            if not np.array_equal(f.loc[mask,'y_pred'],(f.loc[mask,'p_yes']>.5).astype(int)):raise ValueError('Predictions incoherentes avec probabilites')
            m=independent_metrics(f);compare_values(m,record,[*METRIC_NAMES,'tn','fp','fn','tp',*flags])
            pm=probability_metrics(f.y_true,f.p_yes)
            result.append({'experiment_id':identifier,'candidate':key,'model':record.model,'variant':record.variant,**m,**pm})
            for fold,part in f.groupby('fold'):
                original=self.fold_results.loc[self.fold_results.experiment_id.eq(identifier)&self.fold_results.fold.eq(fold)].iloc[0]
                fm=independent_metrics(part)
                compare_values(fm,{k:original['validation_'+k] for k in [*METRIC_NAMES,'tn','fp','fn','tp',*flags]},[*METRIC_NAMES,'tn','fp','fn','tp',*flags])
                by_fold.append({'candidate':key,'fold':fold,**fm,**probability_metrics(part.y_true,part.p_yes)})
            self.oof[key]=f
        self.pooled=pd.DataFrame(result);self.fold_table=pd.DataFrame(by_fold)
        # Verifier aussi les moyennes et ecarts-types enregistres, sans inventer des predictions train absentes.
        for _,row in self.comparison.iterrows():
            folds=self.fold_results.loc[self.fold_results.experiment_id.eq(row.experiment_id)]
            for subset in ['train','validation']:
                for metric in METRIC_NAMES:
                    values=folds[subset+'_'+metric]
                    compare_values({'mean':values.mean(),'std':values.std(ddof=1)},
                                   {'mean':row[f'{subset}_{metric}_mean'],'std':row[f'{subset}_{metric}_std']},['mean','std'])
        self.pooled.to_csv(self.metrics/'oof_metrics_verified.csv',index=False)
        self.fold_table.to_csv(self.metrics/'fold_metrics_verified.csv',index=False)
        self.pooled[['candidate','tn','fp','fn','tp','alerts','alert_rate','recall','specificity','precision']].to_csv(self.metrics/'business_errors.csv',index=False)
        prior=fold_prior(self.y,self.folds.validation_fold)
        self.prior=pd.DataFrame({'fold':self.folds.validation_fold,'y_true':self.y,'p_yes':prior})
        cal=self.pooled[['candidate','brier','log_loss','mean_probability','observed_rate','probability_zero_count','probability_one_count']].copy()
        cal=pd.concat([cal,pd.DataFrame([{'candidate':'fold_train_prior',**probability_metrics(self.y,prior)}])],ignore_index=True)
        cal.to_csv(self.metrics/'probability_quality.csv',index=False)
        bins=[];curves=[]
        for key,f in {**self.oof,'fold_train_prior':self.prior}.items():
            bins.append(reliability_bins(f.y_true,f.p_yes).assign(candidate=key))
            # Toutes les courbes OOF et par fold exportees sous forme agregee.
            if key=='fold_train_prior':continue
            for fold,part in [('pooled',f),*[(str(k),p) for k,p in f.groupby('fold')]]:
                fpr,tpr,thr=roc_curve(part.y_true,part.p_yes,drop_intermediate=False)
                curves.extend({'candidate':key,'fold':fold,'kind':'ROC','x':x,'y':y,'threshold':t} for x,y,t in zip(fpr,tpr,thr))
                precision,recall,thr=precision_recall_curve(part.y_true,part.p_yes)
                curves.extend({'candidate':key,'fold':fold,'kind':'PR','x':x,'y':y,'threshold':t} for x,y,t in zip(recall,precision,np.r_[thr,np.nan]))
        pd.concat(bins).to_csv(self.metrics/'calibration_bins.csv',index=False)
        # Les points exacts peuvent reveler des scores uniques : export prive.
        pd.DataFrame(curves).to_csv(self.private/'curve_points.csv',index=False)
        self.audit={'oof_files':21,'rows_each':len(self.y),'validation_metrics_recalculated':len(by_fold)*7,
                    'pooled_metrics_recalculated':len(result)*7,'divergences':0,'same_groups_folds_targets':True,
                    'original_artifacts_checked':len(self.initial['artifacts']),'protected_files_checked':len(self.before),
                    'train_metric_aggregates_checked':True,'train_predictions_not_available_for_independent_recompute':True}
        dump(self.metrics/'integrity_and_recalculation.json',self.audit)
        return self.pooled

    def thresholds(self):
        tables=[];capacities=[]
        for key in CANDIDATES+['A_decision_tree']:
            f=self.oof[key]
            tables.append(threshold_table(f.y_true,f.p_yes,np.round(np.arange(0,1.001,.025),6)).assign(candidate=key))
            for cap in [.1,.2]:capacities.append({'candidate':key,**capacity_bounds(f.y_true,f.p_yes,cap)})
        self.thresholds_table=pd.concat(tables,ignore_index=True)
        self.thresholds_table.to_csv(self.metrics/'threshold_sensitivity.csv',index=False)
        pd.DataFrame(capacities).to_csv(self.metrics/'capacity_tie_bounds.csv',index=False)
        return self.thresholds_table

    def robustness(self,repeats=400):
        print('Bootstrap groupe apparie :',repeats,'tirages communs',flush=True)
        draws=group_draws(self.controls.group_id,repeats=repeats)
        bootstrap={key:bootstrap_values(self.oof[key],draws) for key in CANDIDATES}
        ci=pd.concat([intervals(v).assign(candidate=k) for k,v in bootstrap.items()],ignore_index=True)
        ci.to_csv(self.metrics/'bootstrap_intervals.csv',index=False)
        pairs=[('C_logistic','A_logistic'),('C_gradient_boosting','A_gradient_boosting'),('B_gradient_boosting','C_gradient_boosting'),('D_gradient_boosting','C_gradient_boosting')]
        differences=[];foldpairs=[]
        for left,right in pairs:
            delta=bootstrap[left]-bootstrap[right]
            tab=intervals(delta);tab['left']=left;tab['right']=right
            for key in ['f1','average_precision','brier']:
                mleft=self.pooled.set_index('candidate').loc[left,key];mright=self.pooled.set_index('candidate').loc[right,key]
                tab.loc[tab.metric.eq(key),'observed_difference']=mleft-mright
            differences.append(tab)
            a=self.fold_table.loc[self.fold_table.candidate.eq(left)].set_index('fold')
            b=self.fold_table.loc[self.fold_table.candidate.eq(right)].set_index('fold')
            for fold in a.index:
                foldpairs.append({'left':left,'right':right,'fold':fold,**{k:a.loc[fold,k]-b.loc[fold,k] for k in ['f1','average_precision','recall','brier']}})
        pd.concat(differences).to_csv(self.metrics/'paired_bootstrap_differences.csv',index=False)
        pd.DataFrame(foldpairs).to_csv(self.metrics/'paired_fold_differences.csv',index=False)
        return ci

    def fairness(self,repeats=300):
        print('Audit agrege des disparites, groupes entiers',flush=True)
        personal=pd.read_csv(self.root/'data/processed/development/cv/personal_audit_only.csv',dtype={'employee_id':'string'})
        aligned=align_personal(personal,self.controls)
        tables=[];contrasts=[];draws=group_draws(self.controls.group_id,repeats=repeats)
        for key in CANDIDATES:
            tables.append(fairness_table(self.oof[key],aligned,repeats=repeats).assign(candidate=key))
            contrasts.append(fairness_contrasts(self.oof[key],aligned,draws).assign(candidate=key))
        self.fairness_results=pd.concat(tables,ignore_index=True)
        self.fairness_results.to_csv(self.metrics/'fairness_aggregated.csv',index=False)
        pd.concat(contrasts,ignore_index=True).to_csv(self.metrics/'fairness_paired_contrasts.csv',index=False)
        return self.fairness_results

    def prepare_nested(self):
        rows=[]
        for outer,(tr,va) in enumerate(cv_indices(self.folds),1):
            for inner,(itr,iva) in enumerate(inner_splits(self.y,self.controls.group_id,tr,va),1):
                rows.append({'outer_fold':outer,'inner_fold':inner,'train_rows':len(itr),'validation_rows':len(iva),
                             'train_groups':self.controls.iloc[itr].group_id.nunique(),'validation_groups':self.controls.iloc[iva].group_id.nunique(),
                             'train_positive_rate':self.y.iloc[itr].mean(),'validation_positive_rate':self.y.iloc[iva].mean(),
                             'shared_groups':0,'outer_validation_used':False,'models_fitted':0})
        result=pd.DataFrame(rows);result.to_csv(self.metrics/'nested_cv_structure.csv',index=False)
        return result

    def finalize(self):
        self.check_integrity()
        summary={**self.audit,'protected_files_unchanged':True,'initial_28_artifacts_unchanged':True,
                 'test_values_read':False,'final_model_selected':False,'threshold_fixed':False,
                 'calibrator_fitted':False,'hyperparameter_search':False,'nested_cv_models_fitted':0,
                 'bootstrap_repeats':400,'fairness_bootstrap_repeats':300,'additional_diagnostic_fits':30,
                 'original_training_results_preserved':105}
        dump(self.root/'docs/evaluation_summary.json',summary)
        return summary
