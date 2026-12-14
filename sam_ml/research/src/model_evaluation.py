"""Métriques binaires et couverture OOF ; aucun accès aux fichiers de test."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix

METRIC_NAMES=['accuracy','balanced_accuracy','precision','recall','f1','roc_auc','average_precision']

def valid_binary(values,name):
    values=np.asarray(values)
    if values.ndim!=1 or len(values)==0 or not np.isin(values,[0,1]).all():raise ValueError(name+' doit contenir seulement 0/1, sans NA')
    return values.astype(int)

def positive_probability(pipeline,frame):
    classes=np.asarray(pipeline.classes_)
    if set(classes.tolist())!={0,1} or len(classes)!=2:raise ValueError('Classes apprises différentes de 0/1')
    probabilities=np.asarray(pipeline.predict_proba(frame),dtype=float)
    if probabilities.shape!=(len(frame),2) or not np.isfinite(probabilities).all():raise ValueError('Probabilités invalides')
    if ((probabilities<0)|(probabilities>1)).any() or not np.allclose(probabilities.sum(axis=1),1):raise ValueError('Probabilités hors domaine ou somme différente de 1')
    return probabilities[:,int(np.flatnonzero(classes==1)[0])]

def binary_metrics(y,predicted,probabilities):
    y=valid_binary(y,'Cible');predicted=valid_binary(predicted,'Prédiction');p=np.asarray(probabilities,dtype=float)
    if len(y)!=len(predicted) or p.shape!=y.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Dimensions ou probabilités invalides')
    tn,fp,fn,tp=confusion_matrix(y,predicted,labels=[0,1]).ravel()
    both=len(np.unique(y))==2
    return {'accuracy':float(accuracy_score(y,predicted)),
        'balanced_accuracy':float(balanced_accuracy_score(y,predicted)) if both else np.nan,
        'precision':float(precision_score(y,predicted,pos_label=1,zero_division=0)),
        'recall':float(recall_score(y,predicted,pos_label=1,zero_division=0)),
        'f1':float(f1_score(y,predicted,pos_label=1,zero_division=0)),
        'roc_auc':float(roc_auc_score(y,p)) if both else np.nan,
        'average_precision':float(average_precision_score(y,p)) if y.sum() else np.nan,
        'precision_denominator_nonzero':bool(tp+fp),'recall_denominator_nonzero':bool(tp+fn),
        'f1_denominator_nonzero':bool(2*tp+fp+fn),'roc_auc_defined':both,'average_precision_defined':bool(y.sum()),
        'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'predicted_positives':int(predicted.sum()),
        'zero_division_convention':0}

class OOFAccumulator:
    def __init__(self,y,controls,folds):
        self.y=valid_binary(y,'Cible');self.controls=controls.reset_index(drop=True).copy()
        self.folds=np.asarray(folds,dtype=int);self.n=len(y)
        if len(controls)!=self.n or self.folds.shape!=(self.n,) or not controls.employee_id.is_unique:raise ValueError('Clés OOF non alignées')
        if controls[['employee_id','group_id']].isna().any().any() or not np.isin(self.folds,[1,2,3,4,5]).all():raise ValueError('Clés/folds OOF invalides')
        self.count=np.zeros(self.n,dtype=int);self.predicted=np.full(self.n,-1,dtype=int);self.probabilities=np.full(self.n,np.nan)
    def add(self,train_indices,validation_indices,fold,predicted,probabilities):
        train=np.asarray(train_indices,dtype=int);val=np.asarray(validation_indices,dtype=int)
        expected=np.flatnonzero(self.folds==fold)
        if not np.array_equal(np.sort(val),expected) or len(train)!=len(set(train)) or len(val)!=len(set(val)):raise ValueError('Indices différents du fold figé')
        if set(train)&set(val) or set(train)|set(val)!=set(range(self.n)):raise ValueError('Partitions OOF incorrectes')
        if set(self.controls.iloc[train].group_id)&set(self.controls.iloc[val].group_id):raise ValueError('Groupes partagés en OOF')
        if (self.count[val]!=0).any():raise ValueError('Prédiction OOF répétée')
        binary_metrics(self.y[val],predicted,probabilities)
        self.count[val]+=1;self.predicted[val]=np.asarray(predicted,dtype=int);self.probabilities[val]=probabilities
    def frame(self):
        if not np.all(self.count==1):raise ValueError('Couverture OOF incomplète')
        result=self.controls.copy();result['fold']=self.folds;result['y_true']=self.y;result['y_pred']=self.predicted;result['p_yes']=self.probabilities
        if not result.groupby('group_id').fold.nunique().eq(1).all():raise ValueError('Groupe divisé dans les prédictions')
        return result

def aggregate_folds(fold_results):
    rows=[]
    for experiment,frame in fold_results.groupby('experiment_id',sort=False):
        first=frame.iloc[0]
        row={key:first[key] for key in ['experiment_id','model','variant','features_before','features_after']}
        for metric in METRIC_NAMES:
            for subset in ['train','validation']:
                values=frame[f'{subset}_{metric}']
                row[f'{subset}_{metric}_mean']=float(values.mean());row[f'{subset}_{metric}_std']=float(values.std(ddof=1))
            row[f'gap_{metric}']=row[f'train_{metric}_mean']-row[f'validation_{metric}_mean']
        for timer in ['fit_seconds','train_prediction_seconds','validation_prediction_seconds']:
            row[timer+'_sum']=float(frame[timer].sum());row[timer+'_mean']=float(frame[timer].mean())
        row['features_after_min']=int(frame.features_after.min());row['features_after_max']=int(frame.features_after.max())
        row['folds']=len(frame);row['warnings_count']=int(frame.warnings_count.sum())
        rows.append(row)
    return pd.DataFrame(rows)
