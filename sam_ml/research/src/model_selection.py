"""Regles deterministes preregistrees ; aucune entree de validation externe."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from calibration_analysis import validate_scores

AP_TOLERANCE=.005
FAMILY_RANK={'logistic':0,'decision_tree':1,'gradient_boosting':2,'random_forest':3}

def academic_threshold(y,p):
    y,p=validate_scores(y,p)
    if set(y)!={0,1}:raise ValueError('Deux classes necessaires au choix de seuil')
    precision,recall,thresholds=precision_recall_curve(y,p)
    denominator=precision[:-1]+recall[:-1]
    f1=np.divide(2*precision[:-1]*recall[:-1],denominator,out=np.zeros(len(thresholds)),where=denominator>0)
    best=float(f1.max());eligible=np.isclose(f1,best,rtol=0,atol=1e-12)
    # Plus grand seuil a F1 egal : moins d'alertes, sans recours aux identifiants.
    threshold=float(thresholds[eligible].max())
    return {'threshold':threshold,'internal_oof_f1_max':best,'distinct_thresholds':len(thresholds)}

def choose_configuration(table,variant=None,model=None):
    """AP principale, zone academique 0.005 puis criteres secondaires fixes."""
    f=table.copy()
    if variant is not None:f=f[f.variant.eq(variant)]
    if model is not None:f=f[f.model.eq(model)]
    if f.empty or not np.isfinite(f.ap_mean).all():raise ValueError('Scores internes invalides')
    maximum=float(f.ap_mean.max());f=f[f.ap_mean>=maximum-AP_TOLERANCE-1e-12].copy()
    f['family_rank']=f.model.map(FAMILY_RANK)
    keys=['features_before','family_rank','brier','ap_std','fair_recall_gap','fair_fpr_gap',
          'f1_at_selected_threshold','recall_at_selected_threshold','precision_at_selected_threshold','config_id']
    ascending=[True,True,True,True,True,True,False,False,False,True]
    f=f.sort_values(keys,ascending=ascending,kind='stable',na_position='last')
    row=f.iloc[0].to_dict();row['best_internal_ap']=maximum;row['ap_tolerance']=AP_TOLERANCE
    return row

def class_balance(y):
    values=np.asarray(y)
    if values.ndim!=1 or not np.isin(values,[0,1]).all() or set(values)!={0,1}:raise ValueError('Classes du train invalides')
    counts=np.bincount(values.astype(int),minlength=2)
    weights=len(values)/(2*counts)
    return {0:float(weights[0]),1:float(weights[1])},weights[values.astype(int)]

def exploratory_disparities(y,pred,personal):
    """Ecarts secondaires descriptifs, tailles minimales deja definies."""
    y=np.asarray(y);pred=np.asarray(pred);recall_gaps=[];fpr_gaps=[]
    for attr in ['gender','marital_status','age_band']:
        recalls=[];fprs=[]
        for category in personal[attr].dropna().unique():
            mask=personal[attr].eq(category).to_numpy();part=personal.loc[mask]
            positives=part.loc[y[mask]==1,'group_id'].nunique();negatives=part.loc[y[mask]==0,'group_id'].nunique()
            if part.group_id.nunique()<30 or min(positives,negatives)<10:continue
            recalls.append(float(pred[mask][y[mask]==1].mean()));fprs.append(float(pred[mask][y[mask]==0].mean()))
        if len(recalls)>=2:recall_gaps.append(max(recalls)-min(recalls));fpr_gaps.append(max(fprs)-min(fprs))
    return {'fair_recall_gap':max(recall_gaps) if recall_gaps else np.nan,
            'fair_fpr_gap':max(fpr_gaps) if fpr_gaps else np.nan}
