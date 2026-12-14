"""Seuils et capacites hypothetique : aucune selection definitive."""
import numpy as np
import pandas as pd
from calibration_analysis import validate_scores

def decision_metrics(y,pred):
    y,pred=validate_scores(y,pred)
    if not np.isin(pred,[0,1]).all():raise ValueError('Classes binaires attendues')
    pred=pred.astype(int)
    tp=int(((y==1)&(pred==1)).sum());fp=int(((y==0)&(pred==1)).sum())
    fn=int(y.sum()-tp);tn=int((y==0).sum()-fp)
    def ratio(a,b):return a/b if b else np.nan
    return {'tn':tn,'fp':fp,'fn':fn,'tp':tp,'precision':ratio(tp,tp+fp),
            'recall':ratio(tp,tp+fn),'specificity':ratio(tn,tn+fp),
            'fpr':ratio(fp,fp+tn),'fnr':ratio(fn,fn+tp),
            'f1':ratio(2*tp,2*tp+fp+fn),'balanced_accuracy':
            (ratio(tp,tp+fn)+ratio(tn,tn+fp))/2,
            'alerts':tp+fp,'alert_rate':(tp+fp)/len(y)}

def threshold_table(y,p,thresholds):
    y,p=validate_scores(y,p);rows=[]
    for t in thresholds:
        if not np.isfinite(t) or not 0<=t<=1:raise ValueError('Seuil hors [0,1]')
        rows.append({'threshold':float(t),**decision_metrics(y,p>=t)})
    return pd.DataFrame(rows)

def capacity_bounds(y,p,fraction):
    """Quota exact et ex aequo : bornes sans trier selon y ou EmployeeID."""
    y,p=validate_scores(y,p)
    if not 0<fraction<=1:raise ValueError('Fraction hors ]0,1]')
    n=len(y);k=max(1,int(np.floor(n*fraction)))
    cutoff=float(np.sort(p)[-k]);above=p>cutoff;tied=p==cutoff
    slots=k-int(above.sum());ties=int(tied.sum());positives=int(y[tied].sum())
    known=int(y[above].sum())
    tp_min=known+max(0,slots-(ties-positives));tp_max=known+min(slots,positives)
    expected=known+slots*positives/ties
    return {'fraction':fraction,'quota':k,'cutoff':cutoff,'strictly_above':int(above.sum()),
            'ties_at_cutoff':ties,'slots_in_ties':slots,'tp_min':tp_min,'tp_max':tp_max,
            'tp_expected_random_ties':expected,'recall_min':tp_min/y.sum() if y.sum() else np.nan,
            'recall_max':tp_max/y.sum() if y.sum() else np.nan,
            'precision_expected':expected/k,'selected_with_all_ties':int((p>=cutoff).sum())}
