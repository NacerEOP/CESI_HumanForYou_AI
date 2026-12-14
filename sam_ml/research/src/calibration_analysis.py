"""Evaluation des probabilites, sans apprendre de calibrateur."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from model_evaluation import valid_binary

def validate_scores(y,p):
    y=valid_binary(y,'Cible');p=np.asarray(p,dtype=np.float64)
    if p.shape!=y.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Probabilites hors domaine ou dimensions invalides')
    return y,p

def probability_metrics(y,p):
    y,p=validate_scores(y,p)
    return {'brier':float(np.mean((p-y)**2)),
            'log_loss':float(log_loss(y,p,labels=[0,1])),
            'mean_probability':float(p.mean()),'observed_rate':float(y.mean()),
            'probability_zero_count':int((p==0).sum()),'probability_one_count':int((p==1).sum()),
            'log_loss_clip_epsilon':float(np.finfo(np.float64).eps)}

def reliability_bins(y,p,bins=10):
    y,p=validate_scores(y,p)
    if bins<2:raise ValueError('Au moins deux intervalles')
    index=np.minimum((p*bins).astype(int),bins-1)
    rows=[]
    for k in range(bins):
        mask=index==k;n=int(mask.sum())
        rows.append({'bin':k,'lower':k/bins,'upper':(k+1)/bins,'count':n,
                     'mean_probability':float(p[mask].mean()) if n else np.nan,
                     'observed_rate':float(y[mask].mean()) if n else np.nan})
    return pd.DataFrame(rows)

def fold_prior(y,folds):
    y=valid_binary(y,'Cible');folds=np.asarray(folds)
    if folds.shape!=y.shape or len(np.unique(folds))<2:raise ValueError('Folds invalides')
    p=np.full(len(y),np.nan)
    for k in np.unique(folds):
        mask=folds==k
        p[mask]=y[~mask].mean()
    return p
