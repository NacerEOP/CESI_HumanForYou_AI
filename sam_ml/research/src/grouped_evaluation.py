"""Reechantillonnage de groupes complets et preparation de plis internes."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score,roc_auc_score
from threshold_analysis import decision_metrics
from calibration_analysis import probability_metrics

def group_draws(groups,repeats=400,seed=42):
    groups=np.asarray(groups)
    if groups.ndim!=1 or pd.isna(groups).any() or repeats<1:raise ValueError('Groupes invalides')
    unique=np.unique(groups)
    if not len(unique):raise ValueError('Aucun groupe')
    positions=[np.flatnonzero(groups==g) for g in unique]
    rng=np.random.default_rng(seed)
    return [np.concatenate([positions[k] for k in rng.integers(0,len(unique),len(unique))]) for _ in range(repeats)]

def bootstrap_values(frame,draws):
    y=frame.y_true.to_numpy();p=frame.p_yes.to_numpy();pred=frame.y_pred.to_numpy();rows=[]
    for ix in draws:
        m=decision_metrics(y[ix],pred[ix]);both=len(np.unique(y[ix]))==2
        rows.append({**{k:m[k] for k in ['f1','recall','precision','fpr','fnr','alert_rate']},
                     'average_precision':average_precision_score(y[ix],p[ix]) if y[ix].sum() else np.nan,
                     'roc_auc':roc_auc_score(y[ix],p[ix]) if both else np.nan,
                     'brier':float(np.mean((p[ix]-y[ix])**2))})
    return pd.DataFrame(rows)

def intervals(values):
    rows=[]
    for key in values:
        valid=values[key].dropna()
        rows.append({'metric':key,'lower':float(valid.quantile(.025)) if len(valid) else np.nan,
                     'upper':float(valid.quantile(.975)) if len(valid) else np.nan,
                     'valid_replicates':len(valid),'replicates':len(values)})
    return pd.DataFrame(rows)

def inner_splits(y,groups,outer_train,outer_validation,n_splits=3,seed=42):
    """Indices globaux ; ne construit ni ne fit aucun modele."""
    y=np.asarray(y);groups=np.asarray(groups);tr=np.asarray(outer_train,dtype=int);va=np.asarray(outer_validation,dtype=int)
    if len(np.unique(tr))!=len(tr) or len(np.unique(va))!=len(va) or set(tr)&set(va):raise ValueError('Indices externes repetes/partages')
    if set(groups[tr])&set(groups[va]):raise ValueError('Groupes externes partages')
    split=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=seed)
    result=[]
    for a,b in split.split(np.zeros((len(tr),1)),y[tr],groups[tr]):
        train,val=tr[a],tr[b]
        if set(groups[train])&set(groups[val]) or set(train)|set(val)!=set(tr):raise ValueError('Fuite interne')
        if set(y[train])!={0,1} or set(y[val])!={0,1}:raise ValueError('Classe absente du pli interne')
        result.append((train,val))
    return result

def nested_group_subset(y,groups,outer_train,fraction,seed=42):
    """Prefixe de chaque classe de groupes : tailles emboitees, seed fixe."""
    y=np.asarray(y);groups=np.asarray(groups);outer_train=np.asarray(outer_train)
    if not 0<fraction<=1:raise ValueError('Fraction invalide')
    table=pd.DataFrame({'group':groups[outer_train],'y':y[outer_train]})
    if table.groupby('group').y.nunique().max()!=1:raise ValueError('Cible heterogene dans un groupe')
    table=table.drop_duplicates('group');rng=np.random.default_rng(seed);selected=[]
    for label in [0,1]:
        candidates=table.loc[table.y.eq(label),'group'].to_numpy()
        if not len(candidates):raise ValueError('Classe manquante')
        selected.extend(rng.permutation(candidates)[:max(1,int(len(candidates)*fraction))])
    return outer_train[np.isin(groups[outer_train],selected)]
