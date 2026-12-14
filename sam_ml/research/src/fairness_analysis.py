"""Disparites exploratoires agregees, aucune variable personnelle dans X."""
import numpy as np
import pandas as pd
from threshold_analysis import decision_metrics
from grouped_evaluation import group_draws,intervals

def align_personal(personal,controls):
    required={'employee_id','gender','marital_status','age'}
    if set(personal)!=required or personal.employee_id.isna().any() or not personal.employee_id.is_unique:
        raise ValueError('Table personnelle invalide')
    p=personal.copy();p['employee_id']=p.employee_id.astype('string')
    if set(p.employee_id)!=set(controls.employee_id):raise ValueError('Salaries differents')
    p=controls[['employee_id','group_id']].merge(p,on='employee_id',validate='one_to_one',sort=False)
    if not p.employee_id.equals(controls.employee_id):raise ValueError('Ordre personnel non aligne')
    if p[['age','gender','marital_status']].isna().any().any():raise ValueError('Attribut personnel manquant')
    if not p.age.between(18,100).all():raise ValueError('Age hors domaine')
    # Ces attributs sont constants au sein des familles synthetiques.
    if (p.groupby('group_id')[['age','gender','marital_status']].nunique()>1).any().any():raise ValueError('Attributs personnels contradictoires dans un groupe')
    p['age_band']=pd.cut(p.age,[17,29,39,49,np.inf],labels=['18-29','30-39','40-49','50+'])
    return p

def fairness_table(frame,personal,repeats=300,min_groups=30,min_class_groups=10):
    if not frame.employee_id.equals(personal.employee_id) or not frame.group_id.equals(personal.group_id):raise ValueError('OOF/personnel non aligne')
    rows=[]
    for attr in ['gender','marital_status','age_band']:
        for label in personal[attr].dropna().unique():
            mask=personal[attr].eq(label);f=frame.loc[mask].reset_index(drop=True)
            ng=f.group_id.nunique();pg=f.loc[f.y_true.eq(1),'group_id'].nunique();ng0=f.loc[f.y_true.eq(0),'group_id'].nunique()
            eligible=ng>=min_groups and min(pg,ng0)>=min_class_groups
            row={'attribute':attr,'category':str(label),'observations':len(f),'groups':ng,
                 'positive_groups':pg,'negative_groups':ng0,'eligible':eligible}
            if eligible:
                m=decision_metrics(f.y_true,f.y_pred)
                row.update({'observed_rate':f.y_true.mean(),**m})
                draws=group_draws(f.group_id,repeats=repeats)
                vals=pd.DataFrame([decision_metrics(f.y_true.to_numpy()[ix],f.y_pred.to_numpy()[ix]) for ix in draws])
                for key in ['recall','fpr','fnr','alert_rate','precision']:
                    v=vals[key].dropna();row[key+'_lower']=v.quantile(.025);row[key+'_upper']=v.quantile(.975);row[key+'_valid_replicates']=len(v)
            rows.append(row)
    return pd.DataFrame(rows)

def fairness_contrasts(frame,personal,draws):
    """Differences de taux sur les memes tirages globaux, references descriptives."""
    if not frame.employee_id.equals(personal.employee_id) or not frame.group_id.equals(personal.group_id):raise ValueError('Alignement personnel incorrect')
    rows=[];y=frame.y_true.to_numpy();pred=frame.y_pred.to_numpy()
    for attr,reference in [('gender','Female'),('marital_status','Married'),('age_band','30-39')]:
        labels=personal[attr].astype('string').to_numpy()
        for category in personal[attr].dropna().unique():
            category=str(category)
            if category==reference:continue
            masks=[labels==category,labels==reference]
            eligible=True
            for mask in masks:
                part=frame.loc[mask]
                if part.group_id.nunique()<30 or min(part.loc[part.y_true.eq(v),'group_id'].nunique() for v in [0,1])<10:eligible=False
            if not eligible:continue
            observed=[decision_metrics(y[m],pred[m]) for m in masks]
            values={k:[] for k in ['recall','fpr','alert_rate','precision']}
            for ix in draws:
                mm=[labels[ix]==category,labels[ix]==reference]
                if not all(m.any() for m in mm):continue
                metrics=[decision_metrics(y[ix][m],pred[ix][m]) for m in mm]
                for k in values:values[k].append(metrics[0][k]-metrics[1][k])
            for k,v in values.items():
                valid=pd.Series(v).dropna()
                rows.append({'attribute':attr,'category':category,'reference':reference,'metric':k,
                             'difference':observed[0][k]-observed[1][k],'lower':valid.quantile(.025),
                             'upper':valid.quantile(.975),'valid_replicates':len(valid),'replicates':len(draws)})
    return pd.DataFrame(rows)
