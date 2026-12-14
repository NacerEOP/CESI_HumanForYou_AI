"""Permutations hors entraînement et erreurs agrégées, sans fit supplémentaire."""
import os
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,confusion_matrix
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'src'))
from run_campaign import OUT,MODELS,development_guard,csv,dump,sha
from report_campaign import aligned,FIG
from merge_datasets import load_development
from model_evaluation import positive_probability

def category_mask(series,category):
    return series.isna().to_numpy(dtype=bool) if category is None else series.eq(category).fillna(False).to_numpy(dtype=bool)

def main():
    decision=json.loads((OUT/'candidate_proposal.json').read_text(encoding='utf-8'))
    complete=json.loads((OUT/'campaign_completed.json').read_text(encoding='utf-8'))
    c=decision['winner_parameters'];winner=decision['winner']
    a,b,y,controls=load_development(ROOT)
    folds=pd.read_csv(ROOT/'data/processed/development/cv/fold_assignments.csv').validation_fold.to_numpy()
    source=b[[col for col in c['features'] if col in b]]
    # F/G : les entrées sont les variables sources ; les dérivées sont recalculées par l'objet appris.
    columns=source.columns.tolist();rows=[];internals=[]
    resume_report='--resume-report' in sys.argv
    for outer in ([] if resume_report else range(1,6)):
        ix=np.flatnonzero(folds==outer);X=source.iloc[ix].copy();yy=y.iloc[ix]
        if c['algorithm']=='calibrated_gradient_boosting':
            path=MODELS/f'base_outer_{outer}_{c["dataset"]}.joblib'
            cp=MODELS/f'outer_{outer}_{winner}_calibrator.joblib'
            assert sha(cp)==complete['artifact_sha256'][cp.relative_to(ROOT).as_posix()]
            calibrator=joblib.load(cp)
        else:path=MODELS/f'outer_{outer}_{winner}.joblib';calibrator=None
        assert sha(path)==complete['artifact_sha256'][path.relative_to(ROOT).as_posix()]
        model=joblib.load(path);before=joblib.hash(model)
        def predict(frame):
            p=positive_probability(model,frame)
            return calibrator.predict(p) if calibrator is not None else p
        p=predict(X);base=average_precision_score(yy,p)
        blocks=[np.flatnonzero(controls.iloc[ix].group_id.to_numpy()==g) for g in sorted(controls.iloc[ix].group_id.unique())]
        assert all(len(block)==3 for block in blocks)
        for j,column in enumerate(columns):
            rng=np.random.default_rng(42+outer*1000+j)
            for repeat in range(10):
                moved=X.copy();donors=rng.permutation(len(blocks))
                for dest,donor in enumerate(donors):
                    moved.iloc[blocks[dest],j]=X.iloc[blocks[donor],j].to_numpy()
                value=average_precision_score(yy,predict(moved))
                rows.append(dict(outer_fold=outer,variable=column,repeat=repeat,baseline_AP=base,
                    permuted_AP=value,importance_AP=base-value,validation_rows=len(ix),validation_groups=len(blocks)))
        assert joblib.hash(model)==before
        print(f'Permutation hors apprentissage : pli {outer}/5 termine.',flush=True)
    values=pd.read_csv(OUT/'permutation_importance_private.csv') if resume_report else pd.DataFrame(rows)
    assert len(values)==5*10*len(columns) and values.outer_fold.nunique()==5
    if not resume_report:csv(OUT/'permutation_importance_private.csv',values)
    summary=values.groupby('variable').importance_AP.agg(['mean','std','min','max']).sort_values('mean',ascending=False).reset_index()
    csv(OUT/'permutation_importance_summary.csv',summary)
    fig,ax=plt.subplots(figsize=(9,7));plot=summary.head(15).iloc[::-1]
    ax.barh(plot.variable,plot['mean'],xerr=plot['std'],color='#357c86',capsize=2)
    ax.axvline(0,color='black',lw=.7);ax.set(xlabel='Diminution AP (moyenne ± dispersion)',title=f'{winner} — permutation hors entraînement\n5 plis × 10 permutations par blocs de familles')
    fig.tight_layout();fig.savefig(FIG/'permutation_importance.png');plt.close(fig)
    winnerframe=pd.read_csv(OUT/f'pooled_oof/{winner}.csv',dtype={'employee_id':'string','group_id':'string'})
    f=aligned(winnerframe,controls,y.to_numpy())
    fig,ax=plt.subplots(figsize=(5.5,5));m=confusion_matrix(f.y_true,f.y_pred,labels=[0,1])
    ax.imshow(m,cmap='Blues')
    for i in [0,1]:
        for j in [0,1]:ax.text(j,i,str(m[i,j]),ha='center',va='center',fontsize=17,color='white' if m[i,j]>m.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Reste','Départ'],yticklabels=['Reste','Départ'],
        xlabel='Prédiction au seuil interne du pli',ylabel='Classe observée',title='Confusion OOF de développement\n3 528 salariés / 1 176 familles')
    fig.tight_layout();fig.savefig(FIG/'confusion_winner.png');plt.close(fig)
    errors=[]
    for name in ['job_role','job_level','job_satisfaction','years_at_company','business_travel']:
        categories=list(b[name].dropna().unique())+([None] if b[name].isna().any() else [])
        for category in categories:
            mask=category_mask(b[name],category)
            part=f.loc[mask]
            errors.append(dict(variable=name,category='Non renseigné' if category is None else str(category),rows=len(part),groups=part.group_id.nunique(),
                fp=int((part.y_true.eq(0)&part.y_pred.eq(1)).sum()),fn=int((part.y_true.eq(1)&part.y_pred.eq(0)).sum()),
                actual_departures=int(part.y_true.sum())))
    csv(OUT/'error_groups.csv',pd.DataFrame(errors))
    report=ROOT/'docs/RAPPORT_AMELIORATION_AVANCEE.md'
    text=report.read_text(encoding='utf-8')+'\n## Explicabilité hors apprentissage et erreurs\n\n'
    text+='Permutation des caractéristiques sources avec les objets de chaque train externe :5 plis,10 répétitions par variable, blocs de trois salariés par famille. Les caractéristiques dérivées sont recalculées sans réapprendre les médianes. Les valeurs sont des baisses d’AP, pas des effets causaux ; corrélations et combinaisons artificielles peuvent réduire leur interprétabilité. Aucune sélection supplémentaire de variable à partir de ce graphique.\n\n'
    text+='Principales variables selon cette permutation : '+', '.join(summary.head(5).variable)+'. Les cas individuels restent privés. Confusion et erreurs par groupes professionnels disponibles dans les exports ; aucune liste nominative publiée. SHAP/PDP/ICE non exécutés dans cette campagne, à considérer dans l’étape d’interprétation si pertinents.\n'
    report.write_text(text,encoding='utf-8')
    dump(OUT/'explanation_receipt.json',dict(status='passed',model=winner,fits=0,permutations=len(values),
        original_features=len(columns),folds=5,repeats=10,groups_permuted_together=True,test_read=False,
        model_objects_unchanged=True))

if __name__=='__main__':
    with development_guard():main()
