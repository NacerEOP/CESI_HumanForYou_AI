"""Comparaison de procédures, séparée des configurations fixes, sans fit."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'src'))
from run_campaign import OUT,csv,development_guard
from report_campaign import bootstrap_pair,aligned,mdtable
from fairness_analysis import align_personal

def main():
    controls=pd.read_csv(ROOT/'data/processed/development/ids_and_groups.csv',dtype={'employee_id':'string','group_id':'string'})
    y=pd.read_csv(ROOT/'data/processed/development/y.csv').attrition.to_numpy()
    personal=align_personal(pd.read_csv(ROOT/'data/processed/development/cv/personal_audit_only.csv',dtype={'employee_id':'string'}),controls)
    new=pd.read_csv(OUT/'procedure_fold_metrics.csv')
    old=pd.read_csv(ROOT/'results/metrics/optimisation/external_fold_results.csv')
    rows=[]
    for scope,historical in [('all','selected_all'),('professional','selected_A'),('attendance','selected_C')]:
        for key in ['average_precision','roc_auc','precision','recall','f1','brier','log_loss']:
            a=new.loc[new.scope.eq(scope),key].mean();b=old.loc[old.procedure.eq(historical),'validation_'+key].mean()
            rows.append(dict(scope=scope,metric=key,new_mean=a,historical_mean=b,difference=a-b))
    table=pd.DataFrame(rows);csv(OUT/'procedure_comparison.csv',table)
    a=aligned(pd.read_csv(OUT/'procedure_all_oof.csv',dtype={'employee_id':'string','group_id':'string'}),controls,y)
    b=aligned(pd.read_csv(ROOT/'results/metrics/optimisation_private/external_oof/selected_all.csv',dtype={'employee_id':'string','group_id':'string'}),controls,y)
    print('Comparaison des procedures : bootstrap apparie 2000.',flush=True)
    ci,_,_,_=bootstrap_pair(a,b,personal)
    csv(OUT/'procedure_paired_bootstrap.csv',ci)
    path=ROOT/'docs/RAPPORT_AMELIORATION_AVANCEE.md'
    text=path.read_text(encoding='utf-8')+'\n## Procédures de sélection comparées séparément\n\n'
    text+=mdtable(table)+'\n\n'+mdtable(ci)+'\n\n'
    text+='Ces procédures choisissent configuration et seuil dans chaque train externe ; elles ne sont pas un seul modèle. La comparaison nouvelle/historique sur les mêmes plis a déjà été exposée au développement. Elle ne doit pas remplacer la comparaison fixe du gagnant09 au GB C non pondéré. La baisse des pertes de la procédure peut notamment refléter la disparition de choix pondérés dont les probabilités avaient une autre échelle ; ne pas l’attribuer à une calibration isolée. Aucun nouveau fit, aucun choix additionnel de modèle.\n'
    path.write_text(text,encoding='utf-8')
    print('Comparaison des procedures terminee sans entrainement.',flush=True)

if __name__=='__main__':
    with development_guard():main()
