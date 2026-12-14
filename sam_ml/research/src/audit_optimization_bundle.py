"""Audit en lecture seule d'une archive sans donnees reservees du test."""
import json,hashlib,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score
from model_evaluation import binary_metrics,positive_probability
from calibration_analysis import probability_metrics
from model_selection import choose_configuration,academic_threshold
from fairness_analysis import align_personal

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def archived_view(root):
    root=Path(root);folder=root/'data/processed/development'
    controls=pd.read_csv(folder/'ids_and_groups.csv',dtype={'employee_id':'string','group_id':'string'})
    y=pd.read_csv(folder/'y.csv').attrition.astype(int)
    folds=pd.read_csv(folder/'cv/fold_assignments.csv',dtype={'employee_id':'string','group_id':'string'})
    personal=align_personal(pd.read_csv(folder/'cv/personal_audit_only.csv',dtype={'employee_id':'string'}),controls)
    return SimpleNamespace(root=root,metrics=root/'results/metrics/optimisation',private=root/'results/metrics/optimisation_private',
                           models=root/'models/optimisation_private',controls=controls,y=y,folds=folds,personal=personal,
                           summary=json.loads((root/'results/metrics/optimisation/summary.json').read_text(encoding='utf-8')),cache_reused=True)

def audit_bundle(root):
    root=Path(root).resolve();context_path=root/'AUDIT_CONTEXT.json'
    context=json.loads(context_path.read_text(encoding='utf-8')) if context_path.exists() else None
    checked=0
    if context is not None:
        manifest=json.loads((root/'AUDIT_BUNDLE_MANIFEST.json').read_text(encoding='utf-8'))
        for item in manifest['files']:
            p=(root/item['path']).resolve()
            if not p.is_relative_to(root) or not p.is_file() or sha(p)!=item['sha256']:raise ValueError('Fichier archive modifie : '+item['path'])
            checked+=1
        if (root/'data/processed/final_test').exists() or (root/'data/raw').exists() or (root/'data/intermediate').exists() or (root/'.git').exists():
            raise ValueError('Contenu interdit dans archive')
    e=archived_view(root);controls=e.controls;y=e.y
    if len(y)!=3528 or controls.group_id.nunique()!=1176 or not controls.employee_id.is_unique:raise ValueError('Developpement invalide')
    if not e.folds[['employee_id','group_id']].equals(controls) or not e.folds.groupby('group_id').validation_fold.nunique().eq(1).all():raise ValueError('Folds externes invalides')
    candidate=json.loads((e.models/'candidate_manifest.json').read_text(encoding='utf-8'))
    initial=json.loads((root/'results/metrics/modelisation_initiale_private/completed_manifest.json').read_text(encoding='utf-8'))
    for p,expected_sha in initial['artifacts'].items():
        if not (root/p).is_file() or sha(root/p)!=expected_sha:raise ValueError('Artefact historique initial modifie : '+p)
    optimization=json.loads((e.private/'completed.json').read_text(encoding='utf-8'))
    historical_present=0;historical_absent=0
    for p,expected_sha in optimization['signature']['history'].items():
        if (root/p).is_file():
            if sha(root/p)!=expected_sha:raise ValueError('Historique fourni modifie : '+p)
            historical_present+=1
        else:
            if context is None:raise ValueError('Historique local manquant : '+p)
            historical_absent+=1
    for p,expected_sha in optimization['signature']['sources'].items():
        if sha(root/'src'/p)!=expected_sha:raise ValueError('Source de campagne modifiee : '+p)
    # Les hashes du test sont des preuves fournies ; aucune donnee de test a relire ici.
    expected=candidate['protected_file_hashes']
    for name in ['development/X_A.csv','development/X_B.csv','development/y.csv','development/ids_and_groups.csv','feature_sets.json',
                 'development/cv/fold_assignments.csv','development/cv/manifest.json','development/cv/personal_audit_only.csv']:
        key='data/processed/'+name
        if sha(root/key)!=expected[key]:raise ValueError('Developpement change : '+key)
    fold_metrics=pd.read_csv(e.metrics/'external_fold_results.csv');pooled=pd.read_csv(e.metrics/'external_oof_metrics.csv').set_index('procedure')
    names=['accuracy','balanced_accuracy','precision','recall','f1','roc_auc','average_precision','brier','log_loss'];external_count=0
    for p in (e.private/'external_oof').glob('*.csv'):
        f=pd.read_csv(p,dtype={'employee_id':'string','group_id':'string'})
        if not f[['employee_id','group_id']].equals(controls) or not np.array_equal(f.y_true,y) or not np.array_equal(f.fold,e.folds.validation_fold):raise ValueError('OOF externe non alignee')
        if not np.array_equal(f.y_pred,(f.p_yes>=f.threshold).astype(int)):raise ValueError('Seuil externe incorrect')
        m={**binary_metrics(f.y_true,f.y_pred,f.p_yes),**probability_metrics(f.y_true,f.p_yes)}
        for key in names:
            if not np.isclose(m[key],pooled.loc[p.stem,key],rtol=1e-10,atol=1e-12):raise ValueError('Metrique OOF divergente')
        for fold,part in f.groupby('fold'):
            row=fold_metrics.loc[fold_metrics.procedure.eq(p.stem)&fold_metrics.outer_fold.eq(fold)].iloc[0]
            m={**binary_metrics(part.y_true,part.y_pred,part.p_yes),**probability_metrics(part.y_true,part.p_yes)}
            for key in names:
                if not np.isclose(m[key],row['validation_'+key],rtol=1e-10,atol=1e-12):raise ValueError('Metrique externe de fold divergente')
        external_count+=1
    summaries=pd.read_csv(e.metrics/'inner_configuration_results.csv');assignments=pd.read_csv(e.private/'inner_assignments.csv',dtype={'employee_id':'string','group_id':'string'})
    internal_count=0
    for scope,folder in [(f'outer_{k}',e.private/f'inner_outer_{k}') for k in range(1,6)]+[('final_selection',e.private/'inner_final')]:
        for p in folder.glob('*.csv'):
            f=pd.read_csv(p,dtype={'employee_id':'string','group_id':'string'})
            expected_controls=controls if scope=='final_selection' else controls.loc[e.folds.validation_fold.ne(int(scope[-1]))].reset_index(drop=True)
            if not f[['employee_id','group_id']].equals(expected_controls):raise ValueError('Population interne incorrecte')
            mapping=controls.reset_index().set_index('employee_id')['index'];ix=f.employee_id.map(mapping).to_numpy()
            if not np.array_equal(f.y_true,y.iloc[ix]) or not f.groupby('group_id').inner_fold.nunique().eq(1).all():raise ValueError('Cibles/groupes internes incorrects')
            if scope!='final_selection':
                assigned=assignments.loc[assignments.outer_fold.eq(int(scope[-1]))].set_index('employee_id')
                if not np.array_equal(f.inner_fold,f.employee_id.map(assigned.inner_validation_fold)):raise ValueError('Plis internes modifies')
            else:
                if not np.array_equal(f.inner_fold,e.folds.validation_fold):raise ValueError('Plis selection finale modifies')
            row=summaries.loc[summaries.scope.eq(scope)&summaries.config_id.eq(p.stem)].iloc[0]
            aps=[average_precision_score(part.y_true,part.p_yes) for _,part in f.groupby('inner_fold')]
            threshold=academic_threshold(f.y_true,f.p_yes)
            if not np.isclose(np.mean(aps),row.ap_mean,rtol=1e-10) or not np.isclose(threshold['threshold'],row.threshold,rtol=1e-10):raise ValueError('Selection interne divergente')
            internal_count+=1
    final=pd.read_csv(e.metrics/'final_selection_results.csv');selected=choose_configuration(final)
    if external_count!=11 or internal_count!=144:raise ValueError('Nombre incomplet de tables OOF')
    if selected['config_id']!=candidate['config']['config_id'] or not np.isclose(selected['threshold'],candidate['threshold'],atol=1e-12):raise ValueError('Candidat final non conforme a regle')
    spec=json.loads((root/'data/processed/feature_sets.json').read_text(encoding='utf-8'))
    x=pd.read_csv(root/'data/processed/development/X_B.csv').astype({k:v for k,v in spec['dtypes'].items()})
    if sha(root/candidate['model_path'])!=candidate['model_sha256']:raise ValueError('Modele final modifie')
    model=joblib.load(root/candidate['model_path']);prob=positive_probability(model,x[candidate['config']['features']])
    return {'status':'passed','manifest_files_verified':checked,'development_rows':len(y),'development_groups':controls.group_id.nunique(),
            'external_oof_files':external_count,'external_fold_metrics_verified':external_count*5*len(names),
            'pooled_metrics_verified':external_count*len(names),'internal_oof_files_verified':internal_count,
            'candidate_selection_recomputed':True,'candidate_probability_contract_rows':len(prob),
            'initial_artifacts_verified':len(initial['artifacts']),'historical_files_present_verified':historical_present,
            'historical_files_excluded_proofs_only':historical_absent,
            'test_data_present':False if context else 'not inspected; project mode','test_data_read':False,
            'holdout_hashes_are_supplied_proofs_only':bool(context),'fits_executed':0}

if __name__=='__main__':print(json.dumps(audit_bundle(Path(__file__).resolve().parents[1]),ensure_ascii=False,indent=2))
