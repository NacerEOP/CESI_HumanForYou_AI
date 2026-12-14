import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.utils.class_weight import compute_sample_weight
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from model_optimization import configuration_grid,make_optimized_pipeline,fit_training_pipeline,probabilities_without_fit,all_scores
from model_selection import academic_threshold,choose_configuration,class_balance
from nested_validation import inner_search,NestedOptimization
from grouped_evaluation import inner_splits
from fairness_analysis import align_personal

def toy():
    g=np.repeat(np.arange(40),3);y=pd.Series(np.repeat(np.arange(40)%2,3))
    frame=pd.DataFrame({'monthly_income':2000.+500.*y+np.tile([0,1,2],40),'department':np.where(g%3==0,'Sales','Research')})
    frame['department']=frame.department.astype('string')
    frame.loc[0,'monthly_income']=np.nan
    controls=pd.DataFrame({'employee_id':pd.Series([str(i) for i in range(len(g))],dtype='string'),
                           'group_id':pd.Series(g.astype(str),dtype='string')})
    personal=controls.assign(gender=np.where(g%2==0,'Female','Male'),marital_status='Single',age=35,age_band='30-39')
    return frame,y,controls,personal

def test_grid_budget_and_prespecified_pairs():
    grid=configuration_grid();assert len(grid)==24 and len({c['config_id'] for c in grid})==24
    assert pd.Series([c['model'] for c in grid]).value_counts().to_dict()=={'logistic':12,'gradient_boosting':6,'random_forest':4,'decision_tree':2}
    for v in ['A','C']:
        lr=[c for c in grid if c['variant']==v and c['model']=='logistic']
        assert {c['params']['C'] for c in lr}=={.01,.1,1.,10.}
        assert {c['params']['l1_ratio'] for c in lr}=={0.,1.}
    assert 24*3*5+8*5+24*5+2==522

@pytest.mark.parametrize('config',configuration_grid(),ids=lambda c:c['config_id'])
def test_all_24_pipeline_configurations_on_fictional_data(config):
    x,y,_,_=toy();pipe,meta=fit_training_pipeline(x.iloc[:90],y.iloc[:90],config)
    p,_=probabilities_without_fit(pipe,x.iloc[90:]);assert p.shape==(30,) and np.isfinite(p).all()
    assert ((p>=0)&(p<=1)).all() and set(pipe.classes_)=={0,1}
    assert meta['fresh_pipeline'] and meta['preprocessing_train_only_verified']
    assert meta['warnings_count']==0
    prep=pipe.named_steps['preprocess'];quant=prep.named_transformers_['quantitative']
    assert quant.named_steps['imputer'].statistics_[0]==pytest.approx(x.iloc[:90].monthly_income.median())
    changed=x.iloc[90:].copy();changed['department']='PreviouslyUnseen';changed['monthly_income']=np.nan
    p,_=probabilities_without_fit(pipe,changed);assert np.isfinite(p).all()

def test_weights_formula_and_transmission_to_gradient_boosting(monkeypatch):
    import model_optimization as mo
    x,y,_,_=toy();y.iloc[:60]=0
    weights,values=class_balance(y)
    assert np.allclose(values,compute_sample_weight('balanced',y)) and values.sum()==pytest.approx(len(y))
    captured={};original=mo.make_optimized_pipeline
    def factory(frame,config):
        pipe=original(frame,config);fit=pipe.fit
        def wrapped(X,target,**kwargs):
            captured.update(kwargs);captured['target']=np.asarray(target).copy()
            return fit(X,target,**kwargs)
        pipe.fit=wrapped;return pipe
    monkeypatch.setattr(mo,'make_optimized_pipeline',factory)
    config=next(c for c in configuration_grid() if c['model']=='gradient_boosting' and c['weight_policy']=='balanced')
    pipe,meta=mo.fit_training_pipeline(x,y,config)
    assert np.array_equal(captured['target'],y) and np.allclose(captured['model__sample_weight'],values)
    assert meta['class1_weight']==weights[1] and meta['sample_weight_passed']

def test_new_pipeline_and_reject_forbidden_predictors():
    x,_,_,_=toy();c=configuration_grid()[0]
    assert make_optimized_pipeline(x,c) is not make_optimized_pipeline(x,c)
    with pytest.raises(ValueError):make_optimized_pipeline(x.assign(attrition=0),c)

def test_threshold_exact_and_tie_break_deterministic():
    # Deux seuils ont F1=2/3 : prendre le plus grand, 0.9.
    choice=academic_threshold([1,0,0,1],[.9,.8,.7,.6])
    assert choice['threshold']==.9 and choice['internal_oof_f1_max']==pytest.approx(2/3)
    assert academic_threshold([0,1],[.5,.5])['threshold']==.5
    with pytest.raises(ValueError):academic_threshold([0,0],[.2,.3])

def selection_fixture():
    return pd.DataFrame([{'config_id':'C','model':'logistic','variant':'C','features_before':22,'ap_mean':.4,'brier':.12},
                         {'config_id':'A','model':'decision_tree','variant':'A','features_before':21,'ap_mean':.398,'brier':.13},
                         {'config_id':'bad','model':'logistic','variant':'A','features_before':21,'ap_mean':.3,'brier':.1}]).assign(
        ap_std=.02,fair_recall_gap=.1,fair_fpr_gap=.01,f1_at_selected_threshold=.4,recall_at_selected_threshold=.5,precision_at_selected_threshold=.3)

def test_configuration_selection_rules_stable_and_filters():
    f=selection_fixture()
    assert choose_configuration(f)['config_id']=='A'
    assert choose_configuration(f.sample(frac=1,random_state=4))['config_id']=='A'
    assert choose_configuration(f,variant='C')['config_id']=='C'
    f.loc[f.config_id.eq('A'),'ap_mean']=.394
    assert choose_configuration(f)['config_id']=='C'

def test_external_labels_cannot_affect_inner_hyperparameters_or_threshold():
    data,y,controls,personal=toy();groups=controls.group_id.astype(int).to_numpy()
    train=np.flatnonzero(groups<30);validation=np.flatnonzero(groups>=30)
    configs=[c for c in configuration_grid() if c['variant']=='A' and c['model']=='logistic'][:2]
    configs=[{**c,'features':list(data)} for c in configs]
    splits=inner_splits(y,controls.group_id,train,validation)
    a,_,_=inner_search(data,y,controls,personal,train,splits,configs,'fictional',lambda row:None)
    changed=y.copy();changed.iloc[validation]=1-changed.iloc[validation]
    b,_,_=inner_search(data,changed,controls,personal,train,splits,configs,'fictional',lambda row:None)
    ca,cb=choose_configuration(a),choose_configuration(b)
    assert ca['config_id']==cb['config_id'] and ca['threshold']==cb['threshold']
    assert np.allclose(a[['ap_mean','brier','threshold']],b[['ap_mean','brier','threshold']])

def test_archive_policy_excludes_global_data_history_and_secrets():
    from build_optimization_archive import eligible
    for path in ['data/raw/general_data.csv','data/intermediate/employee_attendance_features.csv',
                 'data/processed/final_test/X_A.csv','data/processed/humanforyou_merged.csv','data/processed/split_assignments.csv',
                 '.git/objects/pack/anything.pack','.env','src/.env.local','private.key','.venv/anything.py',
                 'results/metrics/audit/individuals.csv','docs/sources/enonce.txt']:
        assert not eligible(path),path

def test_archive_policy_keeps_development_and_audit_evidence():
    from build_optimization_archive import eligible
    for path in ['data/processed/development/X_A.csv','data/processed/development/cv/personal_audit_only.csv',
                 'data/processed/feature_sets.json','src/nested_validation.py','tests/test_model_optimization.py',
                 'models/optimisation_private/candidate.joblib','docs/CANDIDAT_FINAL_MANIFEST.json',
                 'results/metrics/optimisation_private/external_oof/selected_all.csv','notebooks/09_Optimisation_Modeles.ipynb']:
        assert eligible(path),path

def test_saved_candidate_uses_registered_threshold_not_native_predict(tmp_path):
    import joblib,hashlib
    from sklearn.dummy import DummyClassifier
    from predict_candidate import predict_candidate
    x=pd.DataFrame({'monthly_income':[1.,2.,3.,4.,5.]})
    model=DummyClassifier(strategy='prior').fit(x,[0,0,0,0,1])
    path=tmp_path/'candidate.joblib';joblib.dump(model,path)
    manifest={'config':{'features':list(x)},'threshold':.1,'model_path':'candidate.joblib','model_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    mpath=tmp_path/'manifest.json';mpath.write_text(json.dumps(manifest))
    result=predict_candidate(x,mpath,root=tmp_path)
    assert result.y_pred.eq(1).all() and (model.predict(x)==0).all()
    manifest['model_sha256']='0'*64;mpath.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):predict_candidate(x,mpath,root=tmp_path)

@pytest.mark.integration
@pytest.mark.development_only
def test_real_nested_campaign_integrity_and_recalculation(monkeypatch):
    from nested_validation import METRICS
    from model_evaluation import binary_metrics
    from calibration_analysis import probability_metrics
    original=pd.read_csv
    def guard(path,*args,**kwargs):
        p=Path(path);assert not set(p.parts)&{'raw','intermediate','final_test'}
        assert p.name not in {'humanforyou_merged.csv','split_assignments.csv'}
        return original(path,*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',guard)
    e=NestedOptimization(ROOT);e.run();assert e.cache_reused
    original_manifest=json.loads((ROOT/'results/metrics/modelisation_initiale_private/completed_manifest.json').read_text(encoding='utf-8'))
    assert e.before==original_manifest['fingerprint']['protected_inputs']
    e.assert_history();e.preregister()
    summary=e.summary;assert summary['configurations']==24 and 521<=summary['fits']<=522 and summary['warnings_count']==0
    logs=pd.read_csv(e.metrics/'fit_log.csv')
    assert logs.scope.str.startswith('outer_').sum()==360
    assert logs.scope.eq('external_refit').sum()==40 and logs.scope.eq('final_selection').sum()==120
    assert logs.fresh_pipeline.all() and logs.preprocessing_train_only_verified.all()
    weighted=logs.class1_weight.ne(1)
    assert np.allclose(logs.loc[weighted,'class1_weight'],logs.loc[weighted,'train_rows']/(2*logs.loc[weighted,'train_positives']))
    pooled=pd.read_csv(e.metrics/'external_oof_metrics.csv').set_index('procedure')
    folds=pd.read_csv(e.metrics/'external_fold_results.csv')
    for path in (e.private/'external_oof').glob('*.csv'):
        f=pd.read_csv(path,dtype={'employee_id':'string','group_id':'string'})
        assert f[['employee_id','group_id']].equals(e.controls) and np.array_equal(f.y_true,e.y)
        assert np.array_equal(f.fold,e.folds.validation_fold) and f.employee_id.is_unique
        assert f.groupby('group_id').fold.nunique().eq(1).all()
        assert np.array_equal(f.y_pred,(f.p_yes>=f.threshold).astype(int))
        m={**binary_metrics(f.y_true,f.y_pred,f.p_yes),**probability_metrics(f.y_true,f.p_yes)}
        for key in METRICS:assert pooled.loc[path.stem,key]==pytest.approx(m[key],abs=1e-12)
        for fold,part in f.groupby('fold'):
            expected=folds.loc[folds.procedure.eq(path.stem)&folds.outer_fold.eq(fold)].iloc[0]
            m={**binary_metrics(part.y_true,part.y_pred,part.p_yes),**probability_metrics(part.y_true,part.p_yes)}
            for key in METRICS:assert expected['validation_'+key]==pytest.approx(m[key],abs=1e-12)
    final=pd.read_csv(e.metrics/'final_selection_results.csv')
    chosen=choose_configuration(final);manifest=json.loads((e.models/'candidate_manifest.json').read_text(encoding='utf-8'))
    assert chosen['config_id']==manifest['config']['config_id'] and chosen['threshold']==pytest.approx(manifest['threshold'])
    # Controle d'absence de cible et variables personnelles dans le candidat sauvegarde.
    import joblib
    model=joblib.load(ROOT/manifest['model_path'])
    assert not set(model.feature_names_in_)&{'age','gender','marital_status','attrition','employee_id','group_id','partition'}
    from predict_candidate import predict_candidate
    contract=predict_candidate(e.b[manifest['config']['features']].iloc[:20],e.models/'candidate_manifest.json',root=ROOT)
    assert contract.shape==(20,2) and np.array_equal(contract.y_pred,(contract.p_yes>=manifest['threshold']).astype(int))
    from audit_optimization_bundle import audit_bundle
    audit=audit_bundle(ROOT)
    assert audit['external_fold_metrics_verified']==495 and audit['pooled_metrics_verified']==99
    assert audit['internal_oof_files_verified']==144 and audit['fits_executed']==0
