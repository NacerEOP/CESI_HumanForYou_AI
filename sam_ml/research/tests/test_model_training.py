"""Tests fictifs ; intégration des résultats réels sans réentraîner la campagne."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from model_registry import build_initial_pipeline,initial_plan
from model_evaluation import binary_metrics,positive_probability,OOFAccumulator
from development_protocol import make_folds,cv_indices

def toy():
    rng=np.random.default_rng(42);y=pd.Series(np.repeat(np.arange(40)%2,3),dtype='Int8')
    x=pd.DataFrame({'monthly_income':pd.Series(1000.0+100.0*y.astype(float)+rng.normal(0,10,len(y)),dtype='Float64'),
        'job_satisfaction':pd.Series(np.where(y,1,4),dtype='Int64'),
        'job_role':pd.Series(np.where(np.arange(len(y))%2,'A','B'),dtype='string')})
    x.loc[[1,9],'monthly_income']=pd.NA;x.loc[5,'job_satisfaction']=pd.NA
    controls=pd.DataFrame({'employee_id':pd.Series([str(i) for i in range(len(y))],dtype='string'),
        'group_id':pd.Series([str(i//3) for i in range(len(y))],dtype='string')})
    folds=make_folds(y,controls)
    return x,y,controls,folds

@pytest.mark.parametrize('model',['dummy','logistic','decision_tree','random_forest','gradient_boosting'])
def test_toy_pipeline_fit_probabilities_missing_unknown_and_reproducibility(model):
    x,y,controls,folds=toy();train,val=cv_indices(folds)[0]
    pipeline=build_initial_pipeline(x.iloc[train],model);pipeline.fit(x.iloc[train],y.iloc[train].to_numpy(dtype=int))
    changed=x.iloc[val].copy();changed.iloc[0,changed.columns.get_loc('job_role')]='UNKNOWN'
    p=positive_probability(pipeline,changed);pred=pipeline.predict(changed)
    assert p.shape==pred.shape==(len(val),) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    assert set(pred)<={0,1}
    confident=np.abs(p-.5)>1e-10
    assert np.array_equal(pred[confident],(p[confident]>.5).astype(int))
    again=build_initial_pipeline(x.iloc[train],model);again.fit(x.iloc[train],y.iloc[train].to_numpy(dtype=int))
    assert np.allclose(p,positive_probability(again,changed))
    assert np.array_equal(pred,again.predict(changed))
    if model=='dummy':
        assert pipeline.named_steps['model'].strategy=='most_frequent' and (pred==0).all()
    else:assert not set(controls.iloc[train].group_id)&set(controls.iloc[val].group_id)

def test_positive_probability_follows_classes_order_not_fixed_column():
    class Reversed:
        classes_=np.array([1,0])
        def predict_proba(self,x):return np.tile([.8,.2],(len(x),1))
    assert np.allclose(positive_probability(Reversed(),pd.DataFrame({'x':[1,2]})),[.8,.8])

def test_metrics_known_confusion_matrix_and_constant_baseline():
    result=binary_metrics([0,0,1,1],[0,1,0,1],[.1,.7,.4,.8])
    assert result['tp']==result['fp']==result['tn']==result['fn']==1
    assert result['accuracy']==result['precision']==result['recall']==result['f1']==.5
    assert result['roc_auc']==.75 and result['average_precision']==pytest.approx(5/6)
    baseline=binary_metrics([0,0,0,1],[0,0,0,0],[0,0,0,0])
    assert baseline['accuracy']==.75 and baseline['balanced_accuracy']==.5
    assert baseline['f1']==baseline['precision']==baseline['recall']==0
    assert not baseline['precision_denominator_nonzero']
    assert baseline['roc_auc']==.5 and baseline['average_precision']==.25

@pytest.mark.parametrize('y,pred,p',[
    ([0,2],[0,1],[.2,.8]),([0,None],[0,1],[.2,.8]),([0,1],[0,2],[.2,.8]),
    ([0,1],[0,1],[.2,1.1]),([0,1],[0,1],[.2,np.nan]),([0,1],[0],[.2,.8])])
def test_invalid_targets_predictions_or_probabilities_block(y,pred,p):
    with pytest.raises(ValueError):binary_metrics(y,pred,p)

def test_undefined_ranking_metrics_are_not_invented_zero():
    result=binary_metrics([0,0],[0,0],[.1,.2])
    assert np.isnan(result['roc_auc']) and np.isnan(result['average_precision'])
    assert not result['roc_auc_defined'] and not result['average_precision_defined']

def test_oof_exact_coverage_no_duplicate_and_no_group_overlap():
    x,y,controls,folds=toy();oof=OOFAccumulator(y,controls,folds.validation_fold)
    with pytest.raises(ValueError,match='incomplète'):oof.frame()
    for fold,(train,val) in enumerate(cv_indices(folds),1):
        oof.add(train,val,fold,y.iloc[val],y.iloc[val].to_numpy(dtype=float))
        with pytest.raises(ValueError,match='répétée'):oof.add(train,val,fold,y.iloc[val],y.iloc[val].to_numpy(dtype=float))
    result=oof.frame();assert len(result)==len(y) and result.employee_id.is_unique
    train,val=cv_indices(folds)[0]
    broken=controls.copy();broken.loc[val[0],'group_id']=broken.loc[train[0],'group_id']
    bad=OOFAccumulator(y,broken,folds.validation_fold)
    with pytest.raises(ValueError,match='partagés'):bad.add(train,val,1,y.iloc[val],y.iloc[val].to_numpy(dtype=float))

def test_campaign_is_fixed_and_no_resampling_or_weighting():
    choices={name:['monthly_income'] for name in 'ABCDE'};plan=initial_plan(choices)
    assert len(plan)==21 and len({r['experiment_id'] for r in plan})==21
    assert sum(r['model']=='dummy' for r in plan)==1
    assert all(r['seed']==42 and r['folds']==[1,2,3,4,5] and r['class_weight'] is None and r['resampling'] is None for r in plan)

@pytest.mark.integration
@pytest.mark.development_only
def test_real_oof_metrics_partitions_and_protected_test(monkeypatch):
    from merge_datasets import load_development
    from protected_integrity import protected_snapshot
    original=pd.read_csv
    def guard(path,*args,**kwargs):
        p=Path(path)
        assert not any(x in p.parts for x in ['raw','intermediate','final_test'])
        assert p.name not in ['humanforyou_merged.csv','split_assignments.csv']
        return original(path,*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',guard)
    _,_,y,controls=load_development(ROOT)
    from development_protocol import frozen_folds,cv_indices
    folds=frozen_folds(ROOT);private=ROOT/'results/metrics/modelisation_initiale_private'
    if not (private/'completed_manifest.json').exists():pytest.skip('Exécuter le notebook 07 avant ce contrôle réel')
    records=pd.read_csv(ROOT/'results/metrics/modelisation_initiale/fold_results.csv')
    pooled=pd.read_csv(ROOT/'results/metrics/modelisation_initiale/oof_pooled_metrics.csv')
    assert len(records)==105 and records.experiment_id.nunique()==21
    assert records.shared_groups.eq(0).all() and records.preprocessing_train_only_verified.all()
    assert records.preprocessor_unchanged_after_prediction.all()
    for experiment in pooled.itertuples():
        data=pd.read_csv(private/'oof'/(experiment.experiment_id+'.csv'),dtype={'employee_id':'string','group_id':'string'})
        assert len(data)==3528 and data.employee_id.is_unique
        pd.testing.assert_frame_equal(data[['employee_id','group_id']],controls)
        assert np.array_equal(data.fold,folds.validation_fold) and np.array_equal(data.y_true,y)
        confident=data.p_yes.sub(.5).abs().gt(1e-10)
        assert np.array_equal(data.loc[confident,'y_pred'],data.loc[confident,'p_yes'].gt(.5).astype(int))
        assert data.groupby('group_id').fold.nunique().eq(1).all()
        result=binary_metrics(data.y_true,data.y_pred,data.p_yes)
        for name in ['accuracy','balanced_accuracy','precision','recall','f1','roc_auc','average_precision']:
            assert result[name]==pytest.approx(getattr(experiment,name))
        for fold,(train,val) in enumerate(cv_indices(folds),1):
            rows=data.iloc[val];row=records[(records.experiment_id==experiment.experiment_id)&(records.fold==fold)].iloc[0]
            assert len(rows)==row.validation_rows
            assert not set(controls.iloc[train].group_id)&set(rows.group_id)
            assert binary_metrics(rows.y_true,rows.y_pred,rows.p_yes)['f1']==pytest.approx(row.validation_f1)
    before=json.loads((private/'protected_before.json').read_text())
    assert before==protected_snapshot(ROOT)
