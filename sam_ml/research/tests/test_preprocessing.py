"""Tests unitaires fictifs et intégration réelle explicitement distincts."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from development_protocol import make_preprocessor
from preprocess_validation import parameter_hash,assert_training_statistics,CONFIGS
from model_templates import make_model_pipeline,training_sample_weights,METRICS

def sample():
    return pd.DataFrame({'monthly_income':pd.Series([100,200,pd.NA,400],dtype='Float64'),
                         'num_companies_worked':pd.Series([1,2,pd.NA,2],dtype='Int64'),
                         'job_satisfaction':pd.Series([1,4,pd.NA,4],dtype='Int64'),
                         'job_role':pd.Series(['A','B',pd.NA,'A'],dtype='string')},index=[0,1,2,3])

@pytest.mark.parametrize('configuration',list(CONFIGS))
def test_train_only_imputation_scaling_schema_and_validation_mutation(configuration):
    train=sample();original=train.copy(deep=True);config=CONFIGS[configuration]
    prep=make_preprocessor(train,**config).set_output(transform='pandas')
    with pytest.raises(NotFittedError):check_is_fitted(prep)
    prep.fit(train);assert_training_statistics(prep,train,config)
    before=parameter_hash(prep)
    val=train.iloc[[0,2]].copy();val.index=[10,20]
    transformed=prep.transform(val)
    changed=val.copy();changed.loc[10,'monthly_income']=1000000;changed.loc[10,'job_role']='NEW'
    other=prep.transform(changed)
    assert parameter_hash(prep)==before
    assert transformed.index.tolist()==[10,20] and other.shape==transformed.shape
    assert list(other)==list(prep.get_feature_names_out())
    assert np.isfinite(other.to_numpy(dtype=float)).all()
    assert prep.named_transformers_['quantitative'].named_steps['imputer'].statistics_.tolist()==[200.,2.]
    pd.testing.assert_frame_equal(train,original)

@pytest.mark.parametrize('family',['tree','linear'])
def test_all_missing_nominal_keeps_column_and_does_not_invent_numeric_category(family):
    train=sample();train['job_role']=pd.Series([pd.NA]*4,dtype='string')
    prep=make_preprocessor(train,family=family).set_output(transform='pandas');result=prep.fit_transform(train)
    assert 'nominal__job_role_Non renseigne' in result
    assert result['nominal__job_role_Non renseigne'].eq(1).all()
    val=train.iloc[[0]].copy();val.loc[0,'job_role']='NEW'
    transformed=prep.transform(val)
    assert transformed['nominal__job_role_Non renseigne'].eq(0).all()
    assert transformed.shape[1]==result.shape[1]

def test_all_missing_quantitative_fails_instead_of_dropping_or_filling_zero():
    train=sample();train['monthly_income']=pd.Series([pd.NA]*4,dtype='Float64')
    with pytest.raises(ValueError,match='Quantité entièrement manquante'):make_preprocessor(train).fit(train)

def test_explicit_missing_ordinal_is_available_when_train_has_no_missing():
    train=sample();train['job_satisfaction']=pd.Series([1,4,1,4],dtype='Int64')
    prep=make_preprocessor(train,ordinal_strategy='explicit').set_output(transform='pandas');prep.fit(train)
    val=train.iloc[[0]].copy();val.loc[0,'job_satisfaction']=pd.NA
    transformed=prep.transform(val)
    assert transformed['ordinal__job_satisfaction_Non renseigne'].iloc[0]==1
    assert transformed.filter(regex='ordinal__job_satisfaction_[1-4]$').sum(axis=1).iloc[0]==0

@pytest.mark.parametrize('strategy',['mode','explicit'])
def test_invalid_ordinal_notes_block_in_train_and_transform(strategy):
    train=sample();prep=make_preprocessor(train,ordinal_strategy=strategy);prep.fit(train)
    val=train.iloc[[0]].copy();val.loc[0,'job_satisfaction']=5
    with pytest.raises(ValueError,match='Niveau ordinal interdit'):prep.transform(val)
    train.loc[0,'job_satisfaction']=0
    with pytest.raises(ValueError,match='Niveau ordinal interdit'):make_preprocessor(train,ordinal_strategy=strategy).fit(train)

def test_fractional_count_median_is_an_estimate_not_a_rounded_observation():
    train=pd.DataFrame({'num_companies_worked':pd.Series([1,2,pd.NA],dtype='Int64')})
    prep=make_preprocessor(train,family='tree').set_output(transform='pandas');result=prep.fit_transform(train)
    assert result.iloc[2,0]==1.5
    assert train.num_companies_worked.isna().sum()==1

@pytest.mark.parametrize('name',['employee_id','group_id','partition','attrition','age','gender','marital_status','standard_hours'])
def test_forbidden_feature_blocked_before_fitting(name):
    frame=sample();frame[name]=1
    with pytest.raises(ValueError):make_preprocessor(frame)

@pytest.mark.parametrize('model',['dummy','logistic','decision_tree','random_forest','gradient_boosting'])
def test_future_classifiers_and_preprocessors_are_not_fitted(model):
    pipe=make_model_pipeline(sample(),model=model)
    with pytest.raises(NotFittedError):check_is_fitted(pipe.named_steps['model'])
    with pytest.raises(NotFittedError):check_is_fitted(pipe.named_steps['preprocess'])
    assert not hasattr(pipe.named_steps['model'],'classes_')
    if model in ['logistic','random_forest','decision_tree']:
        assert make_model_pipeline(sample(),model=model,class_weight='balanced').named_steps['model'].class_weight=='balanced'
    else:
        with pytest.raises(ValueError):make_model_pipeline(sample(),model=model,class_weight='balanced')

def test_weight_interface_and_metric_contract():
    y=pd.Series([0,0,0,1])
    assert np.allclose(training_sample_weights(y,'balanced'),[2/3,2/3,2/3,2])
    assert set(METRICS)=={'f1','precision','recall','balanced_accuracy','roc_auc','average_precision'}

@pytest.mark.integration
@pytest.mark.development_only
def test_real_fold_reports_and_integrity(monkeypatch):
    from merge_datasets import load_development
    from development_protocol import frozen_folds,cv_indices,feature_variants
    from protected_integrity import protected_snapshot
    original=pd.read_csv
    def guarded(path,*args,**kwargs):
        p=Path(path)
        assert not any(part in p.parts for part in ['raw','intermediate','final_test'])
        assert p.name not in ['humanforyou_merged.csv','split_assignments.csv']
        return original(path,*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',guarded)
    a,b,y,c=load_development(ROOT);folds=frozen_folds(ROOT);variants=feature_variants(a,b)
    m=ROOT/'results/metrics/preprocessing'
    table=pd.read_csv(m/'dimensions_par_fold_variante.csv')
    assert len(table)==9*6*5 and table.nonfinite_after.eq(0).all() and table.shared_groups.eq(0).all()
    assert table.parameter_hash_before_after_validation_equal.all() and table.train_only_statistics_verified.all()
    for fold,(train,val) in enumerate(cv_indices(folds),1):
        rows=table[table.fold.eq(fold)]
        assert rows.train_rows.eq(len(train)).all() and rows.validation_rows.eq(len(val)).all()
        assert set(c.iloc[train].group_id).isdisjoint(c.iloc[val].group_id)
    encoded=pd.read_csv(m/'variables_encodees.csv')
    assert not set(encoded.source_feature)&{'employee_id','group_id','partition','attrition','age','gender','marital_status'}
    for (variant,fold,config),rows in encoded.groupby(['variant','fold','configuration']):
        assert rows.position.tolist()==list(range(len(rows))) and rows.transformed_feature.is_unique
        assert len(rows)==table.query('variant==@variant and fold==@fold and configuration==@config').features_after.iloc[0]
        assert set(rows.source_feature)<=set(variants[variant])
    dictionary=pd.read_csv(m/'dictionnaire_caracteristiques.csv')
    assert len(dictionary)==42 and dictionary.nom_actuel.is_unique
    assert set(dictionary.nom_actuel)==set(b)|{'attrition','employee_id','group_id','partition'}
    before=json.loads((ROOT/'results/metrics/preprocessing_local/protected_before.json').read_text())
    assert before==protected_snapshot(ROOT)
