"""Nouveaux besoins seulement ; toutes les observations sont fictives."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
import joblib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from advanced_features import AdvancedProfessionalFeatures, NativeFrameAdapter, ADDED
from controls import validate_crossfit_sources,project_budget,accept_candidate,OOFProbabilityCalibrator

@pytest.fixture(autouse=True)
def no_real_data(monkeypatch):
    orig=Path.read_bytes;csv=pd.read_csv
    def check(p):
        if Path(p).resolve().is_relative_to(ROOT/'data'):raise AssertionError('Aucune donnee RH autorisee dans ces tests')
    def read(p):check(p);return orig(p)
    def read_csv(p,*a,**k):check(p);return csv(p,*a,**k)
    monkeypatch.setattr(Path,'read_bytes',read);monkeypatch.setattr(pd,'read_csv',read_csv)

@pytest.fixture
def example():
    g=np.repeat(np.arange(24),3)
    X=pd.DataFrame({'job_role':pd.Series(np.where(g<12,'RoleA','RoleB'),dtype='string'),
      'job_level':(g%2+1).astype(float),'monthly_income':1000.+100.*g,
      'years_at_company':np.full(len(g),4.),'years_with_current_manager':np.full(len(g),2.),
      'environment_satisfaction':np.full(len(g),2.),'job_satisfaction':np.full(len(g),4.),
      'work_life_balance':np.full(len(g),3.),'department':pd.Series(['Research']*len(g),dtype='string')})
    return X,pd.Series(g.astype(str)),pd.Series(g%2)

def test_salary_statistics_train_only_and_fallbacks(example):
    X,g,_=example;fe=AdvancedProfessionalFeatures().fit(X,groups=g)
    before=joblib.hash(fe)
    V=X.iloc[:3].copy();V['monthly_income']=999999.
    out=fe.transform(V)
    assert out.relative_monthly_income.iloc[0]==pytest.approx(999999/1550)
    V['job_role']='UNKNOWN';V['job_level']=5.
    assert fe.transform(V).relative_monthly_income.iloc[0]==pytest.approx(999999/2150)
    assert joblib.hash(fe)==before

def test_formulae_and_nonresponse_before_imputation(example):
    X,g,_=example;fe=AdvancedProfessionalFeatures().fit(X,groups=g)
    V=X.iloc[:3].copy()
    V.loc[V.index[0],['environment_satisfaction','job_satisfaction']]=np.nan
    V.loc[V.index[1],'job_satisfaction']=np.nan
    out=fe.transform(V)
    assert np.isnan(out.satisfaction_min.iloc[0]) and np.isnan(out.satisfaction_low_count.iloc[0])
    assert out.survey_missing_count.tolist()==[2.,1.,0.]
    assert out.satisfaction_min.iloc[1]==2 and out.satisfaction_low_count.iloc[1]==1
    assert out.manager_tenure_ratio.eq(.5).all()
    assert list(out)==list(X)+ADDED

@pytest.mark.parametrize('tenure,manager',[(0,0),(np.nan,1),(2,3),(2,-1)])
def test_invalid_ratio_is_unknown_not_zero(example,tenure,manager):
    X,g,_=example;fe=AdvancedProfessionalFeatures().fit(X,groups=g)
    V=X.iloc[:1].copy();V['years_at_company']=tenure;V['years_with_current_manager']=manager
    assert np.isnan(fe.transform(V).manager_tenure_ratio.iloc[0])

@pytest.mark.parametrize('problem',['no_groups','shuffled_groups','incomplete_groups','contradiction'])
def test_support_is_independent_and_aligned(example,problem):
    X,g,_=example
    if problem=='no_groups':g=None
    elif problem=='shuffled_groups':g=g.iloc[::-1]
    elif problem=='incomplete_groups':g=g.copy();g.iloc[0]='other'
    else:X=X.copy();X.loc[0,'monthly_income']+=1
    with pytest.raises(ValueError):AdvancedProfessionalFeatures().fit(X,groups=g)

@pytest.mark.parametrize('problem',['personal','target','missing_column','type','invalid_rating','invalid_income','infinity'])
def test_schema_business_domains(example,problem):
    X,g,_=example;fe=AdvancedProfessionalFeatures().fit(X,groups=g);V=X.copy()
    if problem=='personal':V['gender']='Female'
    elif problem=='target':V['attrition']=1
    elif problem=='missing_column':V=V.drop(columns='department')
    elif problem=='type':V['monthly_income']='not a salary'
    elif problem=='invalid_rating':V.loc[0,'job_satisfaction']=5
    elif problem=='invalid_income':V.loc[0,'monthly_income']=0
    else:V.loc[0,'monthly_income']=np.inf
    with pytest.raises(ValueError):fe.transform(V)

def test_nominal_vocabulary_train_only_and_catboost_strings(example):
    X,_,_=example
    h=NativeFrameAdapter('hist').fit(X);c=NativeFrameAdapter('catboost').fit(X)
    V=X.iloc[:2].copy();V['department']=pd.Series(['NEW',pd.NA],dtype='string')
    assert h.transform(V).department.isna().all()
    assert c.transform(V).department.tolist()==['NEW','__HFY_MISSING__']
    assert clone(h).get_params()==h.get_params()

def test_cardinality_limit_and_sentinel_collision(example):
    X,_,_=example
    with pytest.raises(ValueError):NativeFrameAdapter('hist',max_bins=1).fit(X)
    X=X.copy();X.loc[0,'department']='__HFY_MISSING__'
    with pytest.raises(ValueError):NativeFrameAdapter('catboost').fit(X)

def test_native_hist_unknown_categories_missing_values_no_early_stopping(example):
    X,_,y=example
    pipe=Pipeline([('frame',NativeFrameAdapter('hist')),
      ('model',HistGradientBoostingClassifier(max_iter=3,max_depth=2,max_leaf_nodes=7,
        min_samples_leaf=12,categorical_features='from_dtype',early_stopping=False,random_state=42))])
    pipe.fit(X,y)
    V=X.iloc[:4].copy();V['job_role']='NEW';V['monthly_income']=np.nan
    before=joblib.hash(pipe);p=pipe.predict_proba(V)
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
    assert pipe.named_steps['model'].is_categorical_.sum()==2
    assert pipe.named_steps['model'].do_early_stopping_ is False
    assert joblib.hash(pipe)==before

def test_calibration_oof_provenance_and_external_isolation():
    assert validate_crossfit_sources(['a','b'],['a','b'],['c'],{'a':['b'],'b':['a']})
    for source in [{'a':['a'],'b':['a']},{'a':['c'],'b':['a']},{'a':['b']}]:
        with pytest.raises(ValueError):validate_crossfit_sources(['a','b'],['a','b'],['c'],source)
    with pytest.raises(ValueError):validate_crossfit_sources(['a','b'],['a'],['a'],{'a':['b']})

def test_budget_deduplicates_shared_models():
    b=project_budget()
    assert sum(b.values())==452
    assert sum(v for k,v in b.items() if k not in ['learning_curve_base','full_development_after_adoption_max'])==420

def test_acceptance_needs_credible_gain_and_all_guards():
    reference={'ap_fold_std':.08,'gap_ap':.3}
    candidate=dict(delta_ap_mean=.025,delta_ap_bootstrap_lower=.001,folds_ap_nonnegative=4,
        delta_brier=.004,delta_log_loss=.01,delta_f1=0.,delta_recall=0.,delta_fpr=.01,
        ap_fold_std=.08,gap_ap=.2,fairness_noninferiority_established=True)
    assert accept_candidate(reference,candidate)
    for key,value in [('delta_ap_mean',.019),('delta_ap_bootstrap_lower',-.001),('gap_ap',.31),
                      ('delta_brier',.006),('fairness_noninferiority_established',False),('delta_ap_mean',np.nan)]:
        assert not accept_candidate(reference,{**candidate,key:value})

@pytest.mark.parametrize('method',['sigmoid','isotonic'])
def test_calibration_fictional_probabilities_and_group_minimum(method):
    groups=np.repeat(np.arange(60),3);y=(groups%2).astype(int)
    p=np.where(y==1,.65,.25)
    provenance={g:set(groups)-{g} for g in set(groups)}
    c=OOFProbabilityCalibrator(method).fit(p,y,groups,['external'],provenance)
    before=joblib.hash(c);out=c.predict([0.,.2,.8,1.])
    assert np.isfinite(out).all() and ((out>=0)&(out<=1)).all() and (np.diff(out)>=0).all()
    assert joblib.hash(c)==before
    with pytest.raises(ValueError):OOFProbabilityCalibrator(method).fit(p[:30],y[:30],groups[:30],['external'],provenance)

def test_configuration_factories_do_not_fit(example):
    from candidate_factory import make_candidate
    X,_,_=example
    pipe=make_candidate(X,{'algorithm':'gradient_boosting','dataset':'F','params':{'random_state':42}})
    assert pipe.steps[0][0]=='features' and not hasattr(pipe.named_steps['model'],'estimators_')
    with pytest.raises(ValueError):make_candidate(X,{'algorithm':'calibrated_gradient_boosting','dataset':'C','params':{}})

def test_calibration_acceptance_is_not_claimed_ap_improvement():
    from controls import accept_calibration
    c=dict(delta_ap_mean=0.,delta_roc_auc=0.,delta_ap_bootstrap_lower=0.,delta_brier=-.006,
           delta_brier_bootstrap_upper=-.001,delta_log_loss=-.02,folds_brier_improved=4,secondary_guards_passed=True)
    assert accept_calibration(c)
    assert not accept_calibration({**c,'delta_brier':-.001})
    assert not accept_calibration({**c,'delta_ap_mean':-.01})

def test_learning_subsets_are_nested_grouped_reproducible():
    from controls import count_learning_groups
    groups=np.repeat(np.arange(30),3)
    c=pd.DataFrame({'employee_id':pd.Series(np.arange(90).astype(str),dtype='string'),
                    'group_id':pd.Series(groups.astype(str),dtype='string')})
    y=pd.Series(groups%2)
    folds=c.assign(validation_fold=groups%5+1)
    a,counts=count_learning_groups(folds,c,y)
    b,again=count_learning_groups(folds,c,y)
    pd.testing.assert_frame_equal(a,b);pd.testing.assert_frame_equal(counts,again)
    for outer in range(1,6):
        part=a.loc[a.outer_fold.eq(outer)]
        assert set(part.group_id).isdisjoint(set(c.loc[folds.validation_fold.eq(outer),'group_id']))
        assert (part.in_25<=part.in_50).all() and (part.in_50<=part.in_75).all() and part.in_100.all()
    assert (counts.rows==3*counts.groups).all()
