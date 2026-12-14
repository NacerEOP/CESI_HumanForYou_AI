"""Compatibilité réelle des moteurs sur cas fictifs et gardes du nouvel orchestrateur."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import joblib
from test_preparation import example,no_real_data
from candidate_factory import make_candidate
from run_campaign import FitLedger,choose,complexity

def test_catboost_binary_native_roundtrip(example,tmp_path):
    X,_,y=example
    proposal=json.loads((Path(__file__).parent/'manifests/proposal.json').read_text(encoding='utf-8'))
    c=next(c for c in proposal['configurations'] if c['algorithm']=='catboost')
    pipe=make_candidate(X,c).fit(X,y)
    V=X.iloc[:4].copy();V['job_role']='Unseen';V['monthly_income']=np.nan
    p=pipe.predict_proba(V);before=joblib.hash(pipe)
    path=tmp_path/'fictional.joblib';joblib.dump(pipe,path);restored=joblib.load(path)
    assert np.array_equal(p,restored.predict_proba(V)) and joblib.hash(pipe)==before
    assert pipe.named_steps['model'].get_all_params()['boosting_type']=='Ordered'

def test_advanced_features_pipeline_routes_groups(example):
    X,g,y=example
    c={'algorithm':'gradient_boosting','dataset':'F','params':{'n_estimators':2,'random_state':42,'max_depth':1}}
    pipe=make_candidate(X,c).fit(X,y,features__groups=g)
    assert np.isfinite(pipe.predict_proba(X)).all()
    assert pipe.named_steps['features'].global_median_==2150.

def test_ledger_counts_failures_rejects_retry_and_existing_log(tmp_path):
    p=tmp_path/'ledger.json';l=FitLedger(p)
    def fail():raise RuntimeError('fictional failure')
    with pytest.raises(RuntimeError):l.fit('once','learning',fail,{})
    assert len(l.events)==1 and l.events[0]['status']=='failed'
    with pytest.raises(ValueError):l.fit('once','learning',lambda:None,{})
    with pytest.raises(FileExistsError):FitLedger(p)

def test_ledger_phase_and_time_limits(tmp_path):
    l=FitLedger(tmp_path/'a.json');l.events=[dict(key=str(i),phase='learning') for i in range(30)]
    with pytest.raises(ValueError):l.fit('new','learning',lambda:None,{})
    l=FitLedger(tmp_path/'b.json',clock_start=-10000.)
    with pytest.raises(ValueError):l.fit('new','core_inner',lambda:None,{})

def test_selection_is_internal_deterministic_with_declared_band():
    rows=[dict(config_id='complex',ap_mean=.5,n_features=22,calibrated=False,complexity=1000,brier=.12,ap_std=.05),
          dict(config_id='simple',ap_mean=.497,n_features=21,calibrated=False,complexity=800,brier=.13,ap_std=.06)]
    assert choose(rows)['config_id']=='simple'
    assert choose(rows[::-1])['config_id']=='simple'
    assert complexity({'params':{'n_estimators':200,'max_depth':2}})==800
