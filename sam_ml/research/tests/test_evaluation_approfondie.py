import sys,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_curve,precision_recall_curve,average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from calibration_analysis import probability_metrics,reliability_bins,fold_prior
from threshold_analysis import decision_metrics,threshold_table,capacity_bounds
from grouped_evaluation import group_draws,bootstrap_values,inner_splits,nested_group_subset
from fairness_analysis import align_personal,fairness_table,fairness_contrasts
from evaluation_approfondie import independent_metrics,DeepEvaluation

def test_confusion_known_and_metrics():
    m=decision_metrics([0,0,0,1,1],[0,1,0,1,0])
    assert [m[k] for k in ['tn','fp','fn','tp']]==[2,1,1,1]
    assert m['precision']==m['recall']==m['f1']==.5
    assert m['specificity']==pytest.approx(2/3)
    assert m['balanced_accuracy']==pytest.approx((.5+2/3)/2)

def test_undefined_and_constant_probabilities():
    m=decision_metrics([0,1],[0,0]);assert np.isnan(m['precision']) and m['recall']==0
    f=pd.DataFrame({'y_true':[0,1],'y_pred':[0,0],'p_yes':[.2,.2]})
    m=independent_metrics(f);assert m['precision']==0 and not m['precision_denominator_nonzero']
    assert m['roc_auc']==.5 and m['average_precision']==.5
    f['y_true']=0;m=independent_metrics(f);assert np.isnan(m['roc_auc']) and np.isnan(m['average_precision'])

def test_brier_logloss_known():
    m=probability_metrics([0,1],[.2,.8])
    assert m['brier']==pytest.approx(.04)
    assert m['log_loss']==pytest.approx(-np.log(.8))
    m=probability_metrics([1,0],[0,1]);assert np.isfinite(m['log_loss'])
    assert m['log_loss']==pytest.approx(-np.log(np.finfo(float).eps))
    assert m['brier']==1

@pytest.mark.parametrize('p',[[np.nan,.5],[-.1,.5],[1.1,.5],[np.inf,.5],[.2]])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):probability_metrics([0,1],p)

def test_prior_uses_complement_and_reliability_endpoints():
    p=fold_prior([0,0,1,1],[1,1,2,2]);assert np.array_equal(p,[1,1,0,0])
    t=reliability_bins([0,1,1],[0,.5,1]);assert t['count'].sum()==3 and t.iloc[-1]['count']==1
    assert t.loc[t['count'].eq(0),'mean_probability'].isna().all()

def test_curves_ties_and_ap_not_trapezoid():
    y=[1,0,1,0];p=[.8,.8,.6,.1]
    fpr,tpr,thr=roc_curve(y,p);assert fpr[0]==tpr[0]==0 and fpr[-1]==tpr[-1]==1
    precision,recall,thr=precision_recall_curve(y,p)
    assert len(precision)==len(thr)+1 and precision[-1]==1 and recall[-1]==0
    ap=-np.sum(np.diff(recall)*precision[:-1])
    assert ap==pytest.approx(average_precision_score(y,p))
    assert not np.isclose(ap,-np.trapezoid(precision,recall))

def test_threshold_exact_comparator_and_capacity_ties():
    t=threshold_table([1,0,1,0],[.9,.8,.8,.1],[.8,.81]).set_index('threshold')
    assert t.loc[.8,'alerts']==3 and t.loc[.81,'alerts']==1
    b=capacity_bounds([1,0,1,0],[.9,.8,.8,.1],.5)
    assert b['quota']==2 and b['ties_at_cutoff']==2
    assert b['tp_min']==1 and b['tp_max']==2 and b['tp_expected_random_ties']==1.5
    assert b['selected_with_all_ties']==3
    constant=capacity_bounds([1,0,1,0],[.5]*4,.25)
    assert constant['ties_at_cutoff']==4 and constant['tp_expected_random_ties']==.5

@pytest.mark.parametrize('fraction',[0,-.1,1.1,np.nan])
def test_bad_capacity(fraction):
    with pytest.raises(ValueError):capacity_bounds([0,1],[.1,.8],fraction)

def test_group_bootstrap_complete_reproducible_and_paired():
    g=np.repeat(np.arange(10),3);a=group_draws(g,20);b=group_draws(g,20)
    assert all(np.array_equal(x,y) for x,y in zip(a,b))
    for ix in a:
        counts=np.bincount(ix,minlength=len(g)).reshape(-1,3)
        assert np.all(counts==counts[:,[0]])
    f=pd.DataFrame({'y_true':np.repeat(np.arange(10)%2,3),'y_pred':np.zeros(30,dtype=int),'p_yes':np.linspace(0,1,30)})
    values=bootstrap_values(f,a);assert np.allclose((values-values).fillna(0),0)
    assert values['f1'].eq(0).all()
    perfect=f.copy();perfect['y_pred']=perfect.y_true;perfect['p_yes']=perfect.y_true.astype(float)
    better=bootstrap_values(perfect,a)
    assert (better['f1']-values['f1'])[better.recall.notna()].eq(1).all()

def fixture_groups():
    groups=np.repeat(np.arange(40),3);y=np.repeat(np.arange(40)%2,3)
    train=np.flatnonzero(groups<30);val=np.flatnonzero(groups>=30)
    return y,groups,train,val

def test_inner_splits_grouped_no_fit_and_nested_subsets():
    y,g,tr,va=fixture_groups();seen=[]
    for a,b in inner_splits(y,g,tr,va):
        assert not set(g[a])&set(g[b]);assert not set(g[a])&set(g[va])
        assert set(a)|set(b)==set(tr);seen.extend(b)
    assert sorted(seen)==list(tr)
    small=nested_group_subset(y,g,tr,.25);big=nested_group_subset(y,g,tr,.5)
    assert set(small)<=set(big)<=set(tr)
    assert pd.Series(g[small]).value_counts().eq(3).all()
    assert np.array_equal(small,nested_group_subset(y,g,tr,.25))

def test_outer_group_overlap_rejected():
    y,g,tr,va=fixture_groups()
    with pytest.raises(ValueError):inner_splits(y,g,np.r_[tr,va[0]],va[1:])

def personal_fixture():
    ids=pd.Series([str(i) for i in range(12)],dtype='string');groups=pd.Series(np.repeat(['a','b','c','d'],3),dtype='string')
    controls=pd.DataFrame({'employee_id':ids,'group_id':groups})
    personal=pd.DataFrame({'employee_id':ids,'gender':np.repeat(['Male','Female','Male','Female'],3),
                           'marital_status':['Single']*12,'age':[28]*6+[45]*6})
    return controls,personal

def test_personal_alignment_restore_order_and_reject_ids():
    c,p=personal_fixture();a=align_personal(p.sample(frac=1,random_state=2),c)
    assert a.employee_id.equals(c.employee_id) and a.group_id.equals(c.group_id)
    with pytest.raises(ValueError):align_personal(p.iloc[:-1],c)
    p.loc[0,'employee_id']=p.loc[1,'employee_id']
    with pytest.raises(ValueError):align_personal(p,c)

def test_fairness_small_groups_suppressed_and_misalignment():
    c,p=personal_fixture();a=align_personal(p,c)
    f=c.assign(y_true=np.repeat([0,1,0,1],3),y_pred=0,p_yes=.1)
    result=fairness_table(f,a,repeats=5)
    assert not result.eligible.any() and 'recall' not in result
    assert fairness_contrasts(f,a,group_draws(f.group_id,5)).empty
    with pytest.raises(ValueError):fairness_table(f.iloc[::-1],a)

def test_publication_policy_ignores_private_and_historical_paths():
    paths=['data/intermediate/employee_attendance_features.csv','results/metrics/audit/groupes_profils_audit.csv',
           'results/metrics/badgeages/exemples_reels_journaliers.csv','results/metrics/evaluation_private/anything.csv',
           'models/modelisation_initiale_private/decision_tree_A_fold1.joblib','docs/sources/enonce_cesi_transmis.txt']
    result=subprocess.run(['git','check-ignore','--no-index',*paths],cwd=ROOT,capture_output=True,text=True)
    assert result.returncode==0 and set(result.stdout.splitlines())==set(paths)

@pytest.mark.integration
@pytest.mark.development_only
def test_real_evaluation_independent_recalculation_and_guard(monkeypatch):
    original=pd.read_csv
    def guarded(path,*args,**kwargs):
        p=Path(path)
        assert not set(p.parts)&{'raw','intermediate','final_test'}
        assert p.name not in {'humanforyou_merged.csv','split_assignments.csv'}
        return original(path,*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',guarded)
    e=DeepEvaluation(ROOT);e.verify();e.check_integrity()
    assert e.audit['divergences']==0 and e.audit['validation_metrics_recalculated']==735
    gb=e.pooled.set_index('candidate').loc['B_gradient_boosting']
    assert [gb[k] for k in ['tn','fp','fn','tp']]==[2843,115,437,133]
    f=e.oof['B_gradient_boosting']
    t=threshold_table(f.y_true,f.p_yes,[.5,.3,.2]).set_index('threshold')
    assert t.loc[.3,'tp']==223 and t.loc[.3,'fp']==347
    assert t.loc[.2,'tp']==288 and t.loc[.2,'fp']==550
    assert probability_metrics(e.y,fold_prior(e.y,e.folds.validation_fold))['brier']==pytest.approx(.13546,abs=1e-5)
    expected={'A_logistic':.12807,'A_gradient_boosting':.12698,'C_logistic':.12217,'B_gradient_boosting':.12305,'D_random_forest':.11953}
    for key,value in expected.items():assert e.pooled.set_index('candidate').loc[key,'brier']==pytest.approx(value,abs=1e-5)
    aligned=align_personal(original(ROOT/'data/processed/development/cv/personal_audit_only.csv',dtype={'employee_id':'string'}),e.controls)
    assert aligned.employee_id.equals(f.employee_id)
    result=e.prepare_nested();assert len(result)==15 and result.shared_groups.eq(0).all()
    # Les intervalles et contrastes reels sont produits par le notebook, sans fit supplementaire ici.
