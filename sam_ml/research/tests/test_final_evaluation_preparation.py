"""Donnees et modeles fictifs seulement ; aucun CSV du vrai test final."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import pytest
import joblib
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression,SGDClassifier

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import final_evaluation as fe

@pytest.fixture(autouse=True)
def forbid_actual_project_data(monkeypatch):
    original_csv=pd.read_csv;original_bytes=Path.read_bytes
    def check(path):
        if Path(path).resolve().is_relative_to((ROOT/'data').resolve()):pytest.fail('Acces aux vraies donnees interdit dans tests preparatoires')
    def csv(path,*args,**kwargs):check(path);return original_csv(path,*args,**kwargs)
    def data_bytes(path):check(path);return original_bytes(path)
    monkeypatch.setattr(pd,'read_csv',csv);monkeypatch.setattr(Path,'read_bytes',data_bytes)

def fictional_frame(groups=6):
    g=np.repeat(np.arange(groups),3);y=pd.Series(np.repeat(np.arange(groups)%2,3),name='attrition',dtype='Int8')
    a=pd.DataFrame({'income':1000.+300.*np.asarray(y,dtype=float)+np.tile([0,1,2],groups),
                    'department':pd.Series(np.where(g%3==0,'Sales','Research'),dtype='string')})
    b=a.assign(AverageDailyHours=7.+.2*np.asarray(y,dtype=float))
    c=pd.DataFrame({'employee_id':pd.Series([str(i) for i in range(len(g))],dtype='string'),'group_id':pd.Series(g.astype(str),dtype='string')})
    d=pd.DataFrame({'employee_id':pd.Series(['dev-1','dev-2','dev-3'],dtype='string'),'group_id':pd.Series(['dev-group']*3,dtype='string')})
    spec={'A':list(a),'B':list(b),'dtypes':{'income':'float64','department':'string','AverageDailyHours':'float64'}}
    return a,b,y,c,d,spec

def fictional_pipeline(frame,y):
    numeric=[c for c in frame if c!='department']
    pre=ColumnTransformer([('numeric',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),
                           ('category',OneHotEncoder(handle_unknown='ignore'),['department'])])
    return Pipeline([('preprocess',pre),('model',LogisticRegression(random_state=42,max_iter=200))]).fit(frame,y)

@pytest.fixture
def fictional_project(tmp_path):
    root=tmp_path/'fictional';root.mkdir();a,b,y,c,d,spec=fictional_frame()
    protocol=root/fe.PROTOCOL_PATH;protocol.parent.mkdir();protocol.write_text('Synthetic protocol, no real observations.\n')
    models={}
    for role,frame,t in [('A',a,.23557583879360103),('C',b,.17777829345748677)]:
        folder=root/'models/fake';folder.mkdir(parents=True,exist_ok=True)
        modelpath=folder/(role+'.joblib');joblib.dump(fictional_pipeline(frame,y),modelpath)
        manifest={'config':{'features':list(frame),'config_id':'fictional_'+role},'threshold':t,
                  'model_path':modelpath.relative_to(root).as_posix(),'model_sha256':fe.digest(modelpath)}
        mp=folder/(role+'.json');fe.dump(mp,manifest)
        models[role]={'features':list(frame),'threshold':t,'config_id':'fictional_'+role,'model_path':manifest['model_path'],
                      'model_sha256':manifest['model_sha256'],'manifest_path':mp.relative_to(root).as_posix(),'manifest_sha256':fe.digest(mp)}
    folder=root/'data/processed/final_test';folder.mkdir(parents=True)
    paths={}
    for name,frame in [('X_A',a),('X_B',b),('y',y.to_frame()),('controls',c)]:
        p=folder/(name+'.csv');frame.to_csv(p,index=False);paths[name]=p.relative_to(root).as_posix()
    dev=root/'data/processed/development/ids.csv';dev.parent.mkdir();d.to_csv(dev,index=False)
    specpath=root/'data/processed/feature_sets.json';fe.dump(specpath,spec)
    inputs={p:fe.digest(root/p) for p in [*paths.values(),dev.relative_to(root).as_posix(),specpath.relative_to(root).as_posix()]}
    policy={'models':models,'source_sha256':{},'input_sha256':inputs,'feature_sets_path':specpath.relative_to(root).as_posix(),
            'partition_paths':paths,'development_controls_path':dev.relative_to(root).as_posix(),
            'expected_rows':len(y),'expected_groups':c.group_id.nunique(),'environment':{'python':sys.version.split()[0],'packages':{}},
            'naive_references':{'development_rows':4,'development_positives':1,'majority_class':0,'positive_prevalence':.25},
            'bootstrap':{'repeats':12,'seed':42}}
    fe.dump(root/fe.LOCK_PATH,policy)
    authdir=root/'authorizations_private';authdir.mkdir();authpath=authdir/'fictional.json'
    auth={'approved':True,'audit_validated':True,'scope':'evaluate_frozen_final_test_once','authorized_by':'fictitious unit test',
          'user_instruction':'Synthetic fixtures only; no production authorization.','audit_reference':'fictional audit',
          'approved_at':'2026-12-08T00:00:00+02:00','evaluation_id':'synthetic_run',
          'protocol_sha256':fe.digest(protocol),'lock_sha256':fe.digest(root/fe.LOCK_PATH),'executor_sha256':fe.digest(fe.__file__)}
    fe.dump(authpath,auth)
    return root,policy,authpath,(a,b,y,c,d,spec)

def test_closed_gate_before_any_real_read_or_model_load(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('No dataset or model read permitted')
    monkeypatch.setattr(pd,'read_csv',forbidden);monkeypatch.setattr(joblib,'load',forbidden)
    with pytest.raises(PermissionError):fe.run_final_evaluation(ROOT,None)

@pytest.mark.parametrize('field,value',[('approved',False),('audit_validated',False),('scope','other'),('user_instruction',''),
                                        ('protocol_sha256','0'*64),('lock_sha256','0'*64),('executor_sha256','0'*64)])
def test_authorization_conditions_rejected(fictional_project,field,value):
    root,_,path,_=fictional_project;a=json.loads(path.read_text());a[field]=value;fe.dump(path,a)
    with pytest.raises(PermissionError):fe.require_authorization(root,path)

def test_no_active_authorization_template():
    p=ROOT/'docs/AUTORISATION_TEST_FINAL.template.json'
    assert p.is_file()
    a=json.loads(p.read_text(encoding='utf-8'));assert a['approved'] is False and a['audit_validated'] is False

@pytest.mark.parametrize('method',['fit','fit_transform','partial_fit'])
def test_learning_methods_are_blocked(method):
    a,_,y,_,_,_=fictional_frame();pipe=fictional_pipeline(a,y);sgd=SGDClassifier(random_state=42).fit(np.arange(12).reshape(-1,1),[0,1]*6)
    target=sgd if method=='partial_fit' else pipe if method=='fit' else pipe.named_steps['preprocess']
    before=joblib.hash(pipe)
    with fe.forbid_learning(pipe,sgd):
        with pytest.raises(RuntimeError,match='Apprentissage interdit'):getattr(target,method)(a,y)
    assert joblib.hash(pipe)==before

@pytest.mark.parametrize('kind',['model','manifest','partition','source'])
def test_corrupted_assets_refused_before_joblib_load(fictional_project,monkeypatch,kind):
    root,p,_,_=fictional_project
    if kind=='model':path=root/p['models']['C']['model_path']
    elif kind=='manifest':path=root/p['models']['A']['manifest_path']
    elif kind=='partition':path=root/p['partition_paths']['X_A']
    else:
        path=root/'src/fake.py';path.parent.mkdir();path.write_text('x=1');p['source_sha256']={'src/fake.py':fe.digest(path)}
    path.write_bytes(path.read_bytes()+b'\nchanged')
    monkeypatch.setattr(joblib,'load',lambda *a,**k:pytest.fail('Must not load model after hash mismatch'))
    with pytest.raises(ValueError):fe.verify_assets(root,p)

def test_environment_reference_is_enforced(fictional_project):
    _,p,_,_=fictional_project;p['environment']['python']='0.0.0'
    with pytest.raises(RuntimeError):fe.require_environment(p)
    p['environment']['python']=sys.version.split()[0];p['environment']['packages']={'pytest':'0.0.0'}
    with pytest.raises(RuntimeError):fe.require_environment(p)

@pytest.mark.parametrize('problem',['row_order','group_overlap','repeated_id','incomplete_group','target_missing','A_B_values'])
def test_partition_controls(problem):
    a,b,y,c,d,spec=fictional_frame()
    if problem=='row_order':a=a.iloc[::-1]
    elif problem=='group_overlap':d.loc[0,'group_id']=c.loc[0,'group_id']
    elif problem=='repeated_id':c.loc[0,'employee_id']=c.loc[1,'employee_id']
    elif problem=='incomplete_group':c.loc[0,'group_id']='extra'
    elif problem=='target_missing':y.loc[0]=pd.NA
    else:b.loc[0,'income']+=10
    with pytest.raises(ValueError):fe.validate_partition(a,b,y,c,d,spec,18,6)

def test_valid_partition_and_exact_saved_threshold_unknown_categories():
    a,b,y,c,d,spec=fictional_frame();fe.validate_partition(a,b,y,c,d,spec,18,6)
    pipe=fictional_pipeline(a,y);changed=a.iloc[:3].copy();changed['department']='new_category';changed['income']=np.nan
    p,pred,timing=fe.predict_frozen(pipe,changed,list(a),.23557583879360103)
    assert np.isfinite(p).all() and np.array_equal(pred,(p>=.23557583879360103).astype(int))
    assert timing['rows']==3 and timing['transform_seconds']>=0 and timing['prediction_seconds']>=0

class ReverseProbabilityModel(BaseEstimator):
    def __init__(self):self.classes_=np.array([1,0])
    def predict_proba(self,X):return np.tile([.2,.8],(len(X),1))

class IdentityTransformer(BaseEstimator):
    def transform(self,X):return X

def test_positive_column_and_threshold_equality():
    x=pd.DataFrame({'income':[1.,2.]});p=Pipeline([('preprocess',IdentityTransformer()),('model',ReverseProbabilityModel())])
    prob,pred,_=fe.predict_frozen(p,x,list(x),.2)
    assert np.array_equal(prob,[.2,.2]) and np.array_equal(pred,[1,1])

def test_known_metrics_and_undefined_precision():
    m=fe.scores([0,0,1,1],[0,1,0,1],[.1,.7,.4,.8])
    assert [m[k] for k in ['tn','fp','fn','tp']]==[1,1,1,1]
    assert m['recall']==m['precision']==m['f1']==.5
    assert m['roc_auc']==.75 and m['average_precision']==pytest.approx(5/6)
    assert m['brier']==pytest.approx(.225)
    assert m['log_loss']==pytest.approx(-np.log([.9,.3,.4,.8]).mean())
    m=fe.scores([0,1],[0,0],[.1,.1]);assert np.isnan(m['precision']) and not m['precision_denominator_nonzero']

def test_baselines_cannot_use_test_labels():
    baseline={'development_rows':4,'development_positives':1,'majority_class':0,'positive_prevalence':.25}
    p=fe.naive_references(baseline,5)
    assert p['majority_development'][0].tolist()==[0]*5 and p['prior_development'][0].tolist()==[.25]*5
    assert all(pred.eq(0).all() if isinstance(pred,pd.Series) else (pred==0).all() for _,pred in p.values())

def test_paired_bootstrap_group_integrity_and_reproducibility():
    _,_,y,c,_,_=fictional_frame();prob=np.where(y==1,.8,.2);pred=np.asarray(y,dtype=int)
    from grouped_evaluation import group_draws
    draws=group_draws(c.group_id,20,42)
    for ix in draws:
        counts=np.bincount(ix,minlength=len(c)).reshape(-1,3);assert np.all(counts==counts[:,[0]])
    a=fe.paired_bootstrap(y,{'A':(prob,pred),'C':(prob,pred)},c.group_id,repeats=20)
    b=fe.paired_bootstrap(y,{'A':(prob,pred),'C':(prob,pred)},c.group_id,repeats=20)
    pd.testing.assert_frame_equal(a,b)
    delta=a.query("comparison == 'C_minus_A'");assert delta.lower.dropna().eq(0).all() and delta.upper.dropna().eq(0).all()

def test_fairness_minimum_independent_groups_and_alignment():
    a,b,y,c,d,spec=fictional_frame(60)
    personal=c[['employee_id']].assign(age=35,gender=np.where(np.repeat(np.arange(60)//2%2,3)==0,'Female','Male'),marital_status='Single')
    aligned=fe.align_personal_optional(personal.sample(frac=1,random_state=42),c)
    result=fe.fairness_final(y,np.asarray(y),c,aligned)
    assert result.loc[result.attribute.eq('gender'),'eligible'].all()
    small=c[['employee_id']].assign(age=35,gender=np.where(np.repeat(np.arange(60)<29,3),'Female','Male'),marital_status='Single')
    f=fe.fairness_final(y,np.asarray(y),c,fe.align_personal_optional(small,c))
    female=f.loc[f.attribute.eq('gender')&f.category.eq('Female')].iloc[0]
    assert female.groups==29 and not female.eligible and np.isnan(female.recall)
    assert female.reason=='fewer_than_30_groups'
    one_class=personal.copy();one_class['gender']=np.where(np.repeat(np.arange(60)%2,3)==0,'Female','Male')
    nd=fe.fairness_final(y,np.asarray(y),c,fe.align_personal_optional(one_class,c))
    assert nd.loc[nd.attribute.eq('gender'),'reason'].eq('fewer_than_10_groups_per_class').all()
    with pytest.raises(ValueError):fe.align_personal_optional(personal.iloc[:-1],c)
    unavailable=fe.fairness_final(y,np.asarray(y),c,None);assert unavailable.recall.isna().all()
    partial=fe.align_personal_optional(personal[['employee_id','gender']],c)
    results=fe.fairness_final(y,np.asarray(y),c,partial)
    assert results.loc[results.attribute.eq('gender'),'eligible'].all()
    assert results.loc[~results.attribute.eq('gender'),'reason'].eq('attribute_unavailable').all()

def test_privacy_output_paths_and_columns(tmp_path):
    frame=pd.DataFrame({'employee_id':['fictional'],'p_yes':[.2]})
    with pytest.raises(ValueError):fe.private_csv(frame,tmp_path/'public.csv',tmp_path)
    with pytest.raises(ValueError):fe.aggregate_csv(frame,tmp_path/'results/metrics/test_final_private/table.csv',tmp_path)
    target=tmp_path/'results/metrics/test_final_private/run/individual.csv';fe.private_csv(frame,target,tmp_path)
    assert target.is_file()

def test_synthetic_end_to_end_no_real_holdout(fictional_project):
    root,_,authorization,_=fictional_project
    result=fe.run_final_evaluation(root,authorization)
    assert result['status']=='complete' and result['fits_executed']==0 and not result['thresholds_changed']
    out=root/result['private_output'];assert (out/'resources.csv').is_file() and (out/'fairness.csv').is_file()
    assert pd.read_csv(out/'metrics.csv').model.tolist()==['A','C','majority_development','prior_development']
    with pytest.raises(FileExistsError):fe.run_final_evaluation(root,authorization)
