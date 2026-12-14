"""Contrats du chargeur, séparation groupée et apprentissage des seuls prétraitements fictifs."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import merge_datasets as merging
import development_protocol as protocol

def toy():
    n=120
    controls=pd.DataFrame({'employee_id':pd.Series([str(i) for i in range(n)],dtype='string'),
                           'group_id':pd.Series([f'g{i//3:03}' for i in range(n)],dtype='string')})
    y=pd.Series([(i//3)%2 for i in range(n)],dtype='Int8',name='attrition')
    a=pd.DataFrame({'monthly_income':pd.Series(np.arange(n)+100,dtype='Float64')})
    b=a.assign(AverageDailyHours=pd.Series([8.]*n,dtype='Float64'))
    return a,b,y,controls

def toy_frozen(root):
    folder=root/'data/processed';folder.mkdir(parents=True)
    a,b,y,ids=toy()
    spec={'A':list(a),'B':list(b),'dtypes':{c:str(b[c].dtype) for c in b},'target':'attrition','target_dtype':'Int8','mapping':{'No':0,'Yes':1}}
    (folder/'feature_sets.json').write_text(json.dumps(spec),encoding='utf-8')
    hashes={'feature_sets.json':merging.digest(folder/'feature_sets.json')}
    for name,frame in [('X_A.csv',a),('X_B.csv',b),('y.csv',y.to_frame()),('ids_and_groups.csv',ids)]:
        hashes['development/'+name]=merging.locked_csv(folder/'development'/name,frame)
    (folder/'split_manifest.json').write_text(json.dumps({'artifacts':hashes}),encoding='utf-8')
    return folder

def test_schema_checksum_checked_before_json_parsing(tmp_path):
    folder=toy_frozen(tmp_path)
    (folder/'feature_sets.json').write_text('INVALID JSON',encoding='utf-8')
    with pytest.raises(ValueError,match='feature_sets.json'):merging.load_development(tmp_path)

@pytest.mark.parametrize('name',['X_A.csv','X_B.csv','y.csv','ids_and_groups.csv'])
def test_every_matrix_hash_is_checked(tmp_path,name):
    folder=toy_frozen(tmp_path)
    path=folder/'development'/name
    path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='modifi'):merging.load_development(tmp_path)

def test_loader_portable_root_and_only_development_reads(tmp_path,monkeypatch):
    toy_frozen(tmp_path)
    moved=tmp_path/'another operating system'/'project';moved.parent.mkdir()
    moved.mkdir(exist_ok=True)
    if not (moved/'data').exists():shutil.move(str(tmp_path/'data'),str(moved/'data'))
    original=pd.read_csv
    def guard(path,*args,**kwargs):
        assert 'development' in Path(path).parts and 'final_test' not in Path(path).parts
        return original(path,*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',guard)
    a,b,y,ids=merging.load_development(moved)
    assert len(ids)==120
    pd.testing.assert_frame_equal(a,b[list(a)])

@pytest.mark.parametrize('problem',['length','index','duplicate_id','missing_id','missing_group','target_unknown','target_missing','target_conflict','forbidden','mismatch','incomplete_group'])
def test_semantic_checks_reject_invalid_data(problem):
    a,b,y,c=toy()
    if problem=='length':a=a.iloc[:-1]
    elif problem=='index':b.index=b.index+1
    elif problem=='duplicate_id':c.loc[1,'employee_id']=c.loc[0,'employee_id']
    elif problem=='missing_id':c.loc[1,'employee_id']=pd.NA
    elif problem=='missing_group':c.loc[1,'group_id']=pd.NA
    elif problem=='target_unknown':y.iloc[0]=2
    elif problem=='target_missing':y.iloc[0]=pd.NA
    elif problem=='target_conflict':y.iloc[0]=1
    elif problem=='forbidden':b['attrition']=y
    elif problem=='mismatch':b.iloc[0,0]=0
    elif problem=='incomplete_group':c.loc[0,'group_id']='orphan'
    with pytest.raises(ValueError):merging.validate_development_tables(a,b,y,c)

def test_group_folds_complete_disjoint_stratified_reproducible():
    _,_,y,c=toy();first=protocol.make_folds(y,c);again=protocol.make_folds(y,c)
    pd.testing.assert_frame_equal(first,again)
    assert first.groupby('group_id').validation_fold.nunique().eq(1).all()
    validated=[]
    for train,val in protocol.cv_indices(first):
        assert set(c.iloc[train].group_id).isdisjoint(c.iloc[val].group_id)
        assert set(y.iloc[val])=={0,1} and y.iloc[val].mean()==.5
        validated.extend(val)
    assert sorted(validated)==list(range(len(y)))

def test_frozen_folds_reused_without_redraw(tmp_path,monkeypatch):
    toy_frozen(tmp_path);first=protocol.frozen_folds(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('No redraw')
    monkeypatch.setattr(protocol,'make_folds',forbidden)
    pd.testing.assert_frame_equal(first,protocol.frozen_folds(tmp_path))
    path=tmp_path/'data/processed/development/cv/fold_assignments.csv'
    path.write_bytes(path.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='fig'):protocol.frozen_folds(tmp_path)

def test_variants_exclude_personal_constant_ids_and_share_fold_positions():
    a,b,y,c=toy()
    for col in protocol.PERSONAL:a[col]=1
    for col in protocol.CONSTANTS:a[col]=1
    for col in set(protocol.COMPACT+['ValidDaysCount','AverageArrivalTime','MedianDailyHours']):b[col]=1
    for col in a:b[col]=a[col]
    variants=protocol.feature_variants(a,b);folds=protocol.make_folds(y,c)
    for cols in variants.values():
        frame=b[cols]
        assert not set(cols)&(protocol.CONSTANTS|set(protocol.PERSONAL))
        for train,val in protocol.cv_indices(folds):assert frame.iloc[val].index.equals(y.iloc[val].index)

def pipeline_sample():
    return pd.DataFrame({'monthly_income':pd.Series([10,20,None],dtype='Float64'),
        'job_satisfaction':pd.Series([1,4,None],dtype='Int64'),'job_role':pd.Series(['A','B',None],dtype='string')})

@pytest.mark.parametrize('family',['linear','tree'])
@pytest.mark.parametrize('strategy',['mode','explicit'])
@pytest.mark.parametrize('indicators',[False,True])
def test_preprocessors_unknown_categories_and_train_only_fit(family,strategy,indicators):
    train=pipeline_sample();validation=pd.DataFrame({'monthly_income':pd.Series([9999,None],dtype='Float64'),
        'job_satisfaction':pd.Series([2,None],dtype='Int64'),'job_role':pd.Series(['UNSEEN',None],dtype='string')})
    prep=protocol.make_preprocessor(train,family=family,ordinal_strategy=strategy,indicators=indicators)
    with pytest.raises(NotFittedError):check_is_fitted(prep)
    prep.fit(train) # Jeu fictif seulement.
    statistics=prep.named_transformers_['quantitative'].named_steps['imputer'].statistics_.copy()
    assert statistics.tolist()==[15.]
    transformed=prep.transform(validation)
    assert np.isfinite(transformed).all() and transformed.shape[0]==2
    assert np.array_equal(statistics,prep.named_transformers_['quantitative'].named_steps['imputer'].statistics_)
    ordinal=prep.named_transformers_['ordinal']
    if strategy=='mode':assert ordinal.named_steps['imputer'].statistics_[0] in [1,4]
    if family=='tree':assert 'scaler' not in prep.named_transformers_['quantitative'].named_steps
    else:assert prep.named_transformers_['quantitative'].named_steps['scaler'].mean_[0]==15.

def test_unknown_column_order_is_rejected(tmp_path):
    folder=toy_frozen(tmp_path)
    b=pd.read_csv(folder/'development/X_B.csv')
    b=b[list(reversed(b.columns))]
    path=folder/'development/X_B.csv';b.to_csv(path,index=False)
    lock=json.loads((folder/'split_manifest.json').read_text())
    lock['artifacts']['development/X_B.csv']=merging.digest(path)
    (folder/'split_manifest.json').write_text(json.dumps(lock))
    with pytest.raises(ValueError,match='Schéma'):merging.load_development(tmp_path)

def test_fully_missing_ordinal_train_does_not_invent_zero():
    train=pipeline_sample();train['job_satisfaction']=pd.Series([pd.NA]*3,dtype='Int64')
    with pytest.raises(ValueError,match='entièrement manquante'):
        protocol.make_preprocessor(train,family='tree').fit(train)
    transformed=protocol.make_preprocessor(train,family='tree',ordinal_strategy='explicit').fit_transform(train)
    assert np.isfinite(transformed).all()
