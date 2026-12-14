import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from eda_supplement import grouped_bootstrap_difference

def test_cluster_bootstrap_known_contrast_and_reproducibility():
    x=pd.Series([1,1,1,3,3,3,1,1,1,3,3,3],dtype='Float64')
    y=pd.Series([0,0,0,1,1,1,0,0,0,1,1,1],dtype='Int8')
    g=pd.Series(['a']*3+['b']*3+['c']*3+['d']*3)
    result=grouped_bootstrap_difference(x,y,g,repetitions=200)
    assert result['difference']==result['lower_95']==result['upper_95']==2
    assert result==grouped_bootstrap_difference(x,y,g,repetitions=200)
    # Répéter chaque copie sans créer de nouveau groupe ne multiplie pas la preuve.
    repeated=grouped_bootstrap_difference(x.repeat(2).reset_index(drop=True),y.repeat(2).reset_index(drop=True),g.repeat(2).reset_index(drop=True),repetitions=200)
    assert result==repeated

def test_bootstrap_missing_values_not_changed():
    x=pd.Series([1,pd.NA,2,3,4,3],dtype='Float64');before=x.copy()
    result=grouped_bootstrap_difference(x,pd.Series([0,0,0,1,1,1]),pd.Series(['a']*3+['b']*3),repetitions=50)
    assert result['difference']==pytest.approx(10/3-1.5)
    pd.testing.assert_series_equal(x,before)

@pytest.mark.integration
@pytest.mark.development_only
def test_real_development_folds_variants_and_supplement(monkeypatch):
    from development_protocol import frozen_folds,feature_variants,cv_indices
    from merge_datasets import load_development
    original=pd.read_csv
    def guard(path,*args,**kwargs):
        assert not any(p in Path(path).parts for p in ['final_test','raw','intermediate'])
        assert Path(path).name not in ['humanforyou_merged.csv','split_assignments.csv']
        return original(path,*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',guard)
    a,b,y,c=load_development(ROOT);folds=frozen_folds(ROOT);variants=feature_variants(a,b)
    assert len(folds)==3528 and folds.group_id.nunique()==1176
    for train,val in cv_indices(folds):
        assert set(c.iloc[train].group_id).isdisjoint(c.iloc[val].group_id)
        assert len(val)%3==0 and int(y.iloc[val].sum())==114
        assert abs(y.iloc[val].mean()-y.mean())<.001
        for columns in variants.values():assert b[columns].iloc[val].index.equals(y.iloc[val].index)
    for name in ['long_days_ratio_rates','attendance_role_satisfaction']:
        table=pd.read_csv(ROOT/f'results/metrics/corrections/{name}.csv')
        assert np.allclose(table.departure_pct,100*table.departures.astype(float)/table.n)
    summary=pd.read_csv(ROOT/'results/metrics/corrections/cluster_bootstrap.csv')
    assert summary.finite_repetitions.eq(2000).all()
