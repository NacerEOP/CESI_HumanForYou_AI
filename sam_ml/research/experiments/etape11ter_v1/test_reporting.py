"""Recalcul et bootstrap sur cas fictifs ; aucun nouvel ajustement."""
import numpy as np
import pandas as pd
import pytest
from test_preparation import no_real_data
from report_campaign import fast_scores,bootstrap_pair
from run_campaign import score

def test_fast_scores_match_reference_including_undefined_precision():
    y=np.array([0,0,1,1])
    for p,t in [(np.array([.1,.7,.4,.8]),.5),(np.array([.1,.1,.1,.1]),.5)]:
        expected=score(y,p,t)
        for key,value in fast_scores(y,p,p>=t).items():assert np.isclose(value,expected[key],equal_nan=True),key

def test_identical_pair_bootstrap_has_zero_differences_and_no_false_certification():
    g=np.repeat(np.arange(120),3);y=g%2;p=np.where(y,.8,.2)
    f=pd.DataFrame({'group_id':g.astype(str),'fold':g%5+1,'y_true':y,'p_yes':p,'y_pred':y})
    personal=pd.DataFrame({'gender':np.where(g%3==0,'Female','Male'),
        'age_band':np.where(g%4<2,'30-39','40-49'),'marital_status':np.where(g%7<3,'Single','Married')})
    ci,fair,support,accepted=bootstrap_pair(f,f,personal,repeats=20)
    assert np.allclose(ci.lower,0,equal_nan=True) and np.allclose(ci.upper,0,equal_nan=True)
    assert fair.valid.eq(20).all() and not accepted
    assert all(s['eligible'] for s in support)

def test_error_masks_keep_missing_as_separate_category():
    from explain_campaign import category_mask
    s=pd.Series([1,pd.NA,2],dtype='Int8')
    assert category_mask(s,1).tolist()==[True,False,False]
    assert category_mask(s,None).tolist()==[False,True,False]
