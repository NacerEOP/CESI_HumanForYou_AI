"""Tests des jointures, groupes et verrouillage ; aucune sélection sur test."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import merge_datasets as merging


def test_target_encoding_never_invents_unknown_response():
    target=pd.Series(["No","Yes"],dtype="string")
    assert merging.encode_target(target).tolist()==[0,1]
    for unknown in [pd.NA,"unknown"]:
        with pytest.raises(ValueError): merging.encode_target(pd.Series(["No",unknown],dtype="string"))


def test_key_join_is_independent_of_row_order_and_preserves_missing_match():
    left=pd.DataFrame({"employee_id":pd.Series(["1","2","3"],dtype="string"),"attrition":pd.Series(["No","Yes","No"],dtype="string")})
    right=pd.DataFrame({"employee_id":pd.Series(["3","1","4"],dtype="string"),"score":[30,10,40]})
    result,report,missing=merging.left_join_checked(left,right,"source")
    assert result.employee_id.tolist()==["1","2","3"]
    assert result.score.iloc[0]==10 and result.score.iloc[2]==30 and pd.isna(result.score.iloc[1])
    assert missing==["2"] and report["correspondances_manquantes"]==1
    pd.testing.assert_series_equal(result.attrition,left.attrition)


@pytest.mark.parametrize("ids",[["1","1"],["1",pd.NA],["1",""]])
def test_invalid_keys_block_before_merge(ids):
    with pytest.raises(ValueError): merging.validate_key(pd.DataFrame({"employee_id":pd.Series(ids,dtype="string")}))


def test_column_collision_not_silently_suffixed():
    frame=pd.DataFrame({"employee_id":pd.Series(["1"],dtype="string"),"attrition":pd.Series(["No"],dtype="string")})
    with pytest.raises(ValueError,match="conflit"):
        merging.left_join_checked(frame,frame,"source")


def toy_groups():
    frame=pd.DataFrame({"employee_id":pd.Series([str(i) for i in range(30)],dtype="string"),
                        "signature":[i//3 for i in range(30)]})
    target=pd.Series([(i//3)%2 for i in range(30)],dtype="Int8")
    return merging.create_groups(frame,["signature"]),target


def test_group_signatures_exclude_target_identifier_and_keep_clones():
    groups,_=toy_groups()
    assert groups.group_id.nunique()==10
    assert groups.group_id.iloc[:3].nunique()==1
    frame=pd.DataFrame({"employee_id":pd.Series(["1"],dtype="string"),"attrition":[1]})
    for forbidden in [["employee_id"],["attrition"]]:
        with pytest.raises(ValueError): merging.create_groups(frame,forbidden)


def test_stratified_group_split_is_disjoint_balanced_reproducible():
    groups,target=toy_groups()
    result=merging.split_groups(groups,target)
    again=merging.split_groups(groups,target)
    pd.testing.assert_frame_equal(result,again)
    dev=result[result.partition.eq("development")]
    test=result[result.partition.eq("final_test")]
    assert len(dev)==24 and len(test)==6
    assert set(dev.group_id).isdisjoint(test.group_id)
    assert result.groupby("group_id").partition.nunique().eq(1).all()
    assert target.loc[test.index].sum()==3


def test_group_target_conflict_does_not_create_target_based_subgroups():
    groups,target=toy_groups()
    target.iloc[0]=1
    with pytest.raises(ValueError,match="contradictoires"):
        merging.split_groups(groups,target)


def test_locked_file_cannot_be_overwritten(tmp_path):
    path=tmp_path/"X.csv"
    original=pd.DataFrame({"x":[1,2]})
    merging.locked_csv(path,original)
    with pytest.raises(ValueError,match="figé"):
        merging.locked_csv(path,pd.DataFrame({"x":[1,3]}))
    assert pd.read_csv(path).x.tolist()==[1,2]


def test_frozen_split_reused_without_redraw_and_policy_change_blocked(tmp_path,monkeypatch):
    groups,target=toy_groups()
    policy={"seed":42,"test_fraction":.2}
    first,_=merging.freeze_assignments(tmp_path,groups,target,policy,"dataset-v1")
    def forbidden_redraw(*args,**kwargs): raise AssertionError("Le tirage ne doit pas être relancé")
    monkeypatch.setattr(merging,"split_groups",forbidden_redraw)
    reused,_=merging.freeze_assignments(tmp_path,groups,target,policy,"dataset-v1")
    pd.testing.assert_frame_equal(first,reused)
    with pytest.raises(ValueError,match="figé"):
        merging.freeze_assignments(tmp_path,groups,target,{**policy,"seed":43},"dataset-v1")
    with pytest.raises(ValueError,match="figé"):
        merging.freeze_assignments(tmp_path,groups,target,policy,"dataset-v2")


def test_development_loader_never_reads_test_and_A_B_share_rows(monkeypatch):
    folder=ROOT/"data/processed"
    if not (folder/"split_manifest.json").exists(): pytest.skip("Exécuter la fusion avant le contrôle d'intégration")
    original=pd.read_csv
    def guarded(path,*args,**kwargs):
        if "final_test" in Path(path).parts: raise AssertionError("Lecture du test interdite")
        return original(path,*args,**kwargs)
    monkeypatch.setattr(pd,"read_csv",guarded)
    a,b,y,ids=merging.load_development(ROOT)
    assert len(a)==len(b)==len(y)==len(ids)
    pd.testing.assert_frame_equal(a,b[a.columns])
    assert ids.employee_id.is_unique and y.isin([0,1]).all()
    assert not set(a.columns).intersection({"employee_id","attrition","group_id","partition"})
    assert not set(b.columns).intersection({"employee_id","attrition","group_id","partition"})


def test_private_assignments_cover_all_rows_without_shared_group():
    path=ROOT/"data/processed/split_assignments.csv"
    if not path.exists(): pytest.skip("Exécuter la fusion avant le contrôle d'intégration")
    assignments=pd.read_csv(path,dtype="string")
    assert assignments.employee_id.is_unique and assignments.partition.isin(["development","final_test"]).all()
    assert assignments.groupby("group_id").partition.nunique().eq(1).all()
    assert len(assignments)==4410
    assert assignments.partition.eq("final_test").sum()==882
