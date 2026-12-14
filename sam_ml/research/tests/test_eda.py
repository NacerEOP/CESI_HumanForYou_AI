"""Calculs statistiques indépendants et barrière de lecture du test final."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from eda_analysis import quantitative_stats,departure_rates,holm_adjust,grouped_categorical_test,rate_heatmap_arrays,DevelopmentEDA


def test_descriptive_statistics_known_values_and_no_mutation():
    values=pd.Series([1,2,2,5,pd.NA],dtype='Float64')
    original=values.copy()
    result=quantitative_stats(values)
    assert result['n']==4 and result['manquants']==1
    assert result['moyenne']==2.5 and result['mediane']==2
    assert result['variance_ddof1']==3 and result['ecart_type_ddof1']==pytest.approx(np.sqrt(3))
    assert result['Q1']==1.75 and result['Q3']==2.75 and result['IQR']==1
    assert json.loads(result['mode_apercu'])==[2.]
    pd.testing.assert_series_equal(values,original)


def test_rates_denominator_is_category_not_all_departures():
    x=pd.Series(['A','A','B','B','B',pd.NA],dtype='string')
    y=pd.Series([1,0,1,0,0,1],dtype='Int8')
    g=pd.Series(['1','2','3','4','5','6'],dtype='string')
    result=departure_rates(x,y,g).set_index('categorie')
    assert result.loc['A','taux_depart_pct']==50
    assert result.loc['B','taux_depart_pct']==pytest.approx(100/3)
    assert result.loc['<Manquant>','taux_depart_pct']==100
    assert result.effectif.sum()==6 and result.departs.sum()==3


def test_holm_hand_calculation_keeps_original_order():
    p=[.03,.001,.04]
    adjusted=holm_adjust(p)
    assert np.allclose(adjusted,[.06,.003,.06])
    assert (adjusted>=p).all()


def coherent_category_sample():
    # 2x2 = [[20,10],[10,20]], un groupe distinct par observation.
    x=pd.Series(['A']*30+['B']*30,dtype='string')
    y=pd.Series([0]*20+[1]*10+[0]*10+[1]*20,dtype='Int8')
    groups=pd.Series([str(i) for i in range(60)],dtype='string')
    return x,y,groups


def test_chi2_and_cramer_known_contingency_no_naive_tripling():
    x,y,g=coherent_category_sample()
    first,table=grouped_categorical_test(x,y,g)
    assert first['test_realise'] and first['attendu_min']==15
    assert first['chi2']==pytest.approx(20/3)
    assert first['V_Cramer']==pytest.approx(1/3)
    x3=x.repeat(3).reset_index(drop=True); y3=y.repeat(3).reset_index(drop=True); g3=g.repeat(3).reset_index(drop=True)
    repeated,_=grouped_categorical_test(x3,y3,g3)
    assert repeated['groupes_utilises']==60
    assert repeated['p_brut']==pytest.approx(first['p_brut'])


def test_sparse_contingency_not_tested():
    x=pd.Series(['A','A','B','B'],dtype='string')
    y=pd.Series([0,1,0,1],dtype='Int8')
    result,_=grouped_categorical_test(x,y,pd.Series(['1','2','3','4']))
    assert not result['test_realise'] and np.isnan(result['p_brut']) and np.isnan(result['V_Cramer'])


def test_mixed_missing_clone_is_excluded_not_imputed():
    x,y,g=coherent_category_sample()
    x=x.repeat(3).reset_index(drop=True);y=y.repeat(3).reset_index(drop=True);g=g.repeat(3).reset_index(drop=True)
    x.iloc[0]=pd.NA
    result,_=grouped_categorical_test(x,y,g)
    assert result['groupes_utilises']==59 and result['groupes_exclus_manquants_ou_divergents']==1
    assert pd.isna(x.iloc[0])


def test_heatmap_arrays_float_and_unknown_cell_not_zero():
    table=pd.DataFrame({'satisfaction':['1','1','2'],'evolution':['0','1','0'],
                        'taux_depart_pct':pd.Series([25,50,0],dtype='Float64'),'effectif':[4,2,5],
                        'groupes_distincts':[4,2,5],'petit_effectif_descriptif':[True]*3})
    rates,annotations=rate_heatmap_arrays(table)
    assert rates.to_numpy().dtype.kind=='f'
    assert pd.isna(rates.loc['2','1']) and rates.loc['2','0']==0
    assert 'n=4' in annotations.loc['1','0']


def test_eda_constructor_does_not_read_test_raw_or_consolidated(monkeypatch):
    original=pd.read_csv
    def guarded(path,*args,**kwargs):
        text=Path(path).as_posix()
        assert '/final_test/' not in text and '/raw/' not in text and '/intermediate/' not in text and not text.endswith('humanforyou_merged.csv')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(pd,'read_csv',guarded)
    eda=DevelopmentEDA(ROOT)
    assert len(eda.x)==len(eda.y)==len(eda.controls)==3528
    assert eda.group.nunique()==1176
    assert eda.summary['test_data_read_for_analysis'] is False


def test_catalog_covers_all_figures_with_five_actual_comments():
    path=ROOT/'results/metrics/eda/catalogue_figures.json'
    if not path.is_file():pytest.skip('Exécuter le notebook avant le contrôle des sorties')
    catalog=json.loads(path.read_text(encoding='utf-8'))
    assert len(catalog)==len({item['id'] for item in catalog})
    assert {Path(item['image']).name for item in catalog}=={p.name for p in (ROOT/'results/figures/eda').glob('*.png')}
    for item in catalog:
        assert all(isinstance(item[key],str) and len(item[key])>20 for key in ['represente','observation','hypothese','limites','utilite'])


def test_exported_rates_match_counts_and_cannot_overflow_int8():
    for name in ['taux_depart_categories','multi_taux_presence_satisfaction','multi_satisfaction_evolution']:
        table=pd.read_csv(ROOT/'results/metrics/eda'/f'{name}.csv')
        expected=table.departs.astype(float).div(table.effectif).mul(100)
        assert np.allclose(table.taux_depart_pct,expected)
        assert table.taux_depart_pct.between(0,100).all()
    # Cas réel : 80 départs sur 273, et non le résultat d'un produit en Int8.
    assert expected.notna().all()


def test_notebook_has_real_paragraphs_below_every_figure():
    import nbformat
    notebook=nbformat.read(ROOT/'notebooks/05_EDA_HumanForYou.ipynb',as_version=4)
    comments=[o.get('data',{}).get('text/markdown','') for c in notebook.cells for o in c.get('outputs',[])]
    comments=[m for m in comments if 'Ce que le graphique représente' in m]
    assert len(comments)==57
    assert all('\n\n2.' in m and '\\n' not in m for m in comments)
