"""Usines sans fit ; CatBoost reste un import optionnel hors venv principal."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier,HistGradientBoostingClassifier
from advanced_features import AdvancedProfessionalFeatures,NativeFrameAdapter,ADDED,NOMINAL

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from development_protocol import make_preprocessor

class DerivedOrdinalDomain(TransformerMixin,BaseEstimator):
    def fit(self,X,y=None):
        self.transform(X)
        if X.isna().all().any():raise ValueError('Note derivee totalement inconnue dans train')
        return self
    def transform(self,X):
        if list(X)!=['satisfaction_min'] or not X.satisfaction_min.dropna().isin([1,2,3,4]).all():
            raise ValueError('Note derivee hors domaine')
        return X.astype(float)

def make_candidate(raw,config):
    engine=config['algorithm'];dataset=config['dataset']
    if engine=='calibrated_gradient_boosting':raise ValueError('Calibration : orchestration OOF obligatoire, pas de fit direct')
    if engine=='catboost':
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:raise RuntimeError('CatBoost exige le futur environnement isole verifie') from exc
        return Pipeline([('native',NativeFrameAdapter('catboost')),
            ('model',CatBoostClassifier(**config['params'],cat_features=[c for c in NOMINAL if c in raw]))])
    if engine=='hist_gradient_boosting':
        return Pipeline([('native',NativeFrameAdapter('hist')),
                         ('model',HistGradientBoostingClassifier(**config['params']))])
    if engine!='gradient_boosting':raise ValueError('Algorithme absent du protocole')
    schema=raw.copy();steps=[]
    if dataset in ['F','G']:
        for c in ADDED:schema[c]=pd.Series(np.nan,index=schema.index,dtype=float)
        steps.append(('features',AdvancedProfessionalFeatures(min_groups=10)))
        other=[c for c in schema if c!='satisfaction_min']
        pre=ColumnTransformer([
            ('original_and_counts',make_preprocessor(schema[other],family='tree'),other),
            ('derived_ordinal',Pipeline([('domain',DerivedOrdinalDomain()),
                ('mode',SimpleImputer(strategy='most_frequent',keep_empty_features=True))]),['satisfaction_min'])])
    else:pre=make_preprocessor(schema,family='tree')
    return Pipeline(steps+[('preprocess',pre),('model',GradientBoostingClassifier(**config['params']))])
