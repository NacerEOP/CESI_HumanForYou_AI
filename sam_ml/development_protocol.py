"""Frozen pipeline compatibility; no dataset access or training at startup."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

CONSTANTS={'employee_count','over_18','standard_hours','IncompletePunchCount'}
PERSONAL=['gender','marital_status','age']
ORDINAL=['education','job_level','stock_option_level','job_involvement','performance_rating',
         'environment_satisfaction','job_satisfaction','work_life_balance']
COMPACT=['AverageDailyHours','StdDailyHours','LongDaysRatio']
ORDINAL_DOMAINS={c:list(range(1,5)) for c in ORDINAL}
ORDINAL_DOMAINS.update(education=list(range(1,6)),job_level=list(range(1,6)),stock_option_level=list(range(4)))

class NonEmptyMedianImputer(SimpleImputer):
    """Une médiane inconnue ne doit pas devenir silencieusement un faux zéro."""
    def fit(self,X,y=None):
        if pd.DataFrame(X).isna().all(axis=0).any():
            raise ValueError('Quantité entièrement manquante dans l’apprentissage : aucune médiane disponible')
        return super().fit(X,y)

class NominalModeImputer(SimpleImputer):
    """Mode ; si colonne entièrement vide, sentinelle textuelle explicite."""
    def fit(self,X,y=None):
        super().fit(X,y)
        self.empty_columns_=pd.DataFrame(X).isna().all(axis=0).to_numpy()
        self.statistics_=self.statistics_.astype(object)
        self.statistics_[self.empty_columns_]='Non renseigne'
        return self

class OrdinalDomainValidator(TransformerMixin,BaseEstimator):
    """Contrat déterministe sur les niveaux, sans statistique de validation."""
    def fit(self,X,y=None):
        self.feature_names_in_=np.asarray(X.columns,dtype=object)
        self.n_features_in_=len(self.feature_names_in_)
        self.transform(X)
        return self
    def transform(self,X):
        if list(X.columns)!=list(self.feature_names_in_):raise ValueError('Schéma ordinal différent')
        result=X.copy()
        for c in result:
            if not result[c].dropna().isin(ORDINAL_DOMAINS[c]).all():raise ValueError('Niveau ordinal interdit : '+c)
            result[c]=result[c].astype('Int64')
        return result
    def get_feature_names_out(self,input_features=None):
        return self.feature_names_in_.copy()

class OrdinalModeImputer(SimpleImputer):
    """Ne pas laisser SimpleImputer inventer zéro si le pli n’a aucune note."""
    def fit(self,X,y=None):
        if pd.DataFrame(X).isna().all(axis=0).any():
            raise ValueError('Note ordinale entièrement manquante dans l’apprentissage : choisir une catégorie explicite')
        return super().fit(X,y)

def string_categories(values):
    # Convention déterministe, sans statistique apprise : codes connus en texte,
    # véritables NA conservés pour l’imputeur de chaque pli.
    frame=pd.DataFrame(values).astype('string').astype(object)
    return frame.where(pd.notna(frame),np.nan).to_numpy()

def missing_flags(values):
    return pd.DataFrame(values).isna().to_numpy(dtype=float)
