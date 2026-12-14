"""Préparation 11 ter v1 : transformeurs sans accès aux fichiers ni à la cible."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PERSONAL={'age','gender','marital_status','employee_id','group_id','attrition','partition'}
NOMINAL=['business_travel','department','education_field','job_role']
ADDED=['manager_tenure_ratio','relative_monthly_income','satisfaction_min',
       'satisfaction_low_count','survey_missing_count']
RATINGS=['environment_satisfaction','job_satisfaction','work_life_balance']
DOMAINS={**{c:[1,2,3,4] for c in RATINGS+['job_involvement','performance_rating']},
         'education':[1,2,3,4,5],'job_level':[1,2,3,4,5],'stock_option_level':[0,1,2,3]}

def check_frame(X):
    if not isinstance(X,pd.DataFrame) or not X.columns.is_unique or not X.index.is_unique:
        raise ValueError('DataFrame et axes uniques requis')
    if {str(c).lower() for c in X}&PERSONAL:raise ValueError('Identifiant/cible/attribut personnel interdit')
    for c in X:
        if c in NOMINAL:
            if not pd.api.types.is_string_dtype(X[c].dtype):raise ValueError('Categorie textuelle attendue : '+c)
        else:
            if not pd.api.types.is_numeric_dtype(X[c]):raise ValueError('Type numerique attendu : '+c)
            a=X[c].to_numpy(dtype=float,na_value=np.nan)
            if np.isinf(a).any():raise ValueError('Infini interdit')
    for c,domain in DOMAINS.items():
        if c in X and not X[c].dropna().isin(domain).all():raise ValueError('Note/niveau hors domaine')
    if 'monthly_income' in X and X.monthly_income.dropna().le(0).any():raise ValueError('Salaire invalide')
    return X

class AdvancedProfessionalFeatures(TransformerMixin,BaseEstimator):
    """F/G : cinq ajouts. groups = métadonnée de fit, jamais une colonne de X."""
    def __init__(self,min_groups=10):self.min_groups=min_groups
    def fit(self,X,y=None,groups=None):
        check_frame(X)
        required={'job_role','job_level','monthly_income','years_at_company','years_with_current_manager',*RATINGS}
        if not required.issubset(X):raise ValueError('Colonnes FE absentes')
        if not isinstance(groups,pd.Series) or not groups.index.equals(X.index) or groups.isna().any():
            raise ValueError('Groupes de train alignes requis, separes des predicteurs')
        if self.min_groups!=10:raise ValueError('Support minimal preregistre a 10 groupes')
        if not groups.value_counts().eq(3).all():raise ValueError('Familles entieres de trois requises')
        train=X[['job_role','job_level','monthly_income']].copy()
        train['_group']=groups.to_numpy()
        if (train.groupby('_group',dropna=False)[['job_role','job_level','monthly_income']].nunique(dropna=False)>1).any().any():
            raise ValueError('Profil salaire/metier/niveau contradictoire dans un groupe')
        # Une unité par famille : les copies ne gonflent pas le support statistique.
        independent=train.drop_duplicates('_group')
        self.global_median_=float(independent.monthly_income.median())
        if not np.isfinite(self.global_median_) or self.global_median_<=0:raise ValueError('Mediane globale de train inconnue')
        self.medians_={}
        for keys in [('job_role','job_level'),('job_role',),('job_level',)]:
            grouping=list(keys)
            stats=independent.groupby(grouping,dropna=True).monthly_income.agg(['count','median'])
            self.medians_[keys]={key if isinstance(key,tuple) else (key,):float(row['median'])
                for key,row in stats.iterrows() if row['count']>=self.min_groups and row['median']>0}
        self.feature_names_in_=np.asarray(X.columns,dtype=object)
        self.n_features_in_=len(X.columns)
        return self
    def transform(self,X):
        check_frame(X)
        if list(X)!=list(self.feature_names_in_):raise ValueError('Schema FE modifie')
        result=X.copy()
        den=X.years_at_company.to_numpy(dtype=float,na_value=np.nan)
        num=X.years_with_current_manager.to_numpy(dtype=float,na_value=np.nan)
        valid=np.isfinite(den)&np.isfinite(num)&(den>0)&(num>=0)&(num<=den)
        result['manager_tenure_ratio']=np.divide(num,den,out=np.full(len(X),np.nan),where=valid)
        references=[]
        for _,row in X.iterrows():
            reference=self.global_median_
            for keys in [('job_role','job_level'),('job_role',),('job_level',)]:
                key=tuple(row[c] for c in keys)
                if any(pd.isna(x) for x in key):continue
                if key in self.medians_[keys]:reference=self.medians_[keys][key];break
            references.append(reference)
        result['relative_monthly_income']=X.monthly_income.to_numpy(dtype=float,na_value=np.nan)/np.asarray(references)
        satisfaction=X[RATINGS[:2]].astype(float)
        result['satisfaction_min']=satisfaction.min(axis=1,skipna=True)
        # Seulement les deux questions à échelle de satisfaction commune ; NA ≠ note faible.
        count=satisfaction.le(2).sum(axis=1).astype(float)
        count.loc[satisfaction.notna().sum(axis=1).eq(0)]=np.nan
        result['satisfaction_low_count']=count
        result['survey_missing_count']=X[RATINGS].isna().sum(axis=1).astype(float)
        return result
    def get_feature_names_out(self,input_features=None):return np.r_[self.feature_names_in_,ADDED]

class NativeFrameAdapter(TransformerMixin,BaseEstimator):
    """CatBoost : chaînes+sentinelle ; HGB : catégories apprises dans train seulement."""
    def __init__(self,engine='hist',max_bins=255):self.engine=engine;self.max_bins=max_bins
    def fit(self,X,y=None):
        check_frame(X)
        if self.engine not in ['hist','catboost']:raise ValueError('Moteur inconnu')
        self.feature_names_in_=np.asarray(X.columns,dtype=object)
        self.categories_={c:sorted(X[c].dropna().astype(str).unique().tolist()) for c in NOMINAL if c in X}
        if self.engine=='hist' and any(len(v)>self.max_bins for v in self.categories_.values()):
            raise ValueError('Trop de categories pour max_bins')
        if self.engine=='catboost' and any(X[c].dropna().eq('__HFY_MISSING__').any() for c in self.categories_):
            raise ValueError('Collision avec la sentinelle categorielle')
        return self
    def transform(self,X):
        check_frame(X)
        if list(X)!=list(self.feature_names_in_):raise ValueError('Schema natif modifie')
        out=X.copy()
        for c in out:
            if c in self.categories_:
                values=out[c].astype('string')
                if self.engine=='hist':
                    values=values.where(values.isin(self.categories_[c]),pd.NA)
                    out[c]=pd.Categorical(values,categories=self.categories_[c])
                else:out[c]=values.fillna('__HFY_MISSING__').astype(object)
            else:out[c]=out[c].astype(float)
        return out
    def get_feature_names_out(self,input_features=None):return self.feature_names_in_.copy()
