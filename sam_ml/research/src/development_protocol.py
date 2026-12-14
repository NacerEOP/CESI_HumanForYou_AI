"""Folds communs, sélections expérimentales et prétraitements non ajustés."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler, FunctionTransformer

from merge_datasets import ROOT, digest, locked_csv, load_development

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

def make_folds(y, controls):
    if len(y)!=len(controls) or not y.index.equals(controls.index):raise ValueError('Index y/groupes non alignés')
    split=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    validation_fold=np.full(len(y),-1,dtype=int)
    for fold,(_,validation) in enumerate(split.split(np.zeros((len(y),1)),y.to_numpy(dtype=int),controls.group_id),1):
        if (validation_fold[validation]!=-1).any():raise ValueError('Observation validée plusieurs fois')
        validation_fold[validation]=fold
    result=controls.copy();result['validation_fold']=validation_fold
    check_folds(result,y)
    return result

def check_folds(folds,y):
    if not folds.index.equals(y.index) or not folds.employee_id.is_unique:raise ValueError('Clés/index folds invalides')
    if set(folds.validation_fold)!={1,2,3,4,5}:raise ValueError('Cinq folds attendus')
    checks=folds.groupby('group_id').validation_fold.agg(['size','nunique'])
    if not checks['size'].eq(3).all() or not checks['nunique'].eq(1).all():raise ValueError('Groupe incomplet ou partagé')
    for fold in range(1,6):
        mask=folds.validation_fold.eq(fold)
        if set(folds.loc[mask,'group_id'])&set(folds.loc[~mask,'group_id']):raise ValueError('Fuite de groupes')
        if set(y[mask])!={0,1} or set(y[~mask])!={0,1}:raise ValueError('Classe absente d’un fold')
        if abs(y[mask].mean()-y.mean())>.02:raise ValueError('Écart de proportion >2 points : protocole à examiner')

def frozen_folds(root=ROOT):
    a,b,y,controls=load_development(root)
    folder=Path(root)/'data/processed/development/cv'
    lock=folder/'manifest.json';path=folder/'fold_assignments.csv'
    policy={'splitter':'StratifiedGroupKFold','n_splits':5,'shuffle':True,'random_state':42,
            'split_manifest_sha256':digest(Path(root)/'data/processed/split_manifest.json')}
    if lock.exists():
        manifest=json.loads(lock.read_text(encoding='utf-8'))
        if manifest['policy']!=policy or digest(path)!=manifest['sha256']:raise ValueError('Folds figés modifiés')
        result=pd.read_csv(path,dtype={'employee_id':'string','group_id':'string','validation_fold':'int64'})
        if not result[controls.columns].equals(controls):raise ValueError('Ordre des salariés des folds différent')
        check_folds(result,y)
        return result
    if path.exists():raise ValueError('Folds sans manifeste : ne pas remplacer')
    result=make_folds(y,controls)
    sha=locked_csv(path,result)
    lock.write_text(json.dumps({'policy':policy,'sha256':sha},indent=2)+'\n',encoding='utf-8')
    return result

def cv_indices(folds):
    """Même liste positionnelle pour A, B, C, D et E, jamais un nouveau tirage."""
    return [(np.flatnonzero(folds.validation_fold.ne(k)),np.flatnonzero(folds.validation_fold.eq(k))) for k in range(1,6)]

def feature_variants(a,b):
    baseline=[c for c in a if c not in CONSTANTS|set(PERSONAL)]
    badges=[c for c in b if c not in a and c not in CONSTANTS]
    choices={'A':baseline,'B':baseline+badges,'C':baseline+['AverageDailyHours'],
             'D':baseline+COMPACT,'E':COMPACT.copy(),
             'D_coverage':baseline+COMPACT+['ValidDaysCount'],
             'D_arrival':baseline+COMPACT+['AverageArrivalTime'],
             'D_coverage_arrival':baseline+COMPACT+['ValidDaysCount','AverageArrivalTime'],
             'C_median_alternative':baseline+['MedianDailyHours']}
    for name,columns in choices.items():
        if len(columns)!=len(set(columns)) or not set(columns)<=set(b):raise ValueError('Sélection invalide : '+name)
        if set(columns)&(CONSTANTS|set(PERSONAL)|{'employee_id','group_id','partition','attrition'}):raise ValueError('Variable interdite')
    return choices

def string_categories(values):
    # Convention déterministe, sans statistique apprise : codes connus en texte,
    # véritables NA conservés pour l’imputeur de chaque pli.
    frame=pd.DataFrame(values).astype('string').astype(object)
    return frame.where(pd.notna(frame),np.nan).to_numpy()

def missing_flags(values):
    return pd.DataFrame(values).isna().to_numpy(dtype=float)

def make_preprocessor(frame, *, family='linear', ordinal_strategy='mode', indicators=False, scaler='standard'):
    """Retourne un objet neuf NON ajusté ; l’appelant le fit dans son pli seulement."""
    if family not in {'linear','tree'} or ordinal_strategy not in {'mode','explicit'} or scaler not in {'standard','robust'}:
        raise ValueError('Option de prétraitement inconnue')
    forbidden={c.lower() for c in CONSTANTS|set(PERSONAL)|{'employee_id','employeeid','group_id','groupid','partition','attrition'}}
    if any(c.lower() in forbidden for c in frame):raise ValueError('Utiliser une sélection professionnelle')
    nominal=[c for c in frame if str(frame[c].dtype)=='string']
    ordinal=[c for c in frame if c in ORDINAL]
    quantitative=[c for c in frame if c not in nominal+ordinal]
    transforms=[]
    def numeric_pipeline(strategy):
        imputer=(OrdinalModeImputer if strategy=='most_frequent' else NonEmptyMedianImputer)
        steps=[('imputer',imputer(strategy=strategy,keep_empty_features=True))]
        if strategy=='most_frequent':steps.insert(0,('domain',OrdinalDomainValidator()))
        if family=='linear':steps.append(('scaler',StandardScaler() if scaler=='standard' else RobustScaler()))
        return Pipeline(steps)
    if quantitative:transforms.append(('quantitative',numeric_pipeline('median'),quantitative))
    if ordinal:
        if ordinal_strategy=='mode':transforms.append(('ordinal',numeric_pipeline('most_frequent'),ordinal))
        else:
            transforms.append(('ordinal',Pipeline([
                ('domain',OrdinalDomainValidator()),
                ('strings',FunctionTransformer(string_categories,feature_names_out='one-to-one')),
                ('imputer',SimpleImputer(strategy='constant',fill_value='Non renseigne',keep_empty_features=True)),
                ('encoder',OneHotEncoder(categories=[[str(x) for x in ORDINAL_DOMAINS[c]]+['Non renseigne'] for c in ordinal],handle_unknown='ignore',sparse_output=False))]),ordinal))
    if nominal:transforms.append(('nominal',Pipeline([
        ('strings',FunctionTransformer(string_categories,feature_names_out='one-to-one')),
        ('imputer',NominalModeImputer(strategy='most_frequent',keep_empty_features=True)),
        ('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),nominal))
    if indicators:
        # features='all' crée un indicateur même si aucun manque n’était présent
        # dans l’apprentissage ; pas d’apprentissage sur la validation.
        transforms.append(('missing_flags',FunctionTransformer(missing_flags,feature_names_out='one-to-one'),list(frame)))
    return ColumnTransformer(transforms,remainder='drop',verbose_feature_names_out=True)

def prepare(root=ROOT):
    a,b,y,controls=load_development(root)
    folds=frozen_folds(root);variants=feature_variants(a,b)
    metrics=Path(root)/'results/metrics/corrections';metrics.mkdir(parents=True,exist_ok=True)
    counts=[]
    for k,(train,val) in enumerate(cv_indices(folds),1):
        counts.append({'fold':k,'train_employees':len(train),'validation_employees':len(val),
                       'validation_groups':controls.iloc[val].group_id.nunique(),'validation_departures':int(y.iloc[val].sum()),
                       'validation_departure_pct':float(100*y.iloc[val].mean()),'shared_groups':0})
    pd.DataFrame(counts).to_csv(metrics/'fold_summary.csv',index=False)
    (metrics/'experimental_features.json').write_text(json.dumps({'selections':variants,
        'personal_excluded':PERSONAL,'constant_excluded':sorted(CONSTANTS),'E_rationale':'Compact mean, variability, long-day ratio; coverage/arrival evaluated separately',
        'all_variants_same_rows_and_folds':True,'not_a_final_selection':True,'preprocessors_fitted_on_real_data':False},indent=2)+'\n',encoding='utf-8')
    personal=controls[['employee_id']].join(b[PERSONAL])
    locked_csv(Path(root)/'data/processed/development/cv/personal_audit_only.csv',personal)
    for name,columns in variants.items():
        frame=b[columns]
        for family in ('linear','tree'):make_preprocessor(frame,family=family)
    return counts,variants

if __name__=='__main__':
    counts,variants=prepare()
    print(pd.DataFrame(counts).to_string(index=False))
    print({name:len(cols) for name,cols in variants.items()})
