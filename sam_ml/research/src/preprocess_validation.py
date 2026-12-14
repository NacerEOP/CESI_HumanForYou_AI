"""Validation réelle de prétraitements par fold ; aucun classifieur ajusté."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from sklearn.preprocessing import StandardScaler,RobustScaler,MinMaxScaler
from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

from merge_datasets import ROOT,load_development,digest
from development_protocol import (frozen_folds,cv_indices,feature_variants,make_preprocessor,
                                  ORDINAL,CONSTANTS,PERSONAL,ORDINAL_DOMAINS)
from audit_dictionary import FIELDS
from clean_data import canonical_name
from audit_data import md_table
from model_templates import make_model_pipeline
from protected_integrity import protected_snapshot

CONFIGS={
 'linear_standard_mode':dict(family='linear',ordinal_strategy='mode',indicators=False,scaler='standard'),
 'linear_robust_mode':dict(family='linear',ordinal_strategy='mode',indicators=False,scaler='robust'),
 'tree_mode':dict(family='tree',ordinal_strategy='mode',indicators=False,scaler='standard'),
 'linear_standard_explicit':dict(family='linear',ordinal_strategy='explicit',indicators=False,scaler='standard'),
 'linear_standard_mode_flags':dict(family='linear',ordinal_strategy='mode',indicators=True,scaler='standard'),
 'tree_explicit_flags':dict(family='tree',ordinal_strategy='explicit',indicators=True,scaler='standard')}
COUNT_VARIABLES={'num_companies_worked','total_working_years','training_times_last_year','years_at_company',
                 'years_since_last_promotion','years_with_current_manager','ValidDaysCount','LongDaysCount'}
BADGE_DESCRIPTIONS={
 'AverageDailyHours':('Moyenne des durées journalières de présence valides','h','quantitative continue','[0,24] pour chaque durée valide'),
 'MedianDailyHours':('Médiane des durées journalières valides','h','quantitative continue','[0,24]'),
 'StdDailyHours':('Écart-type quotidien de présence, ddof=1','h','quantitative continue','≥0 ; NA si moins de deux jours valides'),
 'MinDailyHours':('Durée minimale journalière valide','h','quantitative continue','>0, ≤24'),
 'MaxDailyHours':('Durée maximale journalière valide','h','quantitative continue','>0, ≤24'),
 'ValidDaysCount':('Nombre de paires journalières valides','jours','quantitative discrète','Entier 0–261 dans la grille 2015'),
 'IncompletePunchCount':('Journées avec un seul événement','jours','quantitative discrète','Entier ≥0 ; constante 0 dans le développement'),
 'LongDaysCount':('Journées valides de présence strictement >9 h','jours','quantitative discrète','Entier 0–ValidDaysCount'),
 'LongDaysRatio':('LongDaysCount / ValidDaysCount','proportion','quantitative continue','[0,1] ; NA si aucun jour valide'),
 'AverageArrivalTime':('Moyenne horaire des arrivées sur paires valides','h depuis minuit','quantitative continue','[0,24[ ; prudence pour horaires de nuit'),
 'AverageDepartureTime':('Moyenne horaire des départs sur paires valides','h depuis minuit','quantitative continue','[0,24[ ; prudence pour horaires de nuit')}

def learned_parameters(preprocessor):
    """Copie sérialisable des paramètres appris, pas des lignes transformées."""
    result={}
    for name,pipe,columns in preprocessor.transformers_:
        if not hasattr(pipe,'named_steps'):continue
        info={'columns':list(columns)}
        for step,estimator in pipe.named_steps.items():
            values={}
            for attr in ('statistics_','mean_','var_','center_','scale_','n_samples_seen_','empty_columns_'):
                if hasattr(estimator,attr):values[attr]=np.asarray(getattr(estimator,attr)).tolist()
            if hasattr(estimator,'categories_'):values['categories_']=[x.tolist() for x in estimator.categories_]
            if values:info[step]=values
        result[name]=info
    return result

def parameter_hash(preprocessor):
    payload=json.dumps(learned_parameters(preprocessor),sort_keys=True,ensure_ascii=True,allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()

def assert_training_statistics(preprocessor,train,config):
    """Calcul indépendant des imputations et centres, exclusivement depuis train."""
    for name,pipe,columns in preprocessor.transformers_:
        if name=='nominal':
            for column,levels in zip(columns,pipe.named_steps['encoder'].categories_):
                observed=sorted(train[column].dropna().astype('string').unique().tolist()) or ['Non renseigne']
                if [str(x) for x in levels]!=observed:raise ValueError('Catégories nominales différentes du seul train')
        if name not in ('quantitative','ordinal'):continue
        if name=='ordinal' and config['ordinal_strategy']=='explicit':continue
        imputer=pipe.named_steps['imputer']
        if name=='quantitative':expected=train[columns].median().to_numpy(dtype=float)
        else:expected=np.asarray([train[c].dropna().mode().iloc[0] for c in columns],dtype=float)
        if not np.allclose(imputer.statistics_,expected):raise ValueError('Imputation non conforme à l’apprentissage')
        before_scaling=imputer.transform(train[columns]).to_numpy(dtype=float)
        if 'scaler' in pipe.named_steps:
            scaler=pipe.named_steps['scaler']
            if config['scaler']=='standard':
                center=before_scaling.mean(axis=0);scale=before_scaling.std(axis=0,ddof=0)
                if not np.allclose(scaler.mean_,center):raise ValueError('Centre hors entraînement')
            else:
                center=np.median(before_scaling,axis=0);q=np.quantile(before_scaling,[.25,.75],axis=0);scale=q[1]-q[0]
                if not np.allclose(scaler.center_,center):raise ValueError('Centre robuste hors entraînement')
            scale[scale==0]=1
            if not np.allclose(scaler.scale_,scale):raise ValueError('Échelle hors entraînement')

def source_for_feature(encoded_name,columns):
    suffix=encoded_name.split('__',1)[-1]
    matches=[c for c in columns if suffix==c or suffix.startswith(c+'_')]
    if not matches:raise ValueError('Origine de caractéristique inconnue : '+encoded_name)
    return max(matches,key=len)

class PreprocessingValidation:
    def __init__(self,root=ROOT):
        self.root=Path(root)
        self.metrics=self.root/'results/metrics/preprocessing'
        self.private=self.root/'results/metrics/preprocessing_local'
        self.figures=self.root/'results/figures/preprocessing'
        for folder in (self.metrics,self.private,self.figures):folder.mkdir(parents=True,exist_ok=True)
        self.before=protected_snapshot(self.root)
        path=self.private/'protected_before.json'
        if path.exists() and json.loads(path.read_text())!=self.before:raise ValueError('Fichiers protégés différents depuis le début de l’étape 8')
        if not path.exists():path.write_text(json.dumps(self.before,indent=2),encoding='utf-8')
        self.a,self.b,self.y,self.controls=load_development(self.root)
        self.folds=frozen_folds(self.root)
        selections=json.loads((self.root/'results/metrics/corrections/experimental_features.json').read_text(encoding='utf-8'))['selections']
        if selections!=feature_variants(self.a,self.b):raise ValueError('Sélections expérimentales différentes du protocole validé')
        self.variants=selections
        self.references={};self.catalog=[]
        self.started=time.perf_counter()
        sns.set_theme(style='whitegrid',font_scale=.95)

    def save(self,name,frame,private=False):
        frame.to_csv((self.private if private else self.metrics)/(name+'.csv'),index=False,encoding='utf-8-sig',na_rep='NA')
        return frame

    def dictionary(self):
        lookup={canonical_name(name):name for name in FIELDS}
        data=self.b.assign(attrition=self.y,employee_id=self.controls.employee_id,group_id=self.controls.group_id,partition='development')
        records=[]
        for current in data:
            original=lookup.get(current,current)
            if original in FIELDS:
                meaning,unit,kind,allowed,interest,risk,limit=FIELDS[original]
                source=('manager_survey_data.csv' if current in ['job_involvement','performance_rating'] else
                    'employee_survey_data.csv' if current in ['environment_satisfaction','job_satisfaction','work_life_balance'] else 'general_data.csv')
                if current=='employee_id':source='Clé commune aux cinq fichiers ; référence general_data.csv'
            elif current in BADGE_DESCRIPTIONS:
                meaning,unit,kind,allowed=BADGE_DESCRIPTIONS[current]
                source='in_time.csv + out_time.csv (agrégation employee_attendance_features.csv)'
                risk='Surveillance ; présence non assimilable au travail effectif ; générateur inconnu'
                limit='Seuil >9 h descriptif ; relations et NA documentés ; pas de journées imputées'
            else:
                meaning='Signature des profils pour groupage' if current=='group_id' else 'Affectation technique au développement'
                unit='sans unité';kind='identifiant' if current=='group_id' else 'catégorielle nominale technique'
                allowed='SHA-256 de groupe renseigné' if current=='group_id' else 'development / final_test ; seul development chargé'
                source='construction technique du split';risk='Contamination si utilisé comme prédicteur';limit='Contrôle uniquement'
            membership=[name for name,cols in self.variants.items() if current in cols]
            if current=='attrition':allowed='No→0, Yes→1 ; seules classes 0/1, sans imputation'
            if not membership:
                imputation=encoding=scaling='Non appliqué'
                reason=('Cible uniquement' if current=='attrition' else 'Contrôle technique, jamais dans X' if current in ['employee_id','group_id','partition'] else
                        'Constante confirmée, exclue' if current in CONSTANTS else 'Variable personnelle exclue initialement ; audit séparé')
            elif current in ORDINAL:
                imputation='Mode sur train ; alternative Non renseigne explicite'
                encoding='Niveau numérique autorisé (mode) ; alternative One-Hot sur domaines déclarés + manque'
                scaling='StandardScaler ou RobustScaler si code ordinal numérique et modèle linéaire ; aucun pour arbres/One-Hot'
                reason='Candidat professionnel ; échelle ordonnée sans garantie d’intervalles égaux'
            elif str(data[current].dtype)=='string':
                imputation='Mode sur train ; sentinelle explicite si colonne entièrement vide'
                encoding='OneHotEncoder(handle_unknown=ignore), même pour BusinessTravel ordinal'
                scaling='Aucun sur indicatrices'
                reason='Contexte professionnel ; ne pas imposer de distance ou hiérarchie métrique aux catégories'
            else:
                imputation='Médiane du train ; erreur explicite si colonne entièrement vide'
                encoding='Valeur numérique ; estimation décimale admissible pour un compte, sans prétendre à une mesure entière'
                scaling='StandardScaler référence, RobustScaler alternative pour linéaire ; aucun pour arbres'
                reason='Candidat professionnel ou sensibilité de badgeage ; aucun choix par performance à ce stade'
            records.append({'nom_original':original,'nom_actuel':current,'signification':meaning,'type_statistique':kind,
                'type_informatique':str(data[current].dtype),'valeurs_autorisees':allowed,'unite':unit,'fichier_origine':source,
                'manquants_developpement':int(data[current].isna().sum()),'imputation':imputation,'encodage':encoding,
                'scaling':scaling,'risque_ethique':risk,'variantes':', '.join(membership) or 'Aucune',
                'justification_conservation_ou_exclusion':reason,'limites':limit})
        result=self.save('dictionnaire_caracteristiques',pd.DataFrame(records))
        html=result.to_html(index=False,escape=True)
        (self.root/'docs/DICTIONNAIRE_PREPROCESSING.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><title>Dictionnaire preprocessing HumanForYou</title><style>body{font:14px Arial;margin:24px;color:#172c42}table{border-collapse:collapse}th,td{padding:10px;border:1px solid #ccd5dc;vertical-align:top;min-width:135px}th{background:#e6eff5;position:sticky;top:0}tr:nth-child(even){background:#f5f8fa}</style><h1>Dictionnaire — 38 caractéristiques + cible et trois contrôles</h1><p>Développement exclusivement. Tableau exhaustif, avant encodage. Les domaines non certifiés restent signalés. Valeurs individuelles non affichées.</p>'+html+'</html>',encoding='utf-8')
        return result

    def validate_folds(self):
        dimensions=[];imputations=[];encoded=[];categories=[];unknown=[];count_stats=[]
        for variant,columns in self.variants.items():
            for fold,(train_idx,val_idx) in enumerate(cv_indices(self.folds),1):
                train=self.b[columns].iloc[train_idx];validation=self.b[columns].iloc[val_idx]
                if not train.index.equals(self.y.iloc[train_idx].index) or not validation.index.equals(self.y.iloc[val_idx].index):raise ValueError('X/y non alignés')
                if set(self.controls.iloc[train_idx].group_id)&set(self.controls.iloc[val_idx].group_id):raise ValueError('Groupes partagés')
                for label,config in CONFIGS.items():
                    prep=make_preprocessor(train,**config).set_output(transform='pandas')
                    try:check_is_fitted(prep)
                    except NotFittedError:pass
                    else:raise ValueError('Instance déjà ajustée')
                    tick=time.perf_counter();prep.fit(train)
                    fitted_seconds=time.perf_counter()-tick
                    assert_training_statistics(prep,train,config)
                    params_before=parameter_hash(prep)
                    transformed_train=prep.transform(train);transformed_val=prep.transform(validation)
                    names=list(prep.get_feature_names_out())
                    if not (transformed_train.index.equals(train.index) and transformed_val.index.equals(validation.index)):raise ValueError('Lignes transformées désalignées')
                    if list(transformed_train)!=names or list(transformed_val)!=names or len(names)!=len(set(names)):raise ValueError('Schéma transformé différent')
                    if not np.isfinite(transformed_train.to_numpy(dtype=float)).all() or not np.isfinite(transformed_val.to_numpy(dtype=float)).all():raise ValueError('Valeur transformée non finie')
                    # Mutations de validation seulement : les paramètres ne doivent
                    # jamais changer. Ce diagnostic ne remplit aucun fichier source.
                    changed=validation.copy()
                    numeric=[c for c in columns if c not in ORDINAL and str(changed[c].dtype)!='string']
                    nominal=[c for c in columns if str(changed[c].dtype)=='string']
                    if numeric:changed.iloc[0,changed.columns.get_loc(numeric[0])]=1_000_000
                    if nominal:changed.iloc[0,changed.columns.get_loc(nominal[0])]='__UNSEEN_VALIDATION_ONLY__'
                    transformed_changed=prep.transform(changed)
                    if transformed_changed.shape!=transformed_val.shape or not np.isfinite(transformed_changed.to_numpy(dtype=float)).all():raise ValueError('Catégorie inconnue non gérée')
                    if parameter_hash(prep)!=params_before:raise ValueError('Paramètres modifiés par la validation')
                    # Un traitement par lot doit conserver l’ordre et la valeur de
                    # lignes traitées seules ; pas de réordonnancement silencieux.
                    sample=validation.iloc[[0,-1]]
                    pd.testing.assert_frame_equal(prep.transform(sample),transformed_val.loc[sample.index])
                    prefix={'variant':variant,'fold':fold,'configuration':label}
                    dimensions.append({**prefix,'features_before':len(columns),'train_rows':len(train),'validation_rows':len(validation),
                        'features_after':len(names),'train_groups':self.controls.iloc[train_idx].group_id.nunique(),
                        'validation_groups':self.controls.iloc[val_idx].group_id.nunique(),'shared_groups':0,
                        'train_missing_before':int(train.isna().sum().sum()),'validation_missing_before':int(validation.isna().sum().sum()),
                        'nonfinite_after':0,'same_schema_within_fold':True,'parameter_hash_before_after_validation_equal':True,
                        'fit_seconds':fitted_seconds,'train_only_statistics_verified':True,'row_order_verified':True})
                    for position,name in enumerate(names):
                        source=source_for_feature(name,columns)
                        block=name.split('__')[0]
                        binary=block in ('nominal','missing_flags') or (block=='ordinal' and config['ordinal_strategy']=='explicit')
                        encoded.append({**prefix,'position':position,'transformed_feature':name,'source_feature':source,'block':block,
                            'output_statistical_type':'binaire' if binary else 'code ordinal transformé' if block=='ordinal' else 'quantitative transformée',
                            'output_domain':'0 ou 1' if binary else 'réel ; domaine initial contrôlé avant scaling'})
                    for block,pipe,cols in prep.transformers_:
                        if not hasattr(pipe,'named_steps'):continue
                        stats=pipe.named_steps['imputer'].statistics_
                        for col,value in zip(cols,stats):
                            strategy=('median' if block=='quantitative' else 'mode' if block=='nominal' or config['ordinal_strategy']=='mode' else 'explicit_missing')
                            imputations.append({**prefix,'block':block,'variable':col,'strategy':strategy,'learned_value':str(value),
                                'missing_train':int(train[col].isna().sum()),'missing_validation':int(validation[col].isna().sum())})
                            if col in COUNT_VARIABLES:
                                count_stats.append({**prefix,'variable':col,'median_train':float(value),'fractional_median':not float(value).is_integer(),
                                    'imputations_train':int(train[col].isna().sum()),'imputations_validation':int(validation[col].isna().sum()),
                                    'policy':'Decimal model representation allowed; no rounding and no source modification'})
                        if 'encoder' in pipe.named_steps:
                            for col,levels in zip(cols,pipe.named_steps['encoder'].categories_):
                                for level in levels:categories.append({**prefix,'block':block,'variable':col,'category':str(level),
                                    'origin':'declared_ordinal_domain_including_missing' if block=='ordinal' else 'training_only'})
                                actual=validation[col].dropna().astype('string')
                                unseen=actual[~actual.isin([str(x) for x in levels])]
                                unknown.append({**prefix,'variable':col,'unknown_real_validation_values':len(unseen)})
                    if variant=='A' and fold==1:self.references[label]=(prep,train,validation)
        self.dimensions=self.save('dimensions_par_fold_variante',pd.DataFrame(dimensions))
        self.imputations=self.save('statistiques_imputation',pd.DataFrame(imputations))
        self.encoded=self.save('variables_encodees',pd.DataFrame(encoded))
        self.save('categories_par_fold',pd.DataFrame(categories));self.save('categories_inconnues_validation',pd.DataFrame(unknown))
        self.counts=self.save('mediane_variables_comptage',pd.DataFrame(count_stats))
        return self.dimensions

    def examples_and_figures(self):
        prep,train,validation=self.references['tree_mode']
        explicit=self.references['tree_explicit_flags'][0]
        examples=[];encoding_examples=[]
        for block,pipe,columns in prep.transformers_:
            if not hasattr(pipe,'named_steps'):continue
            values=pipe.named_steps['imputer'].transform(train[columns] if block!='nominal' else pd.DataFrame(train[columns]).astype(object).where(train[columns].notna(),np.nan))
            values=np.asarray(values)
            for j,column in enumerate(columns):
                for pos in np.flatnonzero(train[column].isna().to_numpy())[:2]:
                    examples.append({'fold':1,'subset':'training','variable':column,'before':'NA','after_unscaled':str(values[pos,j]),'observed_or_estimated':'estimated, never a measured value'})
        self.save('exemples_imputation',pd.DataFrame(examples),private=True)
        output=prep.transform(train)
        for col in ['job_role','education_field','department','business_travel']:
            for category in train[col].dropna().unique()[:3]:
                row=train[train[col].eq(category)].iloc[[0]];encoded=prep.transform(row)
                names=[c for c in encoded if c.startswith('nominal__'+col+'_')]
                encoding_examples.append({'variable':col,'before':str(category),'after':json.dumps(encoded[names].iloc[0].to_dict())})
        self.encoding_examples=self.save('exemples_encodage',pd.DataFrame(encoding_examples),private=True)
        def record(slug,title,fig,comments):
            fig.savefig(self.figures/(slug+'.png'),dpi=140,bbox_inches='tight');plt.close(fig)
            self.catalog.append({'id':slug,'title':title,'image':'results/figures/preprocessing/'+slug+'.png',
                **dict(zip(['objectif','observation','justification','limites'],comments))})
        scales=[]
        for col in ['monthly_income','years_at_company']:
            x=train[[col]].astype(float)
            standard=StandardScaler().fit(x);robust=RobustScaler().fit(x);minmax=MinMaxScaler().fit(x)
            charts=[('Valeurs originales',x[col].to_numpy()),('Standard : (x−moyenne)/σ',standard.transform(x).ravel()),
                    ('Robust : (x−médiane)/IQR',robust.transform(x).ravel()),('MinMax : (x−min)/(max−min)',minmax.transform(x).ravel()),
                    ('Logarithme log(1+x)',np.log1p(x[col].to_numpy()))]
            fig,axes=plt.subplots(2,3,figsize=(14,8.5),layout='constrained')
            for ax,(label,array) in zip(axes.flat,charts):
                sns.histplot(array,bins=30,ax=ax,color='#356d9a');ax.set(title=label,xlabel='INR/mois' if label=='Valeurs originales' and col=='monthly_income' else 'années' if label=='Valeurs originales' else 'valeur transformée',ylabel='Salariés du train fold 1')
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axes.flat[-1].axis('off')
            median=float(x[col].median());iqr=float(x[col].quantile(.75)-x[col].quantile(.25));sd=float(x[col].std(ddof=0))
            axes.flat[-1].text(.05,.8,f'Train fold 1 : n={len(train)}\nMoyenne={x[col].mean():.3f}\nMédiane={median:.3f}\nÉcart-type ddof=0 : {sd:.3f}\nIQR={iqr:.3f}\nAucun outlier retiré',va='top')
            fig.suptitle(('Salaire mensuel' if col=='monthly_income' else 'Ancienneté')+' — transformations apprises seulement sur train fold 1')
            v=x.iloc[0,0]
            scales.append({'variable':col,'fold':1,'training_n':len(x),'raw_example':v,'train_mean':float(x[col].mean()),'train_sd_ddof0':sd,
                'train_median':median,'train_IQR':iqr,'train_min':float(x[col].min()),'train_max':float(x[col].max()),
                'standard_example':float(standard.transform(x.iloc[[0]])[0,0]),'robust_example':float(robust.transform(x.iloc[[0]])[0,0]),
                'minmax_example':float(minmax.transform(x.iloc[[0]])[0,0]),'log1p_example':float(np.log1p(v)),
                'validation_outside_minmax_unit_interval':int(((minmax.transform(validation[[col]].astype(float))<0)|(minmax.transform(validation[[col]].astype(float))>1)).sum())})
            record('scaling_'+col,col+' : comparaison des échelles',fig,[
                'Comparer cinq représentations des mêmes observations d’entraînement, sans utiliser la validation pour apprendre une échelle.',
                f'Moyenne {x[col].mean():.3f}, médiane {median:.3f}, écart-type {sd:.3f}, IQR {iqr:.3f}. Standard et Robust changent l’échelle ; log1p change aussi la forme et comprime davantage les grandes valeurs.',
                'StandardScaler est la référence linéaire ; RobustScaler est une alternative à tester. MinMax et log1p sont des démonstrations, pas des traitements sélectionnés.',
                'Valeur standardisée négative = sous la moyenne du train, pas salaire/ancienneté négatif. Aucune amélioration de performance démontrée, aucun extrême supprimé.'])
        self.scaling=self.save('exemples_scaling',pd.DataFrame(scales))
        # Satisfaction : pas de fausse note intermédiaire, manque explicitement visible.
        col='job_satisfaction';modepipe=prep.named_transformers_['ordinal'];columns=list(modepipe.feature_names_in_)
        imputed=np.asarray(modepipe.named_steps['imputer'].transform(train[columns]))[:,columns.index(col)]
        raw=train[col].astype('string').fillna('Manquant');after=pd.Series(imputed.astype(int)).astype('string')
        explicit_labels=raw.copy()
        table=pd.DataFrame({label:series.value_counts().reindex(['1','2','3','4','Manquant'],fill_value=0) for label,series in [('Avant',raw),('Mode',after),('Explicite',explicit_labels)]})
        fig,ax=plt.subplots(figsize=(10,4.5));table.plot.bar(ax=ax,color=['#aabac7','#356d9a','#d98235'],rot=0)
        ax.set(xlabel='Satisfaction au travail : niveaux autorisés et manque',ylabel='Salariés du train fold 1',title='Imputer une note ou conserver le manque comme catégorie ?')
        mode=float(modepipe.named_steps['imputer'].statistics_[columns.index(col)])
        record('ordinal_imputation','Satisfaction : mode et catégorie manquante',fig,[
            'Comparer les effectifs par note avant imputation et après les deux stratégies ; l’option explicite conserve une catégorie dédiée.',
            f'{int(train[col].isna().sum())} notes manquent dans le train fold 1 ; le mode appris est {mode:g}. La stratégie mode renforce cette modalité, tandis que l’autre conserve les non-réponses séparées.',
            'Une non-réponse volontaire n’est pas nécessairement une satisfaction moyenne ; conserver les deux stratégies pour les futurs essais.',
            'Le mode n’est pas la vraie réponse du salarié. Les catégories manquantes peuvent servir de proxys et doivent être évaluées sous l’angle éthique.'])
        self.save('effets_imputation_ordinal',table.rename_axis('note').reset_index())
        (self.metrics/'catalogue_figures.json').write_text(json.dumps(self.catalog,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return pd.DataFrame(examples),self.scaling

    def future_templates(self):
        rows=[]
        for model in ['dummy','logistic','decision_tree','random_forest','gradient_boosting']:
            for weight in ([None,'balanced'] if model in ['logistic','decision_tree','random_forest'] else [None]):
                pipe=make_model_pipeline(self.b[self.variants['A']],model=model,class_weight=weight)
                if hasattr(pipe.named_steps['model'],'classes_'):raise ValueError('Classifieur déjà entraîné')
                rows.append({'model':model,'class_weight':str(weight),'preprocessing_family':'linear' if model=='logistic' else 'tree',
                    'fitted':False,'sample_weight_alternative':model=='gradient_boosting'})
        return self.save('pipelines_futurs_non_entraines',pd.DataFrame(rows))

    def finalize(self):
        if protected_snapshot(self.root)!=self.before:raise ValueError('Fichier protégé modifié pendant preprocessing')
        summary={'scope':'development_training_folds_only','development_employees':len(self.b),'groups':self.controls.group_id.nunique(),
            'variants':{name:len(columns) for name,columns in self.variants.items()},'configurations':CONFIGS,
            'preprocessor_fold_fits':len(self.dimensions),'all_checks_passed':True,'classifiers_fitted':0,
            'global_transformed_dataset_created':False,'holdout_read_for_analysis':False,'protected_files_unchanged':True,
            'protected_files_checked':len(self.before),'initial_and_cv_splits_unchanged':True,'dictionary_rows':42,
            'fractional_count_medians':int(self.counts.fractional_median.sum()),
            'maximum_real_unknown_validation_categories':int(pd.read_csv(self.metrics/'categories_inconnues_validation.csv').unknown_real_validation_values.max()),
            'development_missing_cells':int(self.b.isna().sum().sum()),
            'development_missing_by_variable':{c:int(n) for c,n in self.b.isna().sum().items() if n},
            'figures':len(self.catalog),'duration_seconds':round(time.perf_counter()-self.started,2)}
        (self.root/'docs/preprocessing_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        dims=self.dimensions.groupby(['variant','configuration']).features_after.agg(['min','max']).reset_index()
        self.save('dimensions_synthese',dims)
        lines=['# Rapport du preprocessing — étape 8','',
            'Développement uniquement ; prétraitements ajustés dans chaque train, validation transformée sans réajustement. Aucun classifieur entraîné, aucun test final analysé. Les affectations initiales et les cinq folds sont inchangés.','',
            '## Opérations réellement effectuées','',
            f'{len(self.dimensions)} ajustements de prétraitements : neuf variantes × six configurations × cinq folds. Six transformations de scaling supplémentaires (deux variables × trois scalers) servent aux figures, uniquement sur le train du fold 1. Aucune matrice transformée globale ni objet ajusté réutilisé entre folds.','',
            md_table(dims),'','Les minima/maxima sont entre folds ; au sein de chaque fold le schéma train/validation est strictement identique. Les dimensions détaillées, catégories, noms encodés et statistiques apprises sont dans results/metrics/preprocessing/.','',
            '## Méthodes et observations','',
            f"Développement : {summary['development_missing_cells']} cellules manquantes avant traitement. Répartition : "+', '.join(f'{c}={n}' for c,n in summary['development_missing_by_variable'].items())+'. Ces comptes ne sont pas des suppressions de salariés.','',
            'Médiane pour quantités ; mode pour codes ordinaux, avec alternative explicite au manque et One-Hot sur le domaine déclaré ; mode nominal puis One-Hot avec inconnus ignorés. StandardScaler pour le linéaire, RobustScaler en alternative, aucune standardisation pour arbres. Les indicateurs NA sont des masques déterministes sur toutes les colonnes sélectionnées.','',
            f"Médianes fractionnaires de comptages : {summary['fractional_count_medians']} lignes de contrôles (les mêmes statistiques peuvent être répétées entre variantes/configurations). Une estimation décimale serait admissible comme représentation numérique, pas comme nombre d’entreprises réellement observé ; aucun arrondi automatique. Voir le tableau détaillé.",'',
            'Les colonnes quantitatives/ordinales entièrement vides bloquent la stratégie médiane/mode avec une erreur explicite. Les colonnes nominales entièrement vides reçoivent une sentinelle textuelle ; les ordinales explicites gardent tous les niveaux déclarés plus manque. Les niveaux de validation n’apprennent aucun paramètre. La présence de modalités ordinales prédéclarées n’est pas une observation sur la validation.','',
            '## Exemples de scaling sur train fold 1','',md_table(self.scaling.round(6)),'',
            'Standard utilise σ avec ddof=0, contrairement à l’écart-type descriptif ddof=1 de l’EDA. La normalisation MinMax et log1p sont seulement illustrées ; elles ne sont pas ajoutées aux variantes évaluées ici.','',
            '## Dictionnaire et exemples','',
            'Dictionnaire exhaustif : docs/DICTIONNAIRE_PREPROCESSING.html et results/metrics/preprocessing/dictionnaire_caracteristiques.csv (38 variables, cible et trois contrôles). Exemples avant/après et encodages individuels restent locaux dans results/metrics/preprocessing_local/, et dans le notebook de travail non publié. Aucun export individuel nouveau n’est poussé sur GitHub.','']
        reference=self.imputations.query('variant=="A" and configuration=="tree_mode"')
        relevant=reference[reference.missing_train.gt(0)|reference.missing_validation.gt(0)]
        lines+=['## Statistiques réellement apprises sur les trains A — référence sans scaling','',
                md_table(relevant[['fold','variable','strategy','learned_value','missing_train','missing_validation']]),'',
                'Le nombre total de NA varie entre train et validation ; leurs sommes correspondent aux manques du développement pour chaque variable. Une valeur imputée reste une estimation, les données sources ne sont pas remplacées.','']
        for item in self.catalog:
            lines+=['## '+item['title'],'',f"![{item['title']}](../{item['image']})",'']
            for i,key in enumerate(['objectif','observation','justification','limites'],1):lines += [f'{i}. {item[key]}','']
        lines+=['## Limites et suite','',
            'A est la référence professionnelle, pas un gagnant prédictif. Les modèles ne sont pas comparés. Les usines et le protocole de métriques sont prêts, avec class_weight pour les estimateurs compatibles et sample_weight appris seulement de y_train pour GB si cette option est étudiée plus tard. Voir PROTOCOLE_MODELES_ET_SELECTION.md.','',
            'Le générateur des badgeages reste inconnu, le workshop officiel non fourni et les droits de redistribution non établis. Les variables personnelles exclues ne garantissent pas l’équité. Les anciennes explorations globales sont explicitement reconnues : le test n’a pas toujours été aveugle, mais il n’est pas consulté ici.','',
            'Vérification en noyau neuf et tests : docs/verification_etape_08.json. Les résultats de tests sont distincts des dimensions et ne sont pas des performances de modèle. Arrêt avant entraînement des classifieurs.']
        (self.root/'docs/RAPPORT_PREPROCESSING.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        return summary

def run(root=ROOT):
    validation=PreprocessingValidation(root)
    validation.dictionary();validation.validate_folds();validation.examples_and_figures();validation.future_templates();validation.finalize()
    return validation

if __name__=='__main__':
    validation=run();print(validation.dimensions.groupby('configuration').features_after.agg(['min','max']).to_string())
