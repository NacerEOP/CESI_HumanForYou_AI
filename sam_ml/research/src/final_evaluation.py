"""Evaluation finale preparee, fermee sans autorisation explicite liee aux hashes.

Aucun chargement de donnees/modeles ni execution a l'import. Les tests de ce
module utilisent exclusivement des artefacts et cohortes fictifs temporaires.
"""
from contextlib import contextmanager,ExitStack
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch
import argparse,hashlib,json,re,sys,time
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator
from sklearn.metrics import roc_curve,precision_recall_curve
from model_evaluation import binary_metrics,positive_probability,valid_binary
from calibration_analysis import probability_metrics,reliability_bins
from threshold_analysis import decision_metrics
from grouped_evaluation import group_draws

ROOT=Path(__file__).resolve().parents[1]
LOCK_PATH='docs/FINAL_EVALUATION_LOCK.json'
PROTOCOL_PATH='docs/PROTOCOLE_TEST_FINAL.md'
FORBIDDEN={'employee_id','employeeid','group_id','groupid','partition','attrition','age','gender','marital_status','maritalstatus'}
METRICS=['accuracy','balanced_accuracy','precision','recall','f1','specificity','fpr','fnr','alert_rate','roc_auc','average_precision','brier','log_loss']

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def contained(root,relative):
    root=Path(root).resolve();p=(root/relative).resolve()
    if not p.is_relative_to(root):raise ValueError('Chemin hors projet')
    return p

def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n',encoding='utf-8')

def require_authorization(root,authorization_path=None):
    """Le premier controle : aucun acces a un modele ou CSV avant son succes."""
    root=Path(root).resolve()
    if authorization_path is None:raise PermissionError('VERROUILLE : audit et autorisation separes requis')
    auth_path=Path(authorization_path).resolve()
    if not auth_path.is_relative_to(root/'authorizations_private') or not auth_path.is_file():raise PermissionError('Autorisation privee absente ou hors dossier')
    auth=json.loads(auth_path.read_text(encoding='utf-8'))
    if auth.get('approved') is not True or auth.get('audit_validated') is not True:raise PermissionError('Autorisation non accordee')
    if auth.get('scope')!='evaluate_frozen_final_test_once':raise PermissionError('Perimetre non autorise')
    for key in ['authorized_by','user_instruction','audit_reference','approved_at']:
        value=auth.get(key)
        if not isinstance(value,str) or not value.strip() or value.strip().upper() in {'A_COMPLETER','TO_FILL'}:raise PermissionError('Autorisation incomplete : '+key)
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',str(auth.get('evaluation_id',''))):raise PermissionError('Identifiant d evaluation invalide')
    expected={'protocol_sha256':digest(root/PROTOCOL_PATH),'lock_sha256':digest(root/LOCK_PATH),'executor_sha256':digest(Path(__file__))}
    if any(auth.get(key)!=value for key,value in expected.items()):raise PermissionError('Autorisation non liee aux versions actuelles')
    return auth,json.loads((root/LOCK_PATH).read_text(encoding='utf-8'))

def require_environment(policy):
    if sys.version.split()[0]!=policy['environment']['python']:raise RuntimeError('Version Python incompatible')
    for package,expected in policy['environment']['packages'].items():
        if version(package)!=expected:raise RuntimeError('Version incompatible : '+package)

def verify_assets(root,policy):
    """Verifier les deux manifestes, objets et partitions AVANT joblib.load."""
    for relative,expected in policy['source_sha256'].items():
        if digest(contained(root,relative))!=expected:raise ValueError('Source de verification modifiee : '+relative)
    manifests={}
    for role,entry in policy['models'].items():
        mp=contained(root,entry['manifest_path'])
        if digest(mp)!=entry['manifest_sha256']:raise ValueError('Manifeste modifie : '+role)
        manifest=json.loads(mp.read_text(encoding='utf-8'))
        if manifest['config']['features']!=entry['features'] or manifest['threshold']!=entry['threshold'] or manifest['config']['config_id']!=entry['config_id']:
            raise ValueError('Specification du modele modifiee')
        if manifest['model_path']!=entry['model_path'] or manifest['model_sha256']!=entry['model_sha256'] or digest(contained(root,entry['model_path']))!=entry['model_sha256']:
            raise ValueError('Hash du modele incorrect : '+role)
        if set(c.lower() for c in entry['features'])&FORBIDDEN:raise ValueError('Predicteur interdit')
        manifests[role]=manifest
    for relative,expected in policy['input_sha256'].items():
        if digest(contained(root,relative))!=expected:raise ValueError('Partition ou schema non conforme : '+relative)
    return manifests

@contextmanager
def forbid_learning(*objects):
    """Bloquer les methodes d apprentissage des classes des composants charges."""
    seen=set();classes=set()
    def visit(value):
        if id(value) in seen:return
        seen.add(id(value))
        if isinstance(value,BaseEstimator):
            classes.add(type(value))
            for item in value.get_params(deep=False).values():visit(item)
            if hasattr(value,'estimators_'):visit(value.estimators_)
        elif isinstance(value,dict):
            for item in value.values():visit(item)
        elif isinstance(value,(list,tuple,np.ndarray)):
            for item in np.asarray(value,dtype=object).flat if isinstance(value,np.ndarray) else value:visit(item)
    for obj in objects:visit(obj)
    def blocked(*args,**kwargs):raise RuntimeError('Apprentissage interdit pendant evaluation finale')
    with ExitStack() as stack:
        for cls in sorted(classes,key=lambda c:(len(c.mro()),c.__name__)):
            for name in ['fit','fit_transform','partial_fit']:
                if hasattr(cls,name):stack.enter_context(patch.object(cls,name,blocked))
        yield

def validate_partition(a,b,y,controls,development_controls,spec,expected_rows,expected_groups):
    if list(a)!=spec['A'] or list(b)!=spec['B']:raise ValueError('Schema des matrices incorrect')
    if len(a)!=expected_rows or len(b)!=expected_rows or len(y)!=expected_rows or len(controls)!=expected_rows:raise ValueError('Effectifs incorrects')
    if list(controls)!=['employee_id','group_id'] or controls.isna().any().any() or not controls.employee_id.is_unique:raise ValueError('Identifiants invalides')
    if not a.index.equals(controls.index) or not b.index.equals(controls.index) or not y.index.equals(controls.index):raise ValueError('Observations non alignees')
    if not a.equals(b[list(a)]):raise ValueError('Valeurs communes A/C non alignees')
    if controls.group_id.nunique()!=expected_groups or not controls.groupby('group_id').size().eq(3).all():raise ValueError('Groupes incomplets')
    if set(controls.employee_id)&set(development_controls.employee_id) or set(controls.group_id)&set(development_controls.group_id):raise ValueError('Developpement et test non disjoints')
    valid_binary(y,'Cible')
    if set(y)!={0,1}:raise ValueError('Deux classes necessaires pour evaluation finale prevue')
    if pd.DataFrame({'group':controls.group_id,'y':y}).groupby('group').y.nunique().max()!=1:raise ValueError('Cible contradictoire dans famille repetee')

def predict_frozen(pipeline,frame,features,threshold):
    if list(frame)!=features or not frame.index.is_unique or set(c.lower() for c in features)&FORBIDDEN:raise ValueError('Schema de prediction incorrect')
    if not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('Seuil invalide')
    before=joblib.hash(pipeline)
    with forbid_learning(pipeline):
        start=time.perf_counter();transformed=pipeline.named_steps['preprocess'].transform(frame);transform_seconds=time.perf_counter()-start
        start=time.perf_counter();p=positive_probability(pipeline.named_steps['model'],transformed);prediction_seconds=time.perf_counter()-start
    if joblib.hash(pipeline)!=before:raise RuntimeError('Objet appris modifie par inference')
    return p,(p>=threshold).astype(int),{'transform_seconds':transform_seconds,'prediction_seconds':prediction_seconds,'rows':len(frame)}

def naive_references(baseline,n):
    rows=baseline['development_rows'];positives=baseline['development_positives'];majority=baseline['majority_class'];prior=baseline['positive_prevalence']
    if rows<=0 or not 0<=positives<=rows or prior!=positives/rows or majority!=(1 if positives>rows-positives else 0):raise ValueError('Reference de developpement incoherente')
    pred=np.full(n,majority,dtype=int)
    return {'majority_development':(np.full(n,float(majority)),pred.copy()),'prior_development':(np.full(n,prior),pred.copy())}

def scores(y,pred,p):
    m={**binary_metrics(y,pred,p),**decision_metrics(y,pred),**probability_metrics(y,p)}
    m.pop('zero_division_convention',None);m['undefined_ratio_policy']='ND'
    return m

def paired_bootstrap(y,predictions,groups,repeats=2000,seed=42):
    draws=group_draws(groups,repeats,seed);values={};rows=[]
    for name,(p,pred) in predictions.items():
        metrics=pd.DataFrame([{k:v for k,v in scores(np.asarray(y)[ix],np.asarray(pred)[ix],np.asarray(p)[ix]).items() if k in METRICS} for ix in draws])
        values[name]=metrics
    values['C_minus_A']=values['C']-values['A']
    for name,frame in values.items():
        for metric in frame:
            valid=frame[metric].dropna();minimum=int(np.ceil(.95*repeats))
            rows.append({'comparison':name,'metric':metric,'lower':valid.quantile(.025,interpolation='linear') if len(valid) else np.nan,
                         'upper':valid.quantile(.975,interpolation='linear') if len(valid) else np.nan,
                         'valid_replicates':len(valid),'replicates':repeats,'fragile':len(valid)<minimum})
    return pd.DataFrame(rows)

def align_personal_optional(personal,controls):
    if personal is None:return None
    if 'employee_id' not in personal:raise ValueError('Identifiant personnel absent')
    p=personal.copy();p['employee_id']=p.employee_id.astype('string')
    if p.employee_id.isna().any() or not p.employee_id.is_unique or set(p.employee_id)!=set(controls.employee_id):raise ValueError('Attributs personnels non alignes')
    missing=[attr for attr in ['age','gender','marital_status'] if attr not in p]
    for attr in missing:p[attr]=pd.NA
    p=controls.merge(p[['employee_id','age','gender','marital_status']],on='employee_id',validate='one_to_one',sort=False)
    if not p.employee_id.equals(controls.employee_id):raise ValueError('Ordre personnel incorrect')
    age=pd.to_numeric(p.age,errors='raise')
    if not age.dropna().between(18,100).all():raise ValueError('Age hors domaine')
    p['age_band']=pd.cut(age,[17,29,39,49,np.inf],labels=['18-29','30-39','40-49','50+'])
    if (p.groupby('group_id')[['age','gender','marital_status']].nunique(dropna=False)>1).any().any():raise ValueError('Attribut personnel contradictoire dans groupe')
    p.attrs['unavailable_attributes']=['age_band' if attr=='age' else attr for attr in missing]
    return p

def fairness_final(y,pred,controls,personal):
    if personal is None:return pd.DataFrame([{'attribute':a,'category':'ND','eligible':False,'reason':'attributes_unavailable',**{k:np.nan for k in ['recall','precision','fpr','fnr','alert_rate']}} for a in ['gender','age_band','marital_status']])
    if not personal.employee_id.equals(controls.employee_id) or not personal.group_id.equals(controls.group_id):raise ValueError('Alignement equite incorrect')
    y=np.asarray(y);pred=np.asarray(pred);rows=[]
    for attr in ['gender','age_band','marital_status']:
        if attr in personal.attrs.get('unavailable_attributes',[]):
            rows.append({'attribute':attr,'category':'ND','eligible':False,'reason':'attribute_unavailable',**{k:np.nan for k in ['recall','precision','fpr','fnr','alert_rate']}})
            continue
        labels=personal[attr].astype('string').fillna('Non renseigne')
        for category in labels.unique():
            mask=labels.eq(category).to_numpy();c=controls.loc[mask]
            ng=c.group_id.nunique();positive=c.loc[y[mask]==1,'group_id'].nunique();negative=c.loc[y[mask]==0,'group_id'].nunique()
            reason='missing_attribute' if category=='Non renseigne' else 'fewer_than_30_groups' if ng<30 else 'fewer_than_10_groups_per_class' if min(positive,negative)<10 else ''
            row={'attribute':attr,'category':category,'observations':int(mask.sum()),'groups':ng,'positive_groups':positive,'negative_groups':negative,
                 'eligible':not bool(reason),'reason':reason,'observed_rate':float(y[mask].mean()) if not reason else np.nan}
            row.update({k:(decision_metrics(y[mask],pred[mask])[k] if not reason else np.nan) for k in ['recall','precision','fpr','fnr','alert_rate']})
            rows.append(row)
    return pd.DataFrame(rows)

def private_csv(frame,path,root):
    private=(Path(root)/'results/metrics/test_final_private').resolve();path=Path(path).resolve()
    if not path.is_relative_to(private):raise ValueError('Resultats reserves au dossier prive')
    path.parent.mkdir(exist_ok=True,parents=True);frame.to_csv(path,index=False)

def aggregate_csv(frame,path,root):
    if any(str(c).lower() in {'employee_id','employeeid','group_id','groupid','y_true','y_pred','p_yes'} for c in frame):raise ValueError('Colonnes individuelles dans sortie agregee')
    private_csv(frame,path,root)

def plot_private_results(output,root,prevalence):
    """Figures reservees, appelees uniquement apres une execution autorisee."""
    if not Path(output).resolve().is_relative_to((Path(root)/'results/metrics/test_final_private').resolve()):raise ValueError('Figures reservees au dossier prive')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    curves=pd.read_csv(output/'curve_points.csv');bins=pd.read_csv(output/'calibration_bins.csv');matrices=pd.read_csv(output/'confusion.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for role in ['A','C','majority_development','prior_development']:
        roc=curves.loc[curves.model.eq(role)&curves.kind.eq('ROC')];pr=curves.loc[curves.model.eq(role)&curves.kind.eq('PR')]
        axes[0].plot(roc.x,roc.y,label=role);axes[1].step(pr.x,pr.y,where='post',label=role)
    axes[0].plot([0,1],[0,1],'k--');axes[1].axhline(prevalence,color='gray',ls='--',label='Prevalence observee')
    axes[0].set(xlabel='FPR',ylabel='Recall',title='ROC');axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision-Recall')
    for ax in axes:ax.set(xlim=(0,1),ylim=(0,1.02));ax.legend(fontsize=8)
    fig.suptitle('Test final autorise - objets et seuils figes');fig.tight_layout();fig.savefig(output/'roc_pr.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for role in ['A','C','prior_development']:
        part=bins.loc[bins.model.eq(role)&bins['count'].gt(0)]
        axes[0].plot(part.mean_probability,part.observed_rate,'o-',label=role);axes[1].step(part['bin']/10,part['count'],where='post',label=role)
    axes[0].plot([0,1],[0,1],'k--');axes[0].set(xlabel='Probabilite moyenne predite',ylabel='Taux reel',xlim=(0,1),ylim=(0,1))
    axes[1].set(xlabel='Intervalle de probabilite',ylabel='Observations')
    for ax in axes:ax.legend(fontsize=8)
    fig.suptitle('Calibration descriptive - aucun calibrateur appris');fig.tight_layout();fig.savefig(output/'calibration.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,role in zip(axes,['A','C']):
        m=matrices.loc[matrices.model.eq(role)].pivot(index='actual',columns='predicted',values='count').to_numpy()
        ax.imshow(m,cmap='Blues');ax.set_xticks([0,1],['No predit','Yes predit']);ax.set_yticks([0,1],['No reel','Yes reel']);ax.set_title(role+' - seuil fige')
        for row in [0,1]:
            for col in [0,1]:ax.text(col,row,str(int(m[row,col])),ha='center',va='center',color='black',bbox={'facecolor':'white','alpha':.7,'edgecolor':'none'})
    fig.suptitle('Matrices de confusion - effectifs');fig.tight_layout();fig.savefig(output/'confusion.png',dpi=150);plt.close(fig)

def run_final_evaluation(root=ROOT,authorization_path=None):
    root=Path(root).resolve();auth,policy=require_authorization(root,authorization_path)
    require_environment(policy);manifests=verify_assets(root,policy)
    output=contained(root,'results/metrics/test_final_private/'+auth['evaluation_id'])
    if output.exists():raise FileExistsError('Evaluation deja demarree : aucun ecrasement ou nouvel essai silencieux')
    output.mkdir(parents=True);dump(output/'started.json',{'authorization_sha256':digest(authorization_path),'protocol_sha256':digest(root/PROTOCOL_PATH),'status':'started'})
    # Ce bloc n'est accessible qu'apres toutes les verifications precedentes.
    spec=json.loads(contained(root,policy['feature_sets_path']).read_text(encoding='utf-8'));paths=policy['partition_paths']
    a=pd.read_csv(contained(root,paths['X_A']),dtype={c:spec['dtypes'][c] for c in spec['A']})
    b=pd.read_csv(contained(root,paths['X_B']),dtype=spec['dtypes'])
    yf=pd.read_csv(contained(root,paths['y']),dtype={'attrition':'Int8'})
    if list(yf)!=['attrition']:raise ValueError('Schema cible invalide')
    y=yf.attrition
    controls=pd.read_csv(contained(root,paths['controls']),dtype={'employee_id':'string','group_id':'string'})
    development=pd.read_csv(contained(root,policy['development_controls_path']),dtype={'employee_id':'string','group_id':'string'})
    validate_partition(a,b,y,controls,development,spec,policy['expected_rows'],policy['expected_groups'])
    available=[column for column in ['age','gender','marital_status'] if column in a]
    personal=align_personal_optional(controls[['employee_id']].join(a[available]) if available else None,controls)
    predictions={};metrics=[];resources=[];fair=[];cal=[]
    for role in ['A','C']:
        entry=policy['models'][role];start=time.perf_counter();pipeline=joblib.load(contained(root,entry['model_path']));load_seconds=time.perf_counter()-start
        frame=(a if role=='A' else b)[entry['features']]
        p,pred,timing=predict_frozen(pipeline,frame,entry['features'],entry['threshold']);predictions[role]=(p,pred)
        resources.append({'model':role,'load_seconds':load_seconds,**timing})
    predictions.update(naive_references(policy['naive_references'],len(y)))
    matrices=[];curves=[]
    for role,(p,pred) in predictions.items():
        m=scores(y,pred,p);metrics.append({'model':role,**m})
        individual=controls.assign(y_true=y.to_numpy(),p_yes=p,y_pred=pred)
        private_csv(individual,output/(role+'_predictions.csv'),root)
        f=fairness_final(y,pred,controls,personal);f['model']=role;fair.append(f)
        bins=reliability_bins(y,p);bins['model']=role;cal.append(bins)
        bin_index=np.minimum((np.asarray(p)*10).astype(int),9)
        bins['groups']=[controls.loc[bin_index==k,'group_id'].nunique() for k in bins['bin']]
        matrix=np.array([[m['tn'],m['fp']],[m['fn'],m['tp']]])
        for actual in [0,1]:
            for predicted in [0,1]:matrices.append({'model':role,'actual':actual,'predicted':predicted,'count':int(matrix[actual,predicted]),'rate_within_actual':matrix[actual,predicted]/matrix[actual].sum()})
        x,z,t=roc_curve(y,p,drop_intermediate=False);curves.extend({'model':role,'kind':'ROC','x':xx,'y':zz,'threshold':tt} for xx,zz,tt in zip(x,z,t))
        precision,recall,t=precision_recall_curve(y,p);curves.extend({'model':role,'kind':'PR','x':xx,'y':zz,'threshold':tt} for xx,zz,tt in zip(recall,precision,np.r_[t,np.nan]))
    aggregate_csv(pd.DataFrame(metrics),output/'metrics.csv',root);aggregate_csv(pd.DataFrame(resources),output/'resources.csv',root)
    aggregate_csv(pd.DataFrame(matrices),output/'confusion.csv',root);aggregate_csv(pd.concat(fair),output/'fairness.csv',root)
    aggregate_csv(pd.concat(cal),output/'calibration_bins.csv',root);private_csv(pd.DataFrame(curves),output/'curve_points.csv',root)
    ci=paired_bootstrap(y,predictions,controls.group_id,policy['bootstrap']['repeats'],policy['bootstrap']['seed'])
    aggregate_csv(ci,output/'bootstrap_intervals.csv',root)
    plot_private_results(output,root,float(y.mean()))
    for relative,expected in policy['input_sha256'].items():
        if digest(contained(root,relative))!=expected:raise ValueError('Partition modifiee pendant evaluation')
    verify_assets(root,policy)
    result={'status':'complete','evaluation_id':auth['evaluation_id'],'rows':len(y),'groups':controls.group_id.nunique(),
            'fits_executed':0,'models_modified':False,'thresholds_changed':False,'private_output':output.relative_to(root).as_posix(),
            'protocol_sha256':digest(root/PROTOCOL_PATH),'lock_sha256':digest(root/LOCK_PATH)}
    dump(output/'completed.json',result);return result

def main():
    parser=argparse.ArgumentParser(description='Evaluation finale fermee sans autorisation privee explicite')
    parser.add_argument('--authorization',type=Path);args=parser.parse_args()
    try:print(json.dumps(run_final_evaluation(ROOT,args.authorization),ensure_ascii=False,indent=2))
    except PermissionError as err:print(str(err));raise SystemExit(3)

if __name__=='__main__':main()
