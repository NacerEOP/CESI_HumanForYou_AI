"""Campagne 11ter autorisée, bornée et groupée. Jamais d'accès au test final."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from contextlib import contextmanager
from importlib.metadata import version
from unittest.mock import patch
import builtins,hashlib,json,sys,time,warnings
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from merge_datasets import load_development
from model_selection import academic_threshold
from model_evaluation import positive_probability,binary_metrics
from calibration_analysis import probability_metrics
from threshold_analysis import decision_metrics
from candidate_factory import make_candidate
from controls import OOFProbabilityCalibrator

OUT=ROOT/'results/metrics/amelioration_avancee_v1'
MODELS=ROOT/'models/amelioration_avancee_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n',encoding='utf-8')
def csv(p,frame):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(p,index=False)
def score(y,p,t=.5):
    return {**binary_metrics(y,np.asarray(p)>=t,p),**probability_metrics(y,p),**decision_metrics(y,np.asarray(p)>=t)}

def choose(rows):
    """Uniquement des résultats internes ; convention de complexité préenregistrée."""
    f=pd.DataFrame(rows).copy();m=f.ap_mean.max();f=f.loc[f.ap_mean>=m-.005-1e-12]
    return f.sort_values(['n_features','calibrated','complexity','brier','ap_std','config_id'],kind='stable').iloc[0].to_dict()

def complexity(c):
    p=c['params'];p=p.get('base',p)
    trees=p.get('iterations',p.get('max_iter',p.get('n_estimators',200)))
    leaves=p.get('max_leaf_nodes') or 2**p.get('depth',p.get('max_depth',2))
    return trees*leaves

class FitLedger:
    CAPS={'core_inner':180,'cal_inner_base':90,'cal_inner':60,'core_outer':60,'cal_outer_base':10,'cal_outer':20,'learning':30}
    def __init__(self,path,clock_start=None):
        self.path=Path(path);self.events=[];self.clock_start=clock_start or time.perf_counter()
        if self.path.exists():raise FileExistsError('Journal existant : pas de nouvelle campagne ni retry implicite')
    def fit(self,key,phase,fn,metadata):
        if any(e['key']==key for e in self.events):raise ValueError('Fit duplique')
        if phase not in self.CAPS or sum(e['phase']==phase for e in self.events)>=self.CAPS[phase]:raise ValueError('Budget de phase depasse')
        if len(self.events)>=450 or time.perf_counter()-self.clock_start>5400:raise ValueError('Budget total/temps depasse')
        e=dict(key=key,phase=phase,status='started',**metadata);self.events.append(e);dump(self.path,self.events)
        start=time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as found:
                warnings.simplefilter('always');obj=fn()
            e['warnings']=[str(w.message) for w in found]
            if found:raise RuntimeError('Warning non resolu : '+str(found[0].message))
            e.update(status='complete',seconds=time.perf_counter()-start)
            return obj
        except BaseException as exc:
            e.update(status='failed',seconds=time.perf_counter()-start,error=repr(exc));raise
        finally:
            dump(self.path,self.events)
            if len(self.events)%10==0:print(f"Fits comptabilises : {len(self.events)}/450",flush=True)

@contextmanager
def development_guard():
    old_open=builtins.open;old_path_open=Path.open
    def check(p):
        if not isinstance(p,(str,bytes,Path)):return
        p=Path(p).resolve()
        if p.is_relative_to(ROOT/'data') and not (p.is_relative_to(ROOT/'data/processed/development') or p.name in ['feature_sets.json','split_manifest.json']):
            raise RuntimeError('Acces interdit hors developpement : '+str(p))
    def op(p,*a,**k):check(p);return old_open(p,*a,**k)
    def pop(p,*a,**k):check(p);return old_path_open(p,*a,**k)
    with patch('builtins.open',op),patch.object(Path,'open',pop):yield

class Campaign:
    def __init__(self):
        self.proposal=json.loads((HERE/'manifests/proposal.json').read_text(encoding='utf-8'))
        auth=json.loads((ROOT/'authorizations_private/11ter_campaign.json').read_text(encoding='utf-8'))
        assert auth['approved'] is True and auth['scope']=='development_only_11ter_v1'
        assert auth['proposal_sha256']==sha(HERE/'manifests/proposal.json')
        assert auth['protocol_sha256']==sha(ROOT/'docs/PROTOCOLE_AMELIORATION_AVANCEE.md')
        self.auth=auth
        expected=self.proposal['dependency_checks']['common_versions']
        assert all(version(p)==v for p,v in expected.items())
        assert version('catboost')=='1.2.10' and sys.version.split()[0]=='3.12.10'
        snapshot=json.loads((OUT/'protected_snapshot.json').read_text(encoding='utf-8'))
        # Pas de hachage des bruts ici : les 334 preuves viennent du préflight sans valeur de test.
        for p,h in snapshot.items():
            if p.startswith('data/') and not p.startswith('data/processed/development/') and p not in ['data/processed/feature_sets.json','data/processed/split_manifest.json']:continue
            assert sha(ROOT/p)==h,p
        self.snapshot=snapshot
        a,b,self.y,self.controls=load_development(ROOT)
        self.frames={d:b[columns].copy() for d,columns in self.proposal['feature_sets'].items() if d in ['A','C']}
        self.frames['F']=self.frames['A'];self.frames['G']=self.frames['C']
        self.folds=pd.read_csv(ROOT/self.proposal['frozen_outer_folds'],dtype={'employee_id':'string','group_id':'string'})
        assert self.folds[['employee_id','group_id']].equals(self.controls)
        self.inner=pd.read_csv(ROOT/self.proposal['frozen_inner_folds'],dtype={'employee_id':'string','group_id':'string'})
        self.third=pd.read_csv(ROOT/self.proposal['third_level_folds'],dtype={'group_id':'string'})
        self.configs=self.proposal['configurations'];self.byid={c['id']:c for c in self.configs}
        self.ledger=FitLedger(OUT/'campaign_fit_log.json')
        self.inner_summary=[];self.outer_results=[];self.inner_vectors={};self.outer_vectors={};self.base={};self.routes=[]
        self.indices=np.arange(len(self.y));self.groups=self.controls.group_id.to_numpy()
        dump(OUT/'campaign_started.json',dict(status='started',authorization=auth,source_hashes={p.name:sha(p) for p in HERE.glob('*.py')},test_read=False))

    def check_split(self,train,val):
        assert len(set(train))==len(train) and len(set(val))==len(val) and not set(train)&set(val)
        assert not set(self.groups[train])&set(self.groups[val])
        assert set(self.y.iloc[train])=={0,1} and set(self.y.iloc[val])=={0,1}
        assert self.controls.iloc[train].groupby('group_id').size().eq(3).all()

    def fit_base(self,c,train,val,key,phase):
        self.check_split(train,val);frame=self.frames[c['dataset']]
        pipe=make_candidate(frame,c)
        def fit():
            kwargs={'features__groups':self.controls.iloc[train].group_id} if c['dataset'] in ['F','G'] else {}
            return pipe.fit(frame.iloc[train],self.y.iloc[train],**kwargs)
        pipe=self.ledger.fit(key,phase,fit,dict(config_id=c['id'],train_rows=len(train),validation_rows=len(val),
            train_groups=len(set(self.groups[train])),validation_groups=len(set(self.groups[val])),shared_groups=0))
        before=joblib.hash(pipe)
        pt=positive_probability(pipe,frame.iloc[train]);pv=positive_probability(pipe,frame.iloc[val])
        assert joblib.hash(pipe)==before
        return pipe,pt,pv

    def historic(self,variant,outer=None):
        folder='inner_final' if outer is None else 'inner_outer_'+str(outer)
        p=ROOT/f'results/metrics/optimisation_private/{folder}/opt_v1_{variant}_gradient_boosting_regular_None.csv'
        f=pd.read_csv(p,dtype={'employee_id':'string','group_id':'string'})
        assert sha(p)==self.snapshot[p.relative_to(ROOT).as_posix()]
        ids=self.controls.employee_id
        ix=ids.reset_index().set_index('employee_id')['index'].loc[f.employee_id].to_numpy()
        assert np.array_equal(f.y_true.to_numpy(),self.y.iloc[ix].to_numpy())
        assert f.group_id.tolist()==self.controls.iloc[ix].group_id.tolist()
        return f,ix

    def provenance(self,indices,fold_vector):
        groupfold=pd.DataFrame({'g':self.groups[indices],'f':np.asarray(fold_vector)}).groupby('g').f
        assert groupfold.nunique().eq(1).all()
        gf=groupfold.first();return {g:set(gf.index[gf.ne(v)]) for g,v in gf.items()}

    def add_inner(self,c,outer,indices,prob,fold_vector):
        assert np.isfinite(prob).all();t=academic_threshold(self.y.iloc[indices],prob)['threshold']
        aps=[average_precision_score(self.y.iloc[indices[np.asarray(fold_vector)==j]],prob[np.asarray(fold_vector)==j]) for j in [1,2,3]]
        row=dict(config_id=c['id'],outer_fold=outer,ap_mean=float(np.mean(aps)),ap_std=float(np.std(aps,ddof=1)),
            n_features=len(c['features']),calibrated=c['algorithm']=='calibrated_gradient_boosting',complexity=complexity(c),
            threshold=t,**score(self.y.iloc[indices],prob,t))
        self.inner_summary.append(row);self.inner_vectors[(outer,c['id'])]=(indices,prob)
        f=self.controls.iloc[indices].copy();f['y_true']=self.y.iloc[indices].to_numpy();f['p_yes']=prob;f['inner_fold']=fold_vector
        csv(OUT/f'inner_oof/{outer}_{c["id"]}.csv',f)

    def add_outer(self,c,outer,train,val,pt,pv,pipe=None,calibrator=None):
        inner=next(r for r in self.inner_summary if r['outer_fold']==outer and r['config_id']==c['id'])
        t=inner['threshold']
        row=dict(config_id=c['id'],outer_fold=outer,dataset=c['dataset'],algorithm=c['algorithm'],threshold=t,
            train_rows=len(train),validation_rows=len(val),shared_groups=0,
            **{'train_'+k:v for k,v in score(self.y.iloc[train],pt,.5).items()},
            **{'validation_'+k:v for k,v in score(self.y.iloc[val],pv,t).items()},
            **{'native_'+k:v for k,v in score(self.y.iloc[val],pv,.5).items()})
        self.outer_results.append(row);self.outer_vectors[(outer,c['id'])]=(val,pv,pt)
        f=self.controls.iloc[val].copy();f['y_true']=self.y.iloc[val].to_numpy();f['p_yes']=pv;f['y_pred']=(pv>=t).astype(int);f['fold']=outer;f['threshold']=t
        csv(OUT/f'outer_oof/{outer}_{c["id"]}.csv',f)
        if pipe is not None:joblib.dump(pipe,MODELS/f'outer_{outer}_{c["id"]}.joblib')
        if calibrator is not None:joblib.dump(calibrator,MODELS/f'outer_{outer}_{c["id"]}_calibrator.joblib')

    def run(self):
        # Références dans l'environnement commun AVANT les nouveaux modèles.
        for outer in range(1,6):
            train=self.indices[self.folds.validation_fold.ne(outer)];val=self.indices[self.folds.validation_fold.eq(outer)]
            for variant in ['A','C']:
                cal=next(c for c in self.configs if c['algorithm']=='calibrated_gradient_boosting' and c['dataset']==variant)
                base={**cal,'algorithm':'gradient_boosting','params':cal['params']['base']}
                pipe,pt,pv=self.fit_base(base,train,val,f'base_outer_{outer}_{variant}','cal_outer_base')
                cached,ix=self.historic(variant)
                cached=cached.set_index('employee_id').loc[self.controls.iloc[val].employee_id]
                assert np.allclose(pv,cached.p_yes,rtol=1e-10,atol=1e-12),'Reference non reproductible'
                joblib.dump(pipe,MODELS/f'base_outer_{outer}_{variant}.joblib')
                self.base[(outer,variant)]=(pipe,pt,pv)
        print('Dix references reproduites dans le nouvel environnement.',flush=True)
        for outer in range(1,6):
            train=self.indices[self.folds.validation_fold.ne(outer)];val=self.indices[self.folds.validation_fold.eq(outer)]
            assignment=self.inner.loc[self.inner.outer_fold.eq(outer)].set_index('employee_id').inner_validation_fold
            iv=self.controls.iloc[train].employee_id.map(assignment).to_numpy()
            assert not pd.isna(iv).any()
            for c in self.configs:
                if c['algorithm']=='calibrated_gradient_boosting':continue
                p=np.full(len(train),np.nan)
                for j in [1,2,3]:
                    it=train[iv!=j];vv=train[iv==j]
                    _,_,part=self.fit_base(c,it,vv,f'inner_{outer}_{j}_{c["id"]}','core_inner');p[iv==j]=part
                self.add_inner(c,outer,train,p,iv)
                pipe,pt,pv=self.fit_base(c,train,val,f'outer_{outer}_{c["id"]}','core_outer')
                self.add_outer(c,outer,train,val,pt,pv,pipe=pipe)
            for variant in ['A','C']:
                calconfigs=[c for c in self.configs if c['algorithm']=='calibrated_gradient_boosting' and c['dataset']==variant]
                base={**calconfigs[0],'algorithm':'gradient_boosting','params':calconfigs[0]['params']['base']}
                cached,cache_ix=self.historic(variant,outer)
                cached=cached.set_index('employee_id').loc[self.controls.iloc[train].employee_id]
                assert np.array_equal(cached.inner_fold,iv)
                inner_probs={c['id']:np.full(len(train),np.nan) for c in calconfigs}
                for j in [1,2,3]:
                    it=train[iv!=j];vv=train[iv==j]
                    sub=self.third.loc[self.third.outer_fold.eq(outer)&self.third.inner_fold.eq(j)].set_index('group_id').calibration_subfold
                    subfold=self.controls.iloc[it].group_id.map(sub).to_numpy();assert not pd.isna(subfold).any()
                    raw_oof=np.full(len(it),np.nan)
                    for k in [1,2,3]:
                        _,_,p=self.fit_base(base,it[subfold!=k],it[subfold==k],f'sub_{outer}_{j}_{k}_{variant}','cal_inner_base')
                        raw_oof[subfold==k]=p
                    provenance=self.provenance(it,subfold)
                    for c in calconfigs:
                        cal=OOFProbabilityCalibrator(c['params']['method'])
                        self.ledger.fit(f'cal_inner_{outer}_{j}_{c["id"]}','cal_inner',
                            lambda:cal.fit(raw_oof,self.y.iloc[it],self.groups[it],self.groups[vv],provenance),
                            dict(config_id=c['id'],train_rows=len(it),validation_rows=len(vv),shared_groups=0))
                        inner_probs[c['id']][iv==j]=cal.predict(cached.p_yes.to_numpy()[iv==j])
                for c in calconfigs:
                    self.add_inner(c,outer,train,inner_probs[c['id']],iv)
                    cal=OOFProbabilityCalibrator(c['params']['method'])
                    provenance=self.provenance(train,iv)
                    self.ledger.fit(f'cal_outer_{outer}_{c["id"]}','cal_outer',
                        lambda:cal.fit(cached.p_yes,self.y.iloc[train],self.groups[train],self.groups[val],provenance),
                        dict(config_id=c['id'],train_rows=len(train),validation_rows=len(val),shared_groups=0))
                    _,pt,pv=self.base[(outer,variant)]
                    self.add_outer(c,outer,train,val,cal.predict(pt),cal.predict(pv),calibrator=cal)
            rows=[r for r in self.inner_summary if r['outer_fold']==outer]
            for scope,allowed in [('all',rows),('professional',[r for r in rows if self.byid[r['config_id']]['dataset'] in ['A','F']]),
                                  ('attendance',[r for r in rows if self.byid[r['config_id']]['dataset'] in ['C','G']])]:
                chosen=choose(allowed);self.routes.append(dict(outer_fold=outer,scope=scope,config_id=chosen['config_id']))
            csv(OUT/'inner_results.csv',pd.DataFrame(self.inner_summary));csv(OUT/'outer_results.csv',pd.DataFrame(self.outer_results));csv(OUT/'routes.csv',pd.DataFrame(self.routes))
            print(f'Pli externe {outer}/5 termine.',flush=True)
        curves=pd.read_csv(OUT/'learning_curve_group_assignments_private.csv',dtype={'group_id':'string'})
        learning=[]
        for outer in range(1,6):
            val=self.indices[self.folds.validation_fold.eq(outer)]
            for fraction in [25,50,75]:
                gs=set(curves.loc[curves.outer_fold.eq(outer)&curves[f'in_{fraction}'],'group_id'])
                train=self.indices[np.isin(self.groups,list(gs))]
                for variant in ['A','C']:
                    cal=next(c for c in self.configs if c['algorithm']=='calibrated_gradient_boosting' and c['dataset']==variant)
                    base={**cal,'algorithm':'gradient_boosting','params':cal['params']['base']}
                    _,pt,pv=self.fit_base(base,train,val,f'learning_{outer}_{fraction}_{variant}','learning')
                    learning.append(dict(outer_fold=outer,variant=variant,fraction=fraction/100,groups=len(gs),train_rows=len(train),
                        **{'train_'+k:v for k,v in score(self.y.iloc[train],pt).items()},
                        **{'validation_'+k:v for k,v in score(self.y.iloc[val],pv).items()}))
        csv(OUT/'learning_curves_new.csv',pd.DataFrame(learning))
        assert len(self.ledger.events)==450 and all(e['status']=='complete' for e in self.ledger.events)
        for phase,cap in self.ledger.CAPS.items():assert sum(e['phase']==phase for e in self.ledger.events)==cap
        for p,h in self.snapshot.items():
            if p.startswith('data/') and not p.startswith('data/processed/development/') and p not in ['data/processed/feature_sets.json','data/processed/split_manifest.json']:continue
            assert sha(ROOT/p)==h,p
        dump(OUT/'campaign_completed.json',dict(status='complete',fits=450,by_phase={p:sum(e['phase']==p for e in self.ledger.events) for p in self.ledger.CAPS},
            seconds=time.perf_counter()-self.ledger.clock_start,test_read=False,historical_models_modified=False,adoption_authorized=False,
            artifact_sha256={p.relative_to(ROOT).as_posix():sha(p) for folder in [OUT,MODELS] for p in folder.rglob('*') if p.is_file() and p.name!='campaign_completed.json'}))
        print('Campagne complete : 450 fits, test ferme, aucune adoption automatique.',flush=True)

def main():
    with development_guard(),threadpool_limits(1):Campaign().run()
if __name__=='__main__':main()
