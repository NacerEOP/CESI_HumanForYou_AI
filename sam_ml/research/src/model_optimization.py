"""Grille bornee et ajustement complet uniquement sur le train courant."""
import time,warnings
import numpy as np
from sklearn.exceptions import ConvergenceWarning,NotFittedError
from sklearn.utils.validation import check_is_fitted
from model_templates import make_model_pipeline
from model_selection import class_balance
from model_evaluation import positive_probability,binary_metrics
from calibration_analysis import probability_metrics
from preprocess_validation import assert_training_statistics,parameter_hash
from evaluation_diagnostics import model_complexity

def configuration_grid():
    configs=[]
    for variant in ['A','C']:
        def add(model,slug,params,weight,hypothesis):
            configs.append({'config_id':f'opt_v1_{variant}_{model}_{slug}','model':model,'variant':variant,
                            'params':params,'weight_policy':weight,'calibration':'none',
                            'hypothesis':hypothesis,'preprocessing':{'ordinal_strategy':'mode','indicators':False,'scaler':'standard'}})
        for c in [.01,.1,1.,10.]:
            add('logistic','l2_C'+str(c).replace('.','p'),{'C':c,'solver':'liblinear','l1_ratio':0.,'max_iter':2000,'tol':1e-4,'random_state':42},None,
                'Effet isole de C, regularisation L2 ; solver commun pour comparaison L1/L2.')
        add('logistic','l2_balanced',{'C':1.,'solver':'liblinear','l1_ratio':0.,'max_iter':2000,'tol':1e-4,'random_state':42},'balanced',
            'Ponderation seule par rapport a L2 C=1, meme solver.')
        add('logistic','l1_C1',{'C':1.,'solver':'liblinear','l1_ratio':1.,'max_iter':2000,'tol':1e-4,'random_state':42},None,
            'L1 contre L2 a C=1, ponderation et solver identiques.')
        add('decision_tree','pruned',{'max_depth':5,'min_samples_leaf':12,'min_samples_split':24,'criterion':'gini','ccp_alpha':.001,'random_state':42},None,
            'Bloc de regularisation predefini face a arbre libre historique ; pas attribution isolee des effets combines.')
        for weight in [None,'balanced']:
            add('random_forest','regular_'+str(weight),{'n_estimators':100,'max_depth':8,'min_samples_leaf':6,'min_samples_split':12,
                'max_features':'sqrt','max_samples':.8,'bootstrap':True,'oob_score':False,'n_jobs':1,'random_state':42},weight,
                'Foret contrainte ; effet de ponderation isole dans ce bloc, pas de score OOB.')
        add('gradient_boosting','initial',{'loss':'log_loss','n_estimators':100,'learning_rate':.1,'max_depth':3,'min_samples_leaf':1,'subsample':1.,'random_state':42},None,
            'Reference initiale conservee dans la grille interne.')
        for weight in [None,'balanced']:
            add('gradient_boosting','regular_'+str(weight),{'loss':'log_loss','n_estimators':200,'learning_rate':.05,'max_depth':2,
                'min_samples_leaf':12,'subsample':.8,'random_state':42},weight,
                'Moins de profondeur et feuilles plus grandes ; ponderation comparee a architecture identique.')
    assert len(configs)==24 and len({c['config_id'] for c in configs})==24
    return configs

def make_optimized_pipeline(frame,config):
    if set(frame)&{'employee_id','group_id','partition','attrition','age','gender','marital_status'}:raise ValueError('Predicteur interdit')
    cw=config['weight_policy'] if config['model']!='gradient_boosting' else None
    pipe=make_model_pipeline(frame,model=config['model'],class_weight=cw,**config['preprocessing'])
    pipe.named_steps['model'].set_params(**config['params'])
    pipe.named_steps['preprocess'].set_output(transform='pandas')
    return pipe

def fit_training_pipeline(frame,y,config):
    pipe=make_optimized_pipeline(frame,config)
    try:check_is_fitted(pipe)
    except NotFittedError:pass
    else:raise ValueError('Pipeline deja ajuste')
    weights,values=class_balance(y)
    kwargs={'model__sample_weight':values} if config['model']=='gradient_boosting' and config['weight_policy']=='balanced' else {}
    started=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');pipe.fit(frame,y,**kwargs)
    seconds=time.perf_counter()-started
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):raise RuntimeError('Convergence non resolue : arret de campagne')
    prep=pipe.named_steps['preprocess'];assert_training_statistics(prep,frame,config['preprocessing'])
    transformed=prep.transform(frame)
    if len(transformed)!=len(frame) or not np.isfinite(transformed.to_numpy(dtype=float)).all():raise ValueError('Matrice transformee invalide')
    meta={'fit_seconds':seconds,'train_rows':len(frame),'train_positives':int(np.asarray(y).sum()),
          'class0_weight':weights[0] if config['weight_policy']=='balanced' else 1.,
          'class1_weight':weights[1] if config['weight_policy']=='balanced' else 1.,
          'sample_weight_passed':bool(kwargs),'weights_from_train_only':True,'fresh_pipeline':True,
          'preprocessing_train_only_verified':True,'features_after':transformed.shape[1],
          'n_iter':int(np.max(pipe.named_steps['model'].n_iter_)) if hasattr(pipe.named_steps['model'],'n_iter_') else None,
          'warnings_count':len(caught),'warnings':' | '.join(str(w.message) for w in caught),
          **model_complexity(pipe.named_steps['model'])}
    return pipe,meta

def probabilities_without_fit(pipe,frame):
    prep=pipe.named_steps['preprocess'];before=parameter_hash(prep)
    started=time.perf_counter();p=positive_probability(pipe,frame);seconds=time.perf_counter()-started
    if parameter_hash(prep)!=before:raise ValueError('Preprocessor modifie pendant validation')
    return p,seconds

def all_scores(y,p,threshold=.5):
    return {**binary_metrics(y,np.asarray(p)>=threshold,p),**probability_metrics(y,p)}
