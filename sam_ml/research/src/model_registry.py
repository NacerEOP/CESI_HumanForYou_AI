"""Campagne initiale préspécifiée : 21 configurations, cinq folds communs."""
from model_templates import make_model_pipeline

MODELS=['logistic','decision_tree','random_forest','gradient_boosting']
PREPROCESSING={'ordinal_strategy':'mode','indicators':False,'scaler':'standard'}
FIXED_PARAMS={
 'dummy':{'strategy':'most_frequent','random_state':42},
 'logistic':{'C':1.0,'l1_ratio':0.0,'solver':'lbfgs','max_iter':1000,'tol':1e-4,'class_weight':None,'random_state':42},
 'decision_tree':{'criterion':'gini','max_depth':None,'min_samples_split':2,'min_samples_leaf':1,'ccp_alpha':0.0,'class_weight':None,'random_state':42},
 'random_forest':{'n_estimators':100,'criterion':'gini','max_depth':None,'max_features':'sqrt','min_samples_leaf':1,
                  'bootstrap':True,'oob_score':False,'n_jobs':1,'class_weight':None,'random_state':42},
 'gradient_boosting':{'loss':'log_loss','n_estimators':100,'learning_rate':.1,'max_depth':3,'subsample':1.0,'random_state':42}}

def initial_plan(variants):
    plan=[]
    for variant in ['A','B','C','D','E']:
        for model in (['dummy']+MODELS if variant=='A' else MODELS):
            plan.append({'experiment_id':f'initial_v1_{variant}_{model}','variant':variant,'model':model,
                         'features':variants[variant],'fixed_parameters':FIXED_PARAMS[model],
                         'preprocessing':PREPROCESSING,'seed':42,'folds':[1,2,3,4,5],
                         'class_weight':None,'resampling':None,'decision_rule':'estimator.predict default; no threshold tuning'})
    return plan

def build_initial_pipeline(frame,model):
    if model not in FIXED_PARAMS:raise ValueError('Modèle non prévu au registre')
    pipe=make_model_pipeline(frame,model=model,class_weight=None,**PREPROCESSING)
    pipe.named_steps['model'].set_params(**FIXED_PARAMS[model])
    pipe.named_steps['preprocess'].set_output(transform='pandas')
    return pipe
