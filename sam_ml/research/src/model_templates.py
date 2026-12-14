"""Pipelines futurs non ajustés ; aucune expérimentation prédictive ici."""
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import make_scorer,f1_score,precision_score,recall_score
from development_protocol import make_preprocessor

METRICS={'f1':'f1','precision':'precision','recall':'recall','balanced_accuracy':'balanced_accuracy',
         'roc_auc':'roc_auc','average_precision':'average_precision'}

def comparison_scorers():
    """Scorers futurs : classe Yes=1 et dénominateur nul explicitement défini."""
    scorers=dict(METRICS)
    for name,function in [('f1',f1_score),('precision',precision_score),('recall',recall_score)]:
        scorers[name]=make_scorer(function,pos_label=1,zero_division=0)
    return scorers

def make_model_pipeline(frame,model='logistic',class_weight=None,**preprocessing_options):
    if class_weight not in (None,'balanced'):raise ValueError('Comparer None et balanced dans un premier protocole')
    choices={
        'logistic':lambda:LogisticRegression(max_iter=1000,random_state=42,class_weight=class_weight),
        'decision_tree':lambda:DecisionTreeClassifier(random_state=42,class_weight=class_weight),
        'random_forest':lambda:RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1,class_weight=class_weight),
        'gradient_boosting':lambda:GradientBoostingClassifier(random_state=42),
        'dummy':lambda:DummyClassifier(strategy='prior',random_state=42)}
    if model not in choices:raise ValueError('Famille de modèle inconnue')
    if class_weight is not None and model in ('gradient_boosting','dummy'):
        raise ValueError('class_weight non supporté ici ; GB : fournir des sample_weight calculés sur y_train seulement')
    family='linear' if model=='logistic' else 'tree'
    return Pipeline([('preprocess',make_preprocessor(frame,family=family,**preprocessing_options)),('model',choices[model]())])

def training_sample_weights(y_train,mode=None):
    """Pour un futur fit du Gradient Boosting ; ne reçoit que y_train."""
    if mode is None:return None
    if mode!='balanced':raise ValueError('Pondération inconnue')
    return compute_sample_weight(class_weight='balanced',y=y_train)
