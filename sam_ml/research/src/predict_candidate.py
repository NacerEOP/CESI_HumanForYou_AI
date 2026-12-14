"""Appliquer le seuil enregistre, sans nouvel ajustement ou export individuel."""
import json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from model_evaluation import positive_probability

def predict_candidate(frame,manifest_path,root=None):
    root=Path(root) if root is not None else Path(__file__).resolve().parents[1]
    manifest=json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    features=manifest['config']['features'];threshold=float(manifest['threshold'])
    if len(features)!=len(set(features)) or list(frame.columns)!=features:raise ValueError('Schema du candidat different du manifeste')
    if set(features)&{'employee_id','group_id','partition','attrition','age','gender','marital_status'}:raise ValueError('Predicteur interdit')
    if not np.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('Seuil invalide')
    path=(root/manifest['model_path']).resolve()
    if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['model_sha256']:raise ValueError('Objet appris non conforme')
    pipeline=joblib.load(path);p=positive_probability(pipeline,frame)
    return pd.DataFrame({'p_yes':p,'y_pred':(p>=threshold).astype(int)},index=frame.index)
