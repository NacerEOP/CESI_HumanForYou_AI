"""Contrôles purs pour les calibrations et le budget ; aucun lancement de campagne."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

def validate_crossfit_sources(fit_groups,calibration_groups,evaluation_groups,provenance):
    """Calibration sur OOF : chaque score doit provenir d'un train sans son groupe."""
    fit=set(fit_groups);cal=set(calibration_groups);ev=set(evaluation_groups)
    if fit&ev or cal&ev:raise ValueError('Evaluation partagee avec apprentissage/calibration')
    if not cal.issubset(fit):raise ValueError('OOF de calibration hors du train courant')
    if set(provenance)!=cal:raise ValueError('Provenance OOF incomplete')
    for group,source_train in provenance.items():
        if group in set(source_train) or set(source_train)-fit or set(source_train)&ev:
            raise ValueError('Score de calibration non hors-groupe')
    return True

def project_budget():
    # 12 non calibrés ; A/C × sigmoid/isotonic, réutilisation des bases par méthode.
    return {'core_inner_base':12*5*3,'calibration_inner_base_shared':2*5*3*3,
            'inner_calibrators':2*2*5*3,'core_outer_refits':12*5,
            'calibration_outer_base_shared':2*5,'outer_calibrators':2*2*5,
            'final_selection_additional':0,'learning_curve_base':2*3*5,
            'full_development_after_adoption_max':2}

class OOFProbabilityCalibrator:
    """Sigmoïde de type Platt sur logit, ou isotone ; provenance OOF obligatoire."""
    def __init__(self,method='sigmoid'):self.method=method
    def fit(self,p,y,groups,evaluation_groups,provenance):
        p=np.asarray(p,dtype=float);y=np.asarray(y,dtype=int);groups=np.asarray(groups)
        if len(p)!=len(y) or len(y)!=len(groups) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
            raise ValueError('Scores/cibles non conformes')
        labels=pd.DataFrame({'group':groups,'y':y}).groupby('group').y
        if not labels.nunique().eq(1).all() or set(y)!={0,1}:raise ValueError('Cibles de groupes incoherentes')
        counts=labels.first().value_counts()
        if counts.min()<20:raise ValueError('Calibration exige 20 groupes de chaque classe')
        validate_crossfit_sources(groups,groups,evaluation_groups,provenance)
        if self.method=='sigmoid':
            self.model_=LogisticRegression(C=1e6,solver='lbfgs',tol=1e-8,max_iter=2000,random_state=42)
            self.model_.fit(self._logit(p),y)
            if self.model_.coef_[0,0]<=0:raise ValueError('Calibration non croissante : arret, pas de retournement des scores')
        elif self.method=='isotonic':
            self.model_=IsotonicRegression(y_min=0.,y_max=1.,increasing=True,out_of_bounds='clip').fit(p,y)
        else:raise ValueError('Methode de calibration inconnue')
        return self
    @staticmethod
    def _logit(p):
        p=np.clip(p,1e-12,1-1e-12)
        return np.log(p/(1-p)).reshape(-1,1)
    def predict(self,p):
        p=np.asarray(p,dtype=float)
        if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('Probabilites invalides')
        if self.method=='sigmoid':return self.model_.predict_proba(self._logit(p))[:,list(self.model_.classes_).index(1)]
        return self.model_.predict(p)

def accept_candidate(reference,candidate):
    """Garde d'adoption proposée, pas une autorisation de remplacement automatique."""
    # Toutes les statistiques ici doivent provenir du comparateur apparié préenregistré.
    required=['delta_ap_mean','delta_ap_bootstrap_lower','folds_ap_nonnegative',
              'delta_brier','delta_log_loss','delta_f1','delta_recall','delta_fpr',
              'ap_fold_std','gap_ap','fairness_noninferiority_established']
    if set(required)-set(candidate):raise ValueError('Preuves incompletes')
    numeric=[candidate[k] for k in required if k!='fairness_noninferiority_established']
    if not np.isfinite(numeric).all():return False
    return bool(candidate['delta_ap_mean']>=.02 and candidate['delta_ap_bootstrap_lower']>0
        and candidate['folds_ap_nonnegative']>=4 and candidate['delta_brier']<=.005
        and candidate['delta_log_loss']<=.02 and candidate['delta_f1']>=-.02
        and candidate['delta_recall']>=-.03 and candidate['delta_fpr']<=.02
        and candidate['ap_fold_std']<=reference['ap_fold_std']+.02
        and candidate['gap_ap']<=reference['gap_ap']
        and candidate['fairness_noninferiority_established'] is True)

def accept_calibration(candidate):
    """Voie distincte : gain de pertes, pas affirmation d'un gain de classement."""
    required=['delta_ap_mean','delta_roc_auc','delta_ap_bootstrap_lower','delta_brier',
        'delta_brier_bootstrap_upper','delta_log_loss','folds_brier_improved','secondary_guards_passed']
    if set(required)-set(candidate):raise ValueError('Preuves de calibration incompletes')
    if not np.isfinite([candidate[k] for k in required if k!='secondary_guards_passed']).all():return False
    return bool(candidate['delta_ap_mean']>=-.005 and candidate['delta_roc_auc']>=-.005
        and candidate['delta_ap_bootstrap_lower']>=-.005 and candidate['delta_brier']<=-.005
        and candidate['delta_brier_bootstrap_upper']<0 and candidate['delta_log_loss']<=-.01
        and candidate['folds_brier_improved']>=4 and candidate['secondary_guards_passed'] is True)

def count_learning_groups(folds,controls,y):
    """Sous-ensembles emboîtés du train, aucun changement des partitions originales."""
    if not controls.index.equals(y.index) or not controls[['employee_id','group_id']].equals(folds[['employee_id','group_id']]):
        raise ValueError('Alignement invalide')
    grouped=controls.assign(_y=y.to_numpy()).groupby('group_id')
    if not grouped.size().eq(3).all() or not grouped._y.nunique().eq(1).all():raise ValueError('Familles incoherentes')
    assignments=[];counts=[]
    for outer in range(1,6):
        train=controls.loc[folds.validation_fold.ne(outer)].assign(_y=y.loc[folds.validation_fold.ne(outer)].to_numpy())
        labels=train.groupby('group_id')._y.first()
        rng=np.random.default_rng(42+outer)
        ordered={c:rng.permutation(sorted(labels[labels.eq(c)].index)).tolist() for c in [0,1]}
        members={fraction:set(g for c in [0,1] for g in ordered[c][:int(np.floor(len(ordered[c])*fraction))]) for fraction in [.25,.5,.75,1.]}
        assert members[.25]<=members[.5]<=members[.75]<=members[1.]
        for g in sorted(labels.index):
            assignments.append({'outer_fold':outer,'group_id':g,**{f'in_{int(f*100)}':g in members[f] for f in members}})
        for f,groups in members.items():
            positives=int(labels.loc[list(groups)].sum())
            counts.append({'outer_fold':outer,'fraction':f,'groups':len(groups),'rows':3*len(groups),'positive_groups':positives,'positive_rows':3*positives})
    return pd.DataFrame(assignments),pd.DataFrame(counts)
