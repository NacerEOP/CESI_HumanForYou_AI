"""Rapports déterministes des résultats 11ter, sans nouvel apprentissage."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve,precision_recall_curve
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'src'))
from run_campaign import OUT,MODELS,dump,csv,sha,score,choose,complexity,development_guard
from controls import accept_candidate,accept_calibration
from calibration_analysis import reliability_bins
from fairness_analysis import align_personal

FIG=ROOT/'results/figures/amelioration_avancee_v1'
KEYS=['accuracy','balanced_accuracy','precision','recall','f1','roc_auc','average_precision','brier','log_loss','fpr','fnr','alert_rate']
def mdtable(frame):
    f=frame.copy()
    for c in f:
        if pd.api.types.is_float_dtype(f[c]):f[c]=f[c].map(lambda x:f'{x:.5f}' if np.isfinite(x) else 'ND')
    return '\n'.join(['| '+' | '.join(f.columns)+' |','|'+'|'.join(['---']*len(f.columns))+'|']+
        ['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in f.itertuples(index=False,name=None)])

def aligned(frame,controls,y):
    frame=frame.set_index('employee_id').loc[controls.employee_id].reset_index()
    assert frame.employee_id.tolist()==controls.employee_id.tolist() and frame.group_id.tolist()==controls.group_id.tolist()
    assert np.array_equal(frame.y_true,y)
    assert frame.groupby('group_id').fold.nunique().eq(1).all()
    return frame

def fast_scores(y,p,pred):
    y=np.asarray(y);pred=np.asarray(pred);pos=y==1;neg=~pos
    tp=int((pred&pos).sum());fp=int((pred&neg).sum());fn=int((~pred&pos).sum());tn=int((~pred&neg).sum())
    div=lambda a,b:a/b if b else np.nan
    eps=np.finfo(float).eps;clipped=np.clip(p,eps,1-eps)
    return dict(accuracy=float((pred==pos).mean()),balanced_accuracy=.5*(div(tp,tp+fn)+div(tn,tn+fp)),
        recall=div(tp,tp+fn),precision=div(tp,tp+fp),f1=div(2*tp,2*tp+fp+fn),
        roc_auc=roc_auc_score(y,p) if pos.any() and neg.any() else np.nan,
        average_precision=average_precision_score(y,p) if pos.any() else np.nan,
        brier=float(np.mean((p-y)**2)),log_loss=float(-np.mean(y*np.log(clipped)+(1-y)*np.log(1-clipped))),
        fpr=div(fp,fp+tn),fnr=div(fn,tp+fn),alert_rate=float(pred.mean()))

def fairness_masks(personal,y,groups):
    masks={};rows=[]
    for attr in ['gender','age_band','marital_status']:
        for label in personal[attr].dropna().unique():
            mask=personal[attr].eq(label).to_numpy();ng=len(set(groups[mask]));pg=len(set(groups[mask&(y==1)]));ng0=len(set(groups[mask&(y==0)]))
            eligible=ng>=30 and pg>=10 and ng0>=10
            rows.append(dict(attribute=attr,category=str(label),groups=ng,positive_groups=pg,negative_groups=ng0,eligible=eligible))
            if eligible:masks[(attr,str(label))]=mask
    return masks,rows

def gaps(y,pred,masks,ix=None):
    result={}
    for attr in ['gender','age_band','marital_status']:
        rr=[];ff=[]
        for (a,label),mask in masks.items():
            if a!=attr:continue
            yy=y[mask] if ix is None else y[ix][mask[ix]]
            pp=pred[mask] if ix is None else pred[ix][mask[ix]]
            if len(yy)==0 or len(set(yy))<2:return None
            rr.append(float(pp[yy==1].mean()));ff.append(float(pp[yy==0].mean()))
        if len(rr)<2:return None
        result[attr]=(max(rr)-min(rr),max(ff)-min(ff))
    return result

def bootstrap_pair(candidate,reference,personal,repeats=2000):
    y=candidate.y_true.to_numpy(dtype=int);groups=candidate.group_id.to_numpy();folds=candidate.fold.to_numpy()
    p=candidate.p_yes.to_numpy();pr=reference.p_yes.to_numpy();pred=candidate.y_pred.to_numpy(dtype=bool);predr=reference.y_pred.to_numpy(dtype=bool)
    masks,support=fairness_masks(personal,y,groups);fairdraw={a:[] for a in ['gender','age_band','marital_status']};deltas=[]
    positions={f:[np.flatnonzero((folds==f)&(groups==g)) for g in sorted(set(groups[folds==f]))] for f in range(1,6)}
    rng=np.random.default_rng(42)
    for iteration in range(repeats):
        drawparts=[np.concatenate([blocks[k] for k in rng.integers(0,len(blocks),len(blocks))]) for blocks in positions.values()]
        differences=[]
        for ix in drawparts:
            a=fast_scores(y[ix],p[ix],pred[ix]);b=fast_scores(y[ix],pr[ix],predr[ix])
            differences.append({k:a[k]-b[k] for k in KEYS})
        deltas.append({k:float(np.mean([d[k] for d in differences])) for k in KEYS})
        ix=np.concatenate(drawparts);ga=gaps(y,pred,masks,ix);gb=gaps(y,predr,masks,ix)
        if ga is not None and gb is not None:
            for attr in fairdraw:fairdraw[attr].append((ga[attr][0]-gb[attr][0],ga[attr][1]-gb[attr][1]))
    values=pd.DataFrame(deltas)
    intervals=pd.DataFrame([dict(metric=k,lower=values[k].quantile(.025),upper=values[k].quantile(.975),valid=values[k].notna().sum(),repeats=repeats) for k in KEYS])
    fair=[]
    for attr,vals in fairdraw.items():
        a=np.asarray(vals)
        fair.append(dict(attribute=attr,valid=len(vals),recall_gap_delta_upper=float(np.quantile(a[:,0],.975)) if len(vals) else np.nan,
                         fpr_gap_delta_upper=float(np.quantile(a[:,1],.975)) if len(vals) else np.nan))
    fairness_established=all(r['valid']>=1900 and r['recall_gap_delta_upper']<=.05 and r['fpr_gap_delta_upper']<=.03 for r in fair)
    return intervals,pd.DataFrame(fair),support,fairness_established

def main():
    FIG.mkdir(parents=True,exist_ok=True)
    complete=json.loads((OUT/'campaign_completed.json').read_text(encoding='utf-8'));assert complete['fits']==450
    assert all(sha(ROOT/p)==h for p,h in complete['artifact_sha256'].items())
    proposal=json.loads((HERE/'manifests/proposal.json').read_text(encoding='utf-8'));configs=proposal['configurations'];byid={c['id']:c for c in configs}
    controls=pd.read_csv(ROOT/'data/processed/development/ids_and_groups.csv',dtype={'employee_id':'string','group_id':'string'})
    y=pd.read_csv(ROOT/'data/processed/development/y.csv').attrition.to_numpy(dtype=int)
    outer=pd.read_csv(OUT/'outer_results.csv');inner=pd.read_csv(OUT/'inner_results.csv');routes=pd.read_csv(OUT/'routes.csv')
    vectors={};rows=[];selection=[]
    def aggregate(config_id,f,sub,config):
        row=dict(config_id=config_id,dataset=config['dataset'],algorithm=config['algorithm'])
        for key in KEYS:
            row[key]=sub['validation_'+key].mean();row[key+'_std']=sub['validation_'+key].std(ddof=1)
            row[key+'_min']=sub['validation_'+key].min();row[key+'_max']=sub['validation_'+key].max()
            row['native_'+key]=sub['native_'+key].mean()
        row['train_ap']=sub.train_average_precision.mean();row['gap_ap']=row['train_ap']-row['average_precision']
        return row
    for c in configs:
        parts=[pd.read_csv(OUT/f'outer_oof/{k}_{c["id"]}.csv',dtype={'employee_id':'string','group_id':'string'}) for k in range(1,6)]
        f=aligned(pd.concat(parts),controls,y);vectors[c['id']]=f
        sub=outer.loc[outer.config_id.eq(c['id'])];assert len(sub)==5
        row=aggregate(c['id'],f,sub,c);rows.append(row)
        t=academic_threshold_for_report(y,f.p_yes)
        selection.append(dict(config_id=c['id'],ap_mean=row['average_precision'],ap_std=row['average_precision_std'],
            n_features=len(c['features']),calibrated=c['algorithm']=='calibrated_gradient_boosting',complexity=complexity(c),
            brier=score(y,f.p_yes,t)['brier'],threshold=t))
        csv(OUT/f'pooled_oof/{c["id"]}.csv',f)
    summary=pd.DataFrame(rows);csv(OUT/'comparison.csv',summary);csv(OUT/'final_selection.csv',pd.DataFrame(selection))
    winner=choose(selection)['config_id'];professional=choose([r for r in selection if byid[r['config_id']]['dataset'] in ['A','F']])['config_id']
    frozen_inner=pd.read_csv(ROOT/'results/metrics/optimisation/inner_configuration_results.csv')
    log=pd.read_csv(ROOT/'results/metrics/optimisation/fit_log.csv')
    historical={};baseline_rows={}
    for variant in ['A','C']:
        config_id=f'opt_v1_{variant}_gradient_boosting_regular_None'
        f=pd.read_csv(ROOT/f'results/metrics/optimisation_private/inner_final/{config_id}.csv',dtype={'employee_id':'string','group_id':'string'})
        f['fold']=f.inner_fold
        f['threshold']=[float(frozen_inner.loc[frozen_inner.scope.eq(f'outer_{k}')&frozen_inner.config_id.eq(config_id),'threshold'].iloc[0]) for k in f['fold']]
        f['y_pred']=(f.p_yes>=f.threshold).astype(int);f=aligned(f,controls,y);historical[variant]=f
        vals=[]
        for k,part in f.groupby('fold'):
            train=log.loc[log.scope.eq('final_selection')&log.config_id.eq(config_id)&log.inner_fold.eq(k)].iloc[0]
            vals.append(dict(**{'validation_'+key:value for key,value in score(part.y_true,part.p_yes,part.threshold.iloc[0]).items()},
                **{'native_'+key:value for key,value in score(part.y_true,part.p_yes,.5).items()},train_average_precision=train.train_average_precision))
        baseline_rows[variant]=aggregate('historical_'+variant,f,pd.DataFrame(vals),dict(dataset=variant,algorithm='gradient_boosting'))
    csv(OUT/'historical_fixed_reference.csv',pd.DataFrame(baseline_rows.values()))
    # Procédures choisies dans les plis internes, séparées des configurations fixes.
    routed=[]
    for scope in ['all','professional','attendance']:
        f=pd.concat([vectors[r.config_id].loc[vectors[r.config_id].fold.eq(r.outer_fold)] for r in routes.loc[routes.scope.eq(scope)].itertuples()])
        f=aligned(f,controls,y);csv(OUT/f'procedure_{scope}_oof.csv',f)
        for k,part in f.groupby('fold'):routed.append(dict(scope=scope,fold=k,**score(part.y_true,part.p_yes,part.threshold.iloc[0])))
    csv(OUT/'procedure_fold_metrics.csv',pd.DataFrame(routed))
    candidate=vectors[winner];reference=historical['C']
    personal=align_personal(pd.read_csv(ROOT/'data/processed/development/cv/personal_audit_only.csv',dtype={'employee_id':'string'}),controls)
    print('Bootstrap apparié du gagnant et audit de disparités : 2000 répétitions.',flush=True)
    intervals,fairci,support,fairpass=bootstrap_pair(candidate,reference,personal)
    csv(OUT/'winner_paired_bootstrap.csv',intervals);csv(OUT/'winner_fairness_gap_bootstrap.csv',fairci)
    actual=summary.set_index('config_id').loc[winner];ref=baseline_rows['C'];ci=intervals.set_index('metric')
    foldsbetter=sum(average_precision_score(g.y_true,g.p_yes)>=average_precision_score(reference.loc[reference.fold.eq(k),'y_true'],reference.loc[reference.fold.eq(k),'p_yes']) for k,g in candidate.groupby('fold'))
    evidence=dict(delta_ap_mean=float(actual.average_precision-ref['average_precision']),delta_ap_bootstrap_lower=float(ci.loc['average_precision','lower']),
        folds_ap_nonnegative=int(foldsbetter),delta_brier=float(actual.brier-ref['brier']),delta_log_loss=float(actual.log_loss-ref['log_loss']),
        delta_f1=float(actual.f1-ref['f1']),delta_recall=float(actual.recall-ref['recall']),delta_fpr=float(actual.fpr-ref['fpr']),
        ap_fold_std=float(actual.average_precision_std),gap_ap=float(actual.gap_ap),fairness_noninferiority_established=fairpass)
    pass_model=accept_candidate({'ap_fold_std':ref['average_precision_std'],'gap_ap':ref['gap_ap']},evidence)
    pass_calibration=False;cal_evidence=None
    if byid[winner]['algorithm']=='calibrated_gradient_boosting':
        # Comparateur de la même base, A ou C, exigé pour la voie calibration.
        v=byid[winner]['dataset']
        if v=='C':
            improved=sum(float(np.mean((g.p_yes-g.y_true)**2))<float(np.mean((reference.loc[reference.fold.eq(k),'p_yes']-reference.loc[reference.fold.eq(k),'y_true'])**2)) for k,g in candidate.groupby('fold'))
            guards=(evidence['delta_f1']>=-.02 and evidence['delta_recall']>=-.03 and evidence['delta_fpr']<=.02 and fairpass)
            cal_evidence=dict(delta_ap_mean=evidence['delta_ap_mean'],delta_roc_auc=float(actual.roc_auc-ref['roc_auc']),
                delta_ap_bootstrap_lower=evidence['delta_ap_bootstrap_lower'],delta_brier=evidence['delta_brier'],
                delta_brier_bootstrap_upper=float(ci.loc['brier','upper']),delta_log_loss=evidence['delta_log_loss'],
                folds_brier_improved=int(improved),secondary_guards_passed=guards)
            pass_calibration=accept_calibration(cal_evidence)
    decision=dict(winner=winner,professional_selection=professional,winner_parameters=byid[winner],
        selection_scores_not_independent=True,threshold_proposal=float(next(r['threshold'] for r in selection if r['config_id']==winner)),
        acceptance_evidence=evidence,ranking_route_passed=pass_model,calibration_route_passed=pass_calibration,
        calibration_evidence=cal_evidence,adoption_recommended=bool(pass_model or pass_calibration),adoption_authorized=False,
        final_test_read=False,full_development_fit_performed=False)
    dump(OUT/'candidate_proposal.json',decision)
    # Tableau d'équité agrégé, aucun salarié individuel rendu public.
    fairness=[]
    for name,f in [('winner',candidate),('historical_C',reference)]:
        for row in support:
            mask=personal[row['attribute']].astype(str).eq(row['category']).to_numpy()
            metrics=score(y[mask],f.p_yes.to_numpy()[mask],0.5) # remplacé par les décisions internes exactes ci-dessous
            from threshold_analysis import decision_metrics
            metrics=decision_metrics(y[mask],f.y_pred.to_numpy()[mask]) if row['eligible'] else {k:np.nan for k in ['recall','fpr','fnr','precision','alert_rate']}
            fairness.append(dict(model=name,**row,**metrics))
    csv(OUT/'fairness.csv',pd.DataFrame(fairness))
    make_figures(summary,baseline_rows,outer,candidate,reference)
    build_report(summary,baseline_rows,decision,intervals,fairci,complete)
    validate_outputs(summary,outer,vectors,decision,complete)
    print(json.dumps({'winner':winner,'ap':float(actual.average_precision),'baseline_ap':ref['average_precision'],
        'acceptance':decision['adoption_recommended'],'test_read':False},ensure_ascii=True),flush=True)

def academic_threshold_for_report(y,p):
    from model_selection import academic_threshold
    return academic_threshold(y,p)['threshold']

def make_figures(summary,baseline,outer,candidate,reference):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
    top=summary.sort_values('average_precision')
    fig,ax=plt.subplots(figsize=(10,7))
    ax.barh(top.config_id,top.average_precision,xerr=top.average_precision_std,color='#357c86',capsize=3)
    ax.axvline(baseline['C']['average_precision'],ls='--',color='#a54c32',label='GB C historique fixe')
    ax.set(xlabel='Average Precision moyenne ± écart-type des 5 plis',title='11ter — comparaison des configurations fixes, développement');ax.legend()
    fig.tight_layout();fig.savefig(FIG/'comparison_ap.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5));winner=candidate.p_yes.to_numpy()
    for label,f,color in [('Gagnant 11ter',candidate,'#357c86'),('GB C historique',reference,'#a54c32')]:
        fpr,tpr,_=roc_curve(f.y_true,f.p_yes);prec,rec,_=precision_recall_curve(f.y_true,f.p_yes)
        axes[0].plot(fpr,tpr,label=label,color=color);axes[1].plot(rec,prec,label=label,color=color)
    axes[0].plot([0,1],[0,1],'k--',alpha=.4);axes[0].set(xlabel='FPR',ylabel='Recall',title='ROC — OOF regroupées')
    axes[1].axhline(candidate.y_true.mean(),ls='--',color='grey');axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision–Recall — OOF regroupées')
    for ax in axes:ax.legend()
    fig.suptitle('Développement : 3 528 salariés / 1 176 familles — scores exposés à la sélection')
    fig.tight_layout();fig.savefig(FIG/'roc_pr.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6))
    for label,f in [('Gagnant',candidate),('GB C historique',reference)]:
        bins=reliability_bins(f.y_true,f.p_yes);ax.plot(bins.mean_probability,bins.observed_rate,'o-',label=label)
    ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Probabilité moyenne (bins fixes)',ylabel='Fréquence observée',title='Calibration OOF — développement');ax.legend()
    fig.tight_layout();fig.savefig(FIG/'calibration.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6));ax.scatter(summary.train_ap,summary.average_precision)
    for r in summary.itertuples():ax.annotate(r.config_id[-2:],(r.train_ap,r.average_precision),fontsize=8)
    ax.plot([0,1],[0,1],'k--',alpha=.4);ax.set(xlabel='AP entraînement moyenne',ylabel='AP validation moyenne',title='Écarts de généralisation — configurations fixes')
    fig.tight_layout();fig.savefig(FIG/'generalization.png');plt.close(fig)
    new=pd.read_csv(OUT/'learning_curves_new.csv');old=pd.read_csv(ROOT/'results/metrics/optimisation/fit_log.csv')
    extra=[]
    for v in ['A','C']:
        f=old.loc[old.scope.eq('final_selection')&old.config_id.eq(f'opt_v1_{v}_gradient_boosting_regular_None')]
        for r in f.itertuples():extra.append(dict(variant=v,fraction=1.,train_average_precision=r.train_average_precision,validation_average_precision=r.validation_average_precision))
    curves=pd.concat([new,pd.DataFrame(extra)]);fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,v in zip(axes,['A','C']):
        s=curves.loc[curves.variant.eq(v)].groupby('fraction')
        for key,label in [('train_average_precision','Entraînement'),('validation_average_precision','Validation')]:
            ax.errorbar(s[key].mean().index,s[key].mean(),yerr=s[key].std(),marker='o',capsize=3,label=label)
        ax.set(xlabel='Fraction des familles du train',ylabel='Average Precision',title=f'GB régularisé exact {v}');ax.legend()
    fig.suptitle('Learning Curves — validations fixes, seuil non nécessaire pour AP ; ± écart-type')
    fig.tight_layout();fig.savefig(FIG/'learning_curves_exact.png');plt.close(fig)

def build_report(summary,baseline,decision,intervals,fairci,complete):
    winner=decision['winner'];r=summary.set_index('config_id').loc[winner];ref=baseline['C'];e=decision['acceptance_evidence']
    view=summary[['config_id','dataset','average_precision','roc_auc','accuracy','precision','recall','f1','brier','log_loss','gap_ap']].sort_values('average_precision',ascending=False)
    text='# Résultats de la campagne avancée 11ter v1\n\n'
    text+='Campagne autorisée par « vasy essae dameliorer le model au max », limitée au développement. Aucun test final consulté. **450 fits achevés**, aucun candidat complet de remplacement ajusté et aucune adoption automatique.\n\n'
    text+='## Comparaison des configurations fixes\n\n'+mdtable(view)+'\n\n'
    text+='Moyennes des cinq validations groupées ; seuils appris dans chaque train externe. AP/ROC-AUC indépendantes des seuils. Ces plis ont déjà été examinés et servent à la sélection : ce ne sont pas des scores de test indépendant.\n\n'
    text+=f"Gagnant selon AP et départages préenregistrés : **{winner}** ; sélection professionnelle : **{decision['professional_selection']}**. AP={r.average_precision:.6f} contre {ref['average_precision']:.6f} pour le GB C historique fixe, différence={e['delta_ap_mean']:+.6f}. Le vainqueur brut au maximum AP peut différer dans la bande académique0,005.\n\n"
    text+='## Gardes et proposition d’adoption\n\n'+json.dumps(decision,ensure_ascii=False,indent=2)+'\n\n'
    text+='Le verdict d’adoption applique les critères annoncés, pas seulement le meilleur score. Une réussite propose un changement à l’utilisateur ; un échec conserve le candidat historique sans parcourir les suivants jusqu’à obtenir une conclusion favorable. Aucun modèle A/C historique ni seuil modifié.\n\n'
    text+='## Incertitude appariée et équité\n\n'+mdtable(intervals)+'\n\n'+mdtable(fairci)+'\n\n'
    text+='Bootstrap2000, seed42, familles entières rééchantillonnées dans chaque pli, mêmes tirages pour la paire ; moyenne non pondérée des métriques des cinq plis. Catégories admissibles fixées sur les effectifs originaux (30 familles et10 par classe), pas redéfinies opportunément à chaque tirage. Les IC restent exploratoires après sélection et ne couvrent ni toute la sélection répétée ni l’incertitude des modèles réentraînés. Les attributs personnels ne sont jamais dans X.\n\n'
    text+='## Figures\n\n'
    for name,description in [('comparison_ap.png','AP des16 configurations avec dispersion ; comparer au repère historique. Un petit écart n’est pas une preuve de supériorité.'),
         ('roc_pr.png','Classement des OOF regroupées ; distinct des AP moyennes des plis, particulièrement si les calibrations changent l’échelle des scores.'),
         ('calibration.png','Fiabilité par10 bins ; les bins peu remplis sont instables et Brier seul ne prouve pas une meilleure calibration.'),
         ('generalization.png','Scores train/validation ; l’éloignement de la diagonale indique un écart, pas à lui seul sa cause.'),
         ('learning_curves_exact.png','Quantité de familles et généralisation des GB A/C exacts ;100 % réutilisé des journaux historiques, nouvelles tailles25/50/75 %.')]:
        text+=f'- `results/figures/amelioration_avancee_v1/{name}` : {description}\n'
    text+='\nLes ablations comparent les mêmes paramètres pour A/F, C/G et A/C de chaque moteur. Elles mesurent un bloc de caractéristiques ou un système de modélisation, pas une cause RH. Les variantes non incluses (H, SMOTE, réseaux, stacking, SHAP) n’ont pas été entraînées. Les recommandations RH attendent l’interprétation.\n\n'
    text+=f"Accuracy native du gagnant={r.native_accuracy:.3%}, Accuracy aux seuils internes={r.accuracy:.3%}. Une précision globale≥80 % ne supprime pas les faux négatifs ; la référence majoritaire atteint≈83,84 % sans aucun départ détecté. Aucun seuil historique n’a été relevé pour satisfaire artificiellement cette demande.\n\n"
    text+='## Ressources et limites\n\n'+json.dumps({k:v for k,v in complete.items() if k!='artifact_sha256'},ensure_ascii=False,indent=2)+'\n\n'
    text+='Les données sont générées, les familles répétées et le générateur de présence inconnu. Le test a connu une exposition exploratoire globale historique, puis est resté fermé. Les définitions CESI de carrière/formation restent ambiguës. CatBoost et les transformations n’établissent ni causalité ni validité sur de vrais salariés. Aucun gain de complexité n’efface ces limites.\n'
    (ROOT/'docs/RAPPORT_AMELIORATION_AVANCEE.md').write_text(text,encoding='utf-8')
    short=f'''# Bilan exécuté — étape11ter

450 fits terminés dans le venv séparé :340 bases+80 calibrateurs comparatifs, puis30 diagnostics. Les versions communes sont identiques ; CatBoost1.2.10 a réussi le smoke test et la sérialisation. Les33 tests préparatoires ont réussi avant la campagne. Aucun ancien fit immobilier ou campagne historique relancé ; les10 refits de bases historiques étaient explicitement comptés et reproduisent leurs prédictions.

Gagnant de sélection : {winner}, AP moyenne{r.average_precision:.6f} (référence C fixe{ref['average_precision']:.6f}), gain{e['delta_ap_mean']:+.6f}. Admission selon gardes : {decision['adoption_recommended']}. Voir le rapport pour les métriques natives et les seuils internes, écarts train-validation, IC et équité.

Il s’agit de résultats de développement déjà exposés à la sélection, pas d’un test final. Aucun objet complet de remplacement appris ni adopté ; modèles A/C, seuils et ancien protocole préservés. Les deux fits complets réservés à une adoption ultérieure ne sont pas exécutés.

Prochaine étape : examiner les résultats et la proposition. Toute adoption nécessite accord, nouveaux manifestes/protocole et audit complémentaire ; l’ouverture du test882 observations demande toujours une autorisation distincte.
'''
    (ROOT/'docs/BILAN_ETAPE_11_TER.md').write_text(short,encoding='utf-8')

def validate_outputs(summary,outer,vectors,decision,complete):
    assert len(summary)==16 and len(outer)==80 and complete['fits']==450
    for config_id,f in vectors.items():
        assert len(f)==3528 and f.employee_id.nunique()==3528 and f.group_id.nunique()==1176
        assert np.array_equal(f.y_pred,(f.p_yes>=f.threshold).astype(int))
        assert np.isfinite(f.p_yes).all()
        # Recalcul indépendant des métriques des80 sorties de validation.
        for k,part in f.groupby('fold'):
            expected=outer.loc[outer.config_id.eq(config_id)&outer.outer_fold.eq(k)].iloc[0]
            m=score(part.y_true,part.p_yes,part.threshold.iloc[0])
            for metric in KEYS:assert np.isclose(m[metric],expected['validation_'+metric],equal_nan=True,rtol=1e-10,atol=1e-12)
    snapshot=json.loads((OUT/'protected_snapshot.json').read_text(encoding='utf-8'))
    for p,h in snapshot.items():
        if p.startswith('data/') and not p.startswith('data/processed/development/') and p not in ['data/processed/feature_sets.json','data/processed/split_manifest.json']:continue
        assert sha(ROOT/p)==h,p
    dump(ROOT/'docs/VERIFICATION_EXECUTION_11_TER.json',dict(status='passed',completed_fits=450,configurations=16,
        metric_values_recomputed=80*len(KEYS),groups_separated=True,historical_sources_models_preserved=True,
        test_final_read=False,full_development_replacement_fits=0,adoption_authorized=False,proposal=decision['winner'],
        artifact_sha256={p.relative_to(ROOT).as_posix():sha(p) for folder in [OUT,FIG] for p in folder.rglob('*') if p.is_file()}))

if __name__=='__main__':
    with development_guard():main()
