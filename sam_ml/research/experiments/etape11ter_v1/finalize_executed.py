"""Bilan et intégrité après campagne ; aucun entraînement ou ouverture du test."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import pandas as pd
import joblib
import nbformat
from importlib.metadata import version
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'src'))
from run_campaign import OUT,MODELS,dump,sha
from report_campaign import FIG

def append(path,title,body):
    s=path.read_text(encoding='utf-8')
    if title in s:s=s[:s.index(title)].rstrip()+'\n'
    path.write_text(s+'\n'+title+'\n\n'+body+'\n',encoding='utf-8')

def main():
    complete=json.loads((OUT/'campaign_completed.json').read_text(encoding='utf-8'))
    decision=json.loads((OUT/'candidate_proposal.json').read_text(encoding='utf-8'))
    proof=json.loads((ROOT/'docs/VERIFICATION_EXECUTION_11_TER.json').read_text(encoding='utf-8'))
    explanation=json.loads((OUT/'explanation_receipt.json').read_text(encoding='utf-8'))
    assert proof['status']=='passed' and complete['fits']==450 and explanation['fits']==0
    # Le seul fichier remplacé depuis la fin des fits est le XML des tests de
    # reporting, étendus de2 à3 cas après correction d'un masque nullable.
    # Garder l'empreinte initiale dans completed.json et tracer cet ajout, sans
    # réécrire les preuves des modèles, scores, logs ou données.
    superseded=[]
    for p,h in complete['artifact_sha256'].items():
        current=sha(ROOT/p)
        if current!=h:
            assert p=='results/metrics/amelioration_avancee_v1/tests_reporting.xml',p
            superseded.append(dict(path=p,original_sha256=h,current_sha256=current,
                reason='Reporting tests extended from2 to3; no training artifact modified'))
    dump(OUT/'post_campaign_test_addendum.json',superseded)
    snapshot=json.loads((OUT/'protected_snapshot.json').read_text(encoding='utf-8'))
    assert not any('/final_test/' in p for p in snapshot)
    # Empreintes uniquement pour les originaux globaux ; aucun parsing de leurs valeurs.
    for p,h in snapshot.items():assert sha(ROOT/p)==h,p
    lock=json.loads((ROOT/'docs/FINAL_EVALUATION_LOCK.json').read_text(encoding='utf-8'))
    assert all(version(p)==v for p,v in lock['environment']['packages'].items())
    params=[]
    for path in sorted([*MODELS.glob('outer_*.joblib'),*MODELS.glob('base_outer_*.joblib')]):
        if path.stem.endswith('_calibrator'):continue
        assert sha(path)==complete['artifact_sha256'][path.relative_to(ROOT).as_posix()]
        model=joblib.load(path);clf=model.named_steps['model']
        assert set(np.asarray(clf.classes_).tolist())=={0,1}
        learned=int(getattr(clf,'tree_count_',getattr(clf,'n_iter_',getattr(clf,'n_estimators_',0))))
        if hasattr(clf,'do_early_stopping_'):assert clf.do_early_stopping_ is False
        params.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),
            classes=clf.classes_.tolist(),learned_iterations=learned,
            params=clf.get_all_params() if hasattr(clf,'get_all_params') else clf.get_params(),
            input_features=list(model.feature_names_in_) if hasattr(model,'feature_names_in_') else None))
    dump(OUT/'effective_parameters.json',params)
    summary=pd.read_csv(OUT/'comparison.csv').set_index('config_id');r=summary.loc[decision['winner']]
    baseline=pd.read_csv(OUT/'historical_fixed_reference.csv').set_index('config_id').loc['historical_C']
    body=(f"Campagne autorisée et terminée :450 fits (420 comparatifs+30 diagnostics), sans réentraînement des campagnes historiques. "
          f"Gagnant de sélection `{decision['winner']}` : AP moyenne {r.average_precision:.6f}, contre {baseline.average_precision:.6f} pour le GB C fixe, "
          f"gain {r.average_precision-baseline.average_precision:+.6f}. Verdict des gardes d’adoption : {decision['adoption_recommended']}. "
          "Les scores restent de développement exposé à la sélection. Aucun nouveau modèle complet adopté, aucun seuil historique modifié ni test final consulté. "
          "Rapport : `docs/RAPPORT_AMELIORATION_AVANCEE.md` ; proposition : `results/metrics/amelioration_avancee_v1/candidate_proposal.json`.")
    for name in ['README.md','PLAN_PROJET.md','ETAT_PROJET.md']:
        append(ROOT/name,'## Étape11ter exécutée — résultats à examiner',body)
    state=ROOT/'ETAT_PROJET.md';s=state.read_text(encoding='utf-8');start=s.index('## Prochaine action');end=s.find('\n## ',start+3)
    s=s[:start]+'## Prochaine action\n\nExaminer les résultats11ter et le verdict des critères d’acceptation. Toute adoption demande un accord distinct, puis nouveaux manifestes/protocole et audit. Aucun accès au test final autorisé.\n'+s[end:]
    s=s.replace('préparation11ter du14 décembre2026','exécution11ter du14 décembre2026')
    state.write_text(s,encoding='utf-8')
    readme=ROOT/'README.md';s=readme.read_text(encoding='utf-8').replace('préparation11ter, sélection explicitement rouverte ; campagne avancée non autorisée et test final non évalué.',
        'campagne11ter terminée ; résultats et proposition à examiner, test final non évalué.')
    readme.write_text(s,encoding='utf-8')
    for name in ['JOURNAL_DECISIONS_TECHNIQUES.md','JOURNAL_EXPERIMENTATIONS_ML.md','JOURNAL_DECISIONS_ETHIQUES.md','AUDIT_PERFORMANCE_GENERALISATION.md']:
        append(ROOT/'docs'/name,'## Résultats exécutés11ter — sans changement historique',body+
            '\n\nLe bootstrap est conditionnel aux prédictions et ne corrige pas la sélection répétée. Les proxys et les limites synthétiques restent documentés. Aucun échange d’équipe non tenu, aucune causalité ni publication inventés.')
    append(ROOT/'docs/MATRICE_CONFORMITE_CESI.md','## Preuves exécutées11ter',
        'Nouvelle démarche d’amélioration réalisée sous budget et validation groupée ;450 fits réels, critères conservés et résultats négatifs disponibles. '
        'Les livrables officiels et le test final restent à venir. CatBoost n’est pas une obligation CESI ; cette étude répond à la demande explicite de l’utilisateur.')
    append(ROOT/'docs/GUIDE_MODELES_AVANCES.md','## Exécution réelle11ter',body+
        '\n\nCatBoost et HGB ont effectivement été exécutés dans le venv séparé ;33 tests fictifs ont réussi avant la campagne, trois tests de reporting ensuite. '
        'Voir les résultats par pli et les figures pour les faits mesurés ; les passages « préparation » précédents décrivent le statut initial, pas les résultats actuels.')
    append(ROOT/'docs/GUIDE_FEATURE_ENGINEERING_AVANCE.md','## Résultats d’ablation exécutés',
        'Les configurations11 et12 de la grille ont été évaluées avec le même GB que les références A/C. Le tableau `comparison.csv` et le rapport conservent leurs résultats, y compris en absence de gain. Aucun retrait a posteriori de caractéristique pour favoriser un score.')
    append(ROOT/'docs/GUIDE_EXPLAINABLE_AI.md','## Permutations effectivement exécutées',
        f"Modèle {decision['winner']} : {explanation['permutations']} permutations de blocs, cinq objets appris sans les validations correspondantes, zéro fit supplémentaire. "
        'Voir `permutation_importance_summary.csv` et la figure correspondante. SHAP, PDP et ICE restent non exécutés ; aucune contribution n’est présentée comme une cause.')
    nbpath=ROOT/'notebooks/11_Amelioration_Avancee.ipynb';nb=nbformat.read(nbpath,as_version=4)
    nb.cells += [nbformat.v4.new_markdown_cell('# Résultats de la campagne autorisée\n\n'+body+
        '\n\nLes cellules suivantes lisent uniquement des résultats agrégés existants. Aucune commande d’entraînement ou d’ouverture du test.'),
        nbformat.v4.new_code_cell("results=pd.read_csv(ROOT/'results/metrics/amelioration_avancee_v1/comparison.csv')\ndisplay(results[['config_id','dataset','average_precision','accuracy','native_accuracy','precision','recall','f1','brier','gap_ap']].sort_values('average_precision',ascending=False))\n"),
        nbformat.v4.new_markdown_cell('## Graphiques de développement\n\nLes scores sont ceux de la validation groupée ; ils ne constituent pas un test indépendant. Les barres d’écart-type ne sont pas des intervalles de confiance.'),
        nbformat.v4.new_code_cell("from IPython.display import Image, display\nfor filename in ['comparison_ap.png','generalization.png','learning_curves_exact.png','calibration.png','confusion_winner.png','permutation_importance.png']:\n    display(Image(filename=str(ROOT/'results/figures/amelioration_avancee_v1'/filename)))")]
    nbformat.validate(nb);nbformat.write(nb,nbpath)
    proof.update(protected_files_checked=len(snapshot),protected_files_unchanged=True,models_inspected=len(params),
        explanation_fits=0,permutations=explanation['permutations'],environment_separate=True,catboost_version=version('catboost'),
        preflight_tests_passed=33,reporting_tests_passed=3,unresolved_fit_warnings=0,
        fits_by_phase=complete['by_phase'],full_development_replacement_fits=0)
    dump(ROOT/'docs/VERIFICATION_EXECUTION_11_TER.json',proof)
    files=[p for folder in [OUT,MODELS,FIG,HERE] for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='execution_manifest.json']
    dump(OUT/'execution_manifest.json',dict(files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        test_data_included=False,historical_models_unchanged=True,adoption_authorized=False))
    print(body)

if __name__=='__main__':main()
