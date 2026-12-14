"""Preuves finales et journaux de proposition ; aucun apprentissage RH."""
from pathlib import Path
from importlib.metadata import distributions,metadata
import json
import hashlib
import sys
import xml.etree.ElementTree as ET
import nbformat
from nbclient import NotebookClient
from prepare_protocol import ROOT,HERE,DOCS,OUT,write,dump,sha
from controls import project_budget

def append_once(path,heading,body):
    text=path.read_text(encoding='utf-8')
    if heading in text:text=text[:text.index(heading)].rstrip()+'\n'
    write(path,text+'\n'+heading+'\n\n'+body.rstrip()+'\n')

def main():
    proposal=json.loads((HERE/'manifests/proposal.json').read_text(encoding='utf-8'))
    snapshot=json.loads((OUT/'protected_snapshot.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==h for p,h in snapshot.items())
    lock=json.loads((DOCS/'FINAL_EVALUATION_LOCK.json').read_text(encoding='utf-8'))
    assert all(sha(ROOT/p)==h for p,h in lock['source_sha256'].items())
    tree=ET.parse(OUT/'tests_preparation.xml')
    suites=tree.getroot().findall('testsuite') or [tree.getroot()]
    tests=sum(int(s.get('tests','0')) for s in suites)
    assert tests==28 and not tree.findall('.//failure') and not tree.findall('.//error')
    nbpath=ROOT/'notebooks/11_Amelioration_Avancee.ipynb'
    nb=nbformat.read(nbpath,as_version=4)
    guard=nbformat.v4.new_code_cell('''from pathlib import Path as _Path
import pandas as _pd, joblib as _joblib
_root=next(p for p in [_Path.cwd(),*_Path.cwd().parents] if (p/'docs/FINAL_EVALUATION_LOCK.json').exists())
_old=_Path.open
def _guard(self,*args,**kwargs):
    if self.resolve().is_relative_to(_root/'data') or self.resolve().is_relative_to(_root/'models'):
        raise AssertionError('Donnees et modeles interdits dans notebook de proposition')
    return _old(self,*args,**kwargs)
_Path.open=_guard
def _blocked(*a,**k):raise AssertionError('Aucun CSV ou Joblib permis dans notebook preparatoire')
_pd.read_csv=_blocked;_joblib.load=_blocked
''')
    nb.cells.insert(0,guard)
    NotebookClient(nb,timeout=60,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT)}}).execute()
    nb.cells.pop(0)
    for c in nb.cells:
        if c.cell_type=='code':c.execution_count-=1
    nbformat.validate(nb);nbformat.write(nb,nbpath)
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    environment={d.metadata['Name']:d.version for d in distributions()}
    dump(OUT/'main_environment_versions.json',environment)
    deps=json.loads((OUT/'dependencies.json').read_text(encoding='utf-8'))
    deps['scikit_learn_license_metadata']=metadata('scikit-learn').get('License-Expression') or metadata('scikit-learn').get('License')
    dump(OUT/'dependencies.json',deps)
    verdict='Préparation seulement : 16 configurations, 450 fits RH au maximum avant adoption (420 comparatifs, dont 80 calibrateurs, +30 Learning Curves) ; jusqu’à2 fits complets additionnels après accord distinct, plafond452. Aucun fit RH ni accès au test. 28 nouveaux tests fictifs réussis ; un HGB fictif et deux calibrateurs fictifs dans la suite finale, pas des résultats de performance. Les31 tests du verrou final déjà réussis sont référencés, pas relancés ni additionnés à cette suite. CatBoost reste non installé et non testé binairement.'
    write(DOCS/'BILAN_ETAPE_11_TER.md', '# Bilan de préparation de l’étape11ter\n\n14 décembre2026. **Campagne non lancée ; proposition soumise à examen.**\n\n'+verdict+'\n\n'
        '## Documents à examiner\n\n'
        '- `PROTOCOLE_AMELIORATION_AVANCEE.md` : hypothèses, tableau16, paramètres, ablations, calibration, critères proposés, budget exact et arrêts.\n'
        '- `GUIDE_MODELES_AVANCES.md`, `GUIDE_FEATURE_ENGINEERING_AVANCE.md`, `GUIDE_EXPLAINABLE_AI.md` : compléments des40 fiches, avec statuts explicites et renvois au code.\n'
        '- `RAPPORT_AMELIORATION_AVANCEE.md` : rapport de préparation, sans verdict de performance inventé.\n'
        '- `experiments/etape11ter_v1/manifests/proposal.json` et CSV dans `results/metrics/amelioration_avancee_v1/` : paramètres/colonnes ordonnés et affectations diagnostiques.\n'
        '- `notebooks/11_Amelioration_Avancee.ipynb` : deux cellules de code exécutées dans un noyau neuf avec lectures RH/CSV/Joblib bloquées, aucun lancement de campagne.\n\n'
        '## Arbitrages à valider\n\n'
        'Quatre CatBoost, quatre HGB, deux régularisations GB C, deux FE F/G et quatre calibrations historiques A/C. Cinq ajouts professionnels retenus ; F=26 et G=27. H et de nouvelles variables temporelles sont différés, sans relire les badgeages globaux. Expérience extérieure et ratios de carrière écartés pour définitions non compatibles ou ambiguës. Salaire relatif apprend ses médianes dans le train avec support10 familles et replis.\n\n'
        'Le gain AP minimal+0,02, les marges secondaires et gardes d’équité sont des **propositions académiques**, pas des besoins RH certifiés. La calibration a une voie distincte : préservation du classement sous garde AP, baisse crédible des pertes ; une sigmoïde croissante ne peut prétendre à une amélioration mécanique d’AP. Aucun remplacement automatique.\n\n'
        '## Tests et préservation\n\n'
        f'{len(snapshot)} fichiers surveillés inchangés, dont58 sources, modèles/manifestes/seuils, résultats privés historiques, plis et annexes. Les six bruts sont conformes aux empreintes déjà enregistrées, sans analyse des valeurs. Les fichiers du test ne sont pas hachés ou lus ; leurs empreintes attendues restent des métadonnées. Les derniers contrôles du verrou sont ceux de la phase précédente et son modèle d’autorisation reste désactivé.\n\n'
        'Les nouveaux tests couvrent salaires appris sur train et support indépendant, replis, NA et formules, ratio0/incohérences, domaines/schémas/types, catégories inconnues, vocabulaire natif, calibrations fictives/provenance, sous-ensembles emboîtés, budget partagé et gardes d’adoption. Deux suites intermédiaires de23 puis26 tests ont précédé la suite finale de28 tests ; ces comptes ne s’additionnent pas. Un avertissement Pandas de catégories inconnues dans le prototype a été corrigé en les convertissant explicitement en NA ; dernière suite sans avertissement.\n\n'
        'Le notebook de proposition est validé et exécuté, pas les expériences. Aucun résultat scientifique nouveau, aucune courbe ou importance de modèle nouveau n’est simulé. Les sources des prototypes sont compilables et hachées. Aucun entraînement historique, aucun fit immobilier, aucune installation dans le venv principal et aucun push GitHub.\n\n'
        '## Conditions restantes avant campagne\n\n'
        'L’utilisateur doit examiner et autoriser ce protocole, notamment budget et critères. Il reste à créer/tester le venv CatBoost distinct, résoudre/figer ses transitives et confirmer l’import/sérialisation. Les métadonnées de la wheel ne prouvent pas la compatibilité binaire. Puis finaliser l’orchestrateur et ses tests de bout en bout conformément au plan accepté, vérifier la reproduction des références dans cet environnement et le cache strict. Toute divergence ou besoin de modifier les versions impose un arrêt.\n\n'
        'L’évaluation11bis est suspendue pendant cette réouverture ; le protocole historique reste intact. Après l’unique campagne autorisée : éventuelle adoption sur accord, nouveaux manifestes/protocole, audit complémentaire, autorisation distincte d’ouverture du test. Les gains restent inconnus à ce stade et les validations de développement ont déjà été explorées.\n')
    body=verdict+'\n\nProchaine action : examiner `docs/PROTOCOLE_AMELIORATION_AVANCEE.md`. L’utilisateur a explicitement rouvert la sélection ; les validations de développement déjà vues ne sont pas une nouvelle évaluation indépendante. Le test11bis reste suspendu. Préserver tous les objets historiques et ne pas ouvrir le test après cette seule préparation.'
    for name in ['README.md','PLAN_PROJET.md','ETAT_PROJET.md']:
        append_once(ROOT/name,'## Étape11ter — proposition avancée à examiner',body)
    p=ROOT/'ETAT_PROJET.md';s=p.read_text(encoding='utf-8')
    start=s.index('## Prochaine action');end=s.find('\n## ',start+3)
    s=s[:start]+'## Prochaine action\n\nExaminer la proposition11ter_v1 et ses critères/budget avant toute campagne. Aucune campagne ni ouverture du test n’est autorisée. Voir `docs/BILAN_ETAPE_11_TER.md`.\n'+s[end:]
    s=s.replace('Dernière mise à jour : validation indépendante et contrôles locaux avant 11 bis, le 14 décembre 2026 ; preuves dans `docs/BILAN_VERIFICATIONS_AVANT_11BIS.md` et `docs/VERIFICATION_LOCALE_AVANT_11BIS.json`.',
        'Dernière mise à jour : préparation11ter du14 décembre2026 ; `docs/BILAN_ETAPE_11_TER.md`. L’audit historique reste acquis, la sélection est explicitement rouverte et le test fermé.')
    write(p,s)
    p=ROOT/'README.md';s=p.read_text(encoding='utf-8')
    s=s.replace('**Étape actuelle : optimisation de l’étape 11 et candidat sélectionné, test final toujours non évalué.**','**Étape actuelle : préparation11ter, sélection explicitement rouverte ; campagne avancée non autorisée et test final non évalué.**')
    s=s.replace('Le workshop officiel annoncé reste à fournir ; aucun contenu n’en est inventé.','Les trois workshops officiels ont été retrouvés et audités ; voir les matrices et le guide d’apprentissage CESI.')
    write(p,s)
    for name in ['JOURNAL_DECISIONS_TECHNIQUES.md','JOURNAL_EXPERIMENTATIONS_ML.md','JOURNAL_DECISIONS_ETHIQUES.md']:
        append_once(DOCS/name,'## Réouverture11ter explicitement demandée — préparation du14 décembre2026',body+
            '\n\nRisque : sélection répétée sur développement exposé ; les moyennes de CV et IC sont exploratoires. Les non-réponses, salaires relatifs et présence peuvent créer des proxys ; aucun usage individuel ni causalité. Ni réunion d’équipe ni décision métier non fournie ne sont inventées.')
    append_once(DOCS/'AUDIT_PERFORMANCE_GENERALISATION.md','## Suite11ter proposée, sans nouveaux résultats',body)
    append_once(DOCS/'MATRICE_CONFORMITE_CESI.md','## Complément11ter — statut de préparation',
        'L’amélioration avancée est une demande explicite supplémentaire de l’utilisateur, pas une exigence algorithmique CESI inventée. Protocole16 configurations et tests fictifs préparés ; aucune amélioration scientifique nouvelle revendiquée. Les livrables officiels restent à finaliser après sélection/audit/évaluation séparément autorisés.')
    append_once(DOCS/'GUIDE_APPRENTISSAGE_CESI.md','## Compléments11ter — sans duplication des40 fiches',
        'Voir `GUIDE_MODELES_AVANCES.md`, `GUIDE_FEATURE_ENGINEERING_AVANCE.md` et `GUIDE_EXPLAINABLE_AI.md`. Statut : préparation, tests fictifs et documentation. Résultats RH et visualisations de la future campagne non encore produits ; ne pas les confondre avec les résultats historiques.')
    append_once(DOCS/'BIBLIOGRAPHIE.md','## Références de préparation11ter — 14 décembre2026',
        '- Prokhorenkova et al., NeurIPS2018, [CatBoost: unbiased boosting with categorical features](https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf). Apport : permutations/statistiques ordonnées et prediction shift. Impact : hypothèse d’un moteur catégoriel natif, sans supposer qu’il élimine les effets des familles répétées. Article consulté, pas preuve de performance sur HumanForYou.\n'
        '- [Paramètres officiels CatBoost](https://catboost.ai/docs/en/references/training-parameters/common) et [gestion des NA](https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing). Apport : paramètres/version et représentation des manques. Impact : catégories textuelles et NA numériques, itérations fixées, pas d’early stopping externe.\n'
        '- [PyPI CatBoost1.2.10](https://pypi.org/project/catboost/1.2.10/) et son API JSON, consultés pour dépendances et SHA de la wheel Windows Python3.12. [Licence Apache2.0](https://github.com/catboost/catboost/blob/master/LICENSE). Impact : environnement séparé et compatibilité binaire restant à tester ; aucun transfert de droits aux données CESI.\n'
        '- [HGB scikit-learn1.9](https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) et API installée1.9.1. Apport : catégories, NA, max_bins et early stopping. Impact : adaptateur train-only testé sur données fictives.\n'
        '- [Calibration scikit-learn1.9](https://scikit-learn.org/1.9/modules/calibration.html). Apport : distinction classement/fiabilité et apprentissage séparé. Impact : troisième niveau groupé et voie d’acceptation probabiliste distincte. Pas de reproduction de texte substantiel ni d’affirmation que Brier seul prouve la calibration.')
    gitignore=ROOT/'.gitignore';text=gitignore.read_text(encoding='utf-8')
    if '.venv-11ter/' not in text:write(gitignore,text+'\n# Futur environnement experimental separe\n.venv-11ter/\n')
    assert all(sha(ROOT/p)==h for p,h in snapshot.items())
    # L'ancien protocole et son autorisation restent strictement inchangés.
    auth=json.loads((DOCS/'AUTORISATION_TEST_FINAL.template.json').read_text(encoding='utf-8'))
    assert not auth['approved'] and sha(DOCS/'PROTOCOLE_TEST_FINAL.md')==auth['protocol_sha256']
    assert sha(DOCS/'FINAL_EVALUATION_LOCK.json')==auth['lock_sha256']
    result=dict(status='prepared_not_authorized',new_fictional_tests=28,failed=0,skipped=0,
        current_suite_fictional_model_fits=3,real_model_fits=0,historical_campaign_restarted=False,housing_fits_restarted=False,
        protected_files_unchanged=len(snapshot),frozen_sources_unchanged=58,
        main_environment_modified=False,catboost_binary_tested=False,test_final_values_read=False,
        final_protocol_unchanged=True,final_test_authorization_active=False,
        notebook_fresh_kernel=True,notebook_code_cells_executed=2,notebook_data_reads_blocked=True,
        configurations=16,proposed_main_fits=420,diagnostic_fits=30,max_before_adoption=450,max_including_adoption=452,
        source_files_compiled=0,known_limits=['CatBoost environment/import and serialization pending','orchestrator not yet implemented','development already exposed','all performance outcomes unknown'])
    for p in HERE.glob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec');result['source_files_compiled']+=1
    dump(DOCS/'VERIFICATION_PREPARATION_11_TER.json',result)
    files=[p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts]
    files += [DOCS/n for n in ['PROTOCOLE_AMELIORATION_AVANCEE.md','RAPPORT_AMELIORATION_AVANCEE.md','BILAN_ETAPE_11_TER.md',
               'GUIDE_MODELES_AVANCES.md','GUIDE_FEATURE_ENGINEERING_AVANCE.md','GUIDE_EXPLAINABLE_AI.md','VERIFICATION_PREPARATION_11_TER.json']]
    files += [nbpath]
    dump(OUT/'preparation_manifest.json',{'version':'11ter_v1','files':{p.relative_to(ROOT).as_posix():sha(p) for p in files}})
    template=json.loads((HERE/'manifests/CAMPAIGN_AUTHORIZATION.template.json').read_text(encoding='utf-8'))
    template.update(protocol_sha256=sha(DOCS/'PROTOCOLE_AMELIORATION_AVANCEE.md'))
    dump(HERE/'manifests/CAMPAIGN_AUTHORIZATION.template.json',template)
    # L'autorisation désactivée est incluse après son hash définitif.
    m=json.loads((OUT/'preparation_manifest.json').read_text(encoding='utf-8'))
    m['files']['experiments/etape11ter_v1/manifests/CAMPAIGN_AUTHORIZATION.template.json']=sha(HERE/'manifests/CAMPAIGN_AUTHORIZATION.template.json')
    dump(OUT/'preparation_manifest.json',m)
    print(json.dumps(result,ensure_ascii=True))

if __name__=='__main__':main()
