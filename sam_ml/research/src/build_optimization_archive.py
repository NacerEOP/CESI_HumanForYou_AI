"""Archive auditable : developpement uniquement, sans secrets ou donnees reservees."""
import json,hashlib,zipfile,sys,tempfile,subprocess,re
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from merge_datasets import ROOT,digest

ALLOWED_RESULTS={'optimisation','optimisation_private','evaluation','evaluation_private','modelisation_initiale','modelisation_initiale_private','preprocessing'}
ALLOWED_DOCS={'BILAN_ETAPE_08.md','BILAN_ETAPE_09.md','BILAN_ETAPE_10.md','BILAN_ETAPE_11.md','BIBLIOGRAPHIE.md',
 'RAPPORT_PREPROCESSING.md','RAPPORT_MODELISATION_INITIALE.md','RAPPORT_EVALUATION_MODELES.md','RAPPORT_OPTIMISATION.md',
 'GUIDE_ALGORITHMES_ML.md','GUIDE_METRIQUES_ML.md','GUIDE_HYPERPARAMETRES.md','PROTOCOLE_OPTIMISATION.md',
 'PROTOCOLE_AVANT_PREPROCESSING.md','PROTOCOLE_MODELES_ET_SELECTION.md','PLAN_OPTIMISATION.md','AUDIT_PUBLICATION.md',
 'PROVENANCE_ET_LICENCES.md','MATRICE_CONFORMITE_CESI.md','JOURNAL_DECISIONS_TECHNIQUES.md','JOURNAL_DECISIONS_ETHIQUES.md',
 'JOURNAL_EXPERIMENTATIONS_ML.md','CANDIDAT_FINAL_MANIFEST.json','REFERENCE_PROFESSIONNELLE_MANIFEST.json',
 'verification_etape_08.json','verification_etape_09.json','verification_etape_10.json','verification_etape_11.json',
 'preprocessing_summary.json','modelisation_initiale_summary.json','evaluation_summary.json','inventaire_donnees.json'}

def eligible(relative):
    p=Path(relative);parts=p.parts
    if not parts or any(x in {'.git','.venv','__pycache__','.pytest_cache','.ipynb_checkpoints','final_test','raw','intermediate'} for x in parts):return False
    if p.name.startswith('.env') or p.suffix.lower() in {'.pem','.key','.pfx','.p12','.log'}:return False
    if len(parts)==1:return p.name in {'README.md','ETAT_PROJET.md','PLAN_PROJET.md','requirements.txt','requirements-lock.txt','pytest.ini','.gitignore','.gitattributes'}
    if parts[0] in {'src','tests'}:return p.suffix=='.py'
    if parts[0]=='notebooks':return p.suffix=='.ipynb'
    if parts[:3]==('data','processed','development'):return p.suffix in {'.csv','.json'}
    if p.as_posix()=='data/processed/feature_sets.json':return True
    if parts[0]=='docs':return len(parts)==2 and p.name in ALLOWED_DOCS
    if parts[:2]==('results','metrics'):return len(parts)>2 and parts[2] in ALLOWED_RESULTS and p.suffix.lower() in {'.csv','.json','.xml','.jpg','.png'}
    if parts[:2]==('results','figures'):return len(parts)>2 and parts[2] in {'optimisation','evaluation','modelisation_initiale','preprocessing'} and p.suffix=='.png'
    if parts[0]=='models':return len(parts)>1 and parts[1] in {'optimisation_private','modelisation_initiale_private'} and p.suffix in {'.json','.joblib'}
    return False

def assert_no_known_secret(relative,content):
    if Path(relative).suffix not in {'.py','.json','.md','.ipynb','.txt','.ini'}:return
    value=content.decode('utf-8',errors='replace')
    patterns=[r'ghp_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{40,}',r'AKIA[A-Z0-9]{16}',r'-----BEGIN [A-Z ]*PRIVATE KEY-----']
    if any(re.search(pattern,value) for pattern in patterns):raise ValueError('Motif de secret detecte dans '+str(relative))

def build(destination=None):
    dest=Path(destination) if destination else Path.home()/'Downloads'
    stamp=datetime.now(ZoneInfo('Etc/GMT-2')).strftime('%Y-%m-%d_%H-%M-%S')
    path=dest/f'HumanForYou_Audit_Etape11_Sans_Test_{stamp}.zip'
    if path.exists():raise FileExistsError(path)
    candidate=json.loads((ROOT/'models/optimisation_private/candidate_manifest.json').read_text(encoding='utf-8'))
    context={'created_at':datetime.now(ZoneInfo('Etc/GMT-2')).isoformat(),'development_only':True,
             'test_data_included':False,'protected_file_sha256':candidate['protected_file_hashes'],
             'excluded':'raw/intermediate/global consolidated/final_test, Git history, venv, secrets, historical global report data',
             'historical_notebook_policy':'Code preserved; outputs and markdown removed from pre-06 notebooks to avoid global individual data. Local originals unchanged.',
             'split_manifest_policy':'Original full split manifest omitted; its SHA remains in frozen CV metadata and supplied integrity proofs.',
             'raw_and_test_hashes_are_supplied_proofs_not_recomputed_by_recipient':True}
    notice='''AUDIT HUMANFORYOU ETAPE 11 - DEVELOPPEMENT UNIQUEMENT

Archive privee : donnees de developpement, OOF, code, notebooks, rapports,
manifestes et modeles appris. Ne pas publier les donnees individuelles.
Aucune donnee du test final, brute/intermediaire/consolidee, historique Git,
venv ou secret. Leurs empreintes sont des preuves fournies, sans possibilite
de verifier leur contenu absent a partir de cette archive seule.

Les notebooks historiques avant 06 conservent le code, sans sorties ni markdown
potentiellement issus des analyses globales. Leur empreinte d'origine est tracee.
Les notebooks 06-09 portent exclusivement sur le developpement et sont complets.
Les rapports globaux historiques a exemples individuels sont exclus.
Les originaux locaux ne sont pas modifies par ces adaptations d'export.

Installer requirements-lock.txt dans un venv neuf (voir README), puis :
python src/audit_optimization_bundle.py

Cette verification en lecture seule recalcule les metriques OOF externes,
les selections internes et celle du candidat, sans fit ou lecture du test.
Le notebook 09 detecte l'archive et passe en mode audit sans entrainement.
Les integration tests de projet complet requierent des originaux non livres :
ne pas contourner leurs controles en inventant ou remettant des donnees de test.
Le script d'audit est la verification autonome adaptee a cette edition.

Les fichiers incluent tous les scripts/tests, les tables de developpement,
les artefacts necessaires des etapes 8-11 et les preuves des anciennes etapes.
Le paquet n'est pas une reproduction des donnees globales des etapes 1-7.
'''
    manifest=[];transformations=[]
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in sorted(ROOT.rglob('*')):
            if not p.is_file() or not eligible(p.relative_to(ROOT)):continue
            if not p.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Lien hors projet')
            rel=p.relative_to(ROOT).as_posix();content=p.read_bytes();original_sha=hashlib.sha256(content).hexdigest()
            if p.suffix=='.ipynb' and not p.name.startswith(('06_','07_','08_','09_')):
                nb=json.loads(content.decode('utf-8'));cells=[]
                for c in nb['cells']:
                    if c['cell_type']=='code':c['outputs']=[];c['execution_count']=None;cells.append(c)
                nb['cells']=[{'cell_type':'markdown','id':'audit-note','metadata':{},'source':['# Historique — code seul pour audit sans test\nVoir LIRE_AVANT_AUDIT.txt ; original local conserve.']}]+cells
                content=(json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode('utf-8')
                transformations.append({'path':rel,'original_sha256':original_sha,'change':'historical code only, outputs and markdown omitted'})
            assert_no_known_secret(rel,content)
            z.writestr(rel,content);manifest.append({'path':rel,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()})
        context['notebook_transformations']=transformations
        for name,content in [('AUDIT_CONTEXT.json',json.dumps(context,ensure_ascii=False,indent=2).encode('utf-8')),
                             ('LIRE_AVANT_AUDIT.txt',notice.encode('utf-8'))]:
            z.writestr(name,content);manifest.append({'path':name,'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()})
        z.writestr('AUDIT_BUNDLE_MANIFEST.json',json.dumps({'files':manifest,'source_root':'HumanForYou','members_excluding_this_manifest':len(manifest)},indent=2))
    with zipfile.ZipFile(path) as z:
        if z.testzip():raise ValueError('Archive CRC invalide')
        for f in manifest:
            if hashlib.sha256(z.read(f['path'])).hexdigest()!=f['sha256']:raise ValueError('SHA de membre invalide')
        if any('final_test' in Path(n).parts or n.startswith(('data/raw/','data/intermediate/','.git/','.venv/')) for n in z.namelist()):raise ValueError('Contenu interdit')
    archive_sha=digest(path);path.with_suffix('.zip.sha256').write_text(archive_sha+'  '+path.name+'\n',encoding='ascii')
    # Extraire seulement notre archive dans un dossier neuf, sans supprimer le projet.
    audit_root=Path(tempfile.mkdtemp(prefix='HumanForYou-stage11-audit-'))
    with zipfile.ZipFile(path) as z:z.extractall(audit_root)
    run=subprocess.run([sys.executable,str(audit_root/'src/audit_optimization_bundle.py')],cwd=audit_root,capture_output=True,text=True,encoding='utf-8',errors='replace')
    if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    receipt={'archive':str(path),'sha256':archive_sha,'size_mib':round(path.stat().st_size/1024**2,2),
             'members':len(manifest)+1,'zip_crc_and_all_member_hashes_verified':True,'test_data_included':False,
             'extracted_readonly_audit':json.loads(run.stdout),'historical_notebooks_sanitized':len(transformations),
             'secret_files_excluded_and_high_confidence_patterns_checked':True}
    (ROOT/'docs/archive_etape_11.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=True),flush=True);return receipt

if __name__=='__main__':build()
