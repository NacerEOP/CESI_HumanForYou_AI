"""Tester la preparation fermee, jamais l'evaluation du vrai test final."""
import ast,csv,hashlib,io,json,subprocess,sys,time,zipfile,re
from pathlib import Path
from datetime import datetime,timezone
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    started=time.perf_counter();policy=json.loads((ROOT/'docs/FINAL_EVALUATION_LOCK.json').read_text(encoding='utf-8'))
    before={path:sha(ROOT/path) for entry in policy['models'].values() for path in [entry['model_path'],entry['manifest_path']]}
    output=ROOT/'results/metrics/final_preparation';output.mkdir(parents=True,exist_ok=True)
    run=subprocess.run([sys.executable,'-m','pytest','tests/test_final_evaluation_preparation.py','-q','--tb=short',
                        '--junitxml=results/metrics/final_preparation/tests_fictional.xml'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    print(run.stdout,flush=True)
    if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    cli=subprocess.run([sys.executable,'src/final_evaluation.py'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    assert cli.returncode==3 and 'VERROUILLE' in cli.stdout
    path=ROOT/'notebooks/10_Evaluation_Finale.ipynb';nb=nbformat.read(path,4)
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    guard=nbformat.v4.new_code_cell('''from pathlib import Path as _P
import pandas as _pd
import joblib as _joblib
_root=next(p for p in [_P.cwd(),*_P.cwd().parents] if (p/'src/final_evaluation.py').is_file())
_original_read_bytes=_P.read_bytes
def _bytes(path):
    if path.resolve().is_relative_to((_root/'data').resolve()):raise RuntimeError('Vraies donnees interdites en preparation')
    return _original_read_bytes(path)
def _blocked(*args,**kwargs):raise RuntimeError('Aucune lecture CSV ou modele autorisee en preparation')
_P.read_bytes=_bytes
_pd.read_csv=_blocked
_joblib.load=_blocked
''')
    nb.cells.insert(0,guard);nb.cells.append(nbformat.v4.new_code_cell('assert AUTHORIZATION_PATH is None and result is None'))
    NotebookClient(nb,timeout=300,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}}).execute()
    nb.cells.pop();nb.cells.pop(0);nbformat.validate(nb)
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.write(nb,path)
    receipt=json.loads((ROOT/'docs/archive_etape_11.json').read_text(encoding='utf-8'))
    archive=Path(receipt['archive']);archive_sha=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()
    assert archive_sha=='de99ec2635391de7a55362ced79e783deaf91497495517bd649025a0f83f24a7'==receipt['sha256']
    patterns=[r'ghp_[A-Za-z0-9]{30,}',r'github_pat_[A-Za-z0-9_]{40,}',r'AKIA[A-Z0-9]{16}',r'-----BEGIN [A-Z ]*PRIVATE KEY-----']
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None;names=z.namelist();manifest=json.loads(z.read('AUDIT_BUNDLE_MANIFEST.json'))
        for f in manifest['files']:assert hashlib.sha256(z.read(f['path'])).hexdigest()==f['sha256']
        for name in names:
            assert not set(Path(name).parts)&{'final_test','raw','intermediate','.venv','.git','__pycache__'}
            assert not Path(name).name.startswith('.env') and Path(name).suffix.lower() not in {'.pem','.key','.pfx','.p12'}
            if Path(name).suffix.lower() in {'.py','.json','.md','.ipynb','.txt','.ini'}:
                t=z.read(name).decode('utf-8',errors='replace');assert not any(re.search(p,t) for p in patterns),name
        required=['src/audit_optimization_bundle.py','src/nested_validation.py','src/model_optimization.py','src/model_selection.py',
                  'data/processed/development/X_A.csv','data/processed/development/X_B.csv','data/processed/development/y.csv',
                  'data/processed/development/ids_and_groups.csv','data/processed/development/cv/fold_assignments.csv',
                  'results/metrics/optimisation_private/inner_assignments.csv','results/metrics/optimisation/final_selection_results.csv',
                  'results/metrics/optimisation/tests_unit.xml','results/metrics/optimisation/tests_development_only.xml','docs/PROTOCOLE_OPTIMISATION.md']
        assert all(n in names for n in required)
        for entry in policy['models'].values():
            assert hashlib.sha256(z.read(entry['model_path'])).hexdigest()==entry['model_sha256']
            assert hashlib.sha256(z.read(entry['manifest_path'])).hexdigest()==entry['manifest_sha256']
        configs=list(csv.DictReader(io.StringIO(z.read('results/metrics/optimisation/final_selection_results.csv').decode('utf-8-sig'))))
        fits=list(csv.DictReader(io.StringIO(z.read('results/metrics/optimisation/fit_log.csv').decode('utf-8-sig'))))
        assert len(configs)==24 and len(fits)==522
        internal=sum(bool(re.match(r'results/metrics/optimisation_private/inner_(?:outer_[1-5]|final)/.*\.csv$',n)) for n in names)
        external=sum(n.startswith('results/metrics/optimisation_private/external_oof/') and n.endswith('.csv') for n in names)
        assert internal==144 and external==11
    assert all(sha(ROOT/p)==h for p,h in before.items())
    template=json.loads((ROOT/'docs/AUTORISATION_TEST_FINAL.template.json').read_text(encoding='utf-8'))
    assert template['approved'] is False and template['audit_validated'] is False
    assert template['protocol_sha256']==sha(ROOT/'docs/PROTOCOLE_TEST_FINAL.md')
    assert template['lock_sha256']==sha(ROOT/'docs/FINAL_EVALUATION_LOCK.json')
    assert template['executor_sha256']==sha(ROOT/'src/final_evaluation.py')
    assert all(sha(ROOT/p)==h for p,h in policy['source_sha256'].items())
    result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed','fictional_tests':{'exit_code':run.returncode,'output':run.stdout.strip()},
            'no_real_project_data_allowed_in_tests':True,'models_and_manifests_unchanged':True,'real_model_fit_calls':0,
            'test_values_read':False,'test_metrics_computed':False,'authorization_active':False,
            'cli_without_authorization_exit_code':cli.returncode,'fresh_kernel_locked_notebook':True,
            'notebook_code_cells_executed':sum(c.cell_type=='code' for c in nb.cells),'dataset_and_model_loading_blocked_in_notebook':True,
            'archive':str(archive),'archive_sha256':archive_sha,'archive_members':len(names),'archive_member_hashes_verified':len(manifest['files']),
            'archive_recreated':False,'archive_configs':len(configs),'archive_fit_log_rows':len(fits),'archive_internal_oof':internal,'archive_external_oof':external,
            'archive_forbidden_files_found':False,'archive_known_secret_patterns_found':False,'secret_scan_not_absolute_guarantee':True,
            'protocol_sha256':sha(ROOT/'docs/PROTOCOLE_TEST_FINAL.md'),'lock_sha256':sha(ROOT/'docs/FINAL_EVALUATION_LOCK.json'),
            'preparatory_additions_are_separate_from_old_archive':True,'duration_seconds':round(time.perf_counter()-started,2)}
    (ROOT/'docs/VERIFICATION_PREPARATION_TEST_FINAL.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Preparation finale verifiee ; vrai test toujours ferme.',flush=True)

if __name__=='__main__':main()
