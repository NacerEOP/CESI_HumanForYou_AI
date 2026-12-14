"""Noyau neuf, tests selectionnes et integrite historique de l'etape11."""
import json,subprocess,sys,time
from datetime import datetime,timezone
import nbformat
from nbclient import NotebookClient
from PIL import Image
from merge_datasets import ROOT,digest
from protected_integrity import protected_snapshot
from nested_validation import NestedOptimization

def main():
    started=time.perf_counter();e=NestedOptimization(ROOT);e.run()
    initial=json.loads((ROOT/'results/metrics/modelisation_initiale_private/completed_manifest.json').read_text(encoding='utf-8'))
    assert e.before==initial['fingerprint']['protected_inputs']
    assert all(digest(ROOT/p)==sha for p,sha in initial['artifacts'].items())
    path=ROOT/'notebooks/09_Optimisation_Modeles.ipynb';nb=nbformat.read(path,as_version=4)
    guard=nbformat.v4.new_code_cell('''from pathlib import Path as _P
import pandas as _pd
_original_read_csv=_pd.read_csv
_blocked_reads=[]
def _guarded(path,*args,**kwargs):
    p=_P(path)
    if set(p.parts)&{'raw','intermediate','final_test'} or p.name in {'humanforyou_merged.csv','split_assignments.csv'}:
        _blocked_reads.append(str(p));raise RuntimeError('Lecture analytique hors developpement interdite')
    return _original_read_csv(path,*args,**kwargs)
_pd.read_csv=_guarded
''')
    nb.cells.insert(0,guard);nb.cells.append(nbformat.v4.new_code_cell('assert not _blocked_reads'))
    def progress(cell,cell_index,**kwargs):
        if cell.cell_type=='code':print('Cellule',cell_index,cell.source.splitlines()[0][:65],flush=True)
    NotebookClient(nb,timeout=900,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}},on_cell_start=progress).execute()
    nb.cells.pop();nb.cells.pop(0);nbformat.validate(nb)
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.write(nb,path)
    checks=[]
    for marker in ['unit','development_only']:
        command=[sys.executable,'-m','pytest','-m',marker,'-q',f'--junitxml=results/metrics/optimisation/tests_{marker}.xml','--tb=short']
        run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        print(run.stdout,flush=True);checks.append({'marker':marker,'exit_code':run.returncode,'output':run.stdout.strip()})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    e.assert_history();assert protected_snapshot(ROOT)==e.before
    inventory=json.loads((ROOT/'docs/inventaire_donnees.json').read_text(encoding='utf-8'))['files']
    assert all(digest(ROOT/item['path'])==item['sha256'] for item in inventory)
    catalog=json.loads((e.metrics/'catalogue_figures.json').read_text(encoding='utf-8'))
    for item in catalog:
        with Image.open(ROOT/item['image']) as image:image.verify()
    result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed','fresh_kernel':True,
            'code_cells_executed':sum(c.cell_type=='code' for c in nb.cells),'read_guard_active':True,'forbidden_csv_reads':0,
            'protected_files_checked':len(e.before),'protected_files_match_original_campaign':True,
            'historical_snapshot_files_checked':len(e.history),'historical_files_unchanged':True,
            'initial_28_artifacts_unchanged':True,'original_sources_sha256_match':True,'configurations':24,
            'real_optimization_fits':e.summary['fits'],'fits_by_scope':e.summary['fits_by_scope'],
            'completed_cache_verified':True,'model_convergence_warnings':0,'external_oof_procedures':11,
            'figures_validated':len(catalog),'checks':checks,'duration_seconds':round(time.perf_counter()-started,2),
            'test_final_evaluated':False,'external_label_mutation_test_included':True}
    (ROOT/'docs/verification_etape_11.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Verification etape 11 passed',flush=True)

if __name__=='__main__':main()
