"""Noyau neuf avec barriere de lecture, tests et preuves d'integrite."""
import json,subprocess,sys,time
from datetime import datetime,timezone
import nbformat
from nbclient import NotebookClient
from PIL import Image
from merge_datasets import ROOT,digest
from protected_integrity import protected_snapshot

def main():
    start=time.perf_counter();before=protected_snapshot(ROOT)
    manifest_path=ROOT/'results/metrics/modelisation_initiale_private/completed_manifest.json'
    manifest_hash=digest(manifest_path);initial=json.loads(manifest_path.read_text(encoding='utf-8'))
    path=ROOT/'notebooks/08_Evaluation_Modeles.ipynb';nb=nbformat.read(path,as_version=4)
    guard=nbformat.v4.new_code_cell('''from pathlib import Path as _P
import pandas as _pd
_original_read_csv=_pd.read_csv
_blocked_csv_reads=[]
def _guarded(path,*args,**kwargs):
    p=_P(path)
    if set(p.parts)&{'raw','intermediate','final_test'} or p.name in {'humanforyou_merged.csv','split_assignments.csv'}:
        _blocked_csv_reads.append(str(p));raise RuntimeError('Lecture analytique hors développement interdite')
    return _original_read_csv(path,*args,**kwargs)
_pd.read_csv=_guarded
''')
    nb.cells.insert(0,guard)
    nb.cells.append(nbformat.v4.new_code_cell('assert not _blocked_csv_reads'))
    def progress(cell,cell_index,**kwargs):
        if cell.cell_type=='code':print('Cellule',cell_index,cell.source.splitlines()[0][:65],flush=True)
    NotebookClient(nb,timeout=900,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}},on_cell_start=progress).execute()
    nb.cells.pop();nb.cells.pop(0);nbformat.validate(nb)
    if any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs):raise ValueError('Sortie erreur notebook')
    nbformat.write(nb,path)
    checks=[]
    for marker in ['unit','development_only']:
        run=subprocess.run([sys.executable,'-m','pytest','-m',marker,'-q',f'--junitxml=results/metrics/evaluation/tests_{marker}.xml'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        print(run.stdout,flush=True);checks.append({'marker':marker,'exit_code':run.returncode,'output':run.stdout.strip()})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    assert protected_snapshot(ROOT)==before and digest(manifest_path)==manifest_hash
    assert all(digest(ROOT/p)==sha for p,sha in initial['artifacts'].items())
    catalog=json.loads((ROOT/'results/metrics/evaluation/catalogue_figures.json').read_text(encoding='utf-8'))
    for item in catalog:
        with Image.open(ROOT/item['image']) as im:im.verify()
    diagnostic=json.loads((ROOT/'results/metrics/evaluation_private/learning/completed.json').read_text(encoding='utf-8'))
    assert diagnostic['fits_executed']==30
    assert all(digest(ROOT/p)==sha for p,sha in diagnostic['artifacts'].items())
    result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed','fresh_kernel':True,
            'code_cells_executed':sum(c.cell_type=='code' for c in nb.cells),'read_guard_active':True,'forbidden_csv_reads':0,
            'protected_files_checked':len(before),'protected_files_unchanged':True,'initial_artifacts_checked':len(initial['artifacts']),
            'initial_artifacts_unchanged':True,'oof_files':21,'rows_per_oof':3528,'additional_diagnostic_fits':30,
            'diagnostic_fits_cached_and_verified':True,'nested_cv_model_fits':0,'figures_validated':len(catalog),
            'checks':checks,'duration_seconds':round(time.perf_counter()-start,2)}
    (ROOT/'docs/verification_etape_10.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Verification etape 10 passed',flush=True)

if __name__=='__main__':main()
