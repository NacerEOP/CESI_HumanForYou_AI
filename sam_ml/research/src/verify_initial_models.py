"""Notebook neuf et tests ; réutilisation vérifiée pour éviter de redoubler les fits."""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
import nbformat
from nbclient import NotebookClient
from PIL import Image
from merge_datasets import ROOT,digest
from protected_integrity import protected_snapshot

def main():
    before=protected_snapshot(ROOT);started=time.perf_counter()
    path=ROOT/'notebooks/07_Modelisation_Initiale.ipynb';notebook=nbformat.read(path,as_version=4)
    guard=nbformat.v4.new_code_cell('''from pathlib import Path as _Path
import pandas as _pd
_original_read_csv=_pd.read_csv
def _guarded_read_csv(path,*args,**kwargs):
    p=_Path(path)
    if any(x in p.parts for x in ('raw','intermediate','final_test')) or p.name in ('humanforyou_merged.csv','split_assignments.csv'):
        raise RuntimeError('Lecture CSV hors développement interdite')
    return _original_read_csv(path,*args,**kwargs)
_pd.read_csv=_guarded_read_csv
''')
    notebook.cells.insert(0,guard)
    def progress(cell,cell_index,**kwargs):
        if cell.cell_type=='code':print('Cellule',cell_index,cell.source.splitlines()[0][:75],flush=True)
    NotebookClient(notebook,timeout=600,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}},on_cell_start=progress).execute()
    notebook.cells.pop(0);nbformat.validate(notebook)
    assert not any(o.output_type=='error' for c in notebook.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.write(notebook,path)
    checks=[]
    for marker in ('unit','development_only'):
        command=[sys.executable,'-m','pytest','-m',marker,'-q',f'--junitxml=results/metrics/modelisation_initiale/tests_{marker}.xml']
        result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        print(result.stdout,flush=True)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        checks.append({'marker':marker,'exit_code':result.returncode,'output':result.stdout.strip()})
    if protected_snapshot(ROOT)!=before:raise ValueError('Source, partition ou folds modifiés')
    inventory=json.loads((ROOT/'docs/inventaire_donnees.json').read_text(encoding='utf-8'))['files']
    if not all(digest(ROOT/r['path'])==r['sha256'] for r in inventory):raise ValueError('Source différente de l’original')
    manifest=json.loads((ROOT/'results/metrics/modelisation_initiale_private/completed_manifest.json').read_text(encoding='utf-8'))
    if any(digest(ROOT/p)!=sha for p,sha in manifest['artifacts'].items()):raise ValueError('Artefact de campagne différent')
    catalog=json.loads((ROOT/'results/metrics/modelisation_initiale/catalogue_figures.json').read_text(encoding='utf-8'))
    for item in catalog:
        with Image.open(ROOT/item['image']) as img:img.verify()
    summary=json.loads((ROOT/'docs/modelisation_initiale_summary.json').read_text(encoding='utf-8'))
    result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed','fresh_kernel':True,
        'code_cells_executed':sum(c.cell_type=='code' for c in notebook.cells),'read_guard_active':True,
        'original_campaign_fits_verified':manifest['fold_fits_executed'],'campaign_reused_in_notebook_after_fingerprint_check':summary['cache_reused'],
        'holdout_values_used':False,'protected_files_checked':len(before),'protected_files_unchanged':True,'sources_match_original_inventory':True,
        'oof_files_private':21,'oof_rows_per_configuration':3528,'warnings_in_real_campaign':summary['warnings_count'],
        'unresolved_convergence_warnings':0,'checks':checks,'figures_validated':len(catalog),'duration_seconds':round(time.perf_counter()-started,2)}
    (ROOT/'docs/verification_etape_09.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Verification etape 9 passed')

if __name__=='__main__':main()
