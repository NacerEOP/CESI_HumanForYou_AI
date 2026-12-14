"""Exécuter en noyau neuf avec barrières de lecture et d’entraînement de classifieurs."""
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
    started=time.perf_counter();before=protected_snapshot(ROOT)
    path=ROOT/'notebooks/06_Preprocessing.ipynb';nb=nbformat.read(path,as_version=4)
    guard=nbformat.v4.new_code_cell('''from pathlib import Path as _Path
import pandas as _pd
from sklearn.linear_model import LogisticRegression as _LR
from sklearn.tree import DecisionTreeClassifier as _DT
from sklearn.ensemble import RandomForestClassifier as _RF,GradientBoostingClassifier as _GB
from sklearn.dummy import DummyClassifier as _Dummy
_old_read_csv=_pd.read_csv
_reads=[]
def _guarded_read(path,*args,**kwargs):
    p=_Path(path)
    if any(x in p.parts for x in ('raw','intermediate','final_test')) or p.name in ('humanforyou_merged.csv','split_assignments.csv'):
        raise RuntimeError('Lecture hors développement interdite')
    _reads.append(p.name)
    return _old_read_csv(path,*args,**kwargs)
_pd.read_csv=_guarded_read
def _no_classifier_fit(*args,**kwargs):raise RuntimeError('Entraînement de classifieur interdit à l’étape 8')
for _classifier in [_LR,_DT,_RF,_GB,_Dummy]:_classifier.fit=_no_classifier_fit
''')
    nb.cells.insert(0,guard)
    def progress(cell,cell_index,**kwargs):
        if cell.cell_type=='code':print('Cellule',cell_index,cell.source.splitlines()[0][:70],flush=True)
    NotebookClient(nb,timeout=600,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}},on_cell_start=progress).execute()
    nb.cells.pop(0);nbformat.validate(nb)
    if any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs):raise ValueError('Erreur de notebook')
    nbformat.write(nb,path)
    tests=[]
    for marker in ('unit','development_only'):
        args=[sys.executable,'-m','pytest','-m',marker,'-q',f'--junitxml=results/metrics/preprocessing/tests_{marker}.xml']
        result=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        print(result.stdout,flush=True)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        tests.append({'marker':marker,'exit_code':result.returncode,'output':result.stdout.strip()})
    if protected_snapshot(ROOT)!=before:raise ValueError('Un fichier protégé a changé')
    records=json.loads((ROOT/'docs/inventaire_donnees.json').read_text(encoding='utf-8'))['files']
    if not all(digest(ROOT/r['path'])==r['sha256'] for r in records):raise ValueError('Sources différentes de la collecte')
    catalog=json.loads((ROOT/'results/metrics/preprocessing/catalogue_figures.json').read_text(encoding='utf-8'))
    for item in catalog:
        with Image.open(ROOT/item['image']) as img:img.verify()
    result={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed','fresh_kernel':True,
            'code_cells_executed':sum(c.cell_type=='code' for c in nb.cells),'read_guard_active':True,
            'classifier_fit_guard_active':True,'classifiers_fitted':0,'preprocessors_fitted_only_on_training_folds':True,
            'holdout_values_read_for_analysis':False,'protected_files_unchanged':True,'protected_files_checked':len(before),
            'sources_match_original_inventory':True,'initial_and_cv_splits_unchanged':True,'tests':tests,
            'figures_validated':len(catalog),'duration_seconds':round(time.perf_counter()-started,2)}
    (ROOT/'docs/verification_etape_08.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Verification etape 8 passed')

if __name__=='__main__':main()
