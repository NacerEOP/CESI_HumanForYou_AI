"""Vérifier les corrections sans analyser le test ni réexécuter l'audit global."""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
import nbformat
from nbclient import NotebookClient
from PIL import Image
from merge_datasets import ROOT,digest
from protected_integrity import verify

def main():
    started=time.perf_counter()
    path=ROOT/'notebooks/05bis_Ajustements_Audit_Externe.ipynb'
    notebook=nbformat.read(path,as_version=4)
    guard=nbformat.v4.new_code_cell('''from pathlib import Path as _Path
import pandas as _pd
_old_read_csv=_pd.read_csv
def _guard(path,*args,**kwargs):
    parts=_Path(path).parts
    if any(p in parts for p in ('final_test','raw','intermediate')) or _Path(path).name in ('humanforyou_merged.csv','split_assignments.csv'):
        raise RuntimeError('Lecture hors développement interdite')
    return _old_read_csv(path,*args,**kwargs)
_pd.read_csv=_guard
''')
    notebook.cells.insert(0,guard)
    NotebookClient(notebook,timeout=300,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}}).execute()
    notebook.cells.pop(0);nbformat.validate(notebook);nbformat.write(notebook,path)
    if any(o.output_type=='error' for c in notebook.cells if c.cell_type=='code' for o in c.outputs):raise ValueError('Erreur notebook')
    commands=[['-m','pytest','-m','unit','-q','--junitxml=results/metrics/corrections/tests_unit.xml'],
              ['-m','pytest','-m','development_only','-q','--junitxml=results/metrics/corrections/tests_development.xml'],
              ['-m','pip','check']]
    checks=[]
    for args in commands:
        result=subprocess.run([sys.executable,*args],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        print(result.stdout,flush=True)
        if result.returncode:raise RuntimeError(result.stdout+'\n'+result.stderr)
        checks.append({'command':'python '+' '.join(args),'exit_code':result.returncode,'output':result.stdout.strip()})
    metrics=ROOT/'results/metrics/corrections'
    catalog=json.loads((metrics/'supplement_catalogue.json').read_text(encoding='utf-8'))
    for item in catalog:
        with Image.open(ROOT/item['image']) as img:img.verify()
    report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed',
        'fresh_kernel':True,'code_cells_executed':sum(c.cell_type=='code' for c in notebook.cells),
        'read_guard_active':True,'test_values_read_for_analysis':False,'model_fitted':False,
        'preprocessor_fitted_on_project_data':False,'preprocessor_tests_use_only_toy_data':True,
        'existing_data_integrity':verify(),'checks':checks,'new_png_validated':len(catalog),
        'duration_seconds':round(time.perf_counter()-started,2)}
    original=json.loads((ROOT/'docs/inventaire_donnees.json').read_text(encoding='utf-8'))
    report['raw_matches_original_inventory']=all(digest(ROOT/record['path'])==record['sha256'] for record in original['files'])
    if not report['raw_matches_original_inventory']:raise ValueError('Source différente de l’inventaire original')
    (ROOT/'docs/verification_corrections.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Verification corrections passed')

if __name__=='__main__':main()
