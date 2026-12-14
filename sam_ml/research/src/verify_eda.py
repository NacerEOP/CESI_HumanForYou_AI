"""Exécuter l'EDA sous barrière de lecture et contrôler le test par hashes seuls."""

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def snapshot(folder):
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file() and p.name!='.gitkeep'}


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve()
    before=snapshot(ROOT/'data/processed')  # Contrôle binaire, aucune statistique sur test.
    started=time.monotonic()
    path=ROOT/'notebooks/05_EDA_HumanForYou.ipynb'
    notebook=nbformat.read(path,as_version=4)
    # Cellule de vérification temporaire : elle n'est pas livrée dans le notebook.
    guard=nbformat.v4.new_code_cell("""from pathlib import Path as _Path
import pandas as _pd
_original_read_csv=_pd.read_csv
def _development_only_read(path,*args,**kwargs):
    value=_Path(path).as_posix()
    if '/final_test/' in value or '/raw/' in value or '/intermediate/' in value or value.endswith('humanforyou_merged.csv'):
        raise RuntimeError('Lecture analytique hors développement interdite : '+_Path(path).name)
    return _original_read_csv(path,*args,**kwargs)
_pd.read_csv=_development_only_read
""")
    notebook.cells.insert(0,guard)
    def progress(cell,cell_index,**kwargs):
        if cell.cell_type=='code':print('Cellule',cell_index,cell.source.splitlines()[0][:85],flush=True)
    NotebookClient(notebook,timeout=900,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}},on_cell_start=progress).execute()
    notebook.cells.pop(0)
    assert not any(o.output_type=='error' for c in notebook.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.validate(notebook)
    nbformat.write(notebook,path)
    # Tests ciblés : ne relancer aucun ancien audit global durant cette EDA.
    tests=subprocess.run([sys.executable,'-m','pytest','tests/test_eda.py','-q','--junitxml=results/metrics/tests_etape_07.xml'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    print(tests.stdout,flush=True)
    assert tests.returncode==0,tests.stderr
    assert before==snapshot(ROOT/'data/processed')
    catalog=json.loads((ROOT/'results/metrics/eda/catalogue_figures.json').read_text(encoding='utf-8'))
    for item in catalog:
        with Image.open(ROOT/item['image']) as image:image.verify()
    report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed','fresh_kernel':True,
            'code_cells_executed':sum(c.cell_type=='code' for c in notebook.cells),'read_barrier_active_during_execution':True,
            'test_raw_intermediate_and_consolidated_read_as_csv':False,'processed_files_including_holdout_unchanged':True,
            'test_values_used_for_analysis':False,'pytest_exit_code':tests.returncode,'pytest_output':tests.stdout.strip(),
            'figures_validated':len(catalog),'all_figures_five_comments':True,'scope':'development_only',
            'statistical_imputation':False,'final_feature_selection':False,'model_trained':False,
            'duration_seconds':round(time.monotonic()-started,2)}
    (ROOT/'docs/verification_etape_07.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Rapport : docs/verification_etape_07.json',flush=True)


if __name__=='__main__':main()
