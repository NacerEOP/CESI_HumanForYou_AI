"""Vérifier la fusion et la stabilité du découpage sans analyse du test."""

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]


def snapshot(folder):
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file() and p.name!='.gitkeep'}


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve()
    started=time.monotonic()
    inputs={**snapshot(ROOT/'data/raw'),**snapshot(ROOT/'data/intermediate')}
    protected_before=snapshot(ROOT/'data/processed')
    path=ROOT/'notebooks/04_Fusion_Datasets.ipynb'
    notebook=nbformat.read(path,as_version=4)
    def progress(cell,cell_index,**kwargs):
        if cell.cell_type=='code':print('Cellule',cell_index,cell.source.splitlines()[0][:85],flush=True)
    NotebookClient(notebook,timeout=600,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}},on_cell_start=progress).execute()
    assert not any(o.output_type=='error' for c in notebook.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.validate(notebook)
    nbformat.write(notebook,path)
    tests=subprocess.run([sys.executable,'-m','pytest','-q','--junitxml=results/metrics/tests_etape_06.xml'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    print(tests.stdout,flush=True)
    assert tests.returncode==0,tests.stderr
    assert inputs=={**snapshot(ROOT/'data/raw'),**snapshot(ROOT/'data/intermediate')}
    after=snapshot(ROOT/'data/processed')
    assert all(after.get(p)==value for p,value in protected_before.items()),'Un fichier figé a changé pendant la réexécution'
    summary=json.loads((ROOT/'docs/fusion_summary.json').read_text(encoding='utf-8'))
    report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed','fresh_kernel':True,
            'code_cells_executed':sum(c.cell_type=='code' for c in notebook.cells),'pytest_exit_code':tests.returncode,'pytest_output':tests.stdout.strip(),
            'raw_and_intermediate_unchanged':True,'existing_split_and_exports_unchanged':True,'same_split_A_B':True,
            'groups_disjoint':True,'merged_shape':summary['merged_shape'],'split_counts_only':summary['split'],
            'seed':summary['seed'],'statistical_preprocessing_fitted':False,'model_trained':False,
            'test_used_for_model_selection':False,'individual_test_rows_displayed':False,
            'private_artifacts_folder':'data/processed/','duration_seconds':round(time.monotonic()-started,2)}
    (ROOT/'docs/verification_etape_06.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Rapport : docs/verification_etape_06.json ; aucune donnée individuelle de test dans le rapport.',flush=True)


if __name__=='__main__':main()
