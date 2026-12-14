"""Exécution réelle du notebook et des tests, contrôle des sources et exports."""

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


def main():
    assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve()
    before={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for directory in ['data/raw','data/intermediate'] for p in (ROOT/directory).iterdir()
            if p.is_file() and p.name not in {'.gitkeep','employee_attendance_features.csv','employee_attendance_features.schema.json'}}
    started=time.monotonic()
    path=ROOT/'notebooks/03_Feature_Engineering_Badgeages.ipynb'
    notebook=nbformat.read(path,as_version=4)
    def progress(cell,cell_index,**kwargs):
        if cell.cell_type=='code': print('Cellule',cell_index,cell.source.splitlines()[0][:75],flush=True)
    NotebookClient(notebook,timeout=600,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT/'notebooks')}},on_cell_start=progress).execute()
    assert not any(o.output_type=='error' for c in notebook.cells if c.cell_type=='code' for o in c.outputs)
    nbformat.validate(notebook)
    nbformat.write(notebook,path)
    tests=subprocess.run([sys.executable,'-m','pytest','-q','--junitxml=results/metrics/tests_etape_05.xml'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    print(tests.stdout,flush=True)
    assert tests.returncode==0,tests.stderr
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==value for p,value in before.items())
    figures=sorted((ROOT/'results/figures/badgeages').glob('*.png'))
    for p in figures:
        with Image.open(p) as im: im.verify()
    manifest=json.loads((ROOT/'docs/attendance_features_manifest.json').read_text(encoding='utf-8'))
    report={'checked_at_utc':datetime.now(timezone.utc).isoformat(),'status':'passed','fresh_kernel':True,
            'code_cells_executed':sum(c.cell_type=='code' for c in notebook.cells),'pytest_exit_code':tests.returncode,'pytest_output':tests.stdout.strip(),
            'raw_and_cleaned_unchanged':True,'input_sha256':before,'feature_export':manifest['export'],
            'feature_shape':manifest['feature_shape'],'figures_validated':[str(p.relative_to(ROOT)) for p in figures],
            'duration_seconds':round(time.monotonic()-started,2),'model_trained':False}
    (ROOT/'docs/verification_etape_05.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Rapport : docs/verification_etape_05.json',flush=True)


if __name__=='__main__': main()
