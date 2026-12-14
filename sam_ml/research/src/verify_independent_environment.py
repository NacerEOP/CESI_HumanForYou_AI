"""Reproduction dans un second venv isole sur le meme PC, sans donnees de test."""
import json,subprocess,sys,tempfile,venv,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]

def main():
    start=time.perf_counter();folder=Path(tempfile.mkdtemp(prefix='HumanForYou-audit-env-'))
    metrics=ROOT/'results/metrics/evaluation';metrics.mkdir(parents=True,exist_ok=True)
    result={'created_at_utc':datetime.now(timezone.utc).isoformat(),'same_pc':True,
            'independent_virtual_environment':True,'system_site_packages':False,
            'dependency_file':'requirements-lock.txt','commands':[]}
    print('Creation du second venv isole',flush=True)
    venv.EnvBuilder(with_pip=True,system_site_packages=False).create(folder)
    python=folder/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
    commands=[['-m','pip','install','--disable-pip-version-check','--no-input','-r','requirements-lock.txt'],
              ['-m','pip','check'],['-m','pytest','-m','unit','-q','--junitxml=results/metrics/evaluation/independent_unit.xml'],
              ['-m','pytest','-m','development_only','-q','--junitxml=results/metrics/evaluation/independent_development.xml']]
    for args in commands:
        print('Second venv :',' '.join(args[:4]),flush=True)
        run=subprocess.run([str(python),*args],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        # L'installation peut exposer des adresses de miroirs : ne pas recopier son journal.
        record={'arguments':args,'exit_code':run.returncode}
        if args[1]!='pip' or args[2]=='check':record['output']=run.stdout.strip()
        result['commands'].append(record)
        if run.returncode:
            result['status']='failed';break
    else:result['status']='passed'
    installed=subprocess.run([str(python),'-m','pip','list','--format=json'],capture_output=True,text=True)
    if installed.returncode==0:result['installed']=json.loads(installed.stdout)
    result['duration_seconds']=round(time.perf_counter()-start,2)
    result['limitation']='Second venv sur le meme PC Windows, pas un second ordinateur ou Linux ; notebooks executes dans le kernel principal.'
    (metrics/'independent_environment.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Installation independante',result['status'],flush=True)
    if result['status']!='passed':raise SystemExit(1)

if __name__=='__main__':main()
