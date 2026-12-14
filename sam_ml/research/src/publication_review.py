"""Inventorier Git sans afficher les valeurs individuelles ; assainir les chemins personnels."""
import json
import re
import subprocess
from pathlib import Path
import pandas as pd
from merge_datasets import ROOT

INDIVIDUAL={
 'data/intermediate/employee_attendance_features.csv',
 'results/metrics/audit/groupes_profils_audit.csv',
 'results/metrics/audit/badgeages_par_salarie_audit.csv',
 'results/metrics/audit/observations_signalees_regles.csv',
}

def classify(path):
    if path in INDIVIDUAL:return 'private_recommended','Données ou identifiants individuels connus'
    if path.startswith('docs/sources/'):return 'private_recommended','Énoncé ou instructions transmis ; droits non établis'
    if path.endswith('.ipynb'):return 'review_outputs','Sorties historiques et extraits à retirer dans une future édition publique'
    if path.startswith(('results/metrics/audit/','results/metrics/nettoyage/','results/metrics/badgeages/')):
        return 'review_derived_data','Vérifier identifiants, exemples et distributions détaillées avant diffusion'
    if path.endswith(('.py','.txt','.ini','.gitignore','.gitattributes')) or path.startswith('tests/'):
        return 'code_or_environment','Diffusion envisageable après contrôle des secrets et droits propres'
    return 'aggregate_or_document_review','Vérifier droits, petites cellules et extraits avant diffusion'

def run(root=ROOT):
    root=Path(root)
    paths=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode('utf-8').split('\0')
    paths=[p for p in paths if p]
    history=subprocess.check_output(['git','log','--all','--format=%H','--name-only'],cwd=root).decode('utf-8').splitlines()
    commits={};current=None
    for line in history:
        if re.fullmatch('[0-9a-f]{40}',line):current=line
        elif line and current:commits.setdefault(line,set()).add(current)
    rows=[]
    for path in sorted(set(paths)|set(commits)):
        status,reason=classify(path)
        rows.append({'path':path,'currently_tracked':path in paths,'classification':status,'reason':reason,
                     'commits_touching_path':len(commits.get(path,set()))})
    metrics=root/'results/metrics/corrections';metrics.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(metrics/'publication_file_audit.csv',index=False)
    prefix=str(root).replace('\\','/')
    home=Path.home().as_posix()
    sanitized=[]
    replacements=[(prefix,'<racine_projet>'),(home+'/Downloads','<telechargements>'),(home+'/.codex/attachments/','<pieces_jointes>/')]
    def clean(text):
        # Les variantes de séparateurs sont traitées, sans tronquer le texte suivant.
        for old,new in replacements:
            for variant in (old,old.replace('/','\\'),old.replace('/','\\\\')):text=text.replace(variant,new)
        return text
    for relative in paths:
        path=root/relative
        if not path.is_file() or path.suffix not in {'.md','.json','.ipynb','.txt'}:continue
        # Les artefacts de données et sources originaux ne sont jamais modifiés.
        if relative.startswith(('data/','docs/sources/')):continue
        if path.suffix=='.ipynb':
            data=json.loads(path.read_text(encoding='utf-8'));modified=False
            # Sanitisation des sorties uniquement, pas du code pédagogique.
            for cell in data.get('cells',[]):
                for output in cell.get('outputs',[]):
                    encoded=json.dumps(output,ensure_ascii=False)
                    decoded=json.loads(clean(encoded))
                    if decoded!=output:output.clear();output.update(decoded);modified=True
            if modified:
                import nbformat
                nbformat.write(nbformat.from_dict(data),path);sanitized.append(relative)
        else:
            old=path.read_text(encoding='utf-8-sig');new=clean(old)
            if new!=old:path.write_text(new,encoding='utf-8');sanitized.append(relative)
    summary={'tracked_files':len(paths),'historical_paths':len(commits),'classified_paths':len(rows),
        'sanitized_paths':sanitized,'history_rewritten':False,'visibility_changed':False,
        'individual_values_read_for_analysis':False,'history_audit_scope':'path changes across all local refs; no individual blob parsing',
        'historical_sensitive_paths':[r['path'] for r in rows if r['classification']=='private_recommended'],
        'new_public_push_performed':False}
    (metrics/'publication_review.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return summary

if __name__=='__main__':print(json.dumps(run(),ensure_ascii=True,indent=2))
