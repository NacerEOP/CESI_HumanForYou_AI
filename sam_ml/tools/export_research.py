"""Export the current project code and aggregate evidence, never employee datasets.

Usage: python tools/export_research.py --source-root PATH_TO_HumanForYou
Does not execute notebooks, train models, read CSV datasets or open the final test.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    'AUDIT_PERFORMANCE_GENERALISATION.md', 'RAPPORT_OPTIMISATION.md',
    'RAPPORT_AMELIORATION_AVANCEE.md', 'PROTOCOLE_OPTIMISATION.md',
    'PROTOCOLE_AMELIORATION_AVANCEE.md', 'PROTOCOLE_TEST_FINAL.md',
    'FINAL_EVALUATION_LOCK.json', 'PROTOCOLE_AVANT_PREPROCESSING.md',
    'AUTORISATION_TEST_FINAL.template.json',
    'PROTOCOLE_MODELES_ET_SELECTION.md', 'AUDIT_DICTIONNAIRE_CESI.md',
    'GUIDE_METRIQUES_ML.md', 'GUIDE_EXPLAINABLE_AI.md',
]
METRICS = {
    'optimisation': [
        'before_after.csv', 'bootstrap_intervals.csv', 'calibration_bins.csv',
        'external_summary.csv', 'external_oof_metrics.csv',
        'final_selection_results.csv', 'fairness_aggregated.csv',
        'paired_bootstrap.csv', 'probability_quality.csv', 'summary.json',
    ],
    'amelioration_avancee_v1': [
        'comparison.csv', 'configurations.csv', 'final_selection.csv',
        'historical_fixed_reference.csv', 'permutation_importance_summary.csv',
        'procedure_comparison.csv', 'procedure_paired_bootstrap.csv',
        'winner_paired_bootstrap.csv', 'learning_curve_counts.csv',
    ],
}
EXCLUDED_LOCAL_TOOLS = set()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    destination = ROOT / 'research'
    inventory = []

    def save(relative, data, transformation='byte_copy'):
        relative = Path(relative)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        inventory.append({'path': relative.as_posix(), 'sha256': sha(data),
                          'bytes': len(data), 'transformation': transformation})

    for folder in ['src', 'tests']:
        for path in sorted((source / folder).glob('*.py')):
            if path.name not in EXCLUDED_LOCAL_TOOLS:
                save(path.relative_to(source), path.read_bytes())
    for name in ['requirements.txt', 'requirements-lock.txt', 'pytest.ini']:
        save(name, (source / name).read_bytes())
    ignore = (source / '.gitignore').read_bytes()
    ignore += b'\n# Reviewed current aggregate evidence included in this export.\n!results/metrics/amelioration_avancee_v1/\n!results/figures/amelioration_avancee_v1/\n'
    save('.gitignore', ignore, 'original_policy_with_current_aggregate_exceptions')
    for path in sorted((source / 'notebooks').glob('*.ipynb')):
        # Collection and the correction appendix duplicate the current domain pipeline.
        if path.name in {'01_collecte_environnement.ipynb', '05bis_Ajustements_Audit_Externe.ipynb'}:
            continue
        notebook = json.loads(path.read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                cell['outputs'] = []
                cell['execution_count'] = None
            cell.pop('attachments', None)
            cell['metadata'] = {}
        notebook['metadata'] = {
            'kernelspec': {'display_name': 'HumanForYou research',
                           'language': 'python', 'name': 'humanforyou'},
            'language_info': {'name': 'python', 'version': '3.12.10'},
        }
        note = (
            '# Export de recherche — lecture du code\n\n'
            'Sorties et pièces jointes retirées ; données individuelles non incluses. '
            'Ne pas lancer « Run All » sur le projet de recherche historique. '
            'Le test final reste verrouillé. Pour une démonstration exécutable, '
            'utiliser ../../notebooks/00_Demo_Integration.ipynb. '
            'Voir ../README.md pour les fichiers nécessaires à une reproduction autorisée.\n'
        )
        notebook['cells'].insert(0, {'cell_type': 'markdown', 'metadata': {}, 'source': note.splitlines(True)})
        data = (json.dumps(notebook, ensure_ascii=False, indent=1) + '\n').encode('utf-8')
        save(path.relative_to(source), data, 'notebook_outputs_attachments_metadata_removed; warning_added')
    for name in DOCS:
        save(Path('docs') / name, (source / 'docs' / name).read_bytes())
    experimental = source / 'experiments/etape11ter_v1'
    for path in sorted(experimental.rglob('*')):
        if path.is_file() and path.suffix in {'.py', '.md', '.txt', '.json'} and '__pycache__' not in path.parts:
            save(path.relative_to(source), path.read_bytes())
    for family, names in METRICS.items():
        for name in names:
            save(Path('results/metrics') / family / name,
                 (source / 'results/metrics' / family / name).read_bytes())
    for family in METRICS:
        for path in sorted((source / 'results/figures' / family).glob('*.png')):
            save(path.relative_to(source), path.read_bytes())
    for folder in ['data/raw', 'data/intermediate', 'data/processed', 'models',
                   'livrables/ethique', 'livrables/bibliographie', 'livrables/soutenance']:
        save(Path(folder) / '.gitkeep', b'')
    manifest = {'version': 1, 'scope': 'current_code_sanitized_notebooks_aggregate_evidence',
                'excludes': ['employee datasets', 'final test', 'OOF predictions',
                             'individual fold assignments', 'secrets', 'venvs',
                             'obsolete saved models', 'third-party teaching materials'],
                'excluded_local_utilities': sorted(EXCLUDED_LOCAL_TOOLS), 'files': inventory}
    (destination / 'EXPORT_MANIFEST.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f'Exported {len(inventory)} research files. No dataset or reserved test read.')


if __name__ == '__main__':
    main()
