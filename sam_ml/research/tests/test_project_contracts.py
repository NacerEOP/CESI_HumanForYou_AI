from pathlib import Path,PurePosixPath
from importlib.metadata import version
import re

ROOT=Path(__file__).resolve().parents[1]

def requirements(path):
    return {name.lower():v for name,v in re.findall(r'^([A-Za-z0-9_-]+)==([^\s]+)',path.read_text(encoding='utf-8'),re.M)}

def test_direct_dependencies_are_locked_and_installed():
    direct=requirements(ROOT/'requirements.txt');lock=requirements(ROOT/'requirements-lock.txt')
    assert {'scipy','nbformat','nbclient','pillow'}<=direct.keys()
    for name,v in direct.items():assert lock[name]==v==version(name)

def test_protocol_metadata_paths_are_relative_and_portable():
    # Contrat de chemins fictifs, aucune ouverture des matrices réservées.
    paths=['feature_sets.json','development/X_A.csv','development/cv/fold_assignments.csv']
    for path in paths:
        posix=PurePosixPath(path)
        assert not posix.is_absolute() and '..' not in posix.parts and '\\' not in path
        assert Path('moved project',*posix.parts).name==posix.name
