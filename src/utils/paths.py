from pathlib import Path

def get_root():
    return Path(__file__).resolve().parents[2]

def make_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path

ROOT_DIR = get_root()
DATA_DIR = ROOT_DIR / "data"
SPLITS_DIR = DATA_DIR / "splits"
RUNS_DIR = ROOT_DIR / "runs"
FIGURES_DIR = ROOT_DIR / "figures"
SWEEPS_DIR = ROOT_DIR / "sweeps"