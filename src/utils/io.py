from pathlib import Path
from datetime import datetime
import json

from uuid import uuid4

from .paths import RUNS_DIR, FIGURES_DIR, SWEEPS_DIR, make_dir

def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")

def save_json(path, payload):
    make_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default))

def load_json(path):
    return json.loads(path.read_text())

def make_run_dir(prefix, output_dir=None, tag=None, name=None):
    if output_dir is not None:
        return make_dir(output_dir)
    
    if name is not None:
        return make_dir(RUNS_DIR / name)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{prefix}_{timestamp}"

    if tag:
        run_name = f"{run_name}_{tag}"

    return make_dir(RUNS_DIR / run_name)

def default_figure_path(prefix, ext):
    make_dir(FIGURES_DIR)
    return FIGURES_DIR / f"{prefix}_{uuid4().hex}.{ext}"

def default_sweep_path(prefix):
    make_dir(SWEEPS_DIR)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return SWEEPS_DIR / f"{prefix}_{timestamp}.json"