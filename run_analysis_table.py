from pathlib import Path

import torch

import argparse

import matplotlib.pyplot as plt

from src.active_learning.parsing import ACQUISITION_FUNCTION_NAMES, ACQUISITION_FUNCTION_COLORS

from src.utils.paths import DATA_DIR, SPLITS_DIR, RUNS_DIR
from src.utils.io import load_json, make_run_dir, save_json, default_figure_path

from run_analysis_split_by_model import collate_runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", type=lambda x: x.split(","))
    parser.add_argument("--save-prefix", type=str, default="by_model")
    parser.add_argument("--sweep-file", type=Path)

    args = parser.parse_args()

    if args.sweep_file is not None:
        sweep = load_json(args.sweep_file)
        run_dirs = sweep["run_dirs"]
    else:
        run_dirs = args.run_dirs
    
    model_groups = {}

    for run_dir in run_dirs:
        payload = load_json(RUNS_DIR / run_dir / "metrics.json")
        model_name = payload["model"]
        acquisition_function_name = payload["acquisition_function"]

        if model_groups.get(model_name) is None:
            model_groups[model_name] = {}
            model_groups[model_name][acquisition_function_name] = [payload]
        else:
            if model_groups[model_name].get(acquisition_function_name) is None:
                model_groups[model_name][acquisition_function_name] = [payload]
            else:
                model_groups[model_name][acquisition_function_name].append(payload)

    for model_name, runs_by_acquisition in model_groups.items():
        for acquisition_function_name, runs in runs_by_acquisition.items():
            mean, std = collate_runs(runs, "accuracy")

            below_10 = list(filter(lambda x: x[1] >= 90.0, enumerate(mean)))
            below_5 = list(filter(lambda x: x[1] >= 95.0, enumerate(mean)))

            for_10 = "oo" if len(below_10) == 0 else str(10*below_10[0][0])
            for_5 = "oo" if len(below_5) == 0 else str(10*below_5[0][0])

            print(f"{model_name} // {acquisition_function_name} // for 10%: {for_10} // for 5%: {for_5}")

if __name__ == "__main__":
    main()