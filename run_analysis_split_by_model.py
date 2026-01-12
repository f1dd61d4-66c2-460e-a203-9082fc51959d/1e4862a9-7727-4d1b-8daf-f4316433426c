from pathlib import Path

import torch

import argparse
import math

import matplotlib.pyplot as plt

from src.active_learning.parsing import ACQUISITION_FUNCTION_NAMES, ACQUISITION_FUNCTION_COLORS
from src.models.parsing import MODEL_FRIENDLY_NAMES, MODEL_LINESTYLES

from src.utils.paths import DATA_DIR, SPLITS_DIR, RUNS_DIR
from src.utils.io import load_json, make_run_dir, save_json, default_figure_path

from matplotlib import font_manager as fm

font_files = fm.findSystemFonts(fontpaths="/workspace")
for font_file in font_files:
    fm.fontManager.addfont(font_file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", type=lambda x: x.split(","))
    parser.add_argument("--save-prefix", type=str, default="by_model")
    parser.add_argument("--metric", type=str, default="accuracy")
    parser.add_argument("--y-lim-bottom", type=float, default=None)
    parser.add_argument("--sweep-file", type=Path)
    parser.add_argument("--use-compact-names", type=bool, default=True)

    args = parser.parse_args()

    if args.sweep_file is not None:
        sweep = load_json(args.sweep_file)
        run_dirs = sweep["run_dirs"]
        metric = sweep["metric"]
        y_lim_bottom = sweep["y_lim_bottom"] if args.y_lim_bottom is None else args.y_lim_bottom
    else:
        run_dirs = args.run_dirs
        metric = args.metric
        y_lim_bottom = args.y_lim_bottom
    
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

    model_groups_collated = {}

    for model_name, runs_by_acquisition in model_groups.items():
        for acquisition_function_name, runs in runs_by_acquisition.items():
            mean, std = collate_runs(runs, metric)
            
            if args.use_compact_names:
                label = ACQUISITION_FUNCTION_NAMES[acquisition_function_name]
                # if model_name == "ClassificationCNN_Deterministic":
                #     label = f"Deterministic {ACQUISITION_FUNCTION_NAMES[acquisition_function_name]}"
                # elif model_name == "ClassificationCNN_MCDropout":
                #     label = f"{ACQUISITION_FUNCTION_NAMES[acquisition_function_name]}"
                # else:
                #     label = f"{model_name} {ACQUISITION_FUNCTION_NAMES[acquisition_function_name]}"
            else:
                label = f"{model_name}: {ACQUISITION_FUNCTION_NAMES[acquisition_function_name]}"


            data = {
                "mean": mean,
                "std": std,
                "x": [step["num_acquired_images"] for step in runs[0]["metrics"]],
                "color": ACQUISITION_FUNCTION_COLORS[acquisition_function_name],
                "label": label,
                "alpha": 1.0 if "random" not in acquisition_function_name else 0.5,
                "linestyle": MODEL_LINESTYLES[model_name],
            }

            if model_groups_collated.get(model_name) is None:
                model_groups_collated[model_name] = [data]
            else:
                model_groups_collated[model_name].append(data)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times"],
        "font.size": 14,
        "axes.titlesize": 14,
        "figure.titlesize": 14,
        "axes.labelsize": 16,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    })

    model_names = list(model_groups_collated.keys())
    num_plots = len(model_names)
    cols = min(3, num_plots)
    rows = math.ceil(num_plots / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7*cols, 4.5*rows), squeeze=False)
    fig.subplots_adjust(hspace=0.4, wspace=0.25)
    axes = axes.flatten()

    for ax, model_name in zip(axes, model_names):
        runs = model_groups_collated[model_name]

        for run in runs:
            ax.plot(run["x"], run["mean"], label=run["label"], color=run["color"], alpha=run["alpha"], linestyle=run["linestyle"])

        ax.set_xlabel("Acquired Images")

        if metric == "accuracy":
            ax.set_ylabel("Test Accuracy")
        elif metric == "rmse":
            ax.set_ylabel("Test RMSE")

        ax.grid(True, which="major", axis="both", linestyle=(0, (6, 6)), linewidth=1, color="#bdbdbd", alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        location = "lower right" if metric == "accuracy" else "lower left"
        ax.legend(loc=location, framealpha=1.0, facecolor="white", edgecolor="black")
        ax.set_xlim(left=0)

        ax.set_title(MODEL_FRIENDLY_NAMES[model_name])

        if metric == "accuracy":
            ax.set_ylim(y_lim_bottom, 100)
        else:
            ax.set_ylim(y_lim_bottom, 0.25)

    for ax in axes[num_plots:]:
        ax.set_visible(False)

    save_path = default_figure_path(args.save_prefix, "png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    print("Figure saved to", save_path)

def collate_runs(runs, metric):
    test_accuracies = [[step[f"final_test_{metric}"] for step in run["metrics"]] for run in runs]
    return torch.mean(torch.tensor(test_accuracies), dim=0), torch.std(torch.tensor(test_accuracies), dim=0)

if __name__ == "__main__":
    main()
