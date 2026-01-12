import torch
import torch.nn as nn

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt

from src.models.parsing import parse_model_list, MODEL_COLORS, MODEL_LINESTYLES

from src.data.mnist import load_mnist_plain, splits_from_indices

from src.active_learning.classification_active_learn import active_train_classification
from src.active_learning.parsing import ACQUISITION_FUNCTION_NAMES

from src.models.parsing import MODEL_FRIENDLY_NAMES

from src.utils.paths import DATA_DIR, SPLITS_DIR, RUNS_DIR
from src.utils.io import load_json, make_run_dir, save_json, default_figure_path

from matplotlib import font_manager as fm

font_files = fm.findSystemFonts(fontpaths="/workspace")
for font_file in font_files:
    fm.fontManager.addfont(font_file)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", type=lambda x: x.split(","))
    parser.add_argument("--save-prefix", type=str, default="by_acquisition_function")
    parser.add_argument("--metric", type=str, default="accuracy")
    parser.add_argument("--y-lim-bottom", type=float, default=None)
    parser.add_argument("--sweep-file", type=Path)
    parser.add_argument("--plot-std", type=bool, default=True)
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
    
    acquisition_groups = {}

    for run_dir in run_dirs:
        payload = load_json(RUNS_DIR / run_dir / "metrics.json")
        model_name = payload["model"]
        acquisition_function_name = payload["acquisition_function"]

        if acquisition_groups.get(acquisition_function_name) is None:
            acquisition_groups[acquisition_function_name] = {}
            acquisition_groups[acquisition_function_name][model_name] = [payload]
        else:
            if acquisition_groups[acquisition_function_name].get(model_name) is None:
                acquisition_groups[acquisition_function_name][model_name] = [payload]
            else:
                acquisition_groups[acquisition_function_name][model_name].append(payload)

    acquisition_groups_collated = {}

    for acquisition_function_name, runs_by_model in acquisition_groups.items():
        for model_name, runs in runs_by_model.items():
            mean, std = collate_runs(runs, metric)

            if args.use_compact_names:
                label = MODEL_FRIENDLY_NAMES[model_name]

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
                "color": MODEL_COLORS[model_name],
                "label": label,
                "alpha": 1.0 if "random" not in acquisition_function_name else 0.5,
                "linestyle": MODEL_LINESTYLES[model_name],
            }

            if acquisition_groups_collated.get(acquisition_function_name) is None:
                acquisition_groups_collated[acquisition_function_name] = [data]
            else:
                acquisition_groups_collated[acquisition_function_name].append(data)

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

    acquisition_function_names = list(acquisition_groups_collated.keys())
    num_plots = len(acquisition_function_names)
    cols = min(3, num_plots)
    rows = math.ceil(num_plots / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7*cols, 4.5*rows), squeeze=False)
    fig.subplots_adjust(hspace=0.4, wspace=0.25)
    axes = axes.flatten()

    for ax, acquisition_function_name in zip(axes, acquisition_function_names):
        runs = acquisition_groups_collated[acquisition_function_name]

        for run in runs:
            x = run["x"]
            mean = run["mean"].cpu().numpy()
            std = run["std"].cpu().numpy()
            color = run["color"]
            alpha = run["alpha"]
            ax.plot(
                x,
                mean,
                label=run["label"],
                color=color,
                alpha=alpha,
                linestyle=run["linestyle"],
            )
            ax.fill_between(
                x,
                mean-std,
                mean+std,
                color=color,
                alpha=alpha*0.15,
                linewidth=0,
            )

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

        ax.set_title(ACQUISITION_FUNCTION_NAMES[acquisition_function_name])

        if metric == "accuracy":
            ax.set_ylim(y_lim_bottom, 100)
        else:
            ax.set_ylim(y_lim_bottom, 0.25)

    for ax in axes[num_plots:]:
        ax.set_visible(False)

    save_path = default_figure_path(args.save_prefix, "png")
    plt.savefig(save_path, dpi=500, bbox_inches="tight")

    print("Figure saved to", save_path)

def collate_runs(runs, metric):
    test_accuracies = [[step[f"final_test_{metric}"] for step in run["metrics"]] for run in runs]
    return torch.mean(torch.tensor(test_accuracies), dim=0), torch.std(torch.tensor(test_accuracies), dim=0)

if __name__ == "__main__":
    main()
