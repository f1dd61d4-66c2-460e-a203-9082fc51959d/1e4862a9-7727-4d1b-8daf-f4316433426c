import torch
import torch.nn as nn

import argparse
from pathlib import Path

from src.models.parsing import parse_model_list

from src.data.mnist import load_mnist_plain, splits_from_indices

from src.active_learning.classification_active_learn import active_train_classification
from src.active_learning.parsing import parse_acquisition_function_list

from src.utils.paths import DATA_DIR, SPLITS_DIR
from src.utils.io import load_json, make_run_dir, save_json, default_sweep_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_DIR)
    parser.add_argument("--splits-path", type=Path, default=SPLITS_DIR / "mnist.json")
    parser.add_argument("--models", type=parse_model_list)
    parser.add_argument("--num-epochs", type=int, default=50)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--num-acquisition-steps", type=int, default=50)
    parser.add_argument("--acquisition-size", type=int, default=10)
    parser.add_argument("--acquisition-functions", type=parse_acquisition_function_list)
    parser.add_argument("--repetitions", type=int, default=1)

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_set, test_set = load_mnist_plain(DATA_DIR, True)

    splits = load_json(args.splits_path)
    run_dirs = []

    for _ in range(args.repetitions):
        for model_class in args.models:
            for acquisition_function in args.acquisition_functions:
                run_dir = active_learn_run(
                    train_set=train_set,
                    test_set=test_set,
                    splits=splits,
                    device=device,
                    model_class=model_class,
                    num_epochs=args.num_epochs,
                    num_samples=args.num_samples,
                    acquisition_function=acquisition_function,
                    num_acquisition_steps=args.num_acquisition_steps,
                    acquisition_size=args.acquisition_size,
                )
                run_dirs.append(run_dir)

    sweep_path = default_sweep_path("classification")
    sweep_payload = {
        "run_dirs": run_dirs,
        "metric": "accuracy",
        "y_lim_bottom": 80.0,
    }
    save_json(sweep_path, sweep_payload)

    print("\n\n=== DONE ===")
    print("Sweep path:", sweep_path)
    print("Runs this sweep:")

    for run_dir in run_dirs:
        print(run_dir)


def active_learn_run(
        train_set,
        test_set,        
        splits,
        device,
        model_class,
        num_epochs,
        num_samples,
        acquisition_function,
        num_acquisition_steps,
        acquisition_size
    ):
    payload = {
        "model": model_class.__name__,
        "num_epochs": num_epochs,
        "num_samples": num_samples,
        "acquisition_function": acquisition_function.__name__,
        "num_acquisition_steps": num_acquisition_steps,
        "acquisition_size": acquisition_size,
    }
    run_name = f"{model_class.__name__}__{acquisition_function.__name__}__epochs_{num_epochs}__samples_{num_samples}__acq_steps_{num_acquisition_steps}"

    print(f"{run_name}:")

    model = model_class(device).to(device)
    loss = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW

    metrics = active_train_classification(
        ref_model=model,
        full_train_set=train_set,
        full_test_set=test_set,
        initial_train_indices=splits["initial_train_indices"],
        pool_set_indices=splits["pool_indices"],
        test_set_indices=splits["test_indices"],
        loss=loss,
        optimiser=optimiser,
        num_epochs=num_epochs,
        num_samples=num_samples,
        acquisition_function=acquisition_function,
        num_acquisition_steps=num_acquisition_steps,
        acquisition_size=acquisition_size,
    )

    payload["metrics"] = metrics

    run_dir = make_run_dir(run_name)

    save_json(run_dir / "metrics.json", payload)

    print(f"Saved to: {run_dir}")

    return run_dir

if __name__ == "__main__":
    main()