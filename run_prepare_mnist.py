import argparse
from pathlib import Path

from torchvision import datasets

from src.data.mnist import load_mnist_plain, get_split_indices
from src.utils.paths import DATA_DIR, SPLITS_DIR, make_dir
from src.utils.io import save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--splits-path", type=Path, default=None)
    parser.add_argument("--initial-train-set-size", type=int, default=20)
    parser.add_argument("--validation-set-size", type=int, default=100)
    parser.add_argument("--test-set-size", type=int, default=2048)
    parser.add_argument("--pool-set-size", type=int, default=2048)


    args = parser.parse_args()

    make_dir(args.data_dir)

    splits_path = args.splits_path
    if splits_path is None:
        splits_path = SPLITS_DIR / "mnist.json"
    
    train_set, test_set = load_mnist_plain(DATA_DIR, True)

    splits = get_split_indices(
        train_set=train_set,
        test_set=test_set,
        initial_train_set_size=args.initial_train_set_size,
        validation_set_size=args.validation_set_size,
        test_set_size=args.test_set_size,
        pool_set_size=args.pool_set_size,
    )

    payload = {
        "dataset": "mnist",
        **splits,
    }

    save_json(splits_path, payload)
    print(f"Saved splits to {splits_path}")

if __name__ == "__main__":
    main()