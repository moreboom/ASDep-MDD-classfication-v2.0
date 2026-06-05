import argparse
from pathlib import Path

import numpy as np


KEYS = [
    "All_train_data",
    "All_train_label",
    "train_data",
    "train_label",
    "val_data",
    "val_label",
    "test_data",
    "test_label",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Pack split arrays into the ASDep/MDD3 .npy dictionary format")
    parser.add_argument("--split_dir", required=True, help="Directory containing train/val/test/All_train npy files")
    parser.add_argument("--output", required=True, help="Output .npy path")
    return parser.parse_args()


def load_required(split_dir, key):
    path = split_dir / f"{key}.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=True)


def copy_optional_metadata(split_dir, packed):
    for split in ["All_train", "train", "val", "test"]:
        for suffix in ["subject_id", "source", "eval_unit_100s_id"]:
            key = f"{split}_{suffix}"
            path = split_dir / f"{key}.npy"
            if path.exists():
                packed[key] = np.load(path, allow_pickle=True)


def main():
    args = parse_args()
    split_dir = Path(args.split_dir)
    packed = {key: load_required(split_dir, key) for key in KEYS}
    copy_optional_metadata(split_dir, packed)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, packed, allow_pickle=True)
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
