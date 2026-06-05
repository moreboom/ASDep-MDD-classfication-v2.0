import argparse
import re
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Merge subject-level EC windows and labels")
    parser.add_argument("--input_dir", required=True, help="Directory containing H_S*_EC.npy and MDD_S*_EC.npy")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--pattern", default="*_EC.npy")
    parser.add_argument("--subject_regex", default=r"(?P<label>H|MDD)_S(?P<subject>\d+)_EC")
    return parser.parse_args()


def subject_sort_key(subject_id):
    prefix, num = subject_id.split("_S")
    return (0 if prefix == "H" else 1, int(num))


def parse_subject(path, subject_regex):
    match = re.fullmatch(subject_regex, path.stem)
    if not match:
        raise ValueError(f"Could not parse subject from {path.name}")
    label_name = match.group("label")
    subject_id = f"{label_name}_S{int(match.group('subject'))}"
    label = 0 if label_name == "H" else 1
    return subject_id, label


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for path in sorted(input_dir.glob(args.pattern)):
        subject_id, label = parse_subject(path, args.subject_regex)
        records.append((subject_sort_key(subject_id), subject_id, label, path))

    records.sort(key=lambda item: item[0])
    data_parts = []
    label_parts = []
    subject_parts = []

    for _, subject_id, label, path in records:
        data = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        data_parts.append(data)
        label_parts.append(np.full(len(data), label, dtype=np.int64))
        subject_parts.append(np.array([subject_id] * len(data)))
        print(f"loaded {path.name} shape={data.shape} label={label}")

    merged_data = np.concatenate(data_parts, axis=0)
    merged_label = np.concatenate(label_parts, axis=0)
    merged_subject = np.concatenate(subject_parts, axis=0)

    np.save(output_dir / "data.npy", merged_data)
    np.save(output_dir / "label.npy", merged_label)
    np.save(output_dir / "subject_id.npy", merged_subject)
    print(f"saved merged dataset to {output_dir}")


if __name__ == "__main__":
    main()
