import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


DATASET_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = DATASET_ROOT / "MDD_GAN_ORI"
OUTPUT_ROOT = DATASET_ROOT / "MDD_GAN_8fold"
WINDOW_SECONDS = 10
EVAL_UNIT_SECONDS = 100
WINDOWS_PER_EVAL_UNIT = EVAL_UNIT_SECONDS // WINDOW_SECONDS

FOLDS = [
    ["H_S5", "H_S13", "H_S16", "H_S20", "MDD_S14", "MDD_S17", "MDD_S25"],
    ["H_S14", "H_S15", "H_S26", "H_S30", "MDD_S10", "MDD_S15", "MDD_S23"],
    ["H_S1", "H_S3", "H_S9", "H_S27", "MDD_S5", "MDD_S19", "MDD_S21"],
    ["H_S6", "H_S10", "H_S11", "H_S28", "MDD_S3", "MDD_S31", "MDD_S34"],
    ["H_S7", "H_S17", "H_S23", "MDD_S6", "MDD_S18", "MDD_S29", "MDD_S30"],
    ["H_S4", "H_S25", "H_S29", "MDD_S1", "MDD_S13", "MDD_S27", "MDD_S32"],
    ["H_S8", "H_S19", "H_S22", "MDD_S9", "MDD_S20", "MDD_S28"],
    ["H_S2", "H_S21", "H_S24", "MDD_S22", "MDD_S26", "MDD_S33"],
]

MDD3_KEYS = [
    "All_train_data",
    "All_train_label",
    "train_data",
    "train_label",
    "val_data",
    "val_label",
    "test_data",
    "test_label",
    "All_train_subject_id",
    "train_subject_id",
    "val_subject_id",
    "test_subject_id",
    "All_train_source",
    "train_source",
    "val_source",
    "test_source",
    "All_train_eval_unit_100s_id",
    "train_eval_unit_100s_id",
    "val_eval_unit_100s_id",
    "test_eval_unit_100s_id",
]


def subject_sort_key(subject):
    prefix, number = subject.split("_S")
    return (0 if prefix == "H" else 1, int(number))


def parse_sources():
    subjects = {}

    for path in sorted((SOURCE_ROOT / "origion").glob("*.npy")):
        match = re.fullmatch(r"(H|MDD)_S(\d+)_EC\.npy", path.name)
        if not match:
            continue
        prefix, number = match.group(1), int(match.group(2))
        subject = f"{prefix}_S{number}"
        label = 0 if prefix == "H" else 1
        subjects.setdefault(subject, {"label": label, "original": None, "gan": None})
        subjects[subject]["original"] = path

    for class_id, prefix in [(0, "H"), (1, "MDD")]:
        for path in sorted((SOURCE_ROOT / f"s class {class_id}").glob("*.npy")):
            match = re.fullmatch(r"S(\d+)_class([01])_19\.npy", path.name)
            if not match:
                continue
            number = int(match.group(1))
            file_class = int(match.group(2))
            if file_class != class_id:
                raise ValueError(f"Unexpected class in {path}")

            subject = f"{prefix}_S{number}"
            if subject in subjects:
                subjects[subject]["gan"] = path

    missing_original = [s for s, spec in subjects.items() if spec["original"] is None]
    if missing_original:
        raise ValueError(f"Missing original data for subjects: {missing_original}")

    return subjects


def load_subject(subject, spec):
    arrays = []
    source_tags = []
    window_indices = []
    eval_unit_ids = []

    def append_source(array, source_tag):
        arrays.append(array)
        source_tags.extend([source_tag] * len(array))
        window_indices.extend(range(len(array)))
        eval_unit_ids.extend(
            [f"{subject}_{source_tag}_U{idx // WINDOWS_PER_EVAL_UNIT:03d}" for idx in range(len(array))]
        )

    original = np.load(spec["original"], allow_pickle=False).astype(np.float32, copy=False)
    append_source(original, "original")

    if spec.get("gan") is not None:
        gan = np.load(spec["gan"], allow_pickle=False).astype(np.float32, copy=False)
        append_source(gan, "gan")

    data = np.concatenate(arrays, axis=0)
    labels = np.full((len(data),), spec["label"], dtype=np.int64)
    subject_ids = np.array([subject] * len(data))
    sources = np.array(source_tags)
    window_indices = np.array(window_indices, dtype=np.int64)
    eval_unit_ids = np.array(eval_unit_ids)
    return data, labels, subject_ids, sources, window_indices, eval_unit_ids


def build_split(split_subjects, subject_specs):
    data_parts = []
    label_parts = []
    subject_parts = []
    source_parts = []
    window_index_parts = []
    eval_unit_parts = []

    for subject in sorted(split_subjects, key=subject_sort_key):
        data, labels, subject_ids, sources, window_indices, eval_unit_ids = load_subject(
            subject, subject_specs[subject]
        )
        data_parts.append(data)
        label_parts.append(labels)
        subject_parts.append(subject_ids)
        source_parts.append(sources)
        window_index_parts.append(window_indices)
        eval_unit_parts.append(eval_unit_ids)

    return {
        "data": np.concatenate(data_parts, axis=0),
        "label": np.concatenate(label_parts, axis=0),
        "subject": np.concatenate(subject_parts, axis=0),
        "source": np.concatenate(source_parts, axis=0),
        "window_index": np.concatenate(window_index_parts, axis=0),
        "eval_unit_100s": np.concatenate(eval_unit_parts, axis=0),
    }


def summarize_split(split):
    label_counts = Counter(split["label"].tolist())
    source_counts = Counter(split["source"].tolist())
    subjects = sorted(set(split["subject"].tolist()), key=subject_sort_key)
    h_subjects = [s for s in subjects if s.startswith("H_")]
    mdd_subjects = [s for s in subjects if s.startswith("MDD_")]

    return {
        "samples": int(len(split["label"])),
        "data_shape": list(split["data"].shape),
        "label_counts": {str(k): int(v) for k, v in sorted(label_counts.items())},
        "source_counts": {str(k): int(v) for k, v in sorted(source_counts.items())},
        "subject_count": int(len(subjects)),
        "eval_unit_100s_count": int(len(set(split["eval_unit_100s"].tolist()))),
        "h_subject_count": int(len(h_subjects)),
        "mdd_subject_count": int(len(mdd_subjects)),
        "subjects": subjects,
    }


def save_fold(fold_idx, fold_sets, subject_specs, manifest):
    n_folds = len(fold_sets)
    fold_name = f"MDD_FOLD_{fold_idx + 1}"
    fold_dir = OUTPUT_ROOT / fold_name
    fold_dir.mkdir(parents=True, exist_ok=True)

    test_subjects = fold_sets[fold_idx]
    val_subjects = fold_sets[(fold_idx + 1) % n_folds]
    train_subjects = set().union(
        *(fold_sets[j] for j in range(n_folds) if j not in {fold_idx, (fold_idx + 1) % n_folds})
    )

    if train_subjects & val_subjects or train_subjects & test_subjects or val_subjects & test_subjects:
        raise ValueError(f"Subject overlap in {fold_name}")

    train = build_split(train_subjects, subject_specs)
    val = build_split(val_subjects, subject_specs)
    test = build_split(test_subjects, subject_specs)

    all_train_data = np.concatenate([train["data"], val["data"], test["data"]], axis=0)
    all_train_label = np.concatenate([train["label"], val["label"], test["label"]], axis=0)
    all_train_subject = np.concatenate([train["subject"], val["subject"], test["subject"]], axis=0)
    all_train_source = np.concatenate([train["source"], val["source"], test["source"]], axis=0)
    all_train_eval_unit_100s = np.concatenate(
        [train["eval_unit_100s"], val["eval_unit_100s"], test["eval_unit_100s"]], axis=0
    )

    fold_data = {
        "All_train_data": all_train_data,
        "All_train_label": all_train_label,
        "All_train_subject_id": all_train_subject,
        "All_train_source": all_train_source,
        "All_train_eval_unit_100s_id": all_train_eval_unit_100s,
        "train_data": train["data"],
        "train_label": train["label"],
        "train_subject_id": train["subject"],
        "train_source": train["source"],
        "train_eval_unit_100s_id": train["eval_unit_100s"],
        "val_data": val["data"],
        "val_label": val["label"],
        "val_subject_id": val["subject"],
        "val_source": val["source"],
        "val_eval_unit_100s_id": val["eval_unit_100s"],
        "test_data": test["data"],
        "test_label": test["label"],
        "test_subject_id": test["subject"],
        "test_source": test["source"],
        "test_eval_unit_100s_id": test["eval_unit_100s"],
    }

    output_path = fold_dir / f"{fold_name}.npy"
    np.save(output_path, fold_data, allow_pickle=True)

    manifest["folds"].append(
        {
            "fold": fold_idx + 1,
            "name": fold_name,
            "path": str(output_path),
            "train": summarize_split(train),
            "val": summarize_split(val),
            "test": summarize_split(test),
            "all_train": {
                "samples": int(len(all_train_label)),
                "data_shape": list(all_train_data.shape),
                "eval_unit_100s_count": int(len(set(all_train_eval_unit_100s.tolist()))),
                "label_counts": {
                    str(k): int(v) for k, v in sorted(Counter(all_train_label.tolist()).items())
                },
            },
        }
    )

    print(
        f"{fold_name}: train={train['data'].shape} val={val['data'].shape} "
        f"test={test['data'].shape} all={all_train_data.shape} -> {output_path}"
    )


def main():
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(SOURCE_ROOT)
    if OUTPUT_ROOT.exists():
        print(f"Output exists, updating fold files in place: {OUTPUT_ROOT}")

    subject_specs = parse_sources()
    fold_sets = [set(fold) for fold in FOLDS]
    all_subjects = set(subject_specs)
    folded_subjects = set().union(*fold_sets)
    if folded_subjects != all_subjects:
        missing = sorted(all_subjects - folded_subjects, key=subject_sort_key)
        extra = sorted(folded_subjects - all_subjects, key=subject_sort_key)
        raise ValueError(f"Fold subjects do not match source subjects. missing={missing}, extra={extra}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_root": str(SOURCE_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "format": "MDD3-compatible npy dict plus subject/source/100s evaluation-unit metadata",
        "n_folds": len(fold_sets),
        "fold_rule": "fold X test, fold X+1 validation, remaining folds training",
        "gan_policy": "GAN data follows the same subject into train/val/test",
        "all_train_policy": "All_train_data is train + val + test to match MDD3 behavior",
        "eval_unit_policy": f"{EVAL_UNIT_SECONDS}s units are built from consecutive {WINDOW_SECONDS}s windows within each subject/source",
        "label_policy": {"H/original and class0 GAN": 0, "MDD/original and class1 GAN": 1},
        "keys": MDD3_KEYS,
        "folds": [],
    }

    for fold_idx in range(8):
        save_fold(fold_idx, fold_sets, subject_specs, manifest)

    manifest_path = OUTPUT_ROOT / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
