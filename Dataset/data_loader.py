import logging
import os

import numpy as np


logger = logging.getLogger(__name__)


REQUIRED_KEYS = [
    "All_train_data",
    "All_train_label",
    "train_data",
    "train_label",
    "val_data",
    "val_label",
    "test_data",
    "test_label",
]

OPTIONAL_METADATA_SUFFIXES = ["subject_id", "source", "eval_unit_100s_id"]


def _load_dict(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True).item()
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise KeyError(f"Missing required keys in {path}: {missing}")
    return data


def _copy_metadata(source, target):
    for split in ["All_train", "train", "val", "test"]:
        for suffix in OPTIONAL_METADATA_SUFFIXES:
            key = f"{split}_{suffix}"
            if key in source:
                target[key] = source[key]


def load(config):
    npy_path = os.path.join(config["data_dir"], config["problem"] + ".npy")
    logger.info("Loading preprocessed data ...")
    raw = _load_dict(npy_path)

    data = {key: raw[key] for key in REQUIRED_KEYS}
    _copy_metadata(raw, data)

    data["max_len"] = data["train_data"].shape[-1]

    logger.info("{} samples will be used for self-supervised training".format(len(data["All_train_label"])))
    logger.info("{} samples will be used for fine tuning ".format(len(data["train_label"])))
    samples, channels, time_steps = data["train_data"].shape
    logger.info(
        "Train Data Shape is #{} samples, {} channels, {} time steps ".format(samples, channels, time_steps)
    )
    logger.info("{} samples will be used for validation".format(len(data["val_label"])))
    logger.info("{} samples will be used for test".format(len(data["test_label"])))

    return data
