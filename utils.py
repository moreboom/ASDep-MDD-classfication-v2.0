import json
import logging
import os
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import Dataset

from Dataset import data_loader


logging.basicConfig(format="%(asctime)s | %(levelname)s : %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)


def Setup(args):
    config = args.__dict__
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

    output_dir = os.path.join(config["output_dir"], config["Training_mode"], config["data_dir"], timestamp)
    config["output_dir"] = output_dir
    config["save_dir"] = os.path.join(output_dir, "checkpoints")
    config["pred_dir"] = os.path.join(output_dir, "predictions")
    config["tensorboard_dir"] = os.path.join(output_dir, "tb_summaries")
    config["problem"] = os.path.basename(config["data_dir"])

    create_dirs([config["save_dir"], config["pred_dir"], config["tensorboard_dir"]])
    with open(os.path.join(output_dir, "configuration.json"), "w", encoding="utf-8") as fp:
        json.dump(config, fp, indent=4, sort_keys=True)

    logger.info("Stored configuration file in '{}'".format(output_dir))
    return config


def create_dirs(dirs):
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)


def Initialization(config):
    if config["seed"] is not None:
        torch.manual_seed(config["seed"])
        np.random.seed(config["seed"])

    use_cuda = torch.cuda.is_available() and str(config["gpu"]) != "-1"
    device = torch.device("cuda" if use_cuda else "cpu")
    logger.info("Using device: {}".format(device))
    if use_cuda:
        logger.info("Device index: {}".format(torch.cuda.current_device()))
    return device


def Data_Loader(config):
    return data_loader.load(config)


class dataset_class(Dataset):
    def __init__(self, data, label, patch_size, subject_ids=None, sources=None, eval_unit_ids=None):
        super().__init__()
        self.feature = data
        self.labels = label.astype(np.int32)
        self.patch_size = patch_size
        self.subject_ids = None if subject_ids is None else np.asarray(subject_ids)
        self.sources = None if sources is None else np.asarray(sources)
        self.eval_unit_ids = None if eval_unit_ids is None else np.asarray(eval_unit_ids)

    def __getitem__(self, ind):
        data = torch.tensor(self.feature[ind].astype(np.float32))
        label = torch.tensor(self.labels[ind])
        return data, label, ind

    def __len__(self):
        return len(self.labels)


class unit_100s_dataset_class(Dataset):
    def __init__(self, data, label, patch_size, eval_unit_ids, subject_ids=None, sources=None, unit_size=10):
        super().__init__()
        if eval_unit_ids is None:
            raise ValueError("100s unit training requires eval_unit_100s_id metadata")

        self.feature = data
        self.patch_size = patch_size
        self.unit_size = unit_size
        self.is_unit_dataset = True
        self.group_indices = []
        self.labels = []
        self.eval_unit_ids = []
        self.subject_ids = []
        self.sources = []

        labels = np.asarray(label).astype(np.int32)
        subject_ids = None if subject_ids is None else np.asarray(subject_ids).astype(str)
        sources = None if sources is None else np.asarray(sources).astype(str)

        grouped = {}
        for idx, unit_id in enumerate(np.asarray(eval_unit_ids).astype(str)):
            grouped.setdefault(unit_id, []).append(idx)

        for unit_id, indices in grouped.items():
            unit_labels = labels[indices]
            if len(np.unique(unit_labels)) != 1:
                raise ValueError(f"Inconsistent labels inside 100s unit {unit_id}")

            self.group_indices.append(indices)
            self.labels.append(unit_labels[0])
            self.eval_unit_ids.append(unit_id)
            if subject_ids is not None:
                self.subject_ids.append(subject_ids[indices[0]])
            if sources is not None:
                self.sources.append(sources[indices[0]])

        self.labels = np.asarray(self.labels, dtype=np.int32)
        self.eval_unit_ids = np.asarray(self.eval_unit_ids)
        self.subject_ids = np.asarray(self.subject_ids) if subject_ids is not None else None
        self.sources = np.asarray(self.sources) if sources is not None else None

    def __getitem__(self, ind):
        indices = list(self.group_indices[ind])
        if len(indices) == 0:
            raise IndexError(f"Empty 100s unit at index {ind}")
        if len(indices) < self.unit_size:
            indices = indices + [indices[-1]] * (self.unit_size - len(indices))
        else:
            indices = indices[:self.unit_size]

        data = torch.tensor(self.feature[indices].astype(np.float32))
        label = torch.tensor(self.labels[ind])
        return data, label, ind

    def __len__(self):
        return len(self.labels)


def print_title(text):
    title = f"           {text}          "
    border = "*" * len(title)
    print(border)
    print(title)
    print(border)
