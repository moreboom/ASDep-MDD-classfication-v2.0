import builtins
import json
import os
import sys
import time
from copy import deepcopy

import torch


def save_model(path, epoch, model, optimizer=None):
    if isinstance(model, torch.nn.DataParallel):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()

    checkpoint = {"epoch": epoch, "state_dict": state_dict}
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    torch.save(checkpoint, path)


def load_model(model, model_path, optimizer=None, resume=False, change_output=False, lr=None, lr_step=None, lr_factor=None):
    start_epoch = 0
    checkpoint = torch.load(model_path, map_location=lambda storage, loc: storage)
    state_dict = deepcopy(checkpoint["state_dict"])

    if change_output:
        for key in list(state_dict):
            if key.startswith("output_layer"):
                state_dict.pop(key)

    model.load_state_dict(state_dict, strict=False)
    print("Loaded model from {}. Epoch: {}".format(model_path, checkpoint["epoch"]))

    if optimizer is not None and resume and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"]
        if lr is not None and lr_step is not None and lr_factor is not None:
            start_lr = lr
            for index, step in enumerate(lr_step):
                if start_epoch >= step:
                    factor = lr_factor[index] if isinstance(lr_factor, (list, tuple)) else lr_factor
                    start_lr *= factor
            for param_group in optimizer.param_groups:
                param_group["lr"] = start_lr

    if optimizer is not None:
        return model, optimizer, start_epoch
    return model


def load_config(config_filepath):
    with open(config_filepath, encoding="utf-8") as fp:
        return json.load(fp)


def create_dirs(dirs):
    for directory in dirs:
        os.makedirs(directory, exist_ok=True)


class Printer:
    def __init__(self, console=True):
        self.print = self.dyn_print if console else builtins.print

    @staticmethod
    def dyn_print(data):
        sys.stdout.write("\r\x1b[K" + data.__str__())
        sys.stdout.flush()


def readable_time(time_difference):
    hours = time_difference // 3600
    minutes = (time_difference // 60) % 60
    seconds = time_difference % 60
    return hours, minutes, seconds


def timer(func):
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        value = func(*args, **kwargs)
        print(f"Finished {func.__name__!r} in {time.perf_counter() - start_time} secs")
        return value

    return wrapper
