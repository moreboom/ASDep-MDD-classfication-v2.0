import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from Models.loss import get_loss_module
from Models.model import Encoder_factory
from Models.utils import load_model
from running import classification_batch_size, make_dataset
from trainer import SupervisedTrainer
from utils import Data_Loader, print_title


def load_run_config(result_dir):
    config_path = os.path.join(result_dir, "configuration.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Could not find configuration file: {config_path}")
    with open(config_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def resolve_checkpoint(result_dir, checkpoint):
    if checkpoint:
        return checkpoint
    return os.path.join(result_dir, "checkpoints", "model_best.pth")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True, help="Existing run directory containing configuration.json")
    parser.add_argument("--data_dir", default=None, help="Optional data directory override")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint path; defaults to checkpoints/model_best.pth")
    parser.add_argument("--split", default="test", choices={"train", "val", "test"}, help="Split to evaluate")
    parser.add_argument("--batch_size", type=int, default=None, help="Optional batch size override")
    parser.add_argument("--gpu", type=str, default=None, help="GPU index override; use -1 for CPU")
    args = parser.parse_args()

    config = load_run_config(args.result_dir)
    if args.data_dir is not None:
        config["data_dir"] = args.data_dir
        config["problem"] = os.path.basename(args.data_dir)
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.gpu is not None:
        config["gpu"] = args.gpu

    use_cuda = torch.cuda.is_available() and str(config.get("gpu", "0")) != "-1"
    config["device"] = torch.device("cuda" if use_cuda else "cpu")
    config["optimizer"] = None
    config["loss_module"] = get_loss_module()

    Data = Data_Loader(config)
    config["Data_shape"] = Data[f"{args.split}_data"].shape
    config["num_labels"] = int(max(Data[f"{args.split}_label"])) + 1

    model = Encoder_factory(config)
    model.to(config["device"])

    checkpoint_path = resolve_checkpoint(args.result_dir, args.checkpoint)
    model = load_model(model, checkpoint_path)
    model.to(config["device"])

    dataset = make_dataset(Data, args.split, config, use_unit_100s=bool(config.get("train_unit_100s", False)))
    loader_batch_size = classification_batch_size(config, bool(config.get("train_unit_100s", False)))
    loader = DataLoader(dataset=dataset, batch_size=loader_batch_size, shuffle=False, pin_memory=True)

    evaluator = SupervisedTrainer(model, None, loader, None, config, print_conf_mat=True)
    metrics, _ = evaluator.evaluate(keep_all=True)

    print_title(config["problem"])
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Evaluated split: {args.split}")
    print_str = "Saved Model Evaluation Summary: "
    for key, value in metrics.items():
        print_str += f"{key}: {value} | "
    print(print_str)


if __name__ == "__main__":
    main()
