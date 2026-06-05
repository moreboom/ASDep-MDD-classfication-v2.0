import argparse
import logging
import os

import numpy as np
import pandas as pd

from running import Rep_Learning, Supervised
from utils import Data_Loader, Initialization, Setup, print_title


logger = logging.getLogger("__main__")


def build_parser():
    parser = argparse.ArgumentParser(description="ASDep cross-subject EEG depression classification")

    parser.add_argument("--gpu", type=str, default="0", help="GPU index, or -1 for CPU")
    parser.add_argument("--console", action="store_true", help="Use console-friendly progress output")
    parser.add_argument("--seed", default=1234, type=int, help="Random seed")

    parser.add_argument(
        "--data_dir",
        default="Dataset/MDD_GAN_8fold_trainGAN_evalORI/MDD_FOLD_1",
        help="Fold directory containing a same-named .npy dictionary",
    )
    parser.add_argument("--output_dir", default="Results", help="Root output directory")
    parser.add_argument("--print_interval", type=int, default=10)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--Norm", type=bool, default=False)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--val_interval", type=int, default=2)
    parser.add_argument(
        "--train_unit_100s",
        action="store_true",
        help="Use 100s units for downstream classification while keeping SSP on 10s windows",
    )
    parser.add_argument(
        "--key_metric",
        choices={"loss", "accuracy"},
        default="accuracy",
        help="Validation metric used to save the best downstream checkpoint",
    )
    parser.add_argument(
        "--ssl_key_metric",
        choices={"loss", "test_acc"},
        default="test_acc",
        help="Metric used to save the best self-supervised checkpoint",
    )
    parser.add_argument("--ssl_probe_interval", type=int, default=5)

    parser.add_argument(
        "--Training_mode",
        default="Rep-Learning",
        choices={"Rep-Learning", "Initialization", "Supervised"},
    )
    parser.add_argument("--Pre_Training", default="In-domain", choices={"In-domain", "Cross-domain"})
    parser.add_argument("--Input_Embedding", default=["C"], choices={"T", "C", "C-T"})
    parser.add_argument("--Pos_Embedding", default=["Sin"], choices={"Sin", "Emb"})
    parser.add_argument("--Encoder", default=["T"], choices={"T", "C", "C-T"})
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--pre_layers", type=int, default=2)
    parser.add_argument("--mask_ratio", type=float, default=0.5)
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--patch_size", type=int, default=8)
    parser.add_argument("--emb_size", type=int, default=16)
    parser.add_argument("--dim_ff", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=8)

    parser.add_argument("--use_multiband", action="store_true")
    parser.add_argument("--band_fusion", default="concat", choices={"concat", "attention"})
    parser.add_argument("--band_emb_size", type=int, default=16)
    parser.add_argument("--band_fs", type=float, default=128.0)
    return parser


def main():
    args = build_parser().parse_args()
    config = Setup(args)
    config["device"] = Initialization(config)

    print_title(config["problem"])
    logger.info("Loading Data ...")
    data = Data_Loader(config)

    if config["Training_mode"] == "Rep-Learning":
        best_metrics, all_metrics = Rep_Learning(config, data)
    elif config["Training_mode"] == "Supervised":
        best_metrics, all_metrics = Supervised(config, data)
    else:
        raise ValueError(f"Unsupported Training_mode: {config['Training_mode']}")

    print_title(config["problem"])
    print_str = "Best Model Test Summary: "
    for key, value in best_metrics.items():
        print_str += f"{key}: {value} | "
    print(print_str)

    result_row = [config["problem"], all_metrics["total_accuracy"]]
    results = np.vstack((["Datasets", "FC_layer"], result_row))
    pd.DataFrame(results).to_csv(os.path.join(config["output_dir"], config["Training_mode"] + ".csv"))


if __name__ == "__main__":
    main()
