import argparse
import csv
import json
import os
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader

from Models.loss import get_loss_module
from Models.model import Encoder_factory
from Models.utils import load_model
from running import classification_batch_size, make_dataset
from utils import Data_Loader


def load_run_config(result_dir):
    config_path = os.path.join(result_dir, "configuration.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Could not find configuration file: {config_path}")
    with open(config_path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def collect_predictions(model, loader, device):
    model.eval()
    probs_list = []
    targets_list = []
    ids_list = []

    with torch.no_grad():
        for batch in loader:
            X, targets, IDs = batch
            X = X.to(device)
            if X.ndim == 4:
                batch_size, unit_size = X.shape[:2]
                logits = model(X.reshape(batch_size * unit_size, *X.shape[2:]))
                logits = logits.reshape(batch_size, unit_size, -1).mean(dim=1)
            else:
                logits = model(X)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
            probs_list.append(probs)
            targets_list.append(targets.numpy())
            ids_list.append(np.asarray(IDs))

    return (
        np.concatenate(probs_list, axis=0),
        np.concatenate(targets_list, axis=0).astype(int),
        np.concatenate(ids_list, axis=0).astype(int),
    )


def summarize_groups(probs, targets, group_ids, subject_ids, sources):
    groups = OrderedDict()
    for prob, target, group_id, subject_id, source in zip(probs, targets, group_ids, subject_ids, sources):
        group_id = str(group_id)
        if group_id not in groups:
            groups[group_id] = {
                "probs": [],
                "targets": [],
                "subject_id": str(subject_id),
                "source": str(source),
            }
        groups[group_id]["probs"].append(prob)
        groups[group_id]["targets"].append(int(target))

    rows = []
    for group_id, item in groups.items():
        group_probs = np.asarray(item["probs"])
        group_targets = np.asarray(item["targets"])
        window_preds = np.argmax(group_probs, axis=1)
        mean_probs = group_probs.mean(axis=0)
        pred_label = int(np.argmax(mean_probs))
        true_label = int(group_targets[0])
        if np.any(group_targets != true_label):
            raise ValueError(f"Inconsistent labels inside group {group_id}")

        rows.append({
            "group_id": group_id,
            "subject_id": item["subject_id"],
            "source": item["source"],
            "true_label": true_label,
            "pred_label": pred_label,
            "correct": int(pred_label == true_label),
            "window_count": int(len(group_targets)),
            "window_accuracy": float(np.mean(window_preds == group_targets)),
            "mean_p0": float(mean_probs[0]),
            "mean_p1": float(mean_probs[1]) if mean_probs.shape[0] > 1 else "",
            "pred_0_count": int(np.sum(window_preds == 0)),
            "pred_1_count": int(np.sum(window_preds == 1)) if mean_probs.shape[0] > 1 else "",
        })

    return rows


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(name, rows):
    if not rows:
        print(f"{name}: no rows")
        return
    correct = np.asarray([row["correct"] for row in rows], dtype=float)
    window_acc = np.asarray([row["window_accuracy"] for row in rows], dtype=float)
    print(f"{name}: groups={len(rows)} group_accuracy={correct.mean():.4f} mean_window_accuracy={window_acc.mean():.4f}")

    worst = sorted(rows, key=lambda row: (row["correct"], row["window_accuracy"], -row["window_count"]))[:10]
    print(f"{name} worst groups:")
    for row in worst:
        print(
            f"  {row['group_id']} true={row['true_label']} pred={row['pred_label']} "
            f"correct={row['correct']} win_acc={row['window_accuracy']:.3f} "
            f"p1={row['mean_p1']:.3f} n={row['window_count']}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--data_dir", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", default="test", choices={"train", "val", "test"})
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--out_dir", default=None)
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
    checkpoint = args.checkpoint or os.path.join(args.result_dir, "checkpoints", "model_best.pth")
    model = load_model(model, checkpoint)
    model.to(config["device"])

    dataset = make_dataset(Data, args.split, config, use_unit_100s=bool(config.get("train_unit_100s", False)))
    if dataset.eval_unit_ids is None or dataset.subject_ids is None:
        raise RuntimeError("This dataset does not contain subject/eval-unit metadata. Regenerate MDD_GAN_8fold first.")

    loader_batch_size = classification_batch_size(config, bool(config.get("train_unit_100s", False)))
    loader = DataLoader(dataset=dataset, batch_size=loader_batch_size, shuffle=False, pin_memory=True)
    probs, targets, ids = collect_predictions(model, loader, config["device"])

    subject_ids = dataset.subject_ids[ids]
    sources = dataset.sources[ids] if dataset.sources is not None else np.array(["unknown"] * len(ids))
    unit_ids = dataset.eval_unit_ids[ids]

    unit_rows = summarize_groups(probs, targets, unit_ids, subject_ids, sources)
    subject_rows = summarize_groups(probs, targets, subject_ids, subject_ids, sources)

    out_dir = args.out_dir or os.path.join(args.result_dir, "analysis")
    write_csv(os.path.join(out_dir, f"{args.split}_unit_100s_predictions.csv"), unit_rows)
    write_csv(os.path.join(out_dir, f"{args.split}_subject_predictions.csv"), subject_rows)

    print(f"Checkpoint: {checkpoint}")
    print(f"Output dir: {out_dir}")
    print_summary("100s-unit", unit_rows)
    print_summary("subject", subject_rows)


if __name__ == "__main__":
    main()
