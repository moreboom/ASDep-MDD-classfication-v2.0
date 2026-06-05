import argparse
import json
import os
import re
import subprocess
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from torch.utils.data import DataLoader

from Dataset import data_loader
from Models.loss import get_loss_module
from Models.model import Encoder_factory
from Models.utils import load_model
from running import make_dataset


BASE_DATA_ROOT = Path("Dataset/MDD_GAN_8fold_trainGAN_evalORI")
NO_GAN_DATA_ROOT = Path("Dataset/MDD_GAN_8fold_ORI")
DEFAULT_RESULT_TXT = Path("Results/ablation_20epochs_results.txt")
DEFAULT_RUN_OUTPUT_ROOT = Path("Results/ablation_20epochs_runs")
DEFAULT_LOG_ROOT = Path("Results/ablation_20epochs_logs")


def parse_folds(value):
    folds = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            folds.extend(range(int(start), int(end) + 1))
        else:
            folds.append(int(part))
    bad = [fold for fold in folds if fold < 1 or fold > 8]
    if bad:
        raise argparse.ArgumentTypeError(f"Fold IDs must be in 1..8, got {bad}")
    return list(dict.fromkeys(folds))


def fold_dir(root, fold):
    return root / f"MDD_FOLD_{fold}"


def fold_npy(root, fold):
    name = f"MDD_FOLD_{fold}"
    return root / name / f"{name}.npy"


def filter_original_split(data, split):
    source_key = f"{split}_source"
    if source_key not in data:
        raise KeyError(f"Missing {source_key}; cannot build original-only data")
    keep = np.asarray(data[source_key]).astype(str) == "original"
    filtered = {}
    for suffix in ["data", "label", "subject_id", "source", "eval_unit_100s_id"]:
        key = f"{split}_{suffix}"
        if key in data:
            filtered[key] = np.asarray(data[key])[keep]
    return filtered


def no_gan_fold_is_valid(path):
    if not path.exists():
        return False
    try:
        data = np.load(path, allow_pickle=True).item()
        for split in ["train", "All_train"]:
            sources = np.asarray(data[f"{split}_source"]).astype(str)
            if len(sources) == 0 or np.any(sources != "original"):
                return False
        return True
    except Exception:
        return False


def ensure_no_gan_data(folds):
    NO_GAN_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_root": str(BASE_DATA_ROOT),
        "output_root": str(NO_GAN_DATA_ROOT),
        "policy": "train and All_train keep only source == original; val/test are copied unchanged",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "folds": [],
    }

    for fold in folds:
        src_path = fold_npy(BASE_DATA_ROOT, fold)
        dst_path = fold_npy(NO_GAN_DATA_ROOT, fold)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if no_gan_fold_is_valid(dst_path):
            manifest["folds"].append({"fold": fold, "path": str(dst_path), "status": "existing"})
            continue

        data = np.load(src_path, allow_pickle=True).item()
        out = {}
        for key, value in data.items():
            if key.startswith("train_") or key.startswith("All_train_"):
                continue
            out[key] = value

        out.update(filter_original_split(data, "train"))
        out.update(filter_original_split(data, "All_train"))
        np.save(dst_path, out, allow_pickle=True)

        manifest["folds"].append(
            {
                "fold": fold,
                "path": str(dst_path),
                "status": "generated",
                "train_samples": int(len(out["train_label"])),
                "all_train_samples": int(len(out["All_train_label"])),
            }
        )

    manifest_path = NO_GAN_DATA_ROOT / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def stream_command(command, log_path, gpu):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if str(gpu) == "-1":
        env["CUDA_VISIBLE_DEVICES"] = ""

    run_dir = None
    pattern = re.compile(r"Stored configuration file in '([^']+)'")
    with log_path.open("w", encoding="utf-8", errors="replace") as fp:
        fp.write("COMMAND: " + " ".join(command) + "\n\n")
        fp.flush()
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            console_encoding = sys.stdout.encoding or "utf-8"
            safe_line = line.encode(console_encoding, errors="replace").decode(console_encoding, errors="replace")
            print(safe_line, end="")
            fp.write(line)
            match = pattern.search(line)
            if match:
                run_dir = Path(match.group(1))
        return_code = process.wait()
        fp.write(f"\nRETURN_CODE: {return_code}\n")
    return return_code, run_dir


def load_run_config(run_dir, data_dir, gpu):
    with (run_dir / "configuration.json").open("r", encoding="utf-8") as fp:
        config = json.load(fp)
    config["data_dir"] = str(data_dir)
    config["problem"] = Path(data_dir).name
    config["gpu"] = str(gpu)
    use_cuda = torch.cuda.is_available() and str(gpu) != "-1"
    config["device"] = torch.device("cuda" if use_cuda else "cpu")
    config["optimizer"] = None
    config["loss_module"] = get_loss_module()
    return config


def load_data(config):
    return data_loader.load(config)


def collect_window_predictions(run_dir, data_dir, checkpoint_path, gpu):
    config = load_run_config(run_dir, data_dir, gpu)
    data = load_data(config)
    config["Data_shape"] = data["test_data"].shape
    config["num_labels"] = int(max(data["test_label"])) + 1

    model = Encoder_factory(config)
    model.to(config["device"])
    model = load_model(model, str(checkpoint_path))
    model.to(config["device"])
    model.eval()

    dataset = make_dataset(data, "test", config, use_unit_100s=False)
    loader = DataLoader(dataset=dataset, batch_size=config["batch_size"], shuffle=False, pin_memory=False)

    probs = []
    targets = []
    ids = []
    with torch.no_grad():
        for batch in loader:
            x, y, batch_ids = batch
            x = x.to(config["device"])
            logits = model(x)
            batch_probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            probs.append(batch_probs)
            targets.append(y.numpy().astype(int))
            ids.append(np.asarray(batch_ids))

    probs = np.concatenate(probs)
    targets = np.concatenate(targets)
    ids = np.concatenate(ids)
    subject_ids = dataset.subject_ids[ids] if dataset.subject_ids is not None else None
    sources = dataset.sources[ids] if dataset.sources is not None else None
    eval_unit_ids = dataset.eval_unit_ids[ids] if dataset.eval_unit_ids is not None else None
    return probs, targets, subject_ids, sources, eval_unit_ids


def binary_metrics(probs, targets, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    metrics = {
        "accuracy": float(np.mean(preds == targets)),
        "n": int(len(targets)),
    }
    if len(np.unique(targets)) == 2:
        fpr, tpr, _ = roc_curve(targets, probs)
        metrics["AUROC"] = float(auc(fpr, tpr))
        prec, rec, _ = precision_recall_curve(targets, probs)
        metrics["AUPRC"] = float(auc(rec, prec))
    else:
        metrics["AUROC"] = ""
        metrics["AUPRC"] = ""
    return metrics


def grouped_probs(probs, targets, group_ids):
    groups = OrderedDict()
    for prob, target, group_id in zip(probs, targets, group_ids):
        group_id = str(group_id)
        groups.setdefault(group_id, {"probs": [], "target": int(target)})["probs"].append(float(prob))
    group_probs = np.asarray([np.mean(item["probs"]) for item in groups.values()])
    group_targets = np.asarray([item["target"] for item in groups.values()], dtype=int)
    return group_probs, group_targets


def unit_500s_groups(probs, targets, subject_ids, sources, windows_per_unit=50):
    if subject_ids is None or sources is None:
        raise RuntimeError("500s evaluation requires subject/source metadata")
    groups = OrderedDict()
    counters = {}
    for prob, target, subject_id, source in zip(probs, targets, subject_ids, sources):
        key = (str(subject_id), str(source))
        index = counters.get(key, 0)
        counters[key] = index + 1
        group_id = f"{key[0]}_{key[1]}_U500_{index // windows_per_unit:03d}"
        groups.setdefault(group_id, {"probs": [], "target": int(target)})["probs"].append(float(prob))
    group_probs = np.asarray([np.mean(item["probs"]) for item in groups.values()])
    group_targets = np.asarray([item["target"] for item in groups.values()], dtype=int)
    return group_probs, group_targets


def evaluate_checkpoint(run_dir, data_dir, checkpoint_path, gpu):
    probs, targets, subject_ids, sources, eval_unit_ids = collect_window_predictions(
        run_dir, data_dir, checkpoint_path, gpu
    )
    metrics = {
        "10s": binary_metrics(probs, targets),
    }

    if eval_unit_ids is not None:
        unit_probs, unit_targets = grouped_probs(probs, targets, eval_unit_ids)
        metrics["100s"] = binary_metrics(unit_probs, unit_targets)
    else:
        metrics["100s"] = {"accuracy": "", "AUROC": "", "AUPRC": "", "n": 0}

    unit_500_probs, unit_500_targets = unit_500s_groups(probs, targets, subject_ids, sources)
    metrics["500s"] = binary_metrics(unit_500_probs, unit_500_targets)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    metrics["best_epoch"] = checkpoint.get("epoch", "")
    return metrics


def metric_value(metrics, unit, name):
    value = metrics.get(unit, {}).get(name, "")
    if value == "":
        return ""
    return f"{value:.6f}"


def append_result_header(result_txt):
    result_txt.parent.mkdir(parents=True, exist_ok=True)
    if result_txt.exists() and result_txt.stat().st_size > 0:
        return
    header = [
        "timestamp",
        "condition",
        "fold",
        "status",
        "run_dir",
        "checkpoint",
        "best_epoch",
        "acc_10s",
        "auroc_10s",
        "auprc_10s",
        "n_10s",
        "acc_100s",
        "auroc_100s",
        "auprc_100s",
        "n_100s",
        "acc_500s",
        "auroc_500s",
        "auprc_500s",
        "n_500s",
        "log_path",
        "error",
    ]
    result_txt.write_text("\t".join(header) + "\n", encoding="utf-8")


def append_run_result(result_txt, condition, fold, status, run_dir, checkpoint, metrics, log_path, error=""):
    append_result_header(result_txt)
    row = [
        datetime.now().isoformat(timespec="seconds"),
        condition,
        str(fold),
        status,
        "" if run_dir is None else str(run_dir),
        "" if checkpoint is None else str(checkpoint),
        "" if metrics is None else str(metrics.get("best_epoch", "")),
        "" if metrics is None else metric_value(metrics, "10s", "accuracy"),
        "" if metrics is None else metric_value(metrics, "10s", "AUROC"),
        "" if metrics is None else metric_value(metrics, "10s", "AUPRC"),
        "" if metrics is None else str(metrics["10s"].get("n", "")),
        "" if metrics is None else metric_value(metrics, "100s", "accuracy"),
        "" if metrics is None else metric_value(metrics, "100s", "AUROC"),
        "" if metrics is None else metric_value(metrics, "100s", "AUPRC"),
        "" if metrics is None else str(metrics["100s"].get("n", "")),
        "" if metrics is None else metric_value(metrics, "500s", "accuracy"),
        "" if metrics is None else metric_value(metrics, "500s", "AUROC"),
        "" if metrics is None else metric_value(metrics, "500s", "AUPRC"),
        "" if metrics is None else str(metrics["500s"].get("n", "")),
        str(log_path),
        error.replace("\n", " "),
    ]
    with result_txt.open("a", encoding="utf-8") as fp:
        fp.write("\t".join(row) + "\n")


def append_condition_summary(result_txt, condition, rows):
    successful = [row for row in rows if row["status"] == "OK"]
    with result_txt.open("a", encoding="utf-8") as fp:
        fp.write(f"# SUMMARY condition={condition} successful={len(successful)}/{len(rows)}\n")
        for unit in ["10s", "100s", "500s"]:
            values = [row["metrics"][unit]["accuracy"] for row in successful]
            if values:
                arr = np.asarray(values, dtype=float)
                fp.write(
                    f"# SUMMARY condition={condition} unit={unit} "
                    f"accuracy_mean={arr.mean():.6f} accuracy_pop_std={arr.std(ddof=0):.6f} "
                    f"accuracy_sample_std={arr.std(ddof=1) if len(arr) > 1 else 0.0:.6f}\n"
                )
        fp.write("\n")


def conditions_to_run(only):
    definitions = {
        "baseline": {
            "mode": "Rep-Learning",
            "data_root": BASE_DATA_ROOT,
            "description": "Baseline Rep-Learning, train contains GAN and val/test are original-only",
        },
        "no_ssp": {
            "mode": "Supervised",
            "data_root": BASE_DATA_ROOT,
            "description": "No SSP, train still contains GAN",
        },
        "no_gan": {
            "mode": "Rep-Learning",
            "data_root": NO_GAN_DATA_ROOT,
            "description": "No GAN, Rep-Learning remains enabled",
        },
        "no_ssp_no_gan": {
            "mode": "Supervised",
            "data_root": NO_GAN_DATA_ROOT,
            "description": "No SSP and no GAN, supervised training on original-only data",
        },
    }
    if only == "all":
        return ["no_ssp", "no_gan"], definitions
    return [only], definitions


def run_one(condition, fold, definition, args):
    data_dir = fold_dir(definition["data_root"], fold)
    mode = definition["mode"]
    run_output_root = args.run_output_dir / condition
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = args.log_dir / condition / f"MDD_FOLD_{fold}_{timestamp}.log"

    command = [
        sys.executable,
        "main.py",
        "--data_dir",
        str(data_dir),
        "--Training_mode",
        mode,
        "--epochs",
        str(args.epochs),
        "--gpu",
        str(args.gpu),
        "--output_dir",
        str(run_output_root),
        "--key_metric",
        "accuracy",
    ]
    if args.dropout is not None:
        command.extend(["--dropout", str(args.dropout)])

    return_code, run_dir = stream_command(command, log_path, args.gpu)
    if return_code != 0:
        append_run_result(
            args.result_txt,
            condition,
            fold,
            "FAILED",
            run_dir,
            None,
            None,
            log_path,
            error=f"main.py returned {return_code}",
        )
        return {"status": "FAILED", "metrics": None}

    if run_dir is None:
        append_run_result(
            args.result_txt,
            condition,
            fold,
            "FAILED",
            None,
            None,
            None,
            log_path,
            error="Could not locate run_dir from stdout",
        )
        return {"status": "FAILED", "metrics": None}

    checkpoint = run_dir / "checkpoints" / "model_best.pth"
    if not checkpoint.exists():
        append_run_result(
            args.result_txt,
            condition,
            fold,
            "FAILED",
            run_dir,
            checkpoint,
            None,
            log_path,
            error="model_best.pth not found",
        )
        return {"status": "FAILED", "metrics": None}

    try:
        metrics = evaluate_checkpoint(run_dir, data_dir, checkpoint, args.gpu)
        append_run_result(args.result_txt, condition, fold, "OK", run_dir, checkpoint, metrics, log_path)
        return {"status": "OK", "metrics": metrics}
    except Exception as exc:
        append_run_result(
            args.result_txt,
            condition,
            fold,
            "FAILED",
            run_dir,
            checkpoint,
            None,
            log_path,
            error=f"evaluation failed: {exc}",
        )
        return {"status": "FAILED", "metrics": None}


def parse_args():
    parser = argparse.ArgumentParser(description="Run 30-epoch MDD ablations for No-SSP and No-GAN.")
    parser.add_argument("--folds", type=parse_folds, default=parse_folds("1-8"), help="Fold list, e.g. 1,2,5 or 1-8")
    parser.add_argument("--only", choices={"baseline", "no_ssp", "no_gan", "no_ssp_no_gan", "all"}, default="all")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--dropout", type=float, default=None, help="Optional dropout override passed to main.py")
    parser.add_argument("--gpu", default="0", help="GPU index, or -1 for CPU")
    parser.add_argument("--result_txt", type=Path, default=DEFAULT_RESULT_TXT)
    parser.add_argument("--run_output_dir", type=Path, default=DEFAULT_RUN_OUTPUT_ROOT)
    parser.add_argument("--log_dir", type=Path, default=DEFAULT_LOG_ROOT)
    return parser.parse_args()


def main():
    args = parse_args()
    conditions, definitions = conditions_to_run(args.only)

    if any(condition in conditions for condition in ["no_gan", "no_ssp_no_gan"]):
        ensure_no_gan_data(args.folds)

    append_result_header(args.result_txt)
    with args.result_txt.open("a", encoding="utf-8") as fp:
        fp.write(
            f"# RUN started={datetime.now().isoformat(timespec='seconds')} "
            f"conditions={','.join(conditions)} folds={','.join(map(str, args.folds))} "
            f"epochs={args.epochs} dropout={args.dropout}\n"
        )

    for condition in conditions:
        rows = []
        print(f"\n===== Running condition: {condition} ({definitions[condition]['description']}) =====")
        for fold in args.folds:
            print(f"\n----- {condition} MDD_FOLD_{fold} -----")
            result = run_one(condition, fold, definitions[condition], args)
            rows.append(result)
        append_condition_summary(args.result_txt, condition, rows)

    print(f"\nAblation results written to: {args.result_txt}")


if __name__ == "__main__":
    main()
