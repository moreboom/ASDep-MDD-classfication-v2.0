import logging
import os
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from eval import fit_lr, make_representation
from Models import analysis, utils


logger = logging.getLogger("__main__")
NEG_METRICS = {"loss"}


def aggregate_probabilities_by_group(probs, targets, group_ids):
    grouped_probs = OrderedDict()
    grouped_targets = OrderedDict()

    for prob, target, group_id in zip(probs, targets, group_ids):
        group_id = str(group_id)
        grouped_probs.setdefault(group_id, []).append(prob)
        if group_id in grouped_targets and grouped_targets[group_id] != target:
            raise ValueError(f"Inconsistent labels inside evaluation unit {group_id}")
        grouped_targets[group_id] = target

    unit_probs = []
    unit_targets = []
    for group_id, prob_list in grouped_probs.items():
        unit_probs.append(np.mean(prob_list, axis=0))
        unit_targets.append(grouped_targets[group_id])

    unit_probs = np.asarray(unit_probs)
    unit_targets = np.asarray(unit_targets)
    unit_predictions = np.argmax(unit_probs, axis=1)
    return unit_probs, unit_targets, unit_predictions


def off_diagonal(x):
    if x.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {x.shape}")
    n, m = x.shape
    if n != m:
        raise ValueError(f"Expected square matrix, got shape {x.shape}")
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class BaseTrainer:
    def __init__(
        self,
        model,
        pre_train_loader,
        train_loader,
        test_loader,
        config,
        optimizer=None,
        l2_reg=None,
        print_interval=10,
        console=True,
        print_conf_mat=False,
    ):
        self.model = model
        self.pre_train_loader = pre_train_loader
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = config["device"]
        self.config = config
        self.optimizer = config["optimizer"]
        self.loss_module = config["loss_module"]
        self.l2_reg = l2_reg
        self.print_interval = print_interval
        self.printer = utils.Printer(console=console)
        self.print_conf_mat = print_conf_mat
        self.epoch_metrics = OrderedDict()
        self.save_path = config["output_dir"]

    def train_epoch(self, epoch_num=None):
        raise NotImplementedError

    def evaluate(self, epoch_num=None, keep_all=True):
        raise NotImplementedError


class Self_Supervised_Trainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gap = nn.AdaptiveAvgPool1d(1)

    def train_epoch(self, epoch_num=None):
        self.model.copy_weight()
        self.model.train()

        epoch_loss = 0.0
        total_batches = 0
        last_align_loss = torch.tensor(0.0, device=self.device)
        last_std_loss = torch.tensor(0.0, device=self.device)
        last_cov_loss = torch.tensor(0.0, device=self.device)

        for batch in self.pre_train_loader:
            x, targets, _ = batch
            rep_mask, rep_mask_prediction, _, _ = self.model.pretrain_forward(x.to(self.device))

            align_loss = F.mse_loss(rep_mask, rep_mask_prediction)
            y = self.gap(rep_mask_prediction.transpose(2, 1)).squeeze(-1)
            if y.ndim != 2:
                logger.warning("Skipped batch with unexpected SSP representation shape: %s", tuple(y.shape))
                continue

            y = y - y.mean(dim=0)
            std_y = torch.sqrt(y.var(dim=0, unbiased=False) + 1e-4)
            std_loss = torch.mean(F.relu(1 - std_y))

            denom = max(1, len(targets) - 1)
            cov_y = (y.T @ y) / denom
            cov_loss = off_diagonal(cov_y).pow_(2).sum().div(y.shape[-1])
            total_loss = align_loss + std_loss + 0.04 * cov_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            self.model.momentum_update()

            total_batches += 1
            epoch_loss += total_loss.item()
            last_align_loss = align_loss.detach()
            last_std_loss = std_loss.detach()
            last_cov_loss = cov_loss.detach()

        if total_batches == 0:
            raise RuntimeError("No valid batches were processed during self-supervised training")

        self.epoch_metrics = OrderedDict()
        self.epoch_metrics["epoch"] = epoch_num
        self.epoch_metrics["loss"] = epoch_loss / total_batches
        self.epoch_metrics["align"] = last_align_loss
        self.epoch_metrics["std"] = last_std_loss
        self.epoch_metrics["cov"] = last_cov_loss

        probe_interval = max(1, int(self.config.get("ssl_probe_interval", 5)))
        should_probe = (epoch_num % probe_interval == 0) or (epoch_num == self.config.get("epochs"))
        if should_probe:
            self.model.eval()
            train_repr, train_labels = make_representation(self.model, self.train_loader)
            test_repr, test_labels = make_representation(self.model, self.test_loader)
            classifier = fit_lr(train_repr.numpy(), train_labels.numpy())
            y_hat = classifier.predict(test_repr.numpy())
            acc_test = float(np.mean(y_hat == test_labels.numpy()))
            self.epoch_metrics["test_acc"] = acc_test
            print("Test_acc:", acc_test)
            with open(os.path.join(self.save_path, "linear_result.txt"), "a", encoding="utf-8") as fp:
                print(
                    "{}, {}, {}, {}, {}".format(
                        int(epoch_num),
                        acc_test,
                        float(last_align_loss.cpu()),
                        float(last_std_loss.cpu()),
                        float(last_cov_loss.cpu()),
                    ),
                    file=fp,
                )

        return self.epoch_metrics, self.model


class SupervisedTrainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.analyzer = analysis.Analyzer(print_conf_mat=kwargs["print_conf_mat"])

    def _forward_batch(self, x):
        x = x.to(self.device)
        if x.ndim == 4:
            batch_size, unit_size = x.shape[:2]
            logits = self.model(x.reshape(batch_size * unit_size, *x.shape[2:]))
            return logits.reshape(batch_size, unit_size, -1).mean(dim=1)
        return self.model(x)

    def train_epoch(self, epoch_num=None):
        self.model.train()
        epoch_loss = 0.0
        total_batches = 0

        for batch in self.train_loader:
            x, targets, _ = batch
            targets = targets.to(self.device)
            predictions = self._forward_batch(x)
            loss = self.loss_module(predictions, targets)
            total_loss = torch.mean(loss)

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=4.0)
            self.optimizer.step()

            total_batches += 1
            epoch_loss += total_loss.item()

        if total_batches == 0:
            raise RuntimeError("No supervised training batches were processed")

        self.epoch_metrics = OrderedDict()
        self.epoch_metrics["epoch"] = epoch_num
        self.epoch_metrics["loss"] = epoch_loss / total_batches
        return self.epoch_metrics

    def evaluate(self, epoch_num=None, keep_all=True):
        self.model.eval()
        self.epoch_metrics = OrderedDict()

        total_loss = 0.0
        total_samples = 0
        per_batch = {"targets": [], "predictions": [], "losses": [], "ids": []}

        for batch in self.train_loader:
            x, targets, ids = batch
            targets = targets.to(self.device)
            predictions = self._forward_batch(x)
            loss = self.loss_module(predictions, targets)

            total_loss += torch.sum(loss).detach().cpu().item()
            total_samples += len(loss)
            per_batch["targets"].append(targets.detach().cpu().numpy())
            per_batch["predictions"].append(predictions.detach().cpu().numpy())
            per_batch["losses"].append(loss.detach().cpu().numpy())
            per_batch["ids"].append(np.asarray(ids))

        if total_samples == 0:
            raise RuntimeError("No evaluation samples were processed")

        self.epoch_metrics["epoch"] = epoch_num
        self.epoch_metrics["loss"] = total_loss / total_samples

        logits = torch.from_numpy(np.concatenate(per_batch["predictions"], axis=0))
        probs = torch.softmax(logits, dim=1).numpy()
        predictions = np.argmax(probs, axis=1)
        targets = np.concatenate(per_batch["targets"], axis=0).flatten()
        class_names = np.arange(probs.shape[1])

        metrics_dict = self.analyzer.analyze_classification(predictions, targets, class_names)
        self.epoch_metrics["accuracy"] = metrics_dict["total_accuracy"]
        self.epoch_metrics["precision"] = metrics_dict["prec_avg"]

        dataset = self.train_loader.dataset
        if getattr(dataset, "eval_unit_ids", None) is not None and not getattr(dataset, "is_unit_dataset", False):
            ids = np.concatenate(per_batch["ids"], axis=0).astype(int)
            eval_unit_ids = dataset.eval_unit_ids[ids]
            unit_probs, unit_targets, unit_predictions = aggregate_probabilities_by_group(
                probs, targets, eval_unit_ids
            )
            unit_analyzer = analysis.Analyzer(print_conf_mat=False)
            unit_metrics = unit_analyzer.analyze_classification(unit_predictions, unit_targets, class_names)
            self.epoch_metrics["unit_100s_accuracy"] = unit_metrics["total_accuracy"]
            self.epoch_metrics["unit_100s_precision"] = unit_metrics["prec_avg"]

            if len(np.unique(unit_targets)) == 2 and unit_probs.shape[1] > 1:
                false_pos_rate, true_pos_rate, _ = roc_curve(unit_targets, unit_probs[:, 1])
                self.epoch_metrics["unit_100s_AUROC"] = auc(false_pos_rate, true_pos_rate)

                precision, recall, _ = precision_recall_curve(unit_targets, unit_probs[:, 1])
                self.epoch_metrics["unit_100s_AUPRC"] = auc(recall, precision)

        if len(np.unique(targets)) == 2 and probs.shape[1] > 1:
            false_pos_rate, true_pos_rate, _ = roc_curve(targets, probs[:, 1])
            self.epoch_metrics["AUROC"] = auc(false_pos_rate, true_pos_rate)

            precision, recall, _ = precision_recall_curve(targets, probs[:, 1])
            self.epoch_metrics["AUPRC"] = auc(recall, precision)

        return self.epoch_metrics, metrics_dict


def _is_better(metric_name, metric_value, best_value):
    if metric_name in NEG_METRICS:
        return metric_value < best_value
    return metric_value > best_value


def SS_train_runner(config, model, trainer, path):
    epochs = config["epochs"]
    optimizer = config["optimizer"]
    start_time = time.time()
    tensorboard_writer = SummaryWriter(config.get("tensorboard_dir", "summary"))
    ssl_key_metric = config.get("ssl_key_metric", "loss")
    best_value = float("inf") if ssl_key_metric in NEG_METRICS else -float("inf")

    for epoch in tqdm(range(1, epochs + 1), desc="Training Epoch", leave=False):
        metrics, model = trainer.train_epoch(epoch)
        print_str = "Epoch {} Training Summary: ".format(epoch)
        for key, value in metrics.items():
            scalar = value.detach().cpu().item() if torch.is_tensor(value) else value
            tensorboard_writer.add_scalar(f"{key}/train", scalar, epoch)
            print_str += "{}: {:8f} | ".format(key, float(scalar))
        logger.info(print_str)

        if ssl_key_metric in metrics:
            metric_value = metrics[ssl_key_metric]
            metric_value = metric_value.detach().cpu().item() if torch.is_tensor(metric_value) else metric_value
            metric_value = float(metric_value)
            if _is_better(ssl_key_metric, metric_value, best_value):
                best_value = metric_value
                print(f"Best SSL {ssl_key_metric}: {best_value}")
                print(f"Saving best self-supervised model for epoch: {epoch}\n")
                utils.save_model(path, epoch, model, optimizer)

    runtime = time.time() - start_time
    logger.info("Train Time: {} hours, {} minutes, {} seconds\n".format(*utils.readable_time(runtime)))


def validate(val_evaluator, tensorboard_writer, config, best_metrics, best_value, epoch):
    with torch.no_grad():
        metrics, conf_mat = val_evaluator.evaluate(epoch, keep_all=True)

    print()
    print_str = "Validation Summary: "
    for key, value in metrics.items():
        tensorboard_writer.add_scalar(f"{key}/val", value, epoch)
        print_str += "{}: {:8f} | ".format(key, float(value))
    logger.info(print_str)

    key_metric = config["key_metric"]
    if key_metric not in metrics:
        raise KeyError(f"key_metric '{key_metric}' is not in validation metrics: {list(metrics.keys())}")

    metric_value = float(metrics[key_metric])
    if _is_better(key_metric, metric_value, best_value):
        best_value = metric_value
        utils.save_model(os.path.join(config["save_dir"], "model_best.pth"), epoch, val_evaluator.model)
        best_metrics = metrics.copy()

    return metrics, best_metrics, best_value


def Strain_runner(config, model, trainer, evaluator, path):
    epochs = config["epochs"]
    start_time = time.time()
    tensorboard_writer = SummaryWriter(config.get("tensorboard_dir", "summary"))
    best_value = float("inf") if config["key_metric"] in NEG_METRICS else -float("inf")
    best_metrics = {}

    for epoch in tqdm(range(1, epochs + 1), desc="Training Epoch", leave=False):
        train_metrics = trainer.train_epoch(epoch)
        _, best_metrics, best_value = validate(evaluator, tensorboard_writer, config, best_metrics, best_value, epoch)

        print_str = "Epoch {} Training Summary: ".format(epoch)
        for key, value in train_metrics.items():
            tensorboard_writer.add_scalar(f"{key}/train", value, epoch)
            print_str += "{}: {:8f} | ".format(key, float(value))
        logger.info(print_str)

    utils.save_model(path, epochs, model, config["optimizer"])
    runtime = time.time() - start_time
    logger.info("Train Time: {} hours, {} minutes, {} seconds\n".format(*utils.readable_time(runtime)))
