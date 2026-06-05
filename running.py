import logging
import os

from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader

from eval import fit_lr, make_representation
from Models.loss import get_loss_module
from Models.model import Encoder_factory, count_parameters
from Models.optimizers import get_optimizer
from Models.utils import load_model
from trainer import SS_train_runner, Self_Supervised_Trainer, Strain_runner, SupervisedTrainer
from utils import dataset_class, unit_100s_dataset_class


logger = logging.getLogger("__main__")


def make_dataset(data, split_name, config, use_unit_100s=False):
    if use_unit_100s:
        return unit_100s_dataset_class(
            data[f"{split_name}_data"],
            data[f"{split_name}_label"],
            config["patch_size"],
            data.get(f"{split_name}_eval_unit_100s_id"),
            subject_ids=data.get(f"{split_name}_subject_id"),
            sources=data.get(f"{split_name}_source"),
        )

    return dataset_class(
        data[f"{split_name}_data"],
        data[f"{split_name}_label"],
        config["patch_size"],
        subject_ids=data.get(f"{split_name}_subject_id"),
        sources=data.get(f"{split_name}_source"),
        eval_unit_ids=data.get(f"{split_name}_eval_unit_100s_id"),
    )


def classification_batch_size(config, use_unit_100s):
    if not use_unit_100s:
        return config["batch_size"]
    return max(1, int(config.get("unit_batch_size") or config["batch_size"] // 10))


def _make_loader(dataset, batch_size, shuffle):
    return DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True)


def _linear_probe(model, train_loader, test_loader):
    train_repr, train_labels = make_representation(model, train_loader)
    test_repr, test_labels = make_representation(model, test_loader)
    classifier = fit_lr(train_repr.numpy(), train_labels.numpy())
    pred = classifier.predict(test_repr.numpy())
    acc = accuracy_score(test_labels.numpy(), pred)
    print("Test_acc:", acc)
    print("Confusion Matrix:")
    print(confusion_matrix(test_labels.numpy(), pred))


def Rep_Learning(config, data):
    pre_train_dataset = make_dataset(data, "All_train", config)
    pre_train_loader = _make_loader(pre_train_dataset, config["batch_size"], shuffle=True)

    probe_train_dataset = make_dataset(data, "All_train", config)
    probe_test_dataset = make_dataset(data, "test", config)
    probe_train_loader = _make_loader(probe_train_dataset, config["batch_size"], shuffle=True)
    probe_test_loader = _make_loader(probe_test_dataset, config["batch_size"], shuffle=False)

    logger.info("Pre-Training Self Supervised model ...")
    config["Data_shape"] = data["All_train_data"].shape
    config["num_labels"] = int(max(data["All_train_label"])) + 1
    encoder = Encoder_factory(config)
    logger.info("Model:\n{}".format(encoder))
    logger.info("Total number of parameters: {}".format(count_parameters(encoder)))

    networks_to_optimize = [encoder.contex_encoder, encoder.InputEmbedding, encoder.Predictor]
    params_to_optimize = [p for net in networks_to_optimize for p in net.parameters()]
    params_not_to_optimize = [p for p in encoder.target_encoder.parameters()]

    optim_class = get_optimizer("RAdam")
    config["optimizer"] = optim_class(
        [
            {"params": params_to_optimize, "lr": config["lr"]},
            {"params": params_not_to_optimize, "lr": 0.0},
        ]
    )
    config["problem_type"] = "Self-Supervised"
    config["loss_module"] = get_loss_module()

    ssl_path = os.path.join(config["save_dir"], config["problem"] + "model_last.pth")
    encoder.to(config["device"])
    logger.info("Self-Supervised training...")
    ssl_trainer = Self_Supervised_Trainer(
        encoder, pre_train_loader, probe_train_loader, probe_test_loader, config, l2_reg=0, print_conf_mat=False
    )
    SS_train_runner(config, encoder, ssl_trainer, ssl_path)

    encoder, _, _ = load_model(encoder, ssl_path, config["optimizer"])
    encoder.to(config["device"])
    _linear_probe(encoder, probe_train_loader, probe_test_loader)

    use_unit_100s = bool(config.get("train_unit_100s", False))
    train_dataset = make_dataset(data, "train", config, use_unit_100s=use_unit_100s)
    val_dataset = make_dataset(data, "val", config, use_unit_100s=use_unit_100s)
    test_dataset = make_dataset(data, "test", config, use_unit_100s=use_unit_100s)
    batch_size = classification_batch_size(config, use_unit_100s)

    if use_unit_100s:
        logger.info(
            "Fine-tuning with 100s unit samples: train={}, val={}, test={}, batch_size={}".format(
                len(train_dataset), len(val_dataset), len(test_dataset), batch_size
            )
        )

    train_loader = _make_loader(train_dataset, batch_size, shuffle=True)
    val_loader = _make_loader(val_dataset, batch_size, shuffle=False)
    test_loader = _make_loader(test_dataset, batch_size, shuffle=False)

    logger.info("Starting Fine_Tuning...")
    params_to_optimize = [p for module in encoder.finetune_modules() for p in module.parameters()]
    config["optimizer"] = optim_class(params_to_optimize, lr=config["lr"], weight_decay=0)

    trainer = SupervisedTrainer(encoder, None, train_loader, None, config, print_conf_mat=False)
    evaluator = SupervisedTrainer(encoder, None, val_loader, None, config, print_conf_mat=False)
    last_path = os.path.join(config["save_dir"], config["problem"] + "_model_last.pth")
    Strain_runner(config, encoder, trainer, evaluator, last_path)

    best_path = os.path.join(config["save_dir"], "model_best.pth")
    best_encoder, _, _ = load_model(encoder, best_path, config["optimizer"])
    best_encoder.to(config["device"])
    test_evaluator = SupervisedTrainer(best_encoder, None, test_loader, None, config, print_conf_mat=True)
    return test_evaluator.evaluate(keep_all=True)


def Supervised(config, data):
    config["Data_shape"] = data["train_data"].shape
    config["num_labels"] = int(max(data["train_label"])) + 1
    encoder = Encoder_factory(config)
    logger.info("Model:\n{}".format(encoder))
    logger.info("Total number of parameters: {}".format(count_parameters(encoder)))

    optim_class = get_optimizer("RAdam")
    config["optimizer"] = optim_class(encoder.parameters(), lr=config["lr"], weight_decay=0)
    config["problem_type"] = "Supervised"
    config["loss_module"] = get_loss_module()
    encoder.to(config["device"])

    use_unit_100s = bool(config.get("train_unit_100s", False))
    train_dataset = make_dataset(data, "train", config, use_unit_100s=use_unit_100s)
    val_dataset = make_dataset(data, "val", config, use_unit_100s=use_unit_100s)
    test_dataset = make_dataset(data, "test", config, use_unit_100s=use_unit_100s)
    batch_size = classification_batch_size(config, use_unit_100s)

    if use_unit_100s:
        logger.info(
            "Supervised training with 100s unit samples: train={}, val={}, test={}, batch_size={}".format(
                len(train_dataset), len(val_dataset), len(test_dataset), batch_size
            )
        )

    train_loader = _make_loader(train_dataset, batch_size, shuffle=True)
    val_loader = _make_loader(val_dataset, batch_size, shuffle=False)
    test_loader = _make_loader(test_dataset, batch_size, shuffle=False)

    trainer = SupervisedTrainer(encoder, None, train_loader, None, config, print_conf_mat=False)
    evaluator = SupervisedTrainer(encoder, None, val_loader, None, config, print_conf_mat=False)
    last_path = os.path.join(config["save_dir"], config["problem"] + "_supervised_model_last.pth")
    Strain_runner(config, encoder, trainer, evaluator, last_path)

    best_path = os.path.join(config["save_dir"], "model_best.pth")
    best_encoder, _, _ = load_model(encoder, best_path, config["optimizer"])
    best_encoder.to(config["device"])
    test_evaluator = SupervisedTrainer(best_encoder, None, test_loader, None, config, print_conf_mat=True)
    return test_evaluator.evaluate(keep_all=True)
