import torch
import torch.nn as nn
from torch.nn import functional as F


def get_loss_module():
    return NoFussCrossEntropyLoss(reduction="none")


def l2_reg_loss(model):
    for name, param in model.named_parameters():
        if name == "output_layer.weight":
            return torch.sum(torch.square(param))
    return torch.tensor(0.0)


class NoFussCrossEntropyLoss(nn.CrossEntropyLoss):
    def forward(self, inp, target):
        return F.cross_entropy(
            inp,
            target.long(),
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
        )
