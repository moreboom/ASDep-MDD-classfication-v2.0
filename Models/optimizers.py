import torch


def get_optimizer(name):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam
    if name == "adamw":
        return torch.optim.AdamW
    if name == "radam":
        return torch.optim.RAdam
    raise ValueError(f"Unsupported optimizer: {name}")
