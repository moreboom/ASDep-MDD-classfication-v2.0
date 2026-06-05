import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from Models.Attention import CrossAttnTRMBlock, TransformerBlock


def Encoder_factory(config):
    return EEG2Rep(config, num_classes=config["num_labels"])


class EEG2Rep(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        channel_size, seq_len = config["Data_shape"][1], config["Data_shape"][2]
        emb_size = config["emb_size"]

        config["pooling_size"] = 2
        seq_len = int(seq_len / config["pooling_size"])
        self.InputEmbedding = InputEmbedding(config)
        self.PositionalEncoding = PositionalEmbedding(seq_len, emb_size)

        self.momentum = config["momentum"]
        self.device = config["device"]
        self.mask_ratio = config["mask_ratio"]
        self.mask_len = int(config["mask_ratio"] * seq_len)
        self.mask_token = nn.Parameter(torch.randn(emb_size))
        self.contex_encoder = Encoder(config)
        self.target_encoder = copy.deepcopy(self.contex_encoder)
        self.Predictor = Predictor(emb_size, config["num_heads"], config["dim_ff"], 1, config["pre_layers"])
        self.Norm = nn.LayerNorm(emb_size)
        self.Norm2 = nn.LayerNorm(emb_size)
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.use_multiband = config.get("use_multiband", False)
        self.band_fusion = config.get("band_fusion", "concat")
        self.band_emb_size = config.get("band_emb_size", emb_size)
        self.band_ranges = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
        classifier_dim = emb_size

        if self.use_multiband:
            if self.band_emb_size % config["num_heads"] != 0:
                raise ValueError("band_emb_size must be divisible by num_heads when multi-band fusion is enabled")

            band_config = copy.copy(config)
            band_config["emb_size"] = self.band_emb_size
            band_config["pooling_size"] = config["pooling_size"]

            freqs = torch.fft.rfftfreq(config["Data_shape"][2], d=1.0 / config.get("band_fs", 128.0))
            band_masks = [((freqs >= low) & (freqs < high)).float() for low, high in self.band_ranges]
            self.register_buffer("band_masks", torch.stack(band_masks).view(1, len(self.band_ranges), 1, -1))

            self.band_input_embeddings = nn.ModuleList([InputEmbedding(band_config) for _ in self.band_ranges])
            self.band_positional_encodings = nn.ModuleList(
                [PositionalEmbedding(seq_len, self.band_emb_size) for _ in self.band_ranges]
            )
            self.band_norms = nn.ModuleList([nn.LayerNorm(self.band_emb_size) for _ in self.band_ranges])
            self.band_norms2 = nn.ModuleList([nn.LayerNorm(self.band_emb_size) for _ in self.band_ranges])
            self.band_encoders = nn.ModuleList([Encoder(band_config) for _ in self.band_ranges])

            if self.band_fusion == "attention":
                self.band_attention = nn.Linear(self.band_emb_size, 1)
                classifier_dim += self.band_emb_size
            else:
                self.band_attention = None
                classifier_dim += len(self.band_ranges) * self.band_emb_size

        self.predict_head = nn.Linear(classifier_dim, num_classes)

    def copy_weight(self):
        with torch.no_grad():
            for src, dst in zip(self.contex_encoder.parameters(), self.target_encoder.parameters()):
                dst.data = src.data

    def momentum_update(self):
        with torch.no_grad():
            for src, dst in zip(self.contex_encoder.parameters(), self.target_encoder.parameters()):
                dst.data = self.momentum * dst.data + (1 - self.momentum) * src.data

    def linear_prob(self, x):
        with torch.no_grad():
            return self.encode_raw(x)

    def encode_raw(self, x):
        patches = self.InputEmbedding(x)
        patches = self.Norm(patches)
        patches = patches + self.PositionalEncoding(patches)
        patches = self.Norm2(patches)
        out = self.contex_encoder(patches)
        return torch.mean(out, dim=1)

    def make_band_signals(self, x):
        spectrum = torch.fft.rfft(x, dim=-1).unsqueeze(1)
        band_spectrum = spectrum * self.band_masks.to(device=x.device)
        return torch.fft.irfft(band_spectrum, n=x.shape[-1], dim=-1).to(dtype=x.dtype)

    def encode_multiband(self, x):
        band_signals = self.make_band_signals(x)
        band_representations = []
        for band_idx in range(len(self.band_ranges)):
            patches = self.band_input_embeddings[band_idx](band_signals[:, band_idx])
            patches = self.band_norms[band_idx](patches)
            patches = patches + self.band_positional_encodings[band_idx](patches)
            patches = self.band_norms2[band_idx](patches)
            out = self.band_encoders[band_idx](patches)
            band_representations.append(torch.mean(out, dim=1))

        band_representations = torch.stack(band_representations, dim=1)
        if self.band_fusion == "attention":
            weights = torch.softmax(self.band_attention(band_representations), dim=1)
            return torch.sum(weights * band_representations, dim=1)
        return band_representations.flatten(start_dim=1)

    def finetune_modules(self):
        modules = [self.InputEmbedding, self.Norm, self.Norm2, self.contex_encoder, self.predict_head]
        if self.use_multiband:
            modules.extend([self.band_input_embeddings, self.band_norms, self.band_norms2, self.band_encoders])
            if self.band_attention is not None:
                modules.append(self.band_attention)
        return modules

    def pretrain_forward(self, x):
        patches = self.InputEmbedding(x)
        patches = self.Norm(patches)
        patches = patches + self.PositionalEncoding(patches)
        patches = self.Norm2(patches)

        rep_mask_token = self.mask_token.repeat(patches.shape[0], patches.shape[1], 1)
        rep_mask_token = rep_mask_token + self.PositionalEncoding(rep_mask_token)

        all_indices = np.arange(patches.shape[1])
        visible_chunks = Semantic_Subsequence_Preserving(all_indices, 2, self.mask_ratio)
        visible_indices = np.ravel(visible_chunks)
        masked_indices = np.setdiff1d(all_indices, visible_indices)

        visible = patches[:, visible_indices, :]
        rep_mask_token = rep_mask_token[:, masked_indices, :]
        rep_context = self.contex_encoder(visible)
        with torch.no_grad():
            rep_target = self.target_encoder(patches)
            rep_mask = rep_target[:, masked_indices, :]
        rep_mask_prediction = self.Predictor(rep_context, rep_mask_token)
        return [rep_mask, rep_mask_prediction, rep_context, rep_target]

    def forward(self, x):
        raw_repr = self.encode_raw(x)
        if self.use_multiband:
            raw_repr = torch.cat([raw_repr, self.encode_multiband(x)], dim=1)
        return self.predict_head(raw_repr)


class InputEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        channel_size = config["Data_shape"][1]
        emb_size = config["emb_size"]
        kernel_size = 7

        self.depthwise_conv = nn.Conv2d(1, emb_size, kernel_size=(channel_size, 1))
        self.spatial_padding = nn.ReflectionPad2d(
            (int(np.floor((kernel_size - 1) / 2)), int(np.ceil((kernel_size - 1) / 2)), 0, 0)
        )
        self.spatialwise_conv1 = nn.Conv2d(1, 1, kernel_size=(1, kernel_size))
        self.spatialwise_conv2 = nn.Conv2d(1, 1, kernel_size=(1, kernel_size))
        self.SiLU = nn.SiLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=(1, config["pooling_size"]), stride=(1, config["pooling_size"]))

    def forward(self, x):
        out = x.unsqueeze(1)
        out = self.depthwise_conv(out)
        out = out.transpose(1, 2)
        out = self.spatial_padding(out)
        out = self.spatialwise_conv1(out)
        out = self.SiLU(out)
        out = self.maxpool(out)
        out = self.spatial_padding(out)
        out = self.spatialwise_conv2(out)
        out = out.squeeze(1).transpose(1, 2)
        return self.SiLU(out)


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.TRMs = nn.ModuleList(
            [
                TransformerBlock(
                    config["emb_size"],
                    config["num_heads"],
                    config["dim_ff"],
                    True,
                    config["dropout"],
                )
                for _ in range(config["layers"])
            ]
        )

    def forward(self, x):
        for block in self.TRMs:
            x = block(x, mask=None)
        return x


def Semantic_Subsequence_Preserving(time_step_indices, chunk_count, target_percentage):
    total_time_steps = len(time_step_indices)
    target_total_time_steps = int(total_time_steps * target_percentage)
    chunk_size = max(1, target_total_time_steps // chunk_count)
    max_start = max(0, total_time_steps - chunk_size)
    start_points = [random.randint(0, max_start) for _ in range(chunk_count)]
    return [time_step_indices[start:start + chunk_size] for start in start_points]


class Predictor(nn.Module):
    def __init__(self, d_model, attn_heads, d_ffn, enable_res_parameter, layers):
        super().__init__()
        self.layers = nn.ModuleList(
            [CrossAttnTRMBlock(d_model, attn_heads, d_ffn, enable_res_parameter) for _ in range(layers)]
        )

    def forward(self, rep_visible, rep_mask_token):
        for block in self.layers:
            rep_mask_token = block(rep_visible, rep_mask_token)
        return rep_mask_token


class PositionalEmbedding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(np.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, : x.size(1)]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
