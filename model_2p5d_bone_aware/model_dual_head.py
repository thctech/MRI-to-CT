#!/usr/bin/env python3
"""
model_2p5d_bone_aware/model_dual_head.py

Modular PyTorch implementation of the 2.5D Bone-Aware Dual-Head U-Net:
- DualHeadUnet25D (256x256): 8-level U-Net with skip connections and InstanceNorm2d.
- Input: 5-channel axial T2 MRI window [z-2, z-1, z, z+1, z+2]
- Head A (Synthetic CT): ConvTranspose2d -> Tanh -> (B, 1, 256, 256) in [-1.0, 1.0]
- Head B (Bone Mask): ConvTranspose2d -> Logits & Sigmoid Prob -> (B, 1, 256, 256) in [0.0, 1.0]

Architectural Design:
1. Bottleneck Normalization Guard (1x1 Spatial Dimension):
   No InstanceNorm2d is applied at the 1x1 bottleneck stage (e8) to avoid zero-variance degradation.
2. Shared Deep Feature Backbone:
   Both heads branch from the shared 128-channel 128x128 penultimate feature representation,
   ensuring high-level anatomical bone awareness directly informs both intensity and geometry.
3. Warm-Start Support:
   Can directly transfer pre-trained 2D generator weights to warm-start training,
   adapting the first layer from 1 input channel to 5 input channels.
"""

import os
import torch
import torch.nn as nn


def init_weights(net, init_type="normal", init_gain=0.02):
    """
    Initializes network weights using normal distribution (mean=0.0, std=0.02)
    or Xavier/Kaiming if specified.
    """
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, "weight") and (classname.find("Conv") != -1 or classname.find("Linear") != -1):
            if init_type == "normal":
                nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == "xavier":
                nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == "kaiming":
                nn.init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            if hasattr(m, "bias") and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif hasattr(m, "weight") and classname.find("BatchNorm2d") != -1:
            nn.init.normal_(m.weight.data, 1.0, init_gain)
            nn.init.constant_(m.bias.data, 0.0)

    net.apply(init_func)
    return net


class DualHeadUnet25D(nn.Module):
    """
    8-level U-Net with dual output heads:
    - Input: (B, 5, 256, 256)
    - Head A (CT): (B, 1, 256, 256) via Tanh
    - Head B (Bone): (B, 1, 256, 256) via Sigmoid / Logits
    """
    def __init__(self, in_channels=5, ngf=64, norm_layer=nn.InstanceNorm2d, use_dropout=True):
        super().__init__()
        self.in_channels = in_channels
        self.ngf = ngf

        # Encoder (Downsampling stages: 256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1)
        # Stage 1: 256 -> 128 (No norm on input)
        self.e1 = nn.Conv2d(in_channels, ngf, kernel_size=4, stride=2, padding=1, bias=False)

        # Stage 2: 128 -> 64
        self.e2 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(ngf, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 2)
        )

        # Stage 3: 64 -> 32
        self.e3 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 4)
        )

        # Stage 4: 32 -> 16
        self.e4 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(ngf * 4, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 8)
        )

        # Stage 5: 16 -> 8
        self.e5 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 8)
        )

        # Stage 6: 8 -> 4
        self.e6 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 8)
        )

        # Stage 7: 4 -> 2
        self.e7 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 8)
        )

        # Stage 8 (Bottleneck): 2 -> 1 (CRITICAL: NO normalization on 1x1 spatial map)
        self.e8 = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False)
        )

        # Decoder (Upsampling stages: 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128)
        # Stage 8: 1 -> 2
        self.d8 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 8, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 8)
        )

        # Stage 7: 2 -> 4 (input channels: 512 + 512 skip = 1024)
        self.d7 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 16, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 8),
            nn.Dropout(0.5) if use_dropout else nn.Identity()
        )

        # Stage 6: 4 -> 8 (input channels: 512 + 512 skip = 1024)
        self.d6 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 16, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 8),
            nn.Dropout(0.5) if use_dropout else nn.Identity()
        )

        # Stage 5: 8 -> 16 (input channels: 512 + 512 skip = 1024)
        self.d5 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 16, ngf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 8)
        )

        # Stage 4: 16 -> 32 (input channels: 512 + 512 skip = 1024)
        self.d4 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 16, ngf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 4)
        )

        # Stage 3: 32 -> 64 (input channels: 256 + 256 skip = 512)
        self.d3 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 8, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf * 2)
        )

        # Stage 2: 64 -> 128 (input channels: 128 + 128 skip = 256)
        self.d2 = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 4, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            norm_layer(ngf)
        )

        # Outermost resolution: 128x128 feature map with (ngf + ngf skip = 128 channels)
        # Head A: Synthetic CT Regression (128 -> 1, 256x256, Tanh [-1, 1])
        self.head_ct = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 2, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

        # Head B: Bone Segmentation (128 -> 1, 256x256, Logits & Sigmoid Prob [0, 1])
        self.head_bone = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.ConvTranspose2d(ngf * 2, 1, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, x):
        """
        Forward pass.
        Args:
            x: Tensor of shape (B, 5, 256, 256)
        Returns:
            dict containing:
                'ct': (B, 1, 256, 256) in [-1.0, 1.0]
                'bone_logits': (B, 1, 256, 256) raw logits
                'bone_prob': (B, 1, 256, 256) in [0.0, 1.0]
        """
        # Encoder
        x1 = self.e1(x)               # 128x128, 64
        x2 = self.e2(x1)              # 64x64, 128
        x3 = self.e3(x2)              # 32x32, 256
        x4 = self.e4(x3)              # 16x16, 512
        x5 = self.e5(x4)              # 8x8, 512
        x6 = self.e6(x5)              # 4x4, 512
        x7 = self.e7(x6)              # 2x2, 512
        x8 = self.e8(x7)              # 1x1, 512 (bottleneck)

        # Decoder with skip connections
        u8 = self.d8(x8)                               # 2x2, 512
        u7 = self.d7(torch.cat([x7, u8], dim=1))       # 4x4, 512
        u6 = self.d6(torch.cat([x6, u7], dim=1))       # 8x8, 512
        u5 = self.d5(torch.cat([x5, u6], dim=1))       # 16x16, 512
        u4 = self.d4(torch.cat([x4, u5], dim=1))       # 32x32, 256
        u3 = self.d3(torch.cat([x3, u4], dim=1))       # 64x64, 128
        u2 = self.d2(torch.cat([x2, u3], dim=1))       # 128x128, 64

        # Shared penultimate representation
        feat = torch.cat([x1, u2], dim=1)              # 128x128, 128

        # Dual Heads
        pred_ct = self.head_ct(feat)                   # 256x256, 1, Tanh
        bone_logits = self.head_bone(feat)             # 256x256, 1, Logits
        bone_prob = torch.sigmoid(bone_logits)         # 256x256, 1, Prob

        return {
            "ct": pred_ct,
            "bone_logits": bone_logits,
            "bone_prob": bone_prob
        }


def warmstart_from_2d_checkpoint(model, ckpt_path, center_weight=0.6, neighbor_weight=0.1):
    """
    Transfers pre-trained 2D U-Net weights into DualHeadUnet25D.
    Adapts the first convolutional layer e1 from 1 to 5 input channels:
      Channel 2 (Center slice z): center_weight
      Channels 1, 3 (z-1, z+1): neighbor_weight
      Channels 0, 4 (z-2, z+2): neighbor_weight
    Initializes head_bone randomly using normal(0, 0.02).
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint for warmstart not found: {ckpt_path}")

    print(f"\n[Warm-Start] Loading 2D weights from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    g_weights = ckpt.get("generator_state_dict", ckpt)

    # 17 keys from recursive U-Net generator
    weight_mapping = [
        # (source_key, target_module_attr)
        ("model.model.0.weight", "e1.weight"),
        ("model.model.1.model.1.weight", "e2.1.weight"),
        ("model.model.1.model.3.model.1.weight", "e3.1.weight"),
        ("model.model.1.model.3.model.3.model.1.weight", "e4.1.weight"),
        ("model.model.1.model.3.model.3.model.3.model.1.weight", "e5.1.weight"),
        ("model.model.1.model.3.model.3.model.3.model.3.model.1.weight", "e6.1.weight"),
        ("model.model.1.model.3.model.3.model.3.model.3.model.3.model.1.weight", "e7.1.weight"),
        ("model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.1.weight", "e8.1.weight"),
        ("model.model.1.model.3.model.3.model.3.model.3.model.3.model.3.model.3.weight", "d8.1.weight"),
        ("model.model.1.model.3.model.3.model.3.model.3.model.3.model.5.weight", "d7.1.weight"),
        ("model.model.1.model.3.model.3.model.3.model.3.model.5.weight", "d6.1.weight"),
        ("model.model.1.model.3.model.3.model.3.model.5.weight", "d5.1.weight"),
        ("model.model.1.model.3.model.3.model.5.weight", "d4.1.weight"),
        ("model.model.1.model.3.model.5.weight", "d3.1.weight"),
        ("model.model.1.model.5.weight", "d2.1.weight"),
        ("model.model.3.weight", "head_ct.1.weight"),
        ("model.model.3.bias", "head_ct.1.bias"),
    ]

    model_state = model.state_dict()
    transferred_count = 0

    for src_k, tgt_k in weight_mapping:
        if src_k in g_weights and tgt_k in model_state:
            src_val = g_weights[src_k]
            if tgt_k == "e1.weight":
                # Adapt 1 channel to 5 channels
                new_w = torch.zeros_like(model_state[tgt_k])
                new_w[:, 2:3, :, :] = src_val * center_weight         # Center slice z
                new_w[:, 1:2, :, :] = src_val * neighbor_weight       # Slice z-1
                new_w[:, 3:4, :, :] = src_val * neighbor_weight       # Slice z+1
                new_w[:, 0:1, :, :] = src_val * neighbor_weight       # Slice z-2
                new_w[:, 4:5, :, :] = src_val * neighbor_weight       # Slice z+2
                model_state[tgt_k] = new_w
                print(f"  Adapted first layer '{tgt_k}' from 1 channel to 5 channels.")
            else:
                if model_state[tgt_k].shape == src_val.shape:
                    model_state[tgt_k] = src_val
                else:
                    print(f"  WARNING: Shape mismatch for {tgt_k}: {model_state[tgt_k].shape} vs {src_val.shape}")
            transferred_count += 1
        else:
            print(f"  WARNING: Key {src_k} not found in source weights!")

    model.load_state_dict(model_state)
    print(f"  Warm-start successfully transferred {transferred_count}/{len(weight_mapping)} layer weights.")
    return model
