#!/usr/bin/env python3
"""
model_2p5d_bone_aware/losses.py

Multi-task bone-aware loss formulation for 2.5D MRI-to-Synthetic-CT translation:
    L_total = L_global_CT + lambda_bone * L_bone_CT + lambda_seg * L_seg

Loss Components:
1. L_global_CT: Global L1 loss across all body voxels.
2. L_bone_CT: Area-normalized bone L1 loss:
   L_bone_CT = sum(M_bone * |pred_ct - real_ct|) / (sum(M_bone) + eps)
   Normalizing by bone pixel count ensures bone gradients do not scale down or vary
   wildly across slices with small vs large bone cross-sections.
3. L_seg: Binary Cross-Entropy with Logits + Soft Dice Loss for pelvic bone segmentation:
   L_seg = L_BCE(bone_logits, M_bone) + L_Dice(bone_prob, M_bone)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """
    Computes Soft Dice Loss for binary segmentation.
    Input prob: sigmoid probabilities in [0.0, 1.0]
    Target mask: binary ground truth in {0.0, 1.0}
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, prob, target):
        intersection = torch.sum(prob * target, dim=(1, 2, 3))
        cardinality = torch.sum(prob, dim=(1, 2, 3)) + torch.sum(target, dim=(1, 2, 3))
        dice = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        return (1.0 - dice).mean()


class DualHeadLoss(nn.Module):
    """
    Combined loss for Dual-Head 2.5D model:
    - Global CT L1
    - Normalized Bone CT L1
    - Bone Mask Segmentation (BCE + Soft Dice)
    """
    def __init__(self, lambda_bone=3.0, lambda_seg=1.0, eps=1e-6):
        super().__init__()
        self.lambda_bone = float(lambda_bone)
        self.lambda_seg = float(lambda_seg)
        self.eps = eps
        self.l1 = nn.L1Loss()
        self.dice_loss = SoftDiceLoss(eps=eps)

    def forward(self, pred_ct, real_ct, bone_logits, bone_prob, bone_mask):
        """
        Args:
            pred_ct: Predicted CT tensor (B, 1, 256, 256) in [-1.0, 1.0]
            real_ct: Ground truth CT tensor (B, 1, 256, 256) in [-1.0, 1.0]
            bone_logits: Unnormalized logits (B, 1, 256, 256)
            bone_prob: Sigmoid probabilities (B, 1, 256, 256) in [0.0, 1.0]
            bone_mask: Binary ground truth mask (B, 1, 256, 256) in {0.0, 1.0}
        Returns:
            total_loss: scalar loss tensor for backpropagation
            loss_dict: dictionary of individual float values for logging
        """
        # 1. Global CT L1 Loss
        loss_global_ct = self.l1(pred_ct, real_ct)

        # 2. Area-Normalized Bone CT L1 Loss
        # Compute per-sample bone error normalized by bone pixel count
        abs_diff = torch.abs(pred_ct - real_ct)
        bone_diff = abs_diff * bone_mask
        bone_pixel_counts = torch.sum(bone_mask, dim=(1, 2, 3))   # (B,)
        bone_errors = torch.sum(bone_diff, dim=(1, 2, 3))         # (B,)

        has_bone = bone_pixel_counts > 0
        if has_bone.any():
            loss_bone_ct = (bone_errors[has_bone] / (bone_pixel_counts[has_bone] + self.eps)).mean()
        else:
            loss_bone_ct = torch.tensor(0.0, device=pred_ct.device, dtype=pred_ct.dtype)

        # 3. Bone Segmentation Loss (BCEWithLogits + Soft Dice)
        loss_bce = F.binary_cross_entropy_with_logits(bone_logits, bone_mask)
        loss_dice = self.dice_loss(bone_prob, bone_mask)
        loss_seg = loss_bce + loss_dice

        # 4. Total Multi-Task Loss
        total_loss = loss_global_ct + (self.lambda_bone * loss_bone_ct) + (self.lambda_seg * loss_seg)

        loss_dict = {
            "loss_total": total_loss.item(),
            "loss_global_ct": loss_global_ct.item(),
            "loss_bone_ct": loss_bone_ct.item(),
            "loss_seg": loss_seg.item(),
            "loss_bce": loss_bce.item(),
            "loss_dice": loss_dice.item()
        }

        return total_loss, loss_dict
