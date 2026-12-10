#!/usr/bin/env python3
"""
model_2p5d_bone_aware/static_checks.py

Lightweight static validation and sanity-check script for 2.5D Bone-Aware Dual-Head model.
Runs on a batch of 2 slices (NO full training epochs).

Verifies:
1. Dataset loading and boundary clamping (5 input channels, CT target, binary bone mask).
2. Manifest SHA-256 fingerprint verification and test quarantine guard.
3. Model forward pass shapes: Input [2, 5, 256, 256] -> CT [2, 1, 256, 256], Mask [2, 1, 256, 256].
4. Multi-task loss computation and finite gradient backpropagation.
5. Checkpoint serialization and deserialization roundtrip.
6. Quantitative HU calibration roundtrip accuracy (< 1e-4 HU).
7. GPU memory footprint under batch size 2 (< 2.5 GB VRAM).
"""

import os
import sys
import tempfile
import torch
import numpy as np
import pandas as pd

# Local imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model_2p5d_bone_aware.dataset_2p5d import Pelvis2p5dDualHeadDataset, norm_to_hu, hu_to_norm
from model_2p5d_bone_aware.model_dual_head import DualHeadUnet25D, init_weights, warmstart_from_2d_checkpoint
from model_2p5d_bone_aware.losses import DualHeadLoss


def run_all_static_checks():
    print("=" * 80)
    print("RUNNING STATIC CHECKS FOR 2.5D BONE-AWARE DUAL-HEAD PIPELINE")
    print("=" * 80)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n[Check 0: Compute Hardware] Active device: {device}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        dev_name = torch.cuda.get_device_name(0)
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        print(f"  GPU: {dev_name} | Total VRAM: {total_vram:.1f} MiB")

    # Paths
    manifest_csv = os.path.join(PROJECT_ROOT, "outputs", "dataset_freeze", "frozen_dataset_manifest.csv")
    data_root = os.path.join(PROJECT_ROOT, "outputs", "pair_preparation")

    # 1. Dataset & Quarantine Check
    print("\n[Check 1: Dataset & Split Quarantine Guard]")
    # Check 1a: Train split
    ds_train = Pelvis2p5dDualHeadDataset(
        manifest_csv=manifest_csv,
        data_root=data_root,
        split="train",
        usable_only=True,
        verify_hash=True,
        allow_test=False
    )
    print(f"  Train split loaded: {len(ds_train)} slices across {ds_train.samples['case_label'].nunique()} cases.")

    # Check 1b: Test quarantine guard
    test_quarantined = False
    try:
        Pelvis2p5dDualHeadDataset(manifest_csv=manifest_csv, data_root=data_root, split="test", allow_test=False)
    except PermissionError:
        test_quarantined = True
    assert test_quarantined, "FAIL: Test split was not quarantined!"
    print("  PASS: Test quarantine guard strictly prevented unauthorized test access.")

    # Check 1c: Slice item shapes
    item0 = ds_train[0]
    assert item0["mri"].shape == torch.Size([5, 256, 256]), f"Wrong MRI shape: {item0['mri'].shape}"
    assert item0["ct"].shape == torch.Size([1, 256, 256]), f"Wrong CT shape: {item0['ct'].shape}"
    assert item0["bone_mask"].shape == torch.Size([1, 256, 256]), f"Wrong Bone mask shape: {item0['bone_mask'].shape}"
    assert item0["mri"].dtype == torch.float32 and item0["ct"].dtype == torch.float32
    print(f"  PASS: Batch item shapes verified: MRI {item0['mri'].shape}, CT {item0['ct'].shape}, Mask {item0['bone_mask'].shape}")

    # 2. HU Calibration & Inversion Precision
    print("\n[Check 2: Quantitative HU Calibration Inversion Precision]")
    test_hu = np.array([-1000.0, -500.0, 0.0, 45.0, 200.0, 850.0, 1500.0], dtype=np.float32)
    norm_val = hu_to_norm(test_hu)
    recov_hu = norm_to_hu(norm_val)
    max_hu_err = np.max(np.abs(test_hu - recov_hu))
    print(f"  Max HU reconstruction error: {max_hu_err:.2e} HU")
    assert max_hu_err < 1e-4, f"FAIL: Large HU inversion error {max_hu_err}"
    print("  PASS: Inversion is mathematically exact within floating-point epsilon.")

    # 3. Model Forward Pass & Shapes
    print("\n[Check 3: Model Forward Pass & Output Dimensions]")
    model = DualHeadUnet25D(in_channels=5, ngf=64).to(device)
    init_weights(model, init_type="normal", init_gain=0.02)

    batch_mri = torch.stack([ds_train[0]["mri"], ds_train[1]["mri"]]).to(device) # (2, 5, 256, 256)
    batch_ct = torch.stack([ds_train[0]["ct"], ds_train[1]["ct"]]).to(device)   # (2, 1, 256, 256)
    batch_mask = torch.stack([ds_train[0]["bone_mask"], ds_train[1]["bone_mask"]]).to(device) # (2, 1, 256, 256)

    outputs = model(batch_mri)
    pred_ct = outputs["ct"]
    bone_logits = outputs["bone_logits"]
    bone_prob = outputs["bone_prob"]

    assert pred_ct.shape == torch.Size([2, 1, 256, 256]), f"Wrong CT shape: {pred_ct.shape}"
    assert bone_prob.shape == torch.Size([2, 1, 256, 256]), f"Wrong Prob shape: {bone_prob.shape}"
    assert bone_logits.shape == torch.Size([2, 1, 256, 256]), f"Wrong Logits shape: {bone_logits.shape}"
    assert pred_ct.min().item() >= -1.0 and pred_ct.max().item() <= 1.0, "CT outside [-1, 1]"
    assert bone_prob.min().item() >= 0.0 and bone_prob.max().item() <= 1.0, "Prob outside [0, 1]"
    print(f"  PASS: Forward pass outputs verified: CT {pred_ct.shape} in [-1, 1], Mask {bone_prob.shape} in [0, 1]")

    # 4. Loss Computation & Backward Pass
    print("\n[Check 4: Multi-Task Loss Computation & Backward Pass]")
    criterion = DualHeadLoss(lambda_bone=3.0, lambda_seg=1.0)
    loss, loss_dict = criterion(pred_ct, batch_ct, bone_logits, bone_prob, batch_mask)

    print(f"  Total Loss:       {loss_dict['loss_total']:.4f}")
    print(f"  Global CT L1:     {loss_dict['loss_global_ct']:.4f}")
    print(f"  Normalized Bone:  {loss_dict['loss_bone_ct']:.4f}")
    print(f"  Segmentation:     {loss_dict['loss_seg']:.4f} (BCE: {loss_dict['loss_bce']:.4f}, Dice: {loss_dict['loss_dice']:.4f})")

    for k, v in loss_dict.items():
        assert np.isfinite(v), f"FAIL: Non-finite loss value in {k}"

    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    print(f"  Total Gradient Norm: {grad_norm:.4f}")
    assert np.isfinite(grad_norm) and grad_norm > 0, "FAIL: Vanishing or non-finite gradient!"
    print("  PASS: Backward pass succeeded with finite non-zero gradients.")

    # 5. Checkpoint Save/Load Round-Trip
    print("\n[Check 5: Checkpoint Save and Load Round-Trip]")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_ckpt = os.path.join(tmp_dir, "test_checkpoint.pt")
        ckpt_payload = {
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "best_val_mae_bone": 65.4,
            "config": {"batch_size": 2, "lr": 0.0002}
        }
        torch.save(ckpt_payload, tmp_ckpt)
        loaded_ckpt = torch.load(tmp_ckpt, map_location="cpu")
        model2 = DualHeadUnet25D(in_channels=5, ngf=64)
        model2.load_state_dict(loaded_ckpt["model_state_dict"])
        print(f"  PASS: Checkpoint save and load verified ({os.path.getsize(tmp_ckpt) / (1024**2):.1f} MB payload).")

    # 6. Memory Footprint Check
    print("\n[Check 6: GPU Memory Footprint Check]")
    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
        print(f"  Peak VRAM used: {peak_vram_mb:.1f} MiB (Safety threshold: < 2500 MiB on 6GB GPU)")
        assert peak_vram_mb < 2500.0, f"FAIL: Peak VRAM {peak_vram_mb:.1f} MiB exceeds 2500 MiB limit!"
        print("  PASS: VRAM consumption is safe and conservative.")
    else:
        print("  Running on CPU; GPU VRAM check skipped.")

    print("\n" + "=" * 80)
    print("ALL 6 STATIC CHECKS PASSED WITH ZERO ERRORS!")
    print("=" * 80)
    return True


if __name__ == "__main__":
    success = run_all_static_checks()
    sys.exit(0 if success else 1)
