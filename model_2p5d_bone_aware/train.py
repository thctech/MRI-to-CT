#!/usr/bin/env python3
"""
model_2p5d_bone_aware/train.py

Training pipeline for 2.5D Bone-Aware Dual-Head U-Net for Pelvic Synthetic CT.
Translates 5-slice axial T2 MRI window [z-2, z-1, z, z+1, z+2] -> 1-slice CT [z] + Bone Mask [z].

Operational Integrity & Clinical Rigor:
- Cryptographic manifest verification (SHA-256).
- Zero data leakage: patient-level splits only.
- Strict test quarantine: test cases are strictly guarded and prohibited from training.
- Dual-head multi-task loss with area-normalized bone L1 and Soft Dice + BCE segmentation.
- Checkpoints tracked by best validation Bone MAE (HU) and latest epoch.
- Graceful interrupt handling (interrupted_checkpoint.pt).
"""

import os
import sys
import time
import json
import random
import argparse
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Local imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model_2p5d_bone_aware.dataset_2p5d import Pelvis2p5dDualHeadDataset, norm_to_hu
from model_2p5d_bone_aware.model_dual_head import DualHeadUnet25D, init_weights, warmstart_from_2d_checkpoint
from model_2p5d_bone_aware.losses import DualHeadLoss


def set_reproducible_seed(seed=42):
    """Sets deterministic seeds across python, numpy, and pytorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_visual_validation_panel(model, fixed_samples, epoch, out_dir, device):
    """
    Renders 6-column comparison panels for fixed validation slices:
    [T2 MRI (Center) | GT CT | Synthetic CT | GT Bone Mask | Pred Bone Mask | Error Map |HU|]
    """
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    n_samples = len(fixed_samples)

    fig, axs = plt.subplots(n_samples, 6, figsize=(24, 4 * n_samples))
    if n_samples == 1:
        axs = np.expand_dims(axs, axis=0)

    with torch.no_grad():
        for i, sample in enumerate(fixed_samples):
            mri_5ch = sample["mri"].unsqueeze(0).to(device)    # (1, 5, 256, 256)
            gt_ct = sample["ct"].unsqueeze(0).to(device)        # (1, 1, 256, 256)
            gt_mask = sample["bone_mask"].unsqueeze(0).to(device)

            out = model(mri_5ch)
            pred_ct = out["ct"]
            pred_prob = out["bone_prob"]

            # Invert to HU: norm * 1250 + 250
            gt_hu = norm_to_hu(gt_ct).squeeze().cpu().numpy()
            pred_hu = norm_to_hu(pred_ct).squeeze().cpu().numpy()
            diff_hu = np.abs(pred_hu - gt_hu)

            # Center slice MRI
            mri_center = mri_5ch[0, 2].cpu().numpy()
            gt_mask_np = gt_mask.squeeze().cpu().numpy()
            pred_prob_np = pred_prob.squeeze().cpu().numpy()

            case = sample["case_label"]
            sl_idx = sample["slice_idx"]

            # Col 0: T2 MRI Center
            axs[i, 0].imshow(mri_center, cmap="gray", vmin=-1.0, vmax=1.0)
            axs[i, 0].set_title(f"T2 MRI (z)\n{case} sl_{sl_idx:03d}")
            axs[i, 0].axis("off")

            # Col 1: GT CT
            axs[i, 1].imshow(gt_hu, cmap="gray", vmin=-160, vmax=240)
            axs[i, 1].set_title("Ground-Truth CT (HU)\n[-160, 240]")
            axs[i, 1].axis("off")

            # Col 2: Synthetic CT
            axs[i, 2].imshow(pred_hu, cmap="gray", vmin=-160, vmax=240)
            axs[i, 2].set_title(f"Synthetic CT (Ep {epoch})\n[-160, 240]")
            axs[i, 2].axis("off")

            # Col 3: GT Bone Mask
            axs[i, 3].imshow(gt_mask_np, cmap="bone", vmin=0, vmax=1)
            axs[i, 3].set_title("GT Bone Mask\n(CT >= 200 HU)")
            axs[i, 3].axis("off")

            # Col 4: Pred Bone Mask Probability
            im4 = axs[i, 4].imshow(pred_prob_np, cmap="magma", vmin=0, vmax=1)
            axs[i, 4].set_title("Pred Bone Prob\n[0.0, 1.0]")
            axs[i, 4].axis("off")
            plt.colorbar(im4, ax=axs[i, 4], fraction=0.046, pad=0.04)

            # Col 5: Error Map |HU|
            im5 = axs[i, 5].imshow(diff_hu, cmap="hot", vmin=0, vmax=300)
            bone_pixels = gt_mask_np > 0.5
            bone_mae = diff_hu[bone_pixels].mean() if np.any(bone_pixels) else 0.0
            axs[i, 5].set_title(f"|Error| Mean: {diff_hu.mean():.1f} HU\nBone MAE: {bone_mae:.1f} HU")
            axs[i, 5].axis("off")
            plt.colorbar(im5, ax=axs[i, 5], fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"epoch_{epoch:03d}_val_predictions.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    model.train()


def run_validation(model, val_loader, criterion, device):
    """
    Evaluates model across validation loader:
    Returns:
        dict of validation losses and clinical metrics (Global MAE HU, Bone MAE HU, Bone Dice)
    """
    model.eval()
    val_loss_total = 0.0
    val_loss_global = 0.0
    val_loss_bone = 0.0
    val_loss_seg = 0.0

    total_global_ae_hu = 0.0
    total_global_pixels = 0

    total_bone_ae_hu = 0.0
    total_bone_pixels = 0

    total_dice_intersection = 0.0
    total_dice_cardinality = 0.0

    # Per-patient metric accumulators
    patient_accum = {}

    with torch.no_grad():
        for batch in val_loader:
            mri_5ch = batch["mri"].to(device)
            real_ct = batch["ct"].to(device)
            bone_mask = batch["bone_mask"].to(device)
            cases = batch["case_label"] if isinstance(batch["case_label"], list) else [batch["case_label"]]

            out = model(mri_5ch)
            pred_ct = out["ct"]
            bone_logits = out["bone_logits"]
            bone_prob = out["bone_prob"]

            _, l_dict = criterion(pred_ct, real_ct, bone_logits, bone_prob, bone_mask)
            val_loss_total += l_dict["loss_total"]
            val_loss_global += l_dict["loss_global_ct"]
            val_loss_bone += l_dict["loss_bone_ct"]
            val_loss_seg += l_dict["loss_seg"]

            # HU Metrics
            pred_hu = norm_to_hu(pred_ct)
            real_hu = norm_to_hu(real_ct)
            abs_diff_hu = torch.abs(pred_hu - real_hu)

            # Global MAE
            total_global_ae_hu += abs_diff_hu.sum().item()
            total_global_pixels += abs_diff_hu.numel()

            # Bone MAE
            bone_active = bone_mask > 0.5
            n_bone = bone_active.sum().item()
            if n_bone > 0:
                total_bone_ae_hu += abs_diff_hu[bone_active].sum().item()
                total_bone_pixels += n_bone

            # Bone Dice (threshold at 0.5)
            pred_bin = bone_prob >= 0.5
            gt_bin = bone_mask >= 0.5
            total_dice_intersection += (2.0 * (pred_bin & gt_bin).sum().item())
            total_dice_cardinality += (pred_bin.sum().item() + gt_bin.sum().item())

            # Accumulate per-patient
            for b_idx in range(len(cases)):
                c = str(cases[b_idx])
                if c not in patient_accum:
                    patient_accum[c] = {
                        "global_ae": 0.0, "global_pix": 0,
                        "bone_ae": 0.0, "bone_pix": 0,
                        "dice_inter": 0.0, "dice_card": 0.0
                    }
                p_diff = abs_diff_hu[b_idx:b_idx+1]
                p_b_act = bone_active[b_idx:b_idx+1]
                p_pred_b = pred_bin[b_idx:b_idx+1]
                p_gt_b = gt_bin[b_idx:b_idx+1]

                patient_accum[c]["global_ae"] += p_diff.sum().item()
                patient_accum[c]["global_pix"] += p_diff.numel()
                n_b = p_b_act.sum().item()
                if n_b > 0:
                    patient_accum[c]["bone_ae"] += p_diff[p_b_act].sum().item()
                    patient_accum[c]["bone_pix"] += n_b
                patient_accum[c]["dice_inter"] += 2.0 * (p_pred_b & p_gt_b).sum().item()
                patient_accum[c]["dice_card"] += (p_pred_b.sum().item() + p_gt_b.sum().item())

    n_batches = max(1, len(val_loader))
    val_metrics = {
        "val_loss_total": val_loss_total / n_batches,
        "val_loss_global": val_loss_global / n_batches,
        "val_loss_bone": val_loss_bone / n_batches,
        "val_loss_seg": val_loss_seg / n_batches,
        "val_mae_global_hu": total_global_ae_hu / max(1, total_global_pixels),
        "val_mae_bone_hu": total_bone_ae_hu / max(1, total_bone_pixels),
        "val_dice_bone": (total_dice_intersection + 1e-6) / (total_dice_cardinality + 1e-6)
    }

    patient_breakdown = {}
    for c, acc in patient_accum.items():
        patient_breakdown[c] = {
            "mae_global_hu": acc["global_ae"] / max(1, acc["global_pix"]),
            "mae_bone_hu": acc["bone_ae"] / max(1, acc["bone_pix"]),
            "dice_bone": (acc["dice_inter"] + 1e-6) / (acc["dice_card"] + 1e-6)
        }

    model.train()
    return val_metrics, patient_breakdown


def train(args):
    total_start_time = time.time()
    set_reproducible_seed(args.seed)

    # Compute Device
    device_str = args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device '{device_str}' requested, but torch.cuda.is_available() is False!")
    device = torch.device(device_str)
    print(f"\n[Environment] Compute Device: {device}")
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else 0
        print(f"  GPU Name: {torch.cuda.get_device_name(dev_idx)}")
        print(f"  Total VRAM: {torch.cuda.get_device_properties(dev_idx).total_memory / (1024**2):.1f} MiB")

    # Output Directory Setup
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    prefix = args.run_prefix if hasattr(args, "run_prefix") and args.run_prefix else "run"
    run_dir = os.path.join(args.out_dir, f"{prefix}_{timestamp}")
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    vis_dir = os.path.join(run_dir, "visualizations")
    log_dir = os.path.join(run_dir, "logs")

    for d in (ckpt_dir, vis_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    # Save run configuration
    config_dict = vars(args)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    # Dataset Paths
    manifest_csv = os.path.join(PROJECT_ROOT, "outputs", "dataset_freeze", "frozen_dataset_manifest.csv")
    data_root = os.path.join(PROJECT_ROOT, "outputs", "pair_preparation")

    print("\n[Data Loading] Initializing 2.5D datasets from frozen manifest...")
    train_dataset = Pelvis2p5dDualHeadDataset(
        manifest_csv=manifest_csv,
        data_root=data_root,
        split="train",
        bone_threshold_hu=args.bone_threshold_hu,
        usable_only=True,
        verify_hash=True,
        allow_test=False
    )
    val_dataset = Pelvis2p5dDualHeadDataset(
        manifest_csv=manifest_csv,
        data_root=data_root,
        split="val",
        bone_threshold_hu=args.bone_threshold_hu,
        usable_only=False,
        verify_hash=False,
        allow_test=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda")
    )

    # Select 4 diverse fixed validation samples for visualization
    fixed_val_indices = [
        len(val_dataset) // 8,
        3 * len(val_dataset) // 8,
        5 * len(val_dataset) // 8,
        7 * len(val_dataset) // 8
    ]
    fixed_val_samples = [val_dataset[idx] for idx in fixed_val_indices]

    # Validate warmstart vs ngf
    if args.warmstart and args.ngf != 64:
        raise ValueError(
            f"Warmstart checkpoint from 2D Pix2Pix was trained with ngf=64. "
            f"Cannot warm-start a model with ngf={args.ngf}! "
            f"Please set --ngf 64 when using --warmstart, or train from scratch without --warmstart."
        )

    # Instantiate Model
    print(f"\n[Model] Initializing DualHeadUnet25D (in_channels=5, ngf={args.ngf})...")
    model = DualHeadUnet25D(in_channels=5, ngf=args.ngf).to(device)

    # Fine-tune from 2.5D, warm-start from 2D, or random weight initialization
    if getattr(args, "finetune_from", ""):
        print(f"\n[Fine-Tune Initialization] Loading pre-trained 2.5D weights from: {args.finetune_from}")
        pt_ckpt = torch.load(args.finetune_from, map_location=device, weights_only=True)
        st_dict = pt_ckpt["model_state_dict"] if "model_state_dict" in pt_ckpt else pt_ckpt
        model.load_state_dict(st_dict, strict=True)
        print("  [Fine-Tune] Successfully transferred all 2.5D Dual-Head layers into model.")
    elif args.warmstart:
        model = warmstart_from_2d_checkpoint(model, args.warmstart)
    else:
        init_weights(model, init_type="normal", init_gain=0.02)
        print("  Initialized model weights from scratch (Gaussian mean=0.0, std=0.02).")

    # Optimizer & Scheduler
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    criterion = DualHeadLoss(lambda_bone=args.lambda_bone, lambda_seg=args.lambda_seg)

    # Resume capability & Checkpoint Tracking
    start_epoch = 1
    best_val_mae_bone = float("inf")
    best_val_loss_composite = float("inf")
    history_records = []
    patient_breakdown_records = []

    if args.resume:
        print(f"\n[Resume] Loading state from: {args.resume}")
        res_ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(res_ckpt["model_state_dict"])
        optimizer.load_state_dict(res_ckpt["optimizer_state_dict"])
        start_epoch = res_ckpt["epoch"] + 1
        best_val_mae_bone = res_ckpt.get("best_val_mae_bone", float("inf"))
        best_val_loss_composite = res_ckpt.get("best_val_loss_composite", float("inf"))
        history_records = res_ckpt.get("history", [])
        patient_breakdown_records = res_ckpt.get("patient_history", [])
        print(f"  Resumed successfully at epoch {start_epoch}. Best Val Bone MAE: {best_val_mae_bone:.2f} HU, Best Val Loss: {best_val_loss_composite:.4f}")

        # Safeguard: Explicitly set target learning rate across all optimizer parameter groups
        for param_group in optimizer.param_groups:
            param_group["lr"] = args.lr
        print(f"  [Safeguard] Explicitly reset all optimizer parameter groups to target LR: {args.lr:.7f}")

        # Preserve the initial baseline checkpoint into the new run directory without modifying source
        import shutil
        baseline_dest = os.path.join(ckpt_dir, f"epoch_{res_ckpt['epoch']:03d}_baseline.pt")
        if not os.path.exists(baseline_dest):
            shutil.copy2(args.resume, baseline_dest)
            print(f"  [Preservation] Preserved initial baseline checkpoint as: {baseline_dest}")

    # Save visual prediction of initial state (epoch 0)
    save_visual_validation_panel(model, fixed_val_samples, 0, vis_dir, device)

    print(f"\n[Training] Beginning execution: epochs {start_epoch} to {args.num_epochs}...")
    print(f"  Capacity (ngf): {args.ngf} | Batch size: {args.batch_size} | LR: {args.lr} | Lambda Bone: {args.lambda_bone} | Lambda Seg: {args.lambda_seg}")
    print(f"  Primary Checkpoint Criterion: {args.selection_metric.upper()} (Saving both Best Bone MAE & Best Composite Loss)")
    print("-" * 115)

    patience_counter = 0

    try:
        for epoch in range(start_epoch, args.num_epochs + 1):
            epoch_start = time.time()
            model.train()

            # Dynamic Learning Rate (Linear decay after half epochs if enabled and not disabled)
            if args.lr_decay and (not getattr(args, "no_lr_decay", False)) and epoch > (args.num_epochs // 2):
                decay_fraction = (epoch - args.num_epochs // 2) / (args.num_epochs - args.num_epochs // 2)
                curr_lr = max(1e-7, args.lr * (1.0 - decay_fraction))
                for param_group in optimizer.param_groups:
                    param_group["lr"] = curr_lr
            else:
                curr_lr = args.lr
                for param_group in optimizer.param_groups:
                    param_group["lr"] = curr_lr

            # Safeguard: Verify actual active optimizer LR across all parameter groups at epoch start
            actual_lrs = [pg["lr"] for pg in optimizer.param_groups]
            if any(abs(lr_val - curr_lr) > 1e-9 for lr_val in actual_lrs):
                raise RuntimeError(f"LR mismatch at epoch {epoch}: expected {curr_lr:.7f}, actual {actual_lrs}")
            print(f"\n[Epoch {epoch:03d}/{args.num_epochs:03d}] Active Optimizer LR: {actual_lrs[0]:.7f}")

            running_total = 0.0
            running_global = 0.0
            running_bone = 0.0
            running_seg = 0.0

            for batch in train_loader:
                mri_5ch = batch["mri"].to(device)
                real_ct = batch["ct"].to(device)
                bone_mask = batch["bone_mask"].to(device)

                optimizer.zero_grad()
                out = model(mri_5ch)
                pred_ct = out["ct"]
                bone_logits = out["bone_logits"]
                bone_prob = out["bone_prob"]

                loss, l_dict = criterion(pred_ct, real_ct, bone_logits, bone_prob, bone_mask)

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss encountered at epoch {epoch}! loss={loss.item()}")

                loss.backward()
                optimizer.step()

                running_total += l_dict["loss_total"]
                running_global += l_dict["loss_global_ct"]
                running_bone += l_dict["loss_bone_ct"]
                running_seg += l_dict["loss_seg"]

            n_train_batches = len(train_loader)
            train_total = running_total / n_train_batches
            train_global = running_global / n_train_batches
            train_bone = running_bone / n_train_batches
            train_seg = running_seg / n_train_batches

            # Validation Loop
            val_metrics, patient_breakdown = run_validation(model, val_loader, criterion, device)
            epoch_time = time.time() - epoch_start
            vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if device.type == "cuda" else 0.0

            # Logging Line
            print(
                f"Epoch [{epoch:03d}/{args.num_epochs:03d}] ({epoch_time:.1f}s) | "
                f"Train L_tot: {train_total:.4f} (Bone: {train_bone:.4f}, Seg: {train_seg:.4f}) | "
                f"Val Bone MAE: {val_metrics['val_mae_bone_hu']:.1f} HU | "
                f"Val Global MAE: {val_metrics['val_mae_global_hu']:.1f} HU | "
                f"Bone Dice: {val_metrics['val_dice_bone']:.3f} | VRAM: {vram_mb:.0f} MB"
            )

            # Record overall metrics
            record = {
                "epoch": epoch,
                "train_loss_total": round(train_total, 5),
                "train_loss_global_ct": round(train_global, 5),
                "train_loss_bone_ct": round(train_bone, 5),
                "train_loss_seg": round(train_seg, 5),
                "val_loss_total": round(val_metrics["val_loss_total"], 5),
                "val_loss_global_ct": round(val_metrics["val_loss_global"], 5),
                "val_loss_bone_ct": round(val_metrics["val_loss_bone"], 5),
                "val_loss_seg": round(val_metrics["val_loss_seg"], 5),
                "val_mae_global_hu": round(val_metrics["val_mae_global_hu"], 2),
                "val_mae_bone_hu": round(val_metrics["val_mae_bone_hu"], 2),
                "val_dice_bone": round(val_metrics["val_dice_bone"], 4),
                "lr": round(curr_lr, 7),
                "epoch_time_sec": round(epoch_time, 2),
                "vram_alloc_mb": round(vram_mb, 1)
            }
            history_records.append(record)
            pd.DataFrame(history_records).to_csv(os.path.join(log_dir, "training_history.csv"), index=False)

            # Record per-patient validation breakdown
            for p_case, p_met in patient_breakdown.items():
                patient_breakdown_records.append({
                    "epoch": epoch,
                    "case_label": p_case,
                    "mae_global_hu": round(p_met["mae_global_hu"], 2),
                    "mae_bone_hu": round(p_met["mae_bone_hu"], 2),
                    "dice_bone": round(p_met["dice_bone"], 4)
                })
            pd.DataFrame(patient_breakdown_records).to_csv(os.path.join(log_dir, "val_patient_breakdown.csv"), index=False)

            # Checkpoint payload
            ckpt_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "patient_breakdown": patient_breakdown,
                "best_val_mae_bone": best_val_mae_bone,
                "best_val_loss_composite": best_val_loss_composite,
                "config": config_dict,
                "history": history_records,
                "patient_history": patient_breakdown_records
            }

            # 1. Always save latest checkpoint
            torch.save(ckpt_state, os.path.join(ckpt_dir, "latest_checkpoint.pt"))

            # Save independent per-epoch or milestone checkpoint if enabled
            save_interval = getattr(args, "save_interval", 0)
            is_milestone = (save_interval > 0 and epoch % save_interval == 0) or (epoch == args.num_epochs)
            if getattr(args, "save_every_epoch", False) or is_milestone:
                epoch_ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}_checkpoint.pt")
                torch.save(ckpt_state, epoch_ckpt_path)
                print(f"  [Safeguard] Saved independent epoch checkpoint: {epoch_ckpt_path}")

            improved_bone = False
            improved_composite = False

            # 2. Track & save Best Bone MAE Checkpoint
            if val_metrics["val_mae_bone_hu"] < best_val_mae_bone:
                improvement = best_val_mae_bone - val_metrics["val_mae_bone_hu"]
                best_val_mae_bone = val_metrics["val_mae_bone_hu"]
                ckpt_state["best_val_mae_bone"] = best_val_mae_bone
                torch.save(ckpt_state, os.path.join(ckpt_dir, "best_val_checkpoint_bone_mae.pt"))
                torch.save(ckpt_state, os.path.join(ckpt_dir, "best_val_checkpoint.pt"))
                print(f"  >>> [BEST BONE MAE] Checkpoint Saved! Validation Bone MAE improved by {improvement:.2f} HU -> {best_val_mae_bone:.2f} HU")
                improved_bone = True

            # 3. Track & save Best Composite Validation Loss Checkpoint
            if val_metrics["val_loss_total"] < best_val_loss_composite:
                imp_comp = best_val_loss_composite - val_metrics["val_loss_total"]
                best_val_loss_composite = val_metrics["val_loss_total"]
                ckpt_state["best_val_loss_composite"] = best_val_loss_composite
                torch.save(ckpt_state, os.path.join(ckpt_dir, "best_val_checkpoint_composite.pt"))
                print(f"  >>> [BEST COMPOSITE LOSS] Checkpoint Saved! Validation Loss improved by {imp_comp:.4f} -> {best_val_loss_composite:.4f}")
                improved_composite = True

            # Early stopping check based on selection_metric
            if args.selection_metric == "bone_mae":
                if improved_bone:
                    patience_counter = 0
                else:
                    patience_counter += 1
            else:
                if improved_composite:
                    patience_counter = 0
                else:
                    patience_counter += 1

            # Periodic Visualizations
            if epoch % args.vis_interval == 0:
                save_visual_validation_panel(model, fixed_val_samples, epoch, vis_dir, device)

            # Early Stopping check
            if patience_counter >= args.early_stopping_patience:
                print(f"\n[Early Stopping] No improvement in metric '{args.selection_metric}' for {args.early_stopping_patience} epochs. Stopping.")
                break

    except KeyboardInterrupt:
        print("\n[Interrupted] Training interrupted by user. Saving emergency checkpoint...")
        torch.save(ckpt_state, os.path.join(ckpt_dir, "interrupted_checkpoint.pt"))
        print(f"  Saved interrupted checkpoint to: {os.path.join(ckpt_dir, 'interrupted_checkpoint.pt')}")

    total_time = time.time() - total_start_time
    print(f"\n[Done] Training session completed in {total_time/60:.1f} minutes.")
    print(f"  Best Validation Bone MAE:       {best_val_mae_bone:.2f} HU")
    print(f"  Best Composite Validation Loss: {best_val_loss_composite:.4f}")
    print(f"  Checkpoints stored at: {ckpt_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train 2.5D Bone-Aware Dual-Head U-Net for Pelvic Synthetic CT")
    parser.add_argument("--num_epochs", type=int, default=100, help="Total training epochs (default: 100)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (default: 1 for 6GB VRAM safety)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Initial learning rate (default: 0.0002)")
    parser.add_argument("--lr_decay", action="store_true", default=True, help="Enable linear LR decay in 2nd half")
    parser.add_argument("--ngf", type=int, default=64, choices=[32, 48, 64], help="Base channel width: 64 (54.4M params) or 32 (13.6M params)")
    parser.add_argument("--lambda_bone", type=float, default=3.0, help="Weight for normalized bone L1 loss (default: 3.0)")
    parser.add_argument("--lambda_seg", type=float, default=1.0, help="Weight for bone segmentation loss (default: 1.0)")
    parser.add_argument("--selection_metric", type=str, default="bone_mae", choices=["bone_mae", "composite_loss"], help="Primary metric for early stopping (default: bone_mae)")
    parser.add_argument("--bone_threshold_hu", type=float, default=200.0, help="Threshold in HU for bone mask (default: 200.0)")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker count (default: 0 for Windows)")
    parser.add_argument("--device", type=str, default="", help="Torch device (default: auto cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--warmstart", type=str, default="", help="Path to 2D checkpoint to warmstart weights (requires --ngf 64)")
    parser.add_argument("--finetune_from", type=str, default="", help="Path to pre-trained 2.5D checkpoint to fine-tune from")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume training")
    parser.add_argument("--out_dir", type=str, default=os.path.join(PROJECT_ROOT, "outputs", "experiments", "2p5d_bone_aware"), help="Experiment output directory")
    parser.add_argument("--vis_interval", type=int, default=5, help="Epoch interval for saving visualization panels")
    parser.add_argument("--early_stopping_patience", type=int, default=25, help="Early stopping patience in epochs")
    parser.add_argument("--save_every_epoch", action="store_true", default=False, help="Save independent checkpoint for every epoch")
    parser.add_argument("--save_interval", type=int, default=25, help="Epoch interval for saving milestone checkpoints (default: 25)")
    parser.add_argument("--no_lr_decay", action="store_true", default=False, help="Disable learning rate decay (maintain constant LR)")
    parser.add_argument("--run_prefix", type=str, default="run", help="Prefix for run output directory name (default: run)")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

