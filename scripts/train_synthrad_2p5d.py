#!/usr/bin/env python3
"""
scripts/train_synthrad_2p5d.py

Dedicated Stage A Pretraining Runner for SynthRAD2023 Task 1 (Pelvis) 2.5D MRI-to-sCT Translation.
Translates 5-slice axial T2 MRI window [z-2, z-1, z, z+1, z+2] -> 1-slice CT [z] + Bone Mask [z].

Governance & Rigorous Safety Guarantees:
1. Approved Dataset & Split Isolation:
   - Uses SynthRad2p5dDataset exclusively from outputs/synthrad_preprocessed_v1/.
   - Strictly enforces the 144 Train / 36 Val patient-level split (zero cross-contamination).
   - Excludes unusable slices (< 5% tissue) according to documented policy.
   - Quarantined Swedish test cases (case_008, case_015, case_019) are strictly absent and untouched.
2. Architecture & Loss Reuse:
   - Uses DualHeadUnet25D (in_channels=5, ngf=64, InstanceNorm2d, bottleneck normalization guard).
   - Uses DualHeadLoss (Global CT L1 + 3.0 * Normalized Bone L1 + 1.0 * (BCE + Soft Dice)).
   - Bone targets are dynamically generated via (CT >= 200 HU) pseudo-labeling; body mask is NEVER used as bone.
3. Explicit Initialization Control:
   - Default: 'scratch' (Gaussian normal mean=0.0, std=0.02) to ensure unbiased pelvic feature learning.
   - Optional: 'checkpoint' (strictly verified for exact key matching and tensor shape compatibility).
4. Dual Validation Metric Tracking:
   - Micro-average (pooled pixel/slice level): standard clinical challenge benchmark.
   - Macro-average (per-patient level): tracks mean and standard deviation across the 36 validation patients
     to prevent correlated slices from skewing patient-level variance.
   - Validation metrics converted to true Hounsfield Units (HU) via norm_to_hu before error calculation.
   - Bone metrics explicitly labeled as threshold-based pseudo-labels (CT >= 200 HU).
5. Experiment & Overwrite Protection:
   - Isolated output directory with timestamping and artifact detection to prevent overwriting prior results.
   - Supports safe resume from saved checkpoints (--resume).
   - Graceful interrupt handling with emergency state persistence (interrupted_checkpoint.pt).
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

# Resolve Project Root robustly
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if DEFAULT_PROJECT_ROOT not in sys.path:
    sys.path.insert(0, DEFAULT_PROJECT_ROOT)

from scripts.dataset_synthrad_2p5d import SynthRad2p5dDataset, norm_to_hu, hu_to_norm
from model_2p5d_bone_aware.model_dual_head import DualHeadUnet25D, init_weights
from model_2p5d_bone_aware.losses import DualHeadLoss


def set_reproducible_seed(seed=42):
    """
    Sets deterministic seeds across Python, NumPy, and PyTorch.
    
    Documented Limitations:
    Certain CUDA kernel implementations (such as atomic operations or 
    backward passes in specific ConvTranspose2d / interpolation layers)
    may introduce slight numerical variances (< 1e-6) across different GPU 
    hardware microarchitectures or driver versions even when seeds are fixed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def serialize_rng_state():
    """
    Serializes PyTorch, CUDA, NumPy, and Python RNG states into safe primitives and tensors.
    Decomposes NumPy MT19937 state (str, ndarray[uint32], int, int, float) into pure Python
    primitives (str, list[int], int, int, float) so that torch.load(..., weights_only=True)
    can safely deserialize it without requiring unpickling allowlists or code execution.
    PyTorch CPU and CUDA RNG states are stored as CPU ByteTensors.
    """
    np_state = np.random.get_state()
    # np_state: ('MT19937', keys_array, pos, has_gauss, cached_gaussian)
    safe_np_state = {
        "algo": str(np_state[0]),
        "keys": [int(k) for k in np_state[1].tolist()],
        "pos": int(np_state[2]),
        "has_gauss": int(np_state[3]),
        "cached_gaussian": float(np_state[4])
    }
    torch_cpu = torch.get_rng_state().cpu()
    torch_cuda = None
    if torch.cuda.is_available():
        # torch.cuda.get_rng_state_all() returns a list of CPU ByteTensors, one per cuda device
        # Preserving CUDA device order: list index corresponds to cuda device index (0, 1, ...)
        torch_cuda = [s.cpu() for s in torch.cuda.get_rng_state_all()]

    return {
        "torch": torch_cpu,
        "torch_cuda": torch_cuda,
        "numpy": safe_np_state,
        "python": random.getstate()
    }


def restore_rng_state(rng_dict, strict=True):
    """
    Restores PyTorch, CUDA, NumPy, and Python RNG states from serialized safe primitives.
    Supports both decomposed primitive dictionaries and legacy 5-tuple formats.

    Crucial PyTorch Requirement:
    Both torch.set_rng_state() and torch.cuda.set_rng_state_all() / torch.cuda.set_rng_state()
    strictly require CPU torch.ByteTensor (uint8) objects.
    When a checkpoint is loaded via torch.load(..., map_location=device) where device is CUDA,
    PyTorch automatically converts all serialized tensors in the dictionary to CUDA ByteTensors.
    Passing a CUDA ByteTensor directly to torch.set_rng_state() or torch.cuda.set_rng_state_all()
    triggers: "TypeError: RNG state must be a torch.ByteTensor".

    Therefore, before setting RNG states, every PyTorch RNG tensor MUST be converted to
    a CPU ByteTensor via .to(device="cpu", dtype=torch.uint8).

    Args:
        rng_dict (dict): Serialized RNG dictionary containing "torch", "torch_cuda", "numpy", "python".
        strict (bool): If True, raises RuntimeError if any required RNG state fails to restore.
                       If False, logs error messages.

    Returns:
        list[str]: Names of successfully restored RNG components.
    """
    if not isinstance(rng_dict, dict):
        msg = f"Expected rng_dict to be a dictionary, got {type(rng_dict)}"
        if strict:
            raise TypeError(msg)
        print(f"  [RNG Error] {msg}")
        return []

    errors = []
    restored = []

    # 1. PyTorch CPU RNG State
    if "torch" in rng_dict and rng_dict["torch"] is not None:
        try:
            torch_state = rng_dict["torch"]
            if isinstance(torch_state, torch.Tensor):
                cpu_state = torch_state.to(device="cpu", dtype=torch.uint8)
            elif isinstance(torch_state, (bytes, bytearray)):
                cpu_state = torch.frombuffer(torch_state, dtype=torch.uint8).clone()
            elif isinstance(torch_state, (list, tuple)):
                cpu_state = torch.tensor(torch_state, dtype=torch.uint8, device="cpu")
            else:
                raise TypeError(f"Unsupported torch CPU RNG state representation: {type(torch_state)}")
            torch.set_rng_state(cpu_state)
            restored.append("PyTorch CPU")
        except Exception as e:
            msg = f"Could not restore PyTorch CPU RNG state: {e}"
            errors.append(msg)
            print(f"  [RNG Error] {msg}")
    else:
        msg = "PyTorch CPU RNG state ('torch') missing or None in rng_dict."
        errors.append(msg)
        print(f"  [RNG Error] {msg}")

    # 2. PyTorch CUDA RNG State
    if "torch_cuda" in rng_dict and rng_dict["torch_cuda"] is not None:
        if torch.cuda.is_available():
            try:
                cuda_states_raw = rng_dict["torch_cuda"]
                if not isinstance(cuda_states_raw, (list, tuple)):
                    cuda_states_raw = [cuda_states_raw]

                # Convert each CUDA device state tensor to a CPU torch.ByteTensor
                cpu_cuda_states = []
                for idx, s in enumerate(cuda_states_raw):
                    if isinstance(s, torch.Tensor):
                        cpu_cuda_states.append(s.to(device="cpu", dtype=torch.uint8))
                    elif isinstance(s, (bytes, bytearray)):
                        cpu_cuda_states.append(torch.frombuffer(s, dtype=torch.uint8).clone())
                    elif isinstance(s, (list, tuple)):
                        cpu_cuda_states.append(torch.tensor(s, dtype=torch.uint8, device="cpu"))
                    else:
                        raise TypeError(f"Unsupported CUDA device {idx} RNG state representation: {type(s)}")

                num_saved = len(cpu_cuda_states)
                num_available = torch.cuda.device_count()

                if num_saved == num_available:
                    torch.cuda.set_rng_state_all(cpu_cuda_states)
                else:
                    for dev_idx in range(min(num_saved, num_available)):
                        torch.cuda.set_rng_state(cpu_cuda_states[dev_idx], device=dev_idx)
                    if num_saved > num_available:
                        print(f"  [RNG Warning] Checkpoint had CUDA RNG states for {num_saved} device(s), "
                              f"but only {num_available} device(s) are available. Restored {num_available} device(s).")
                restored.append(f"CUDA ({min(num_saved, num_available)} device(s))")
            except Exception as e:
                msg = f"Could not restore CUDA RNG state: {e}"
                errors.append(msg)
                print(f"  [RNG Error] {msg}")
        else:
            print("  [RNG Info] CUDA is not available in current environment; skipping CUDA RNG state restoration.")

    # 3. NumPy RNG State
    if "numpy" in rng_dict and rng_dict["numpy"] is not None:
        try:
            np_st = rng_dict["numpy"]
            if isinstance(np_st, dict) and "keys" in np_st:
                keys_arr = np.array(np_st["keys"], dtype=np.uint32)
                full_tuple = (
                    str(np_st.get("algo", "MT19937")),
                    keys_arr,
                    int(np_st.get("pos", 624)),
                    int(np_st.get("has_gauss", 0)),
                    float(np_st.get("cached_gaussian", 0.0))
                )
                np.random.set_state(full_tuple)
            elif isinstance(np_st, tuple) and len(np_st) == 5:
                # Legacy tuple support (when loaded with weights_only=False)
                np.random.set_state(np_st)
            else:
                raise TypeError(f"Unrecognized NumPy RNG format: {type(np_st)}")
            restored.append("NumPy")
        except Exception as e:
            msg = f"Could not restore NumPy RNG state: {e}"
            errors.append(msg)
            print(f"  [RNG Error] {msg}")
    else:
        msg = "NumPy RNG state ('numpy') missing or None in rng_dict."
        errors.append(msg)
        print(f"  [RNG Error] {msg}")

    # 4. Python standard library RNG State
    if "python" in rng_dict and rng_dict["python"] is not None:
        try:
            py_st = rng_dict["python"]
            if isinstance(py_st, list):
                py_st = tuple(tuple(x) if isinstance(x, list) else x for x in py_st)
            random.setstate(py_st)
            restored.append("Python")
        except Exception as e:
            msg = f"Could not restore Python standard library RNG state: {e}"
            errors.append(msg)
            print(f"  [RNG Error] {msg}")
    else:
        msg = "Python random state ('python') missing or None in rng_dict."
        errors.append(msg)
        print(f"  [RNG Error] {msg}")

    if errors and strict:
        raise RuntimeError(
            f"RNG state restoration failed with {len(errors)} error(s):\n  " + "\n  ".join(errors)
        )

    return restored


def load_checkpoint_safely(model, ckpt_path, device="cpu", weights_only=True):
    """
    Safely loads model weights from a specified checkpoint file.
    Enforces strict key presence and exact tensor shape verification.
    Never modifies the source checkpoint file.
    Defaults strictly to weights_only=True for safe deserialization.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    print(f"\n[Checkpoint Loader] Inspecting checkpoint at: {ckpt_path} (weights_only={weights_only})")
    if not weights_only:
        print("  [SECURITY WARNING] Loading checkpoint with weights_only=False! "
              "Only load checkpoints from trusted sources.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=weights_only)

    # Extract state dict
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and any("weight" in k for k in ckpt.keys()):
        state_dict = ckpt
    else:
        raise ValueError(
            f"Unrecognized checkpoint format at '{ckpt_path}'. "
            f"Expected dictionary with 'model_state_dict' or state dict keys, found keys: {list(ckpt.keys())[:10]}"
        )

    model_state = model.state_dict()
    model_keys = set(model_state.keys())
    ckpt_keys = set(state_dict.keys())

    missing_keys = model_keys - ckpt_keys
    unexpected_keys = ckpt_keys - model_keys

    if missing_keys:
        raise KeyError(
            f"Checkpoint is missing {len(missing_keys)} required model keys: {sorted(list(missing_keys))[:5]}..."
        )
    if unexpected_keys:
        raise KeyError(
            f"Checkpoint contains {len(unexpected_keys)} unexpected keys: {sorted(list(unexpected_keys))[:5]}..."
        )

    # Check tensor shapes
    shape_mismatches = []
    for k in model_keys:
        expected_shape = model_state[k].shape
        actual_shape = state_dict[k].shape
        if expected_shape != actual_shape:
            shape_mismatches.append(f"Key '{k}': expected shape {expected_shape}, found shape {actual_shape}")

    if shape_mismatches:
        raise ValueError(
            f"Checkpoint shape mismatch encountered ({len(shape_mismatches)} tensors):\n" +
            "\n".join(shape_mismatches[:10])
        )

    model.load_state_dict(state_dict, strict=True)
    print(f"  [Checkpoint Loader] Successfully loaded all {len(model_keys)} layer weights with exact key and shape match.")
    return model


def resume_training_state(model, optimizer, resume_path, device, target_lr=None, weights_only=True):
    """
    Safely restores training state from an existing run checkpoint.
    Restores model weights, optimizer state, RNG states, and training progress metrics.
    Defaults strictly to weights_only=True for safe deserialization.
    """
    if not os.path.exists(resume_path):
        raise FileNotFoundError(f"Resume checkpoint file not found: {resume_path}")

    print(f"\n[Resume] Loading training state from: {resume_path} (weights_only={weights_only})")
    if not weights_only:
        print("  [SECURITY WARNING] Resuming checkpoint with weights_only=False! "
              "Only load checkpoints from trusted sources.")
    res_ckpt = torch.load(resume_path, map_location=device, weights_only=weights_only)

    if "model_state_dict" not in res_ckpt or "optimizer_state_dict" not in res_ckpt:
        raise ValueError(f"Resume checkpoint at '{resume_path}' lacks 'model_state_dict' or 'optimizer_state_dict'.")

    model.load_state_dict(res_ckpt["model_state_dict"], strict=True)
    optimizer.load_state_dict(res_ckpt["optimizer_state_dict"])

    start_epoch = res_ckpt["epoch"] + 1
    best_val_mae_bone = res_ckpt.get("best_val_mae_bone", float("inf"))
    best_val_loss_composite = res_ckpt.get("best_val_loss_composite", float("inf"))
    patience_counter = res_ckpt.get("patience_counter", 0)
    history_records = res_ckpt.get("history", [])
    patient_breakdown_records = res_ckpt.get("patient_history", [])

    # Restore RNG states safely if available
    if "rng_state" in res_ckpt and res_ckpt["rng_state"] is not None:
        restored = restore_rng_state(res_ckpt["rng_state"], strict=True)
        print(f"  [Resume] Restored deterministic RNG states: {', '.join(restored)}.")
    else:
        print("  [Resume Info] No 'rng_state' found in checkpoint; continuing with active RNG states.")

    if target_lr is not None:
        for param_group in optimizer.param_groups:
            param_group["lr"] = target_lr
        print(f"  [Resume Safeguard] Reset active optimizer parameter groups to target LR: {target_lr:.7f}")

    print(f"  [Resume] Successfully resumed at epoch {start_epoch}. "
          f"Best Val Bone MAE: {best_val_mae_bone:.2f} HU, Best Val Loss: {best_val_loss_composite:.4f}, "
          f"Patience counter: {patience_counter}")

    return start_epoch, best_val_mae_bone, best_val_loss_composite, patience_counter, history_records, patient_breakdown_records


def setup_run_directory(base_out_dir, run_prefix, resume_path=None, explicit_run_dir=None):
    """
    Sets up the run directory structure. Prevents accidental overwrites.
    """
    if explicit_run_dir:
        run_dir = explicit_run_dir
        if os.path.exists(run_dir) and not resume_path:
            existing_artifacts = [
                f for f in os.listdir(run_dir)
                if f.endswith(".pt") or f.endswith(".csv") or f == "checkpoints"
            ]
            if existing_artifacts:
                raise FileExistsError(
                    f"Target run directory '{run_dir}' already exists and contains artifacts: {existing_artifacts}. "
                    f"To prevent overwriting prior experimental data, choose a different directory or pass --resume."
                )
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(base_out_dir, f"{run_prefix}_{timestamp}")
        counter = 1
        base_name = run_dir
        while os.path.exists(run_dir):
            run_dir = f"{base_name}_{counter}"
            counter += 1

    ckpt_dir = os.path.join(run_dir, "checkpoints")
    vis_dir = os.path.join(run_dir, "visualizations")
    log_dir = os.path.join(run_dir, "logs")

    for d in (run_dir, ckpt_dir, vis_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    return run_dir, ckpt_dir, vis_dir, log_dir


def select_fixed_validation_samples(val_dataset, num_samples=4):
    """
    Selects fixed validation samples deterministically across diverse patients
    to provide consistent multi-panel visual comparisons across epochs.
    """
    n_total = len(val_dataset)
    if n_total == 0:
        return []

    # Pick indices spaced evenly across the validation dataset
    indices = [int(i * n_total / num_samples) for i in range(num_samples)]
    samples = [val_dataset[idx] for idx in indices]
    return samples


def save_visual_validation_panel(model, fixed_samples, epoch, out_dir, device):
    """
    Renders 6-column comparison panels for fixed validation slices:
    [T2 MRI (Center) | GT CT | Synthetic CT | GT Bone Mask | Pred Bone Mask | Error Map |HU|]
    """
    if not fixed_samples:
        return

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

            # Invert to true HU: norm * 1250 + 250
            gt_hu = norm_to_hu(gt_ct).squeeze().cpu().numpy()
            pred_hu = norm_to_hu(pred_ct).squeeze().cpu().numpy()
            diff_hu = np.abs(pred_hu - gt_hu)

            # Center slice MRI
            mri_center = mri_5ch[0, 2].cpu().numpy()
            gt_mask_np = gt_mask.squeeze().cpu().numpy()
            pred_prob_np = pred_prob.squeeze().cpu().numpy()

            pid = sample["patient_id"]
            sl_idx = sample["slice_idx"]
            center = sample.get("center", "")

            # Col 0: T2 MRI Center
            axs[i, 0].imshow(mri_center, cmap="gray", vmin=-1.0, vmax=1.0)
            axs[i, 0].set_title(f"T2 MRI (z)\n{pid} (Ctr {center}) sl_{sl_idx:03d}")
            axs[i, 0].axis("off")

            # Col 1: GT CT
            axs[i, 1].imshow(gt_hu, cmap="gray", vmin=-160, vmax=240)
            axs[i, 1].set_title("Ground-Truth CT (HU)\n[-160, 240]")
            axs[i, 1].axis("off")

            # Col 2: Synthetic CT
            axs[i, 2].imshow(pred_hu, cmap="gray", vmin=-160, vmax=240)
            axs[i, 2].set_title(f"Synthetic CT (Ep {epoch})\n[-160, 240]")
            axs[i, 2].axis("off")

            # Col 3: GT Bone Mask Pseudo-label (CT >= 200 HU)
            axs[i, 3].imshow(gt_mask_np, cmap="bone", vmin=0, vmax=1)
            axs[i, 3].set_title("GT Bone Mask\n(Pseudo: CT >= 200 HU)")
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
    Evaluates the model across the validation loader.
    Computes both:
    1. Pooled micro-average metrics across all validation pixels/slices.
    2. Per-patient metrics and macro-average across validation patients.
    
    Bone metrics are explicitly derived from the CT >= 200 HU threshold pseudo-label.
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
            cases = batch["patient_id"] if isinstance(batch["patient_id"], list) else [batch["patient_id"]]

            out = model(mri_5ch)
            pred_ct = out["ct"]
            bone_logits = out["bone_logits"]
            bone_prob = out["bone_prob"]

            # Multi-task loss computation
            _, l_dict = criterion(pred_ct, real_ct, bone_logits, bone_prob, bone_mask)
            val_loss_total += l_dict["loss_total"]
            val_loss_global += l_dict["loss_global_ct"]
            val_loss_bone += l_dict["loss_bone_ct"]
            val_loss_seg += l_dict["loss_seg"]

            # Scaled HU Metrics
            pred_hu = norm_to_hu(pred_ct)
            real_hu = norm_to_hu(real_ct)
            abs_diff_hu = torch.abs(pred_hu - real_hu)

            # Global MAE
            total_global_ae_hu += abs_diff_hu.sum().item()
            total_global_pixels += abs_diff_hu.numel()

            # Bone MAE (Evaluated strictly on voxels where GT bone pseudo-mask is active)
            bone_active = bone_mask > 0.5
            n_bone = bone_active.sum().item()
            if n_bone > 0:
                total_bone_ae_hu += abs_diff_hu[bone_active].sum().item()
                total_bone_pixels += n_bone

            # Bone Dice (evaluated at probability threshold 0.5 against CT >= 200 HU pseudo-label)
            pred_bin = bone_prob >= 0.5
            gt_bin = bone_mask >= 0.5
            total_dice_intersection += (2.0 * (pred_bin & gt_bin).sum().item())
            total_dice_cardinality += (pred_bin.sum().item() + gt_bin.sum().item())

            # Accumulate per-patient
            for b_idx in range(len(cases)):
                pid = str(cases[b_idx])
                if pid not in patient_accum:
                    patient_accum[pid] = {
                        "global_ae": 0.0, "global_pix": 0,
                        "bone_ae": 0.0, "bone_pix": 0,
                        "dice_inter": 0.0, "dice_card": 0.0,
                        "slice_count": 0
                    }
                p_diff = abs_diff_hu[b_idx:b_idx+1]
                p_b_act = bone_active[b_idx:b_idx+1]
                p_pred_b = pred_bin[b_idx:b_idx+1]
                p_gt_b = gt_bin[b_idx:b_idx+1]

                patient_accum[pid]["global_ae"] += p_diff.sum().item()
                patient_accum[pid]["global_pix"] += p_diff.numel()
                n_b = p_b_act.sum().item()
                if n_b > 0:
                    patient_accum[pid]["bone_ae"] += p_diff[p_b_act].sum().item()
                    patient_accum[pid]["bone_pix"] += n_b
                patient_accum[pid]["dice_inter"] += 2.0 * (p_pred_b & p_gt_b).sum().item()
                patient_accum[pid]["dice_card"] += (p_pred_b.sum().item() + p_gt_b.sum().item())
                patient_accum[pid]["slice_count"] += 1

    n_batches = max(1, len(val_loader))

    # 1. Micro-average metrics (pooled across all validation pixels/slices)
    micro_val_mae_bone = total_bone_ae_hu / max(1, total_bone_pixels)
    micro_val_mae_global = total_global_ae_hu / max(1, total_global_pixels)
    micro_val_dice_bone = (total_dice_intersection + 1e-6) / (total_dice_cardinality + 1e-6)

    # 2. Per-patient breakdown
    patient_breakdown = {}
    for pid, acc in patient_accum.items():
        patient_breakdown[pid] = {
            "patient_id": pid,
            "slice_count": acc["slice_count"],
            "mae_global_hu": acc["global_ae"] / max(1, acc["global_pix"]),
            "mae_bone_pseudo_hu": acc["bone_ae"] / max(1, acc["bone_pix"]),
            "dice_bone_pseudo": (acc["dice_inter"] + 1e-6) / (acc["dice_card"] + 1e-6)
        }

    # 3. Macro-average metrics across patients
    p_bone_maes = [p["mae_bone_pseudo_hu"] for p in patient_breakdown.values()]
    p_global_maes = [p["mae_global_hu"] for p in patient_breakdown.values()]
    p_dices = [p["dice_bone_pseudo"] for p in patient_breakdown.values()]

    val_metrics = {
        "val_loss_total": val_loss_total / n_batches,
        "val_loss_global": val_loss_global / n_batches,
        "val_loss_bone": val_loss_bone / n_batches,
        "val_loss_seg": val_loss_seg / n_batches,
        # Micro-average pooled metrics
        "val_mae_global_hu": micro_val_mae_global,
        "val_mae_bone_hu": micro_val_mae_bone,               # Primary checkpoint selection key
        "val_mae_bone_pseudo_hu": micro_val_mae_bone,        # Explicit pseudo-label nomenclature
        "val_dice_bone_pseudo": micro_val_dice_bone,
        # Macro-average patient-level metrics
        "val_macro_patient_mae_bone_hu_mean": float(np.mean(p_bone_maes)) if p_bone_maes else 0.0,
        "val_macro_patient_mae_bone_hu_std": float(np.std(p_bone_maes)) if p_bone_maes else 0.0,
        "val_macro_patient_mae_global_hu_mean": float(np.mean(p_global_maes)) if p_global_maes else 0.0,
        "val_macro_patient_mae_global_hu_std": float(np.std(p_global_maes)) if p_global_maes else 0.0,
        "val_macro_patient_dice_bone_mean": float(np.mean(p_dices)) if p_dices else 0.0,
        "val_macro_patient_dice_bone_std": float(np.std(p_dices)) if p_dices else 0.0,
        "num_val_patients": len(patient_breakdown)
    }

    model.train()
    return val_metrics, patient_breakdown


def train(args):
    """
    Main training execution function.
    """
    total_start_time = time.time()
    set_reproducible_seed(args.seed)

    # Compute Device Setup
    device_str = args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device '{device_str}' requested, but torch.cuda.is_available() is False!")
    device = torch.device(device_str)

    print("\n" + "=" * 90)
    print("=== SynthRAD2023 Task 1 (Pelvis) 2.5D Dual-Head Pretraining Runner ===")
    print("=" * 90)
    print(f"[Environment] Compute Device: {device}")
    if device.type == "cuda":
        dev_idx = device.index if device.index is not None else 0
        print(f"  GPU Device: {torch.cuda.get_device_name(dev_idx)}")
        print(f"  Total VRAM: {torch.cuda.get_device_properties(dev_idx).total_memory / (1024**2):.1f} MiB")

    # Path Resolution
    project_root = args.project_root if args.project_root else DEFAULT_PROJECT_ROOT
    if not os.path.isabs(args.dataset_root):
        dataset_root = os.path.join(project_root, args.dataset_root)
    else:
        dataset_root = args.dataset_root

    if not os.path.isabs(args.manifest_csv):
        manifest_csv = os.path.join(project_root, args.manifest_csv)
    else:
        manifest_csv = args.manifest_csv

    if not os.path.isabs(args.out_dir):
        out_dir = os.path.join(project_root, args.out_dir)
    else:
        out_dir = args.out_dir

    # In-place resume directory resolution
    if args.resume and getattr(args, "resume_in_place", False) and not getattr(args, "explicit_run_dir", ""):
        ckpt_parent = os.path.dirname(os.path.abspath(args.resume))
        if os.path.basename(ckpt_parent) == "checkpoints":
            args.explicit_run_dir = os.path.dirname(ckpt_parent)
        else:
            args.explicit_run_dir = ckpt_parent
        print(f"  [Resume In-Place] Reusing original run directory: {args.explicit_run_dir}")

    # Run Directory Setup with Collision Protection
    run_dir, ckpt_dir, vis_dir, log_dir = setup_run_directory(
        base_out_dir=out_dir,
        run_prefix=args.run_prefix,
        resume_path=args.resume,
        explicit_run_dir=args.explicit_run_dir if hasattr(args, "explicit_run_dir") else None
    )
    print(f"\n[Run Setup] Output Directory: {run_dir}")
    print(f"  Checkpoints:    {ckpt_dir}")
    print(f"  Visualizations: {vis_dir}")
    print(f"  Logs:           {log_dir}")

    # Save Run Configuration
    config_dict = vars(args)
    config_dict["resolved_paths"] = {
        "project_root": project_root,
        "dataset_root": dataset_root,
        "manifest_csv": manifest_csv,
        "run_dir": run_dir
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    use_usable_only = not args.no_usable_only if getattr(args, "no_usable_only", False) else args.usable_only
    if args.selection_metric == "composite":
        args.selection_metric = "composite_loss"

    # Initialize Datasets using SynthRad2p5dDataset
    print("\n[Data Loading] Initializing SynthRAD 2.5D Datasets...")
    train_dataset = SynthRad2p5dDataset(
        manifest_csv=manifest_csv,
        data_root=dataset_root,
        split="train",
        bone_threshold_hu=args.bone_threshold_hu,
        usable_only=use_usable_only
    )
    val_dataset = SynthRad2p5dDataset(
        manifest_csv=manifest_csv,
        data_root=dataset_root,
        split="val",
        bone_threshold_hu=args.bone_threshold_hu,
        usable_only=use_usable_only
    )

    print(f"  Train: {len(train_dataset)} usable slices across 144 patients.")
    print(f"  Val:   {len(val_dataset)} usable slices across 36 patients.")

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

    # Select deterministic fixed validation samples for panel visualization
    fixed_val_samples = select_fixed_validation_samples(val_dataset, num_samples=4)

    # Instantiate Model
    print(f"\n[Model] Instantiating DualHeadUnet25D (in_channels=5, ngf={args.ngf})...")
    model = DualHeadUnet25D(in_channels=5, ngf=args.ngf).to(device)

    # Model Initialization Control
    weights_only = not getattr(args, "allow_unsafe_checkpoint_loading", False)
    if args.init_mode == "scratch":
        init_weights(model, init_type="normal", init_gain=0.02)
        print("  [Initialization] Fresh model initialized from scratch (Gaussian normal mean=0.0, std=0.02).")
    elif args.init_mode == "checkpoint":
        if not args.checkpoint_path:
            raise ValueError("--init_mode checkpoint specified but --checkpoint_path was not provided.")
        model = load_checkpoint_safely(model, args.checkpoint_path, device=device, weights_only=weights_only)
    else:
        raise ValueError(f"Unsupported init_mode: {args.init_mode}. Must be 'scratch' or 'checkpoint'.")

    # Optimizer & Multi-Task Loss
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    criterion = DualHeadLoss(lambda_bone=args.lambda_bone, lambda_seg=args.lambda_seg)

    # Resume Tracking
    start_epoch = 1
    best_val_mae_bone = float("inf")
    best_val_loss_composite = float("inf")
    patience_counter = 0
    history_records = []
    patient_breakdown_records = []

    if args.resume:
        start_epoch, best_val_mae_bone, best_val_loss_composite, patience_counter, history_records, patient_breakdown_records = resume_training_state(
            model=model,
            optimizer=optimizer,
            resume_path=args.resume,
            device=device,
            target_lr=args.lr,
            weights_only=weights_only
        )
        if start_epoch > args.num_epochs:
            print(f"\n[Done] Training already completed all {args.num_epochs} epochs (current checkpoint is at epoch {start_epoch - 1}). Nothing to train.")
            return

    # Save visual panel of initial state (epoch 0)
    save_visual_validation_panel(model, fixed_val_samples, 0, vis_dir, device)

    print(f"\n[Training] Beginning pretraining execution: Epochs {start_epoch} -> {args.num_epochs}...")
    print(f"  Batch size: {args.batch_size} | Base LR: {args.lr} | Lambda Bone: {args.lambda_bone} | Lambda Seg: {args.lambda_seg}")
    print(f"  Checkpoint Selection Metric: {args.selection_metric.upper()} (Tracking Best Bone MAE & Best Composite Loss)")
    print("-" * 120)

    ckpt_state = {}

    try:
        for epoch in range(start_epoch, args.num_epochs + 1):
            epoch_start = time.time()
            model.train()

            # Dynamic Learning Rate Schedule: Linear decay across second half if enabled
            if args.lr_decay and (not getattr(args, "no_lr_decay", False)) and epoch > (args.num_epochs // 2):
                decay_fraction = (epoch - args.num_epochs // 2) / (args.num_epochs - args.num_epochs // 2)
                curr_lr = max(1e-7, args.lr * (1.0 - decay_fraction))
                for param_group in optimizer.param_groups:
                    param_group["lr"] = curr_lr
            else:
                curr_lr = args.lr
                for param_group in optimizer.param_groups:
                    param_group["lr"] = curr_lr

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

            # Progress Logging
            print(
                f"Epoch [{epoch:03d}/{args.num_epochs:03d}] ({epoch_time:.1f}s) | "
                f"Train L_tot: {train_total:.4f} (Bone: {train_bone:.4f}, Seg: {train_seg:.4f}) | "
                f"Val Bone MAE: {val_metrics['val_mae_bone_hu']:.1f} HU | "
                f"Val Global MAE: {val_metrics['val_mae_global_hu']:.1f} HU | "
                f"Bone Dice: {val_metrics['val_dice_bone_pseudo']:.3f} | "
                f"Patient Macro Bone MAE: {val_metrics['val_macro_patient_mae_bone_hu_mean']:.1f}±{val_metrics['val_macro_patient_mae_bone_hu_std']:.1f} HU | "
                f"VRAM: {vram_mb:.0f} MB"
            )

            # Record history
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
                "val_mae_bone_pseudo_hu": round(val_metrics["val_mae_bone_pseudo_hu"], 2),
                "val_dice_bone_pseudo": round(val_metrics["val_dice_bone_pseudo"], 4),
                "val_macro_patient_mae_bone_hu_mean": round(val_metrics["val_macro_patient_mae_bone_hu_mean"], 2),
                "val_macro_patient_mae_bone_hu_std": round(val_metrics["val_macro_patient_mae_bone_hu_std"], 2),
                "val_macro_patient_mae_global_hu_mean": round(val_metrics["val_macro_patient_mae_global_hu_mean"], 2),
                "val_macro_patient_mae_global_hu_std": round(val_metrics["val_macro_patient_mae_global_hu_std"], 2),
                "val_macro_patient_dice_bone_mean": round(val_metrics["val_macro_patient_dice_bone_mean"], 4),
                "val_macro_patient_dice_bone_std": round(val_metrics["val_macro_patient_dice_bone_std"], 4),
                "lr": round(curr_lr, 7),
                "epoch_time_sec": round(epoch_time, 2),
                "vram_alloc_mb": round(vram_mb, 1)
            }
            history_records.append(record)
            pd.DataFrame(history_records).to_csv(os.path.join(log_dir, "training_history.csv"), index=False)

            # Record per-patient validation breakdown
            for pid, p_met in patient_breakdown.items():
                patient_breakdown_records.append({
                    "epoch": epoch,
                    "patient_id": pid,
                    "slice_count": p_met["slice_count"],
                    "mae_global_hu": round(p_met["mae_global_hu"], 2),
                    "mae_bone_pseudo_hu": round(p_met["mae_bone_pseudo_hu"], 2),
                    "dice_bone_pseudo": round(p_met["dice_bone_pseudo"], 4)
                })
            pd.DataFrame(patient_breakdown_records).to_csv(os.path.join(log_dir, "val_patient_breakdown.csv"), index=False)

            # Checkpoint payload
            ckpt_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "rng_state": serialize_rng_state(),
                "patience_counter": patience_counter,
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

            # Save milestone checkpoints
            save_interval = getattr(args, "save_interval", 0)
            is_milestone = (save_interval > 0 and epoch % save_interval == 0) or (epoch == args.num_epochs)
            if getattr(args, "save_every_epoch", False) or is_milestone:
                epoch_ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}_checkpoint.pt")
                torch.save(ckpt_state, epoch_ckpt_path)
                print(f"  [Safeguard] Saved independent milestone checkpoint: {epoch_ckpt_path}")

            improved_bone = False
            improved_composite = False

            # 2. Track & save Best Bone MAE Checkpoint
            if val_metrics["val_mae_bone_hu"] < best_val_mae_bone:
                improvement = best_val_mae_bone - val_metrics["val_mae_bone_hu"]
                best_val_mae_bone = val_metrics["val_mae_bone_hu"]
                ckpt_state["best_val_mae_bone"] = best_val_mae_bone
                torch.save(ckpt_state, os.path.join(ckpt_dir, "best_val_checkpoint_bone_mae.pt"))
                torch.save(ckpt_state, os.path.join(ckpt_dir, "best_val_checkpoint.pt"))
                print(f"  >>> [BEST BONE MAE] Checkpoint Saved! Val Bone MAE improved by {improvement:.2f} HU -> {best_val_mae_bone:.2f} HU")
                improved_bone = True

            # 3. Track & save Best Composite Loss Checkpoint
            if val_metrics["val_loss_total"] < best_val_loss_composite:
                imp_comp = best_val_loss_composite - val_metrics["val_loss_total"]
                best_val_loss_composite = val_metrics["val_loss_total"]
                ckpt_state["best_val_loss_composite"] = best_val_loss_composite
                torch.save(ckpt_state, os.path.join(ckpt_dir, "best_val_checkpoint_composite.pt"))
                print(f"  >>> [BEST COMPOSITE LOSS] Checkpoint Saved! Val Loss improved by {imp_comp:.4f} -> {best_val_loss_composite:.4f}")
                improved_composite = True

            # Early stopping tracking
            if args.selection_metric == "bone_mae":
                patience_counter = 0 if improved_bone else (patience_counter + 1)
            else:
                patience_counter = 0 if improved_composite else (patience_counter + 1)

            # Periodic Visualizations
            if epoch % args.vis_interval == 0:
                save_visual_validation_panel(model, fixed_val_samples, epoch, vis_dir, device)

            # Early stopping trigger
            if patience_counter >= args.early_stopping_patience:
                print(f"\n[Early Stopping] No improvement in metric '{args.selection_metric}' for {args.early_stopping_patience} epochs. Stopping.")
                break

    except KeyboardInterrupt:
        print("\n[Interrupted] Training interrupted by user. Saving emergency checkpoint...")
        emergency_state = {
            "epoch": epoch if 'epoch' in locals() else start_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": serialize_rng_state(),
            "patience_counter": patience_counter if 'patience_counter' in locals() else 0,
            "best_val_mae_bone": best_val_mae_bone,
            "best_val_loss_composite": best_val_loss_composite,
            "history": history_records,
            "patient_history": patient_breakdown_records,
            "config": config_dict
        }
        torch.save(emergency_state, os.path.join(ckpt_dir, "interrupted_checkpoint.pt"))
        print(f"  Saved emergency checkpoint to: {os.path.join(ckpt_dir, 'interrupted_checkpoint.pt')}")

    total_time = time.time() - total_start_time
    print(f"\n[Done] Training session completed in {total_time/60:.1f} minutes.")
    print(f"  Best Validation Bone MAE:       {best_val_mae_bone:.2f} HU")
    print(f"  Best Composite Validation Loss: {best_val_loss_composite:.4f}")
    print(f"  Checkpoints stored at:          {ckpt_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Dedicated Stage A Pretraining Runner for SynthRAD2023 Task 1 (Pelvis) 2.5D Dual-Head U-Net",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # Paths
    parser.add_argument("--project_root", type=str, default="", help="Project root directory (defaults to parent of scripts/)")
    parser.add_argument("--dataset_root", type=str, default="outputs/synthrad_preprocessed_v1", help="Preprocessed dataset root")
    parser.add_argument("--manifest_csv", type=str, default="outputs/synthrad_preprocessed_v1/synthrad_slice_manifest.csv", help="Slice manifest CSV")
    parser.add_argument("--out_dir", type=str, default="outputs/experiments/synthrad_pretraining", help="Output directory for experiment runs")
    parser.add_argument("--run_prefix", type=str, default="synthrad_stage_a_pretrain", help="Prefix for run subdirectory")
    parser.add_argument("--explicit_run_dir", type=str, default="", help="Explicit directory for run (optional)")

    # Training Hyperparameters
    parser.add_argument("--num_epochs", type=int, default=50, help="Total training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per step")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial Adam learning rate")
    parser.add_argument("--lr_decay", action="store_true", default=True, help="Enable linear learning rate decay in the second half of training")
    parser.add_argument("--no_lr_decay", action="store_true", default=False, help="Disable learning rate decay (maintain constant LR)")
    parser.add_argument("--ngf", type=int, default=64, choices=[32, 48, 64], help="Base channel capacity of DualHeadUnet25D")
    parser.add_argument("--lambda_bone", type=float, default=3.0, help="Weight for area-normalized bone L1 loss")
    parser.add_argument("--lambda_seg", type=float, default=1.0, help="Weight for BCE + Soft Dice bone segmentation loss")

    # Initialization and Checkpoints
    parser.add_argument("--init_mode", type=str, default="scratch", choices=["scratch", "checkpoint"], help="Initialization choice: 'scratch' (Gaussian normal) or 'checkpoint'")
    parser.add_argument("--checkpoint_path", type=str, default="", help="Path to checkpoint file if --init_mode checkpoint")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint file to resume an interrupted training session")
    parser.add_argument("--resume_in_place", action="store_true", default=False, help="When resuming, continue writing checkpoints and logs into the existing run directory of the checkpoint instead of creating a new timestamped folder")
    parser.add_argument("--allow_unsafe_checkpoint_loading", action="store_true", default=False, help="Explicit opt-in: Allow torch.load(weights_only=False) when loading legacy checkpoints. WARNING: Only use with trusted checkpoint files!")

    # Validation & Selection
    parser.add_argument("--selection_metric", type=str, default="bone_mae", choices=["bone_mae", "composite_loss", "composite"], help="Validation metric used to track best checkpoint ('bone_mae' or 'composite_loss' / 'composite')")
    parser.add_argument("--bone_threshold_hu", type=float, default=200.0, help="Threshold in HU for pseudo-label bone target mask")
    parser.add_argument("--usable_only", action="store_true", default=True, help="Filter slices by usable_for_training == True")
    parser.add_argument("--no_usable_only", action="store_true", default=False, help="Include all slices, including non-usable (< 5%% tissue)")
    parser.add_argument("--early_stopping_patience", type=int, default=25, help="Early stopping patience in epochs")
    parser.add_argument("--vis_interval", type=int, default=5, help="Epoch interval for rendering validation visualization panels")
    parser.add_argument("--save_interval", type=int, default=10, help="Epoch interval for saving milestone checkpoints")
    parser.add_argument("--save_every_epoch", action="store_true", default=False, help="Save independent checkpoint for every epoch")

    # Execution & Reproducibility
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader num_workers (0 for safe multithreading on Windows)")
    parser.add_argument("--device", type=str, default="", help="Device string ('cuda:0' or 'cpu'; auto-detect if blank)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
