#!/usr/bin/env python3
"""
scripts/dataset_synthrad_2p5d.py

Dedicated PyTorch Dataset adapter for SynthRAD2023 Task 1 (Pelvis) 2.5D MRI-to-sCT translation.
Constructs a 5-channel axial MRI input [z-2, z-1, z, z+1, z+2] mapped to target CT [z] and Bone Mask [z].

Governance & Clinical Safety Guarantees:
- Strictly reads preprocessed data from outputs/synthrad_preprocessed_v1/.
- Strictly adheres to the 144 Train / 36 Val patient-level split (zero cross-contamination).
- Boundary handling: Clamps slice indices at cranial/caudal volume boundaries (replicate boundary condition).
- Zero cross-patient slice mixing: Target slices never sample outside the current patient's volume.
- Bone target generation: Dynamically derived on-the-fly via (CT >= bone_threshold_norm).
  CRITICAL: npz['mask'] is the patient body boundary mask; it is NEVER used as a bone target.
"""

from pathlib import Path

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Default Preprocessing Parameters (conforming to preprocessing_config.json)
CT_CLIP_MIN = -1000.0
CT_CLIP_MAX = 1500.0
CT_NORM_OFFSET = 250.0
CT_NORM_SCALE = 1250.0
DEFAULT_BONE_THRESHOLD_HU = 200.0


def hu_to_norm(hu_array, offset=CT_NORM_OFFSET, scale=CT_NORM_SCALE):
    """Normalized CT: clip to [-1000, 1500] then (clip - 250) / 1250 -> [-1.0, 1.0]."""
    clipped = np.clip(hu_array, CT_CLIP_MIN, CT_CLIP_MAX)
    return (clipped - offset) / scale


def norm_to_hu(norm_tensor_or_array, offset=CT_NORM_OFFSET, scale=CT_NORM_SCALE):
    """Inverts normalized CT back to true Hounsfield Units: norm * 1250 + 250."""
    return norm_tensor_or_array * scale + offset


class SynthRad2p5dDataset(Dataset):
    """
    Dedicated PyTorch Dataset for 2.5D (5-slice) MRI input to dual-head CT + Bone Mask target.
    Compatible with DualHeadUnet25D and DualHeadLoss.
    """
    def __init__(self,
                 manifest_csv=None,
                 data_root=None,
                 split="train",
                 bone_threshold_hu=DEFAULT_BONE_THRESHOLD_HU,
                 usable_only=True):
        """
        Args:
            manifest_csv: Path to synthrad_slice_manifest.csv
            data_root: Root directory of preprocessed dataset (contains data/train and data/val)
            split: 'train' or 'val'
            bone_threshold_hu: Threshold in HU for generating binary bone mask (default: 200.0 HU)
            usable_only: Filter by usable_for_training flag (default True)
        """
        super().__init__()
        self.split = split.lower().strip()
        if self.split not in ("train", "val"):
            raise ValueError(f"Invalid split '{self.split}'. Must be 'train' or 'val'.")

        project_root = str(Path(__file__).resolve().parents[1])
        if data_root is None:
            data_root = os.path.join(project_root, "outputs", "synthrad_preprocessed_v1")
        self.data_root = data_root

        if manifest_csv is None:
            manifest_csv = os.path.join(self.data_root, "synthrad_slice_manifest.csv")
        self.manifest_csv = manifest_csv

        if not os.path.exists(self.manifest_csv):
            raise FileNotFoundError(f"Slice manifest not found at: {self.manifest_csv}")

        self.bone_threshold_hu = float(bone_threshold_hu)
        # Precompute normalized threshold for bone: (200 - 250) / 1250 = -0.04
        self.bone_threshold_norm = (self.bone_threshold_hu - CT_NORM_OFFSET) / CT_NORM_SCALE

        # Load and filter manifest
        df = pd.read_csv(self.manifest_csv)
        split_df = df[df["split"].str.lower() == self.split].copy()

        if usable_only and "usable_for_training" in split_df.columns:
            split_df = split_df[split_df["usable_for_training"] == True].copy()

        # Sort deterministically by patient and slice index
        split_df = split_df.sort_values(by=["patient_id", "slice_idx"]).reset_index(drop=True)
        self.samples = split_df

        # Build fast slice path lookup and patient boundary dictionary
        # lookup: (patient_id, slice_idx) -> relative_path
        self.slice_lookup = {}
        self.patient_bounds = {}  # patient_id -> (min_slice, max_slice)

        for _, row in self.samples.iterrows():
            pid = str(row["patient_id"])
            s = int(row["slice_idx"])
            self.slice_lookup[(pid, s)] = row["relative_path"]

            if pid not in self.patient_bounds:
                self.patient_bounds[pid] = [int(row["min_slice"]), int(row["max_slice"])]

        print(f"[SynthRad2p5dDataset] Initialized split='{self.split}' with {len(self.samples)} samples "
              f"across {self.samples['patient_id'].nunique()} patients (bone threshold: {self.bone_threshold_hu:.1f} HU, norm: {self.bone_threshold_norm:.4f}).")

    def __len__(self):
        return len(self.samples)

    def _load_slice_npz(self, rel_path):
        full_path = os.path.join(self.data_root, rel_path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Slice NPZ not found on disk: {full_path}")
        with np.load(full_path) as npz:
            mri = npz["mri"]
            ct = npz["ct"]
            mask = npz["mask"]
        return mri, ct, mask

    def __getitem__(self, idx):
        row = self.samples.iloc[idx]
        pid = str(row["patient_id"])
        s_curr = int(row["slice_idx"])
        min_s, max_s = self.patient_bounds[pid]

        # 5-slice sliding window: [z-2, z-1, z, z+1, z+2]
        # Replicate boundary condition: clamp index within [min_s, max_s] for this patient
        offsets = [-2, -1, 0, 1, 2]
        mri_channels = []
        ct_curr = None
        mask_curr = None

        for offset in offsets:
            s_target = min(max(s_curr + offset, min_s), max_s)
            rel_path = self.slice_lookup.get((pid, s_target))
            if rel_path is None:
                # Direct fallback if specific edge slice was marked non-usable
                rel_path = os.path.join("data", self.split, f"{pid}_slice_{s_target:03d}.npz").replace("\\", "/")

            mri_s, ct_s, mask_s = self._load_slice_npz(rel_path)

            if not np.all(np.isfinite(mri_s)):
                raise ValueError(f"Non-finite voxels in MRI slice {rel_path}")

            mri_channels.append(mri_s)
            if offset == 0:
                ct_curr = ct_s
                mask_curr = mask_s

        if not np.all(np.isfinite(ct_curr)):
            raise ValueError(f"Non-finite voxels in CT slice {row['relative_path']}")

        # 5-channel MRI tensor: shape (5, 256, 256) in [-1.0, 1.0]
        mri_5ch = torch.from_numpy(np.stack(mri_channels, axis=0)).float()

        # 1-channel CT target: shape (1, 256, 256) in [-1.0, 1.0]
        ct_tensor = torch.from_numpy(ct_curr).unsqueeze(0).float()

        # 1-channel Body Mask: shape (1, 256, 256) in {0.0, 1.0}
        body_mask = torch.from_numpy(mask_curr).unsqueeze(0).float()

        # Paired Ground-Truth Bone Mask: shape (1, 256, 256) in {0.0, 1.0}
        # Explicitly derived on-the-fly from ground-truth CT attenuation: CT >= bone_threshold_norm
        bone_mask = (ct_tensor >= self.bone_threshold_norm).float()

        return {
            "mri": mri_5ch,
            "ct": ct_tensor,
            "bone_mask": bone_mask,
            "body_mask": body_mask,
            "case_label": pid,
            "patient_id": pid,
            "slice_idx": s_curr,
            "center": str(row["center"]),
            "split": self.split,
            "has_implant": bool(row["has_implant"]),
            "clinical_cohort": str(row["clinical_cohort"])
        }
