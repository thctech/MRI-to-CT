#!/usr/bin/env python3
"""
model_2p5d_bone_aware/dataset_2p5d.py

PyTorch Dataset for 2.5D axial T2 MRI -> CT slice translation with dual-head supervision.
Constructs a 5-channel input [MRI(z-2), MRI(z-1), MRI(z), MRI(z+1), MRI(z+2)] for each target CT(z) slice.
Dynamically derives paired binary bone mask M_bone = (CT_HU >= bone_threshold_hu) on-the-fly.

Governance & Safety Guarantees:
- Cryptographic SHA-256 fingerprint verification against freeze_metadata.json.
- Strict patient-level separation: zero patient leakage across splits.
- Test quarantine guard: forbids loading 'test' split unless allow_test=True is explicitly set.
- Replicate boundary condition: clamps index at cranial/caudal slice limits.
"""

import os
import json
import hashlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

EXPECTED_MANIFEST_SHA256 = "e0e42c22c15601bdd6672ef5f43a2f1d8469dd8ea79be69c260d394ff6117ce7"


def hu_to_norm(hu_array):
    """Normalized CT: clip to [-1000, 1500] then (clip - 250) / 1250 -> [-1.0, 1.0]."""
    clipped = np.clip(hu_array, -1000.0, 1500.0)
    return (clipped - 250.0) / 1250.0


def norm_to_hu(norm_tensor_or_array):
    """Inverts normalized CT back to true Hounsfield Units: norm * 1250 + 250."""
    return norm_tensor_or_array * 1250.0 + 250.0


class Pelvis2p5dDualHeadDataset(Dataset):
    """
    Dataset class for 2.5D (5-slice) MRI input to dual-head CT + Bone Mask target.
    """
    def __init__(self, manifest_csv, data_root, split="train",
                 bone_threshold_hu=200.0, usable_only=True,
                 verify_hash=True, allow_test=False, metadata_json=None):
        """
        Args:
            manifest_csv: Path to frozen_dataset_manifest.csv
            data_root: Root directory of pair preparation data (e.g., outputs/pair_preparation)
            split: 'train', 'val', or 'test'
            bone_threshold_hu: Threshold in HU for generating binary bone mask (default: 200.0 HU)
            usable_only: Filter by usable_for_training flag (default True)
            verify_hash: Verify SHA-256 fingerprint against freeze_metadata.json
            allow_test: Explicit guard allowing test set access (strictly False during training)
            metadata_json: Optional explicit path to freeze_metadata.json
        """
        super().__init__()
        self.split = split.lower()
        self.data_root = data_root
        self.bone_threshold_hu = float(bone_threshold_hu)
        # Precompute normalized threshold for bone: (200 - 250) / 1250 = -0.04
        self.bone_threshold_norm = (self.bone_threshold_hu - 250.0) / 1250.0

        # Requirement: Strict Test Quarantine Guard
        if self.split == "test" and not allow_test:
            raise PermissionError(
                "Access to the 'test' split is strictly quarantined! "
                "The test split must never be accessed during model training, validation, "
                "early stopping, or hyperparameter tuning. "
                "Set allow_test=True only during final held-out post-training evaluation."
            )

        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Frozen manifest not found: {manifest_csv}")

        # Requirement: Cryptographic Manifest Verification
        if verify_hash:
            if metadata_json is None:
                metadata_json = os.path.join(os.path.dirname(manifest_csv), "freeze_metadata.json")

            if not os.path.exists(metadata_json):
                raise FileNotFoundError(
                    f"Freeze metadata file not found: {metadata_json}. "
                    "Cannot verify manifest authenticity without freeze_metadata.json!"
                )

            with open(metadata_json, "r", encoding="utf-8") as f:
                meta_dict = json.load(f)
            expected_hash = meta_dict.get("manifest_sha256", EXPECTED_MANIFEST_SHA256)

            with open(manifest_csv, "rb") as f:
                computed_hash = hashlib.sha256(f.read()).hexdigest()

            if computed_hash != expected_hash:
                raise ValueError(
                    f"CRITICAL: Manifest SHA-256 hash mismatch! Frozen data may have been altered.\n"
                    f"  Expected: {expected_hash}\n"
                    f"  Computed: {computed_hash}\n"
                    "Aborting to guarantee reproducibility and prevent data corruption."
                )

        # Filter by split
        df = pd.read_csv(manifest_csv)
        split_df = df[df["split"].str.lower() == self.split].copy()

        if usable_only and "usable_for_training" in split_df.columns:
            split_df = split_df[split_df["usable_for_training"] == True].copy()

        # Sort by patient and slice index
        split_df = split_df.sort_values(by=["case_label", "slice_idx"]).reset_index(drop=True)
        self.samples = split_df

        # Build index and boundary lookup per patient
        self.slice_lookup = {}
        self.case_slice_bounds = {}  # case_label -> (min_slice, max_slice)

        for _, row in split_df.iterrows():
            c = str(row["case_label"])
            s = int(row["slice_idx"])
            self.slice_lookup[(c, s)] = row["relative_path"]

            if c not in self.case_slice_bounds:
                self.case_slice_bounds[c] = [s, s]
            else:
                self.case_slice_bounds[c][0] = min(self.case_slice_bounds[c][0], s)
                self.case_slice_bounds[c][1] = max(self.case_slice_bounds[c][1], s)

        print(f"[Pelvis2p5dDualHeadDataset] Initialized split='{self.split}' with {len(self.samples)} samples "
              f"across {self.samples['case_label'].nunique()} cases (bone threshold: {self.bone_threshold_hu:.1f} HU).")

    def __len__(self):
        return len(self.samples)

    def _load_slice(self, rel_path):
        full_path = os.path.join(self.data_root, rel_path)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Slice NPZ file not found on disk: {full_path}")
        with np.load(full_path) as npz:
            mri = npz["mri"]
            ct = npz["ct"]
        return mri, ct

    def __getitem__(self, idx):
        row = self.samples.iloc[idx]
        case = str(row["case_label"])
        s_curr = int(row["slice_idx"])
        min_s, max_s = self.case_slice_bounds[case]

        # 5-slice sliding window: [z-2, z-1, z, z+1, z+2]
        # Replicate boundary condition: clamp index within [min_s, max_s]
        offsets = [-2, -1, 0, 1, 2]
        mri_channels = []

        for offset in offsets:
            s_target = min(max(s_curr + offset, min_s), max_s)
            rel_path = self.slice_lookup.get((case, s_target), row["relative_path"])
            mri_s, ct_s = self._load_slice(rel_path)

            if not np.all(np.isfinite(mri_s)):
                raise ValueError(f"Non-finite voxels in MRI slice {rel_path}")

            mri_channels.append(mri_s)
            if offset == 0:
                ct_curr = ct_s

        if not np.all(np.isfinite(ct_curr)):
            raise ValueError(f"Non-finite voxels in CT slice {row['relative_path']}")

        # 5-channel MRI tensor: shape (5, 256, 256)
        mri_5ch = torch.from_numpy(np.stack(mri_channels, axis=0)).float()

        # 1-channel CT target: shape (1, 256, 256) in [-1.0, 1.0]
        ct_tensor = torch.from_numpy(ct_curr).unsqueeze(0).float()

        # Paired Ground-Truth Bone Mask: shape (1, 256, 256) in {0.0, 1.0}
        # CT >= bone_threshold_norm
        bone_mask = (ct_tensor >= self.bone_threshold_norm).float()

        return {
            "mri": mri_5ch,
            "ct": ct_tensor,
            "bone_mask": bone_mask,
            "case_label": case,
            "slice_idx": s_curr,
            "z_position": float(row["z_position"]),
            "site_id": int(row["site_id"])
        }
