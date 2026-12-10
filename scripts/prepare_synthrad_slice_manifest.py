#!/usr/bin/env python3
"""
scripts/prepare_synthrad_slice_manifest.py

Generates a verified, slice-level manifest for the SynthRAD2023 preprocessed dataset.
Maps each 2D slice on disk to its parent patient, center, split, tissue metadata, and boundary limits.

Inputs:
- outputs/synthrad_preprocessed_v1/manifest.csv
- outputs/synthrad_preprocessed_v1/dataset_splits.csv
- outputs/synthrad_preprocessed_v1/data/{train,val}/*.npz

Outputs:
- outputs/synthrad_preprocessed_v1/synthrad_slice_manifest.csv
"""

from pathlib import Path

import os
import sys
import time
import numpy as np
import pandas as pd

ROOT_DIR = str(Path(__file__).resolve().parents[1])
PROD_ROOT = os.path.join(ROOT_DIR, "outputs", "synthrad_preprocessed_v1")
DATA_DIR = os.path.join(PROD_ROOT, "data")
PATIENT_MANIFEST_PATH = os.path.join(PROD_ROOT, "manifest.csv")
SPLIT_PATH = os.path.join(PROD_ROOT, "dataset_splits.csv")
OUTPUT_SLICE_MANIFEST_PATH = os.path.join(PROD_ROOT, "synthrad_slice_manifest.csv")


def generate_slice_manifest():
    print("==========================================================================")
    print("=== Generating SynthRAD2023 Slice-Level Manifest                       ===")
    print("==========================================================================")
    start_time = time.time()

    if not os.path.exists(PATIENT_MANIFEST_PATH):
        raise FileNotFoundError(f"Patient manifest not found at: {PATIENT_MANIFEST_PATH}")
    if not os.path.exists(SPLIT_PATH):
        raise FileNotFoundError(f"Split file not found at: {SPLIT_PATH}")

    df_patient = pd.read_csv(PATIENT_MANIFEST_PATH)
    print(f"Loaded patient manifest with {len(df_patient)} patients.")

    slice_records = []
    total_slices_found = 0
    missing_files = []

    for idx, p_row in df_patient.iterrows():
        pid = str(p_row["patient_id"])
        center = str(p_row["center"])
        cohort = str(p_row["clinical_cohort"])
        has_implant = bool(p_row["has_implant"])
        split = str(p_row["split"]).lower()
        n_slices = int(p_row["total_slices"])

        min_s = 0
        max_s = n_slices - 1

        for z in range(n_slices):
            filename = f"{pid}_slice_{z:03d}.npz"
            rel_path = os.path.join("data", split, filename).replace("\\", "/")
            full_path = os.path.join(DATA_DIR, split, filename)

            if not os.path.exists(full_path):
                missing_files.append(full_path)
                continue

            with np.load(full_path) as npz:
                usable = bool(npz["usable_for_training"])
                tissue_pct = float(npz["tissue_pct"])
                bone_count = int(npz["bone_count"])

            slice_records.append({
                "patient_id": pid,
                "center": center,
                "clinical_cohort": cohort,
                "has_implant": has_implant,
                "split": split,
                "slice_idx": z,
                "total_slices": n_slices,
                "min_slice": min_s,
                "max_slice": max_s,
                "filename": filename,
                "relative_path": rel_path,
                "usable_for_training": usable,
                "tissue_pct": round(tissue_pct, 4),
                "bone_count": bone_count
            })
            total_slices_found += 1

    if missing_files:
        raise FileNotFoundError(f"Encountered {len(missing_files)} missing slice files! Example: {missing_files[:3]}")

    df_slice = pd.DataFrame(slice_records)
    df_slice.to_csv(OUTPUT_SLICE_MANIFEST_PATH, index=False)
    elapsed = time.time() - start_time

    print(f"\nGenerated slice manifest successfully in {elapsed:.2f} seconds.")
    print(f"Saved to: {OUTPUT_SLICE_MANIFEST_PATH}")
    print(f"\n--- Slice Manifest Summary ---")
    print(f"Total Slices: {len(df_slice)}")
    print(f"  Train Slices: {(df_slice['split'] == 'train').sum()} (Usable: {((df_slice['split'] == 'train') & df_slice['usable_for_training']).sum()})")
    print(f"  Val Slices:   {(df_slice['split'] == 'val').sum()} (Usable: {((df_slice['split'] == 'val') & df_slice['usable_for_training']).sum()})")
    print(f"Unique Patients: {df_slice['patient_id'].nunique()}")
    print(f"Patient Breakdown by Center:")
    patient_center = df_slice.groupby(["center", "split"])["patient_id"].nunique()
    print(patient_center)


if __name__ == "__main__":
    generate_slice_manifest()
