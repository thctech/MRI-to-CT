#!/usr/bin/env python3
"""
scripts/preprocess_synthrad_full_v1.py

Controlled Production Preprocessing Pipeline for SynthRAD2023 Task 1 (Pelvis).
Applies the approved and preflight-validated preprocessing configuration to all 180 cases.

Key Features:
- 100% preservation of original data, checkpoints, and previous reports.
- Multi-process parallel execution (configurable workers, default 4).
- 256x256 in-plane matrix at 1.75 mm spacing (448.0 x 448.0 mm physical FOV).
- Continuous physical centroid alignment with body mask.
- Original raw body mask without dilation (0 mm).
- Outside mask filled with -1000 HU (CT) and 0.0 (MR).
- CT normalized: clip [-1000, 1500] -> (CT - 250) / 1250 in [-1.0, 1.0].
- MRI normalized: robust percentile [p01, p99] -> [-1.0, 1.0].
- 100% of cases audited for couch proximity, sacral bone protection, and lateral clearance.
- 6-panel high-resolution QC montages generated for every patient.
- Comprehensive manifest.csv and preprocessing_config.json generated in outputs/synthrad_preprocessed_v1/.
"""

from pathlib import Path

import os
import sys
import json
import time
import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import label, binary_dilation, distance_transform_edt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==============================================================================
# Configuration Constants
# ==============================================================================
ROOT_DIR = str(Path(__file__).resolve().parents[1])
PELVIS_ROOT = os.path.join(ROOT_DIR, "pelvis")
EXCEL_PATH = os.path.join(PELVIS_ROOT, "overview", "1_pelvis_train.xlsx")
APPROVED_SPLITS_PATH = os.path.join(ROOT_DIR, "outputs", "synthrad_preprocessing_pilot_v2", "proposed_splits.csv")

OUT_ROOT = os.path.join(ROOT_DIR, "outputs", "synthrad_preprocessed_v1")
DATA_DIR = os.path.join(OUT_ROOT, "data")
QC_DIR = os.path.join(OUT_ROOT, "qc")
LOGS_DIR = os.path.join(OUT_ROOT, "logs")

TARGET_SIZE = [256, 256]                                  # in-plane pixels
TARGET_SPACING = [1.75, 1.75]                             # mm / pixel
TARGET_FOV_MM = [TARGET_SIZE[0] * TARGET_SPACING[0], TARGET_SIZE[1] * TARGET_SPACING[1]]  # 448.0 x 448.0 mm

CT_CLIP_MIN = -1000.0
CT_CLIP_MAX = 1500.0
CT_NORM_OFFSET = 250.0
CT_NORM_SCALE = 1250.0

BONE_THRESHOLD_HU = 200.0
BONE_VR_THRESHOLD_HU = 250.0
BONE_NORM_THRESHOLD = (BONE_THRESHOLD_HU - CT_NORM_OFFSET) / CT_NORM_SCALE       # -0.04
BONE_VR_NORM_THRESHOLD = (BONE_VR_THRESHOLD_HU - CT_NORM_OFFSET) / CT_NORM_SCALE # 0.00
MRI_TISSUE_PCT_MIN = 5.0                                  # minimum mask tissue % for usable slice


def process_single_patient(args_tuple):
    """
    Worker function to process one patient volume.
    Returns: (manifest_record, error_dict)
    """
    pid, split, meta_info = args_tuple
    case_dir = os.path.join(PELVIS_ROOT, pid)
    ct_p = os.path.join(case_dir, "ct.nii.gz")
    mr_p = os.path.join(case_dir, "mr.nii.gz")
    mk_p = os.path.join(case_dir, "mask.nii.gz")

    start_time = time.time()
    try:
        # 1. Verify existence
        for p in [ct_p, mr_p, mk_p]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing required volume file: {p}")

        # 2. Read images and validate geometry
        ct_img = sitk.ReadImage(ct_p)
        mr_img = sitk.ReadImage(mr_p)
        mk_img = sitk.ReadImage(mk_p)

        geom_match = (ct_img.GetSize() == mr_img.GetSize() == mk_img.GetSize() and
                      np.allclose(ct_img.GetSpacing(), mr_img.GetSpacing(), atol=1e-4) and
                      np.allclose(ct_img.GetOrigin(), mr_img.GetOrigin(), atol=1e-3) and
                      np.allclose(ct_img.GetDirection(), mr_img.GetDirection(), atol=1e-4))
        if not geom_match:
            raise ValueError(f"Geometry mismatch among CT, MR, and Mask for {pid}")

        s_src = ct_img.GetSize()        # (nx, ny, nz)
        sp_src = ct_img.GetSpacing()    # (dx, dy, dz)
        o_src = ct_img.GetOrigin()      # (ox, oy, oz)
        d_src = ct_img.GetDirection()

        nx, ny, nz = s_src
        dx, dy, dz = sp_src

        ct_arr = sitk.GetArrayFromImage(ct_img)  # (nz, ny, nx)
        mr_arr = sitk.GetArrayFromImage(mr_img)
        mk_arr = (sitk.GetArrayFromImage(mk_img) > 0).astype(np.uint8)

        # 3. Mask, Couch, and Sacral Bone Protection Audit
        native_bone_200 = (ct_arr >= BONE_THRESHOLD_HU)
        native_bone_250 = (ct_arr >= BONE_VR_THRESHOLD_HU)

        outside_bone_200_orig = native_bone_200 & (~(mk_arr > 0))
        outside_bone_250_orig = native_bone_250 & (~(mk_arr > 0))
        n_outside_200_orig = int(np.sum(outside_bone_200_orig))
        n_outside_250_orig = int(np.sum(outside_bone_250_orig))

        # Check 3 mm in-plane dilation couch bleed for QC reference
        r = 3
        struct = np.zeros((1, 2*r+1, 2*r+1), dtype=bool)
        y_g, x_g = np.ogrid[-r:r+1, -r:r+1]
        struct[0, y_g**2 + x_g**2 <= r**2] = True
        mk_dil_3mm = binary_dilation(mk_arr > 0, structure=struct)
        couch_zone = np.zeros_like(mk_arr, dtype=bool)
        couch_zone[:, int(ny * 0.65):, :] = True
        couch_entering_3mm = int(np.sum(outside_bone_200_orig & couch_zone & mk_dil_3mm))

        # Sacral bone audit inside pelvic zone
        mid_z_start, mid_z_end = int(nz * 0.35), int(nz * 0.65)
        sacrum_zone = np.zeros_like(mk_arr, dtype=bool)
        sacrum_zone[mid_z_start:mid_z_end, int(ny * 0.45):int(ny * 0.85), int(nx * 0.35):int(nx * 0.65)] = True
        sacral_bone = native_bone_200 & sacrum_zone
        sacral_bone_outside = int(np.sum(sacral_bone & (~(mk_arr > 0))))

        dist_to_outside = distance_transform_edt(mk_arr > 0)
        sacral_min_dist_to_edge = float(np.min(dist_to_outside[sacral_bone])) if np.any(sacral_bone) else 999.0

        # Pelvic bone physical bounds
        bone_inside_mask = native_bone_200 & (mk_arr > 0)
        lbl, n_comp = label(bone_inside_mask)
        if n_comp > 0:
            sizes = [np.sum(lbl == i) for i in range(1, n_comp + 1)]
            main_idx = int(np.argmax(sizes) + 1)
            pts_b = np.where(lbl == main_idx)
            bone_x_min_mm = float(np.min(pts_b[2])) * dx
            bone_x_max_mm = float(np.max(pts_b[2])) * dx
            bone_y_min_mm = float(np.min(pts_b[1])) * dy
            bone_y_max_mm = float(np.max(pts_b[1])) * dy
            pelvis_w_mm = bone_x_max_mm - bone_x_min_mm + dx
            pelvis_d_mm = bone_y_max_mm - bone_y_min_mm + dy
        else:
            pts_b = np.where(mk_arr > 0)
            bone_x_min_mm, bone_x_max_mm = 0.0, float(nx) * dx
            bone_y_min_mm, bone_y_max_mm = 0.0, float(ny) * dy
            pelvis_w_mm, pelvis_d_mm = 0.0, 0.0

        # 4. Continuous Physical Centroid Alignment
        mask_indices = np.where(mk_arr > 0)
        z_mean_idx = float(np.mean(mask_indices[0]))
        y_mean_idx = float(np.mean(mask_indices[1]))
        x_mean_idx = float(np.mean(mask_indices[2]))
        c_phys = ct_img.TransformContinuousIndexToPhysicalPoint([x_mean_idx, y_mean_idx, z_mean_idx])

        # Target physical origin
        O_tgt = [
            float(c_phys[0] - (TARGET_SIZE[0] - 1.0) * 0.5 * TARGET_SPACING[0]),
            float(c_phys[1] - (TARGET_SIZE[1] - 1.0) * 0.5 * TARGET_SPACING[1]),
            float(o_src[2])
        ]

        tgt_x_min = O_tgt[0]
        tgt_x_max = O_tgt[0] + (TARGET_SIZE[0] - 1) * TARGET_SPACING[0]
        tgt_y_min = O_tgt[1]
        tgt_y_max = O_tgt[1] + (TARGET_SIZE[1] - 1) * TARGET_SPACING[1]

        phys_bone_x_min = o_src[0] + bone_x_min_mm
        phys_bone_x_max = o_src[0] + bone_x_max_mm
        phys_bone_y_min = o_src[1] + bone_y_min_mm
        phys_bone_y_max = o_src[1] + bone_y_max_mm

        m_x_l = phys_bone_x_min - tgt_x_min
        m_x_r = tgt_x_max - phys_bone_x_max
        m_y_a = phys_bone_y_min - tgt_y_min
        m_y_p = tgt_y_max - phys_bone_y_max
        min_safety_margin_mm = min(m_x_l, m_x_r, m_y_a, m_y_p)
        pelvis_clipped = bool(min_safety_margin_mm < 0.0)

        # 5. Outside-Mask Cleansing
        ct_arr_clean = np.where(mk_arr > 0, ct_arr, CT_CLIP_MIN).astype(np.float32)
        mr_arr_clean = np.where(mk_arr > 0, mr_arr, 0.0).astype(np.float32)

        ct_clean_img = sitk.GetImageFromArray(ct_arr_clean)
        ct_clean_img.CopyInformation(ct_img)
        mr_clean_img = sitk.GetImageFromArray(mr_arr_clean)
        mr_clean_img.CopyInformation(mr_img)
        mk_clean_img = sitk.GetImageFromArray(mk_arr)
        mk_clean_img.CopyInformation(mk_img)

        # 6. Physical Resampling
        # Resample CT
        res_ct = sitk.ResampleImageFilter()
        res_ct.SetSize([TARGET_SIZE[0], TARGET_SIZE[1], nz])
        res_ct.SetOutputSpacing([TARGET_SPACING[0], TARGET_SPACING[1], dz])
        res_ct.SetOutputOrigin(O_tgt)
        res_ct.SetOutputDirection(d_src)
        res_ct.SetDefaultPixelValue(CT_CLIP_MIN)
        res_ct.SetInterpolator(sitk.sitkLinear)
        res_ct_arr = sitk.GetArrayFromImage(res_ct.Execute(ct_clean_img))

        # Resample MR
        res_mr = sitk.ResampleImageFilter()
        res_mr.SetSize([TARGET_SIZE[0], TARGET_SIZE[1], nz])
        res_mr.SetOutputSpacing([TARGET_SPACING[0], TARGET_SPACING[1], dz])
        res_mr.SetOutputOrigin(O_tgt)
        res_mr.SetOutputDirection(d_src)
        res_mr.SetDefaultPixelValue(0.0)
        res_mr.SetInterpolator(sitk.sitkLinear)
        res_mr_arr = sitk.GetArrayFromImage(res_mr.Execute(mr_clean_img))

        # Resample Mask
        res_mk = sitk.ResampleImageFilter()
        res_mk.SetSize([TARGET_SIZE[0], TARGET_SIZE[1], nz])
        res_mk.SetOutputSpacing([TARGET_SPACING[0], TARGET_SPACING[1], dz])
        res_mk.SetOutputOrigin(O_tgt)
        res_mk.SetOutputDirection(d_src)
        res_mk.SetDefaultPixelValue(0)
        res_mk.SetInterpolator(sitk.sitkNearestNeighbor)
        res_mk_arr = sitk.GetArrayFromImage(res_mk.Execute(mk_clean_img)) > 0

        # 7. Normalization & Invertibility
        # CT Normalization
        ct_clipped = np.clip(res_ct_arr, CT_CLIP_MIN, CT_CLIP_MAX)
        ct_norm = (ct_clipped - CT_NORM_OFFSET) / CT_NORM_SCALE
        ct_norm[~res_mk_arr] = -1.0

        # Invertibility Check
        ct_recovered = ct_norm * CT_NORM_SCALE + CT_NORM_OFFSET
        ct_diff = np.abs(ct_recovered - ct_clipped)
        max_inv_error_hu = float(np.max(ct_diff[res_mk_arr])) if np.any(res_mk_arr) else 0.0

        # MRI Percentile Normalization inside body mask
        mr_fg = res_mr_arr[res_mk_arr]
        n_valid_mask_voxels = int(len(mr_fg))
        if n_valid_mask_voxels > 0:
            p01_mr = float(np.percentile(mr_fg, 1.0))
            p99_mr = float(np.percentile(mr_fg, 99.0))
            if p99_mr <= p01_mr + 1e-4:
                p99_mr = p01_mr + 1.0
            pct_clipped_below = float(np.mean(mr_fg < p01_mr) * 100.0)
            pct_clipped_above = float(np.mean(mr_fg > p99_mr) * 100.0)
        else:
            p01_mr, p99_mr = 0.0, 1.0
            pct_clipped_below, pct_clipped_above = 0.0, 0.0

        mr_norm = np.full_like(res_mr_arr, -1.0, dtype=np.float32)
        mr_norm[res_mk_arr] = 2.0 * (np.clip(res_mr_arr[res_mk_arr], p01_mr, p99_mr) - p01_mr) / (p99_mr - p01_mr) - 1.0

        # 8. Slicing & NPZ Output Generation
        split_dir = os.path.join(DATA_DIR, split)
        os.makedirs(split_dir, exist_ok=True)

        usable_count = 0
        for z in range(nz):
            c_slice = ct_norm[z]
            m_slice = mr_norm[z]
            k_slice = res_mk_arr[z]
            raw_c_slice = res_ct_arr[z]

            tissue_voxels = int(np.sum(k_slice))
            tissue_pct = float(tissue_voxels / (TARGET_SIZE[0] * TARGET_SIZE[1]) * 100.0)
            bone_count = int(np.sum((raw_c_slice >= BONE_THRESHOLD_HU) & k_slice))
            usable = bool(tissue_pct >= MRI_TISSUE_PCT_MIN)
            if usable:
                usable_count += 1

            npz_name = f"{pid}_slice_{z:03d}.npz"
            npz_path = os.path.join(split_dir, npz_name)

            np.savez_compressed(
                npz_path,
                mri=m_slice.astype(np.float32),
                ct=c_slice.astype(np.float32),
                mask=k_slice.astype(np.uint8),
                case_id=pid,
                slice_idx=z,
                usable_for_training=usable,
                tissue_pct=tissue_pct,
                bone_count=bone_count,
                split=split
            )

        # 9. QC Flag Evaluation
        has_implant = meta_info.get("has_implant", False)
        if pelvis_clipped:
            qc_flag = "FLAG_CLIPPED"
        elif min_safety_margin_mm < 15.0:
            qc_flag = "FLAG_TIGHT_MARGIN"
        elif sacral_min_dist_to_edge < 5.0:
            qc_flag = "FLAG_COUCH_PROXIMITY"
        elif has_implant:
            qc_flag = "PASS_WITH_IMPLANT"
        else:
            qc_flag = "PASS"

        # 10. Visual QC Montage Generation
        qc_png = os.path.join(QC_DIR, f"{pid}_qc_montage.png")
        mid_z = nz // 2

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # Panel (0, 0): Native CT + Raw Mask vs Dilated
        axes[0, 0].imshow(ct_arr[mid_z], cmap="gray", vmin=-200, vmax=600)
        axes[0, 0].contour(mk_arr[mid_z], levels=[0.5], colors=["lime"], linewidths=1.2)
        axes[0, 0].contour(mk_dil_3mm[mid_z], levels=[0.5], colors=["magenta"], linewidths=1.0, linestyles="dashed")
        axes[0, 0].set_title(f"Native CT (z={mid_z})\nGreen=Orig Mask | Mag=3mm Dil")

        # Panel (0, 1): Native MR + Mask
        axes[0, 1].imshow(mr_arr[mid_z], cmap="gray")
        axes[0, 1].contour(mk_arr[mid_z], levels=[0.5], colors=["lime"], linewidths=1.2)
        axes[0, 1].set_title(f"Native MR (z={mid_z})\nBody Mask Overlay")

        # Panel (0, 2): Native CT Thresholds
        axes[0, 2].imshow(ct_arr[mid_z], cmap="gray", vmin=-200, vmax=600)
        b200_ov = np.ma.masked_where(ct_arr[mid_z] < BONE_THRESHOLD_HU, ct_arr[mid_z])
        b250_ov = np.ma.masked_where(ct_arr[mid_z] < BONE_VR_THRESHOLD_HU, ct_arr[mid_z])
        axes[0, 2].imshow(b200_ov, cmap="Wistia", alpha=0.5)
        axes[0, 2].imshow(b250_ov, cmap="autumn", alpha=0.7)
        axes[0, 2].contour(mk_arr[mid_z], levels=[0.5], colors=["cyan"], linewidths=1.0)
        axes[0, 2].set_title("CT Thresholds\nYellow>=200 HU | Red>=250 HU")

        # Panel (1, 0): Preprocessed CT
        axes[1, 0].imshow(ct_norm[mid_z], cmap="gray", vmin=-1.0, vmax=1.0)
        axes[1, 0].set_title(f"Preprocessed CT [-1, 1]\nMax Inv Err={max_inv_error_hu:.6f} HU")

        # Panel (1, 1): Preprocessed MR
        axes[1, 1].imshow(mr_norm[mid_z], cmap="gray", vmin=-1.0, vmax=1.0)
        axes[1, 1].set_title(f"Preprocessed MR [-1, 1]\n[p01={p01_mr:.1f}, p99={p99_mr:.1f}]")

        # Panel (1, 2): Preprocessed MR + CT Bone Overlay
        axes[1, 2].imshow(mr_norm[mid_z], cmap="gray", vmin=-1.0, vmax=1.0)
        bone_norm_ov = np.ma.masked_where(ct_norm[mid_z] < BONE_NORM_THRESHOLD, ct_norm[mid_z])
        axes[1, 2].imshow(bone_norm_ov, cmap="autumn", alpha=0.6)
        axes[1, 2].set_title(f"MR + Bone Overlay (>=200 HU)\nMargin={min_safety_margin_mm:.1f} mm | QC: {qc_flag}")

        for ax in axes.ravel():
            ax.axis("off")

        plt.suptitle(f"Production Preprocessing QC: {pid} ({meta_info['center']} / {meta_info['cohort']} / {split.upper()})", fontsize=13, y=0.98)
        plt.tight_layout()
        plt.savefig(qc_png, dpi=100)
        plt.close()

        elapsed = time.time() - start_time

        # 11. Compile Manifest Record
        manifest_record = {
            "patient_id": pid,
            "center": meta_info["center"],
            "explicit_sex": "UNKNOWN",
            "clinical_cohort": meta_info["cohort"],
            "cohort_metadata_source": "StudyDescription",
            "has_implant": has_implant,
            "implant_note": meta_info.get("note", "NONE"),
            "implant_evidence_source": "note",
            "split": split,
            "source_ct_path": ct_p,
            "source_mr_path": mr_p,
            "source_mask_path": mk_p,
            "source_integrity_status": "VALID",
            "native_nx": nx, "native_ny": ny, "native_nz": nz,
            "native_dx_mm": dx, "native_dy_mm": dy, "native_dz_mm": dz,
            "native_origin_x": o_src[0], "native_origin_y": o_src[1], "native_origin_z": o_src[2],
            "native_direction_matrix": str(list(d_src)),
            "pelvis_width_mm": pelvis_w_mm,
            "pelvis_depth_mm": pelvis_d_mm,
            "centroid_phys_x": c_phys[0],
            "centroid_phys_y": c_phys[1],
            "target_nx": TARGET_SIZE[0],
            "target_ny": TARGET_SIZE[1],
            "target_nz": nz,
            "target_spacing_x_mm": TARGET_SPACING[0],
            "target_spacing_y_mm": TARGET_SPACING[1],
            "target_spacing_z_mm": dz,
            "target_origin_x": O_tgt[0],
            "target_origin_y": O_tgt[1],
            "target_origin_z": O_tgt[2],
            "target_direction_matrix": str(list(d_src)),
            "target_fov_x_mm": TARGET_FOV_MM[0],
            "target_fov_y_mm": TARGET_FOV_MM[1],
            "crop_bounds_x_min": tgt_x_min,
            "crop_bounds_x_max": tgt_x_max,
            "crop_bounds_y_min": tgt_y_min,
            "crop_bounds_y_max": tgt_y_max,
            "ct_interpolation": "Linear",
            "mr_interpolation": "Linear",
            "mask_interpolation": "NearestNeighbor",
            "mask_dilation_used": False,
            "mask_dilation_radius_mm": 0.0,
            "min_safety_margin_mm": min_safety_margin_mm,
            "pelvis_clipped": pelvis_clipped,
            "sacral_min_dist_to_edge_voxels": sacral_min_dist_to_edge,
            "sacral_bone_outside_mask": sacral_bone_outside,
            "couch_entering_3mm_voxels": couch_entering_3mm,
            "p01_mri": p01_mr,
            "p99_mri": p99_mr,
            "pct_clipped_below_mri": pct_clipped_below,
            "pct_clipped_above_mri": pct_clipped_above,
            "n_valid_mask_voxels": n_valid_mask_voxels,
            "ct_clip_min_hu": CT_CLIP_MIN,
            "ct_clip_max_hu": CT_CLIP_MAX,
            "ct_norm_offset_hu": CT_NORM_OFFSET,
            "ct_norm_scale_hu": CT_NORM_SCALE,
            "max_inv_error_hu": max_inv_error_hu,
            "outside_mask_fill_ct_norm": -1.0,
            "outside_mask_fill_mr_norm": -1.0,
            "total_slices": nz,
            "usable_slices": usable_count,
            "qc_flag": qc_flag,
            "processing_status": "SUCCESS",
            "processing_time_seconds": round(elapsed, 2),
            "qc_montage_path": qc_png
        }

        return manifest_record, None

    except Exception as e:
        err_msg = traceback.format_exc()
        elapsed = time.time() - start_time
        err_dict = {
            "patient_id": pid,
            "split": split,
            "error_type": type(e).__name__,
            "error_message": str(e),
            "traceback": err_msg,
            "elapsed_seconds": round(elapsed, 2)
        }
        return None, err_dict


def main():
    parser = argparse.ArgumentParser(description="Full Production SynthRAD2023 Preprocessing")
    parser.add_argument("--workers", type=int, default=4, help="Number of worker processes (default: 4)")
    args = parser.parse_args()

    print("==========================================================================")
    print("=== Production Preprocessing Pipeline: SynthRAD2023 Task 1 (Pelvis)    ===")
    print("==========================================================================")
    print(f"Target Output Directory: {OUT_ROOT}")
    print(f"Workers: {args.workers}")

    # Create directories
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(QC_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    log_file_path = os.path.join(LOGS_DIR, "preprocessing_execution.log")
    err_file_path = os.path.join(LOGS_DIR, "error_report.log")

    # 1. Load approved split file
    if not os.path.exists(APPROVED_SPLITS_PATH):
        raise FileNotFoundError(f"Approved split file not found at: {APPROVED_SPLITS_PATH}")
    df_splits = pd.read_csv(APPROVED_SPLITS_PATH)
    splits_dict = dict(zip(df_splits["ID"], df_splits["proposed_split"]))
    print(f"Loaded approved splits: {len(splits_dict)} patients ({sum(s == 'train' for s in splits_dict.values())} Train, {sum(s == 'val' for s in splits_dict.values())} Val)")

    # Save copy of split file into production directory
    prod_split_copy = os.path.join(OUT_ROOT, "dataset_splits.csv")
    df_splits.to_csv(prod_split_copy, index=False)

    # 2. Load metadata
    df_meta = pd.read_excel(EXCEL_PATH)
    meta_lookup = {r["ID"]: r for _, r in df_meta.iterrows()}

    # 3. Export machine-readable configuration
    config = {
        "pipeline_name": "synthrad_production_preprocessing_v1",
        "pipeline_version": "1.0.0",
        "date_executed": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strategy": "Option_D_pretrain_synthrad_finetune_gold_atlas",
        "source_dataset": "SynthRAD2023 Task 1 Pelvis (180 cases)",
        "source_split_reference": APPROVED_SPLITS_PATH,
        "quarantined_test_cases": ["case_008", "case_015", "case_019", "1_08_P", "2_11_P", "3_04_P"],
        "target_matrix_in_plane": TARGET_SIZE,
        "target_spacing_in_plane_mm": TARGET_SPACING,
        "physical_fov_in_plane_mm": TARGET_FOV_MM,
        "centroid_alignment": "body_mask_continuous_physical_centroid",
        "mask_dilation_used": False,
        "mask_dilation_radius_mm": 0.0,
        "mask_rejection_values": {"ct_fill_hu": CT_CLIP_MIN, "mr_fill_val": 0.0},
        "ct_clipping_bounds_hu": [CT_CLIP_MIN, CT_CLIP_MAX],
        "ct_normalization_linear_offset_hu": CT_NORM_OFFSET,
        "ct_normalization_linear_scale_hu": CT_NORM_SCALE,
        "ct_target_range": [-1.0, 1.0],
        "mri_normalization_method": "in_mask_robust_percentile",
        "mri_lower_percentile": 1.0,
        "mri_upper_percentile": 99.0,
        "mri_target_range": [-1.0, 1.0],
        "mri_outside_mask_value": -1.0,
        "bone_supervision_threshold_hu": BONE_THRESHOLD_HU,
        "vr_evaluation_threshold_hu": BONE_VR_THRESHOLD_HU,
        "minimum_slice_tissue_pct": MRI_TISSUE_PCT_MIN
    }

    config_path = os.path.join(OUT_ROOT, "preprocessing_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)
    print(f"Saved production configuration to: {config_path}")

    # 4. Prepare task list
    patient_ids = sorted(list(splits_dict.keys()))
    tasks = []
    for pid in patient_ids:
        row = meta_lookup.get(pid, {})
        split = splits_dict[pid]

        study_desc = str(row.get("StudyDescription", ""))
        if "CERVIX" in study_desc.upper():
            cohort = "cervix"
        elif "PROSTAAT" in study_desc.upper():
            cohort = "prostate"
        elif "RECTUM" in study_desc.upper():
            cohort = "rectum"
        elif pd.isna(row.get("StudyDescription")):
            cohort = "unspecified_center_c"
        else:
            cohort = "pelvis_other"

        meta_info = {
            "center": "Center_A" if pid.startswith("1PA") else "Center_C",
            "explicit_sex": "UNKNOWN",
            "cohort": cohort,
            "field_strength_t": float(row.get("MagneticFieldStrength", 0.0)) if pd.notna(row.get("MagneticFieldStrength")) else 0.0,
            "has_implant": pd.notna(row.get("note")) and ("implant" in str(row.get("note")).lower()),
            "note": str(row.get("note")) if pd.notna(row.get("note")) else "NONE"
        }
        tasks.append((pid, split, meta_info))

    print(f"\nLaunching processing pool with {args.workers} workers across {len(tasks)} patients...")
    total_tasks = len(tasks)
    completed_count = 0
    manifest_records = []
    error_records = []

    with open(log_file_path, "w", encoding="utf-8") as log_f:
        log_f.write(f"Preprocessing Execution Log - Started at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_f.write(f"Total Patients: {total_tasks} | Workers: {args.workers}\n\n")

        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_to_pid = {executor.submit(process_single_patient, t): t[0] for t in tasks}

            for future in as_completed(future_to_pid):
                pid = future_to_pid[future]
                completed_count += 1
                try:
                    rec, err = future.result()
                    if rec is not None:
                        manifest_records.append(rec)
                        log_line = (f"[{completed_count:03d}/{total_tasks:03d}] {pid} ({rec['center']}|{rec['split']}): "
                                    f"Margin={rec['min_safety_margin_mm']:.1f}mm | "
                                    f"Slices={rec['usable_slices']}/{rec['total_slices']} | "
                                    f"QC={rec['qc_flag']} ({rec['processing_time_seconds']}s)")
                        print(log_line)
                        log_f.write(log_line + "\n")
                    else:
                        error_records.append(err)
                        err_line = f"[{completed_count:03d}/{total_tasks:03d}] ERROR on {pid}: {err['error_type']} - {err['error_message']}"
                        print(f"  *** {err_line}")
                        log_f.write(err_line + "\n")
                except Exception as exc:
                    err_dict = {
                        "patient_id": pid,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "traceback": traceback.format_exc()
                    }
                    error_records.append(err_dict)
                    err_line = f"[{completed_count:03d}/{total_tasks:03d}] CRITICAL EXCEPTION on {pid}: {str(exc)}"
                    print(f"  *** {err_line}")
                    log_f.write(err_line + "\n")

    # 5. Save Manifest
    manifest_records.sort(key=lambda r: r["patient_id"])
    manifest_df = pd.DataFrame(manifest_records)
    manifest_csv = os.path.join(OUT_ROOT, "manifest.csv")
    manifest_df.to_csv(manifest_csv, index=False)
    print(f"\nSaved production manifest to: {manifest_csv}")

    # 6. Save Error Report if any
    if error_records:
        with open(err_file_path, "w", encoding="utf-8") as ef:
            json.dump(error_records, ef, indent=4)
        print(f"WARNING: Encountered {len(error_records)} processing errors! Saved to: {err_file_path}")
    else:
        with open(err_file_path, "w", encoding="utf-8") as ef:
            ef.write("Zero processing errors encountered. All 180 cases processed successfully.\n")
        print(f"Zero processing errors encountered. Saved clean status to: {err_file_path}")

    # 7. Print Execution Summary
    print("\n==========================================================================")
    print("=== Processing Execution Summary                                       ===")
    print("==========================================================================")
    print(f"Total Patients: {total_tasks}")
    print(f"Successfully Processed: {len(manifest_records)}")
    print(f"Failed / Errors: {len(error_records)}")
    if len(manifest_records) > 0:
        qc_counts = manifest_df["qc_flag"].value_counts().to_dict()
        print(f"QC Breakdown: {qc_counts}")
        print(f"Total Slices Generated: {manifest_df['total_slices'].sum()} (Usable: {manifest_df['usable_slices'].sum()})")
        print(f"Average Safety Margin: {manifest_df['min_safety_margin_mm'].mean():.2f} mm")
        print(f"Minimum Safety Margin: {manifest_df['min_safety_margin_mm'].min():.2f} mm ({manifest_df.loc[manifest_df['min_safety_margin_mm'].idxmin(), 'patient_id']})")
        print(f"Cases with Pelvis Clipped: {int(manifest_df['pelvis_clipped'].sum())}")
        print(f"Max HU Invertibility Error: {manifest_df['max_inv_error_hu'].max():.8f} HU")


if __name__ == "__main__":
    main()
