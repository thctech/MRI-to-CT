#!/usr/bin/env python3
"""
scripts/predict_ut_endomri.py

Automated inference and normalization pipeline for UT-EndoMRI pelvic dataset:
1. Discovers T2 MRI scans (*_T2.nii.gz) from D1_MHS and D2_TCPW.
2. Derives an accurate 3D patient body contour mask directly from T2 MRI.
3. Performs direction-aware continuous physical centroid alignment in-plane (X, Y)
   while STRICTLY PRESERVING the cranial-caudal Z origin (o_src[2]) to prevent slice truncation.
4. Applies SynthRAD-standard In-Mask Robust Percentile Normalization [p01, p99] -> [-1.0, 1.0].
5. Executes 2.5D Dual-Head U-Net inference using Epoch 2 (lowest bone MAE model).
6. Recovers calibrated Hounsfield Units (HU) and cleans background to -1000 HU.
7. Back-projects predicted Synthetic CT and Normalized MRI onto the patient's NATIVE grid
   (e.g., 480x480x32 @ 0.5x0.5x5.0 mm), ensuring 100% 1:1 physical extent and bounding-box match.
8. Exports both Native-resolution & Model-resolution NIfTI and Part 3 DICOM series.
9. Generates multi-panel QC verification montages (Raw T2, Norm T2, Soft-tissue CT, Bone Window CT).
"""

from pathlib import Path

import os
import sys
import time
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import SimpleITK as sitk
from scipy.ndimage import binary_fill_holes, gaussian_filter, label, binary_closing
from skimage.filters import threshold_otsu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model_2p5d_bone_aware.model_dual_head import DualHeadUnet25D
from scripts.dataset_synthrad_2p5d import norm_to_hu

TARGET_SIZE = [256, 256]
TARGET_SPACING = [1.75, 1.75]


def extract_mri_body_mask(arr):
    """Generates contiguous 3D patient body mask directly from pelvic T2 MRI volume."""
    nz = arr.shape[0]
    smoothed = gaussian_filter(arr, sigma=1.0)
    pos_voxels = smoothed[smoothed > 0]
    if len(pos_voxels) == 0:
        return np.ones_like(arr, dtype=np.uint8)

    otsu_th = threshold_otsu(pos_voxels)
    mask = np.zeros_like(arr, dtype=np.uint8)

    for z in range(nz):
        s = smoothed[z] > (otsu_th * 0.25)
        lbl, n = label(s)
        if n > 0:
            sizes = [np.sum(lbl == i) for i in range(1, n + 1)]
            main = (lbl == (np.argmax(sizes) + 1))
            closed = binary_closing(main, iterations=3)
            mask[z] = binary_fill_holes(closed).astype(np.uint8)

    return mask


def process_subject(
    case_id,
    t2_nii_path,
    model,
    out_dir,
    device="cuda:0",
    epoch_label="02"
):
    print("\n" + "=" * 80)
    print(f"--> Processing UT-EndoMRI Subject: {case_id}")
    print(f"    Source: {t2_nii_path}")
    print("=" * 80, flush=True)

    t0_case = time.time()
    img = sitk.ReadImage(t2_nii_path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    nz, ny, nx = arr.shape
    dx, dy, dz = img.GetSpacing()
    d_src = img.GetDirection()
    D_mat = np.array(d_src).reshape(3, 3)
    o_src = img.GetOrigin()

    print(f"  Native Matrix: [{nx}, {ny}, {nz}] @ [{dx:.2f}, {dy:.2f}, {dz:.2f}] mm", flush=True)
    print(f"  Native Physical Extent: [{nx * dx:.1f}, {ny * dy:.1f}, {nz * dz:.1f}] mm", flush=True)

    # 1. 3D Body Mask Extraction
    print("  Extracting patient body mask from T2 MRI...", flush=True)
    mk_arr = extract_mri_body_mask(arr)
    mask_indices = np.where(mk_arr > 0)
    if len(mask_indices[0]) == 0:
        raise ValueError(f"Failed to extract body mask for {case_id}!")

    z_mean = float(np.mean(mask_indices[0]))
    y_mean = float(np.mean(mask_indices[1]))
    x_mean = float(np.mean(mask_indices[2]))
    c_phys = img.TransformContinuousIndexToPhysicalPoint([x_mean, y_mean, z_mean])

    # 2. Direction-Aware Centroid Alignment in-plane; PRESERVE Z Origin!
    half_extent = np.array([
        (TARGET_SIZE[0] - 1.0) * 0.5 * TARGET_SPACING[0],
        (TARGET_SIZE[1] - 1.0) * 0.5 * TARGET_SPACING[1],
        0.0
    ])
    shift_phys = D_mat @ half_extent
    O_tgt = [
        float(c_phys[0] - shift_phys[0]),
        float(c_phys[1] - shift_phys[1]),
        float(o_src[2])  # STRICTLY PRESERVE Z ORIGIN to prevent slice truncation
    ]

    print(f"  Body Mask In-Plane Centroid Physical: [{c_phys[0]:.2f}, {c_phys[1]:.2f}] mm", flush=True)
    print(f"  Target Grid Origin:                   [{O_tgt[0]:.2f}, {O_tgt[1]:.2f}, {O_tgt[2]:.2f}] mm", flush=True)

    # 3. Clean outside mask before resampling
    mr_clean = np.where(mk_arr > 0, arr, 0.0).astype(np.float32)
    mr_clean_img = sitk.GetImageFromArray(mr_clean)
    mr_clean_img.CopyInformation(img)
    mk_clean_img = sitk.GetImageFromArray(mk_arr)
    mk_clean_img.CopyInformation(img)

    # 4. Resample to standard 256x256 @ 1.75mm
    def resample_vol(i_obj, def_val, interp):
        res = sitk.ResampleImageFilter()
        res.SetSize([TARGET_SIZE[0], TARGET_SIZE[1], nz])
        res.SetOutputSpacing([TARGET_SPACING[0], TARGET_SPACING[1], dz])
        res.SetOutputOrigin(O_tgt)
        res.SetOutputDirection(d_src)
        res.SetDefaultPixelValue(def_val)
        res.SetInterpolator(interp)
        return res.Execute(i_obj)

    print("  Resampling volume to model grid 256x256 @ 1.75 mm...", flush=True)
    res_mr_img = resample_vol(mr_clean_img, 0.0, sitk.sitkLinear)
    res_mk_img = resample_vol(mk_clean_img, 0, sitk.sitkNearestNeighbor)

    res_mr = sitk.GetArrayFromImage(res_mr_img)
    res_mk = sitk.GetArrayFromImage(res_mk_img) > 0

    # 5. SynthRAD In-Mask Robust Percentile Normalization
    mr_fg = res_mr[res_mk]
    if len(mr_fg) > 0:
        p01 = float(np.percentile(mr_fg, 1.0))
        p99 = float(np.percentile(mr_fg, 99.0))
        if p99 <= p01 + 1e-4:
            p99 = p01 + 1.0
    else:
        p01, p99 = 0.0, 1.0

    mr_norm = np.full_like(res_mr, -1.0, dtype=np.float32)
    mr_norm[res_mk] = 2.0 * (np.clip(res_mr[res_mk], p01, p99) - p01) / (p99 - p01) - 1.0
    print(f"  In-Mask Percentiles: p01={p01:.1f}, p99={p99:.1f}", flush=True)

    # 6. Model 2.5D Inference (Epoch 2 lowest bone MAE)
    print(f"  Running 2.5D Dual-Head inference (Epoch {epoch_label})...", flush=True)
    t0_inf = time.time()
    preds = []
    with torch.no_grad():
        for z in range(nz):
            chs = []
            for off in [-2, -1, 0, 1, 2]:
                zt = min(max(z + off, 0), nz - 1)
                chs.append(mr_norm[zt])
            inp = torch.from_numpy(np.stack(chs)).unsqueeze(0).float().to(device)
            out = model(inp)
            pred_hu = norm_to_hu(out["ct"].squeeze().cpu().numpy())
            preds.append(pred_hu)

    pred_vol = np.stack(preds, axis=0)
    pred_vol[~res_mk] = -1000.0
    inf_sec = time.time() - t0_inf
    print(f"  Inference finished in {inf_sec:.2f}s ({inf_sec/nz*1000:.1f} ms/slice).", flush=True)

    # 7. Back-project to Patient's NATIVE Resolution & FOV
    print(f"  Back-projecting Synthetic CT to Native High-Resolution Grid ({nx}x{ny}x{nz} @ {dx:.2f}x{dy:.2f}x{dz:.2f}mm)...", flush=True)
    pred_img_model = sitk.GetImageFromArray(pred_vol)
    pred_img_model.SetSpacing([TARGET_SPACING[0], TARGET_SPACING[1], dz])
    pred_img_model.SetOrigin(O_tgt)
    pred_img_model.SetDirection(d_src)

    res_back = sitk.ResampleImageFilter()
    res_back.SetReferenceImage(img)
    res_back.SetDefaultPixelValue(-1000.0)
    res_back.SetInterpolator(sitk.sitkLinear)
    native_sct_img = res_back.Execute(pred_img_model)
    native_sct_arr = sitk.GetArrayFromImage(native_sct_img)

    # Clean outside native mask
    native_sct_arr[mk_arr == 0] = -1000.0

    # Also compute Native Normalized MRI
    mr_native_fg = arr[mk_arr > 0]
    p01_nat = float(np.percentile(mr_native_fg, 1.0)) if len(mr_native_fg) > 0 else 0.0
    p99_nat = float(np.percentile(mr_native_fg, 99.0)) if len(mr_native_fg) > 0 else 1.0
    native_mr_norm = np.full_like(arr, -1.0, dtype=np.float32)
    native_mr_norm[mk_arr > 0] = 2.0 * (np.clip(arr[mk_arr > 0], p01_nat, p99_nat) - p01_nat) / (p99_nat - p01_nat) - 1.0

    native_norm_img = sitk.GetImageFromArray(native_mr_norm)
    native_norm_img.CopyInformation(img)

    # Intensity Statistics
    body_voxels_nat = int(np.sum(mk_arr > 0))
    bone_voxels_200 = int(np.sum(native_sct_arr >= 200.0))
    bone_voxels_250 = int(np.sum(native_sct_arr >= 250.0))
    mean_hu = float(np.mean(native_sct_arr[mk_arr > 0])) if body_voxels_nat > 0 else 0.0
    max_hu = float(np.max(native_sct_arr[mk_arr > 0])) if body_voxels_nat > 0 else 0.0

    print(f"  Native CT Inside Body: Mean = {mean_hu:.1f} HU | Peak Bone = {max_hu:.1f} HU", flush=True)
    print(f"  Bone Volume (>=200 HU): {bone_voxels_200} voxels ({bone_voxels_200/body_voxels_nat*100:.2f}% of body)", flush=True)
    print(f"  Bone Volume (>=250 HU): {bone_voxels_250} voxels ({bone_voxels_250/body_voxels_nat*100:.2f}% of body)", flush=True)

    # 8. Output Directory Structure
    case_out_dir = os.path.join(out_dir, case_id)
    nii_out_dir = os.path.join(case_out_dir, "nifti")
    dcm_mri_dir = os.path.join(case_out_dir, "01_MRI_Normalized")
    dcm_syn_dir = os.path.join(case_out_dir, "03_Synthetic_CT")
    for d in (nii_out_dir, dcm_mri_dir, dcm_syn_dir):
        os.makedirs(d, exist_ok=True)

    # 9. Export NIfTI Volumes
    print("  Exporting NIfTI volumes with full physical geometry...", flush=True)
    # Native Resolution files (100% 1:1 match with original file)
    sitk.WriteImage(native_norm_img, os.path.join(nii_out_dir, f"{case_id}_t2_native_normalized.nii.gz"))
    sitk.WriteImage(native_sct_img, os.path.join(nii_out_dir, f"{case_id}_synthetic_ct_native_hu.nii.gz"))
    mk_out = sitk.GetImageFromArray(mk_arr.astype(np.uint8))
    mk_out.CopyInformation(img)
    sitk.WriteImage(mk_out, os.path.join(nii_out_dir, f"{case_id}_body_mask_native.nii.gz"))

    # Model Resolution files (256x256 @ 1.75mm)
    sitk.WriteImage(pred_img_model, os.path.join(nii_out_dir, f"{case_id}_synthetic_ct_model_256.nii.gz"))
    mr_norm_img = sitk.GetImageFromArray(mr_norm)
    mr_norm_img.SetSpacing([TARGET_SPACING[0], TARGET_SPACING[1], dz])
    mr_norm_img.SetOrigin(O_tgt)
    mr_norm_img.SetDirection(d_src)
    sitk.WriteImage(mr_norm_img, os.path.join(nii_out_dir, f"{case_id}_t2_model_256.nii.gz"))

    # 10. Export DICOM Series in NATIVE High Resolution (Matches original file 1:1!)
    print(f"  Exporting {nz * 2} DICOM slices in Native High Resolution ({nx}x{ny})...", flush=True)
    study_uid = generate_uid()
    frame_uid = generate_uid()
    uid_mri = generate_uid()
    uid_syn = generate_uid()

    sop_mr = "1.2.840.10008.5.1.4.1.1.4"
    sop_ct = "1.2.840.10008.5.1.4.1.1.2"
    ts = ExplicitVRLittleEndian
    impl_uid = "1.2.826.0.1.3680043.9.7133.1.1"

    spacing_z = float(dz)
    origin_x, origin_y = float(o_src[0]), float(o_src[1])

    for i in range(nz):
        z_pos = float(o_src[2] + i * dz)
        inst_num = i + 1

        # --- 01_MRI_Normalized (Native Resolution) ---
        fn_mr = os.path.join(dcm_mri_dir, f"MR_{case_id}_{i:03d}.dcm")
        meta_mr = FileMetaDataset()
        meta_mr.MediaStorageSOPClassUID = sop_mr
        meta_mr.MediaStorageSOPInstanceUID = generate_uid()
        meta_mr.TransferSyntaxUID = ts
        meta_mr.ImplementationClassUID = impl_uid

        ds_mr = FileDataset(fn_mr, {}, file_meta=meta_mr, preamble=b"\0" * 128)
        ds_mr.PatientName = f"{case_id}^UTEndo"
        ds_mr.PatientID = str(case_id)
        ds_mr.PatientSex = "F"
        ds_mr.Modality = "MR"
        ds_mr.SeriesNumber = 1
        ds_mr.SeriesDescription = f"01 - Normalized T2 MRI Native Grid ({case_id})"
        ds_mr.StudyDescription = "UT-EndoMRI Synthetic CT Evaluation"
        ds_mr.StudyInstanceUID = study_uid
        ds_mr.SeriesInstanceUID = uid_mri
        ds_mr.SOPInstanceUID = meta_mr.MediaStorageSOPInstanceUID
        ds_mr.SOPClassUID = meta_mr.MediaStorageSOPClassUID
        ds_mr.FrameOfReferenceUID = frame_uid

        ds_mr.InstanceNumber = inst_num
        ds_mr.ImagePositionPatient = [origin_x, origin_y, z_pos]
        ds_mr.ImageOrientationPatient = [float(D_mat[0, 0]), float(D_mat[1, 0]), float(D_mat[2, 0]),
                                         float(D_mat[0, 1]), float(D_mat[1, 1]), float(D_mat[2, 1])]
        ds_mr.PixelSpacing = [float(dx), float(dy)]
        ds_mr.SliceThickness = spacing_z
        ds_mr.SpacingBetweenSlices = spacing_z
        ds_mr.SliceLocation = z_pos
        ds_mr.SamplesPerPixel = 1
        ds_mr.PhotometricInterpretation = "MONOCHROME2"
        ds_mr.Rows = ny
        ds_mr.Columns = nx
        ds_mr.BitsAllocated = 16
        ds_mr.BitsStored = 16
        ds_mr.HighBit = 15
        ds_mr.PixelRepresentation = 0
        ds_mr.RescaleIntercept = -1.0
        ds_mr.RescaleSlope = 0.001
        ds_mr.WindowCenter = 1000
        ds_mr.WindowWidth = 2000

        mr_scaled = np.clip(np.round((native_mr_norm[i] + 1.0) * 1000.0), 0, 2000).astype(np.uint16)
        ds_mr.PixelData = mr_scaled.tobytes()
        ds_mr.save_as(fn_mr, write_like_original=False)

        # --- 03_Synthetic_CT (Native Resolution) ---
        fn_syn = os.path.join(dcm_syn_dir, f"CT_SYN_{case_id}_{i:03d}.dcm")
        meta_syn = FileMetaDataset()
        meta_syn.MediaStorageSOPClassUID = sop_ct
        meta_syn.MediaStorageSOPInstanceUID = generate_uid()
        meta_syn.TransferSyntaxUID = ts
        meta_syn.ImplementationClassUID = impl_uid

        ds_syn = FileDataset(fn_syn, {}, file_meta=meta_syn, preamble=b"\0" * 128)
        ds_syn.PatientName = f"{case_id}^UTEndo"
        ds_syn.PatientID = str(case_id)
        ds_syn.PatientSex = "F"
        ds_syn.Modality = "CT"
        ds_syn.SeriesNumber = 3
        ds_syn.SeriesDescription = f"03 - Synthetic CT Native Grid (Model Ep{epoch_label})"
        ds_syn.StudyDescription = "UT-EndoMRI Synthetic CT Evaluation"
        ds_syn.StudyInstanceUID = study_uid
        ds_syn.SeriesInstanceUID = uid_syn
        ds_syn.SOPInstanceUID = meta_syn.MediaStorageSOPInstanceUID
        ds_syn.SOPClassUID = meta_syn.MediaStorageSOPClassUID
        ds_syn.FrameOfReferenceUID = frame_uid

        ds_syn.InstanceNumber = inst_num
        ds_syn.ImagePositionPatient = [origin_x, origin_y, z_pos]
        ds_syn.ImageOrientationPatient = [float(D_mat[0, 0]), float(D_mat[1, 0]), float(D_mat[2, 0]),
                                          float(D_mat[0, 1]), float(D_mat[1, 1]), float(D_mat[2, 1])]
        ds_syn.PixelSpacing = [float(dx), float(dy)]
        ds_syn.SliceThickness = spacing_z
        ds_syn.SpacingBetweenSlices = spacing_z
        ds_syn.SliceLocation = z_pos
        ds_syn.SamplesPerPixel = 1
        ds_syn.PhotometricInterpretation = "MONOCHROME2"
        ds_syn.Rows = ny
        ds_syn.Columns = nx
        ds_syn.BitsAllocated = 16
        ds_syn.BitsStored = 16
        ds_syn.HighBit = 15
        ds_syn.PixelRepresentation = 1
        ds_syn.RescaleIntercept = 0.0
        ds_syn.RescaleSlope = 1.0
        ds_syn.RescaleType = "HU"
        ds_syn.WindowCenter = 350
        ds_syn.WindowWidth = 1200

        syn_int16 = np.clip(np.round(native_sct_arr[i]), -1024, 3071).astype(np.int16)
        ds_syn.PixelData = syn_int16.tobytes()
        ds_syn.save_as(fn_syn, write_like_original=False)

    # 11. Generate Multi-Panel QC Visualization
    print("  Generating QC comparison panel...", flush=True)
    mid_idx = nz // 2
    raw_mid = arr[mid_idx]
    norm_mid = native_mr_norm[mid_idx]
    syn_mid = native_sct_arr[mid_idx]

    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    axs[0].imshow(raw_mid, cmap="gray")
    axs[0].set_title(f"Raw Native T2 MRI\nSlice z={mid_idx}/{nz} ({nx}x{ny})")
    axs[0].axis("off")

    axs[1].imshow(norm_mid, cmap="gray", vmin=-1.0, vmax=1.0)
    axs[1].set_title(f"Harmonized T2 [-1, 1]\n(p01={p01_nat:.0f}, p99={p99_nat:.0f})")
    axs[1].axis("off")

    # Soft Tissue Window: W:400, C:40 -> [-160, 240]
    axs[2].imshow(syn_mid, cmap="gray", vmin=-160, vmax=240)
    axs[2].set_title("Predicted sCT (Soft Tissue Window)\nW:400, C:40 HU")
    axs[2].axis("off")

    # Bone Window: W:1200, C:350 -> [-250, 950]
    axs[3].imshow(syn_mid, cmap="gray", vmin=-250, vmax=950)
    bone_overlay = np.zeros((*syn_mid.shape, 4))
    bone_overlay[syn_mid >= 250.0] = [1.0, 0.2, 0.2, 0.5]
    axs[3].imshow(bone_overlay)
    axs[3].set_title("Predicted sCT (Bone Window + >=250 HU)\nW:1200, C:350 HU")
    axs[3].axis("off")

    plt.tight_layout()
    qc_png = os.path.join(case_out_dir, f"{case_id}_sct_qc_panel.png")
    plt.savefig(qc_png, dpi=180, bbox_inches="tight")
    plt.close()

    total_sec = time.time() - t0_case
    print(f"  [SUCCESS] {case_id} completed in {total_sec:.2f}s -> {case_out_dir}", flush=True)

    return {
        "case_id": case_id,
        "n_slices": nz,
        "native_matrix": f"{nx}x{ny}",
        "slice_thickness_mm": round(dz, 2),
        "native_extent_mm": f"{nx*dx:.1f}x{ny*dy:.1f}x{nz*dz:.1f}",
        "body_voxels_native": body_voxels_nat,
        "mean_hu_body": round(mean_hu, 1),
        "peak_hu_bone": round(max_hu, 1),
        "bone_voxels_250": bone_voxels_250,
        "bone_pct_250": round(bone_voxels_250 / body_voxels_nat * 100, 2),
        "inference_sec": round(inf_sec, 2),
        "total_time_sec": round(total_sec, 2),
        "qc_image": qc_png,
        "dcm_mri_dir": dcm_mri_dir,
        "dcm_syn_dir": dcm_syn_dir
    }


def main():
    parser = argparse.ArgumentParser(description="Predict Synthetic CT on UT-EndoMRI dataset")
    parser.add_argument("--data_root", type=str,
                        default=str(Path(__file__).resolve().parents[1] / "Data" / "UT-EndoMRI" / "UT-EndoMRI"),
                        help="Path to UT-EndoMRI root")
    parser.add_argument("--num_cases", type=int, default=5,
                        help="Number of representative cases to predict (default 5)")
    parser.add_argument("--cases", nargs="+", default=None,
                        help="Optional dataset case IDs to process")
    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join(PROJECT_ROOT, "outputs", "experiments", "synthrad_pretraining",
                                             "synthrad_stage_a_pretrain_20261014_164547", "checkpoints", "best_val_checkpoint_bone_mae.pt"),
                        help="Path to model checkpoint")
    parser.add_argument("--out_dir", type=str,
                        default=os.path.join(PROJECT_ROOT, "outputs", "ut_endomri_predictions"),
                        help="Output directory")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print("=" * 80)
    print("=== ZERO-SHOT SYNTHETIC CT INFERENCE ON UT-EndoMRI DATASET ===")
    print("=" * 80)
    print(f"Data Root:   {args.data_root}")
    print(f"Checkpoint:  {args.checkpoint}")
    print(f"Output Root: {args.out_dir}")
    print(f"Device:      {args.device}")

    # Discover T2 files
    all_t2 = sorted(glob.glob(os.path.join(args.data_root, "**", "*_T2.nii.gz"), recursive=True))
    print(f"\nDiscovered {len(all_t2)} total T2 MRI scans across dataset.", flush=True)

    case_map = {}
    for p in all_t2:
        fname = os.path.basename(p)
        cid = fname.replace("_T2.nii.gz", "")
        case_map[cid] = p

    # Select target cases
    if args.cases:
        target_cases = [c for c in args.cases if c in case_map]
    else:
        d1_cases = [c for c in case_map if c.startswith("D1-")][:3]
        d2_cases = [c for c in case_map if c.startswith("D2-")][:2]
        target_cases = (d1_cases + d2_cases)[:args.num_cases]

    print(f"Selected {len(target_cases)} cases for prediction: {target_cases}\n", flush=True)

    # Load Model
    device = torch.device(args.device)
    model = DualHeadUnet25D(in_channels=5, ngf=64)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    epoch_saved = ckpt.get("epoch", "02")
    print(f"Model loaded successfully (Epoch {epoch_saved}).", flush=True)

    results = []
    for cid in target_cases:
        t2_path = case_map[cid]
        res = process_subject(cid, t2_path, model, args.out_dir, device=device, epoch_label=str(epoch_saved))
        results.append(res)

    res_df = pd.DataFrame(results)
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "prediction_summary.csv")
    res_df.to_csv(csv_path, index=False)

    print("\n" + "=" * 80)
    print("=== UT-EndoMRI PREDICTION COMPLETED ===")
    print("=" * 80)
    cols = ["case_id", "n_slices", "native_matrix", "native_extent_mm", "mean_hu_body", "peak_hu_bone", "bone_pct_250", "total_time_sec"]
    print(res_df[cols].to_string(index=False))
    print(f"\nSummary metrics saved to: {csv_path}")


if __name__ == "__main__":
    main()
