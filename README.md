# MRI-to-CT method

Source for the existing pelvic MRI-to-synthetic-CT method: a five-slice 2.5D dual-head U-Net, CT regression and bone segmentation heads, and a loss combining global CT L1, area-normalized bone L1 (weight 3), and segmentation loss.

## Contents

- `model_2p5d_bone_aware/`: network, losses, dataset loader, configuration, training and static checks.
- `scripts/`: image-pair preparation, split freezing, SynthRAD preprocessing/training and MRI inference/export entry points.

The model, loss and preprocessing recipe are preserved. Publication preparation replaces local absolute paths with repository-relative defaults and omits the cohort-specific batch/report runner and its embedded experimental figures. External evaluation, comparison scripts, reports, figures, datasets, manifests and checkpoints are excluded. Validation inside training remains part of the method.

## Setup and use

Use Python 3.10/3.11. Install `requirements.txt` and a PyTorch build appropriate for the machine separately. From this repository root:

```powershell
python -m pip install -r requirements.txt
python model_2p5d_bone_aware/train.py --help
python scripts/train_synthrad_2p5d.py --help
```

Supply the original local inputs and split metadata expected by the selected script. `config_default.json` refers to excluded local manifests and a warm-start checkpoint. Review local input paths and checkpoint configuration before executing. Publishing this code does not run preprocessing, training or inference.

`static_checks.py` includes dataset-dependent checks and requires the corresponding local assets. Syntax checks and a synthetic model/loss smoke check do not establish performance on patient data.

## Related source

- [ROI-SSR](https://github.com/thctech/ROI-SSR)
- [Desktop application](https://github.com/thctech/desktopapp)
- [VR client and backend](https://github.com/thctech/vr-app)

Project code retains the existing [MIT license](LICENSE). No pretrained models or datasets are distributed.
