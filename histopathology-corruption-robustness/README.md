# Histopathology Corruption Robustness — EfficientNet-B0 vs ViT-B-16

Reproduction and corruption-robustness analysis of EfficientNet-B0 and ViT-B-16 on the
[HMU-GC-HE-30K gastric cancer histopathology dataset](https://doi.org/10.1038/s41597-025-04489-9),
covering an 8-class tumour-microenvironment classification task.

> **Status.** This repository contains the code and protocol for an active research
> project. The manuscript is in preparation. The notebooks here demonstrate the full
> pipeline end-to-end; the headline findings reported below come from the full 10-fold
> cross-validation experiments described in the manuscript.

## What this project does

The HMU-GC-HE-30K dataset releases an 8-class tumour-microenvironment (TME) annotation
over H&E patches from gastric cancer slides. The original dataset paper reports clean
classification performance for EfficientNet-B0 and ViT-B-16. This project takes that
baseline as a starting point and asks a different question:

**How does each architecture's classification performance change when the test patches
are degraded by clinically realistic image corruptions, and where do the failures
concentrate?**

The corruption framework is adapted from
[Hendrycks and Dietterich (2019)](https://openreview.net/forum?id=HJz6tiCqYm),
applied at controlled severities to four perturbation types (brightness, contrast,
Gaussian blur, additive Gaussian noise). The robustness summary is reported with the
relative mean Corruption Error (rmCE), and per-class recall and confusion-drift
analyses identify *which* tumour-microenvironment classes lose the most accuracy under
*which* corruption.

## Headline findings (from the in-prep manuscript)

Findings below come from full 10-fold stratified cross-validation runs, evaluated on a
held-out 20% independent test set. The notebooks in this repository reproduce the
pipeline that produces these numbers; running them with reduced fold counts will
produce qualitatively similar but smaller-sample results.

- **Clean baseline reproduced.** EfficientNet-B0 reaches mean macro AUC 0.964 ± 0.001
  across 10 folds, matching the 0.96 reported in the dataset paper.
- **Brightness perturbation is the most damaging corruption for EfficientNet.**
  At brightness severity 0.30, mucus, stroma, and tumour-epithelium recall collapse by
  0.51 to 0.68 absolute on EfficientNet.
- **Failures are structured, not uniform.** Under brightness corruption, mucus shifts
  toward adipose, stroma toward muscle, and tumour epithelium toward debris. These are
  consistent confusion drifts, not increased uncertainty.
- **ViT degrades less but starts weaker.** ViT-B-16 has a substantially lower clean
  baseline (mean macro F1 0.55) but is more uniform under corruption.
- **Per-class drift framing matters clinically.** Aggregate AUC stays high under several
  corruptions while per-class recall collapses on tissues that the model was previously
  reading well on clean data. This means high clean AUC alone is not a sufficient
  deployment readiness signal.

The full table of results, per-corruption rmCE values, and the confusion-drift analysis
are reported in the manuscript.

## Repository contents

```
histopathology-corruption-robustness/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_efficientnet_training.ipynb   Train EfficientNet-B0, evaluate on clean test
│   ├── 02_vit_training.ipynb            Train ViT-B-16 with same protocol
│   └── 03_corruption_analysis.ipynb     Load both models, run corruption sweep   [pending]
└── figures/                              Output figures from notebook runs
```

## Reproducing the pipeline

The notebooks are written against [Kaggle](https://www.kaggle.com/) because the dataset
is mirrored there and the GPU compute is free. They run elsewhere with minor path
edits.

### On Kaggle

1. Create a new Kaggle notebook.
2. Click **Add Data** in the right sidebar.
3. Search for `hmu-gc-he-30k` (mirrored under user `abdulbasitzia`) and attach it.
4. Save the notebook to mount the dataset under `/kaggle/input/`.
5. In the notebook settings, set **Accelerator** to GPU T4. (The P100 option may
   cause `cudaErrorNoKernelImageForDevice` with current PyTorch builds.)
6. Verify your phone with Kaggle so you can toggle **Internet** on. This is required
   so that `torchvision` can download ImageNet pretrained weights for both backbones.
7. Upload `01_efficientnet_training.ipynb` and run end to end. It writes per-fold
   checkpoints to `/kaggle/working/saved_models/` and figures to `/kaggle/working/figures/`.
8. Upload `02_vit_training.ipynb` and repeat. Notebook 2 reuses the splits created by
   notebook 1 (deterministic from `SEED = 42`), so the test-set patches are identical.
9. Once notebooks 1 and 2 have run, upload `03_corruption_analysis.ipynb` and run.

For a quick smoke test, set `n_folds = 2` in the training cells. For the full
reproduction, set `n_folds = 10`. ViT training at the full setting takes several hours
on a Kaggle T4 and is best run via **Save Version → Save & Run All (Commit)**.

### Locally

Edit the path constants near the top of each notebook:

```python
DATA_ROOT = Path("path/to/HMU-GC-HE-30K/all_image")
PROJECT_ROOT = Path("path/to/working/directory")
```

The dataset folder layout is described in the dataset access markdown cell of each
notebook. Install requirements with:

```bash
pip install -r requirements.txt
```

A CUDA-capable GPU is recommended. The notebooks fall back to MPS (Apple Silicon) and
CPU automatically.

## Methods at a glance

- **Dataset:** HMU-GC-HE-30K, 8 tumour-microenvironment tissue classes, 224×224 H&E
  patches, ~31k patches total.
- **Splits:** 20% stratified independent test, 10-fold stratified cross-validation on
  the remaining 80%. All splits regenerated from a fixed seed and shipped as CSVs.
- **Architectures:** EfficientNet-B0 and ViT-B-16, both initialised from torchvision
  ImageNet-1k pretrained weights. The classifier head is replaced with
  `Dropout(0.3) → Linear(num_classes)` for both.
- **Optimization:** Adam, learning rate `1e-3`, weight decay `1e-4`, cross-entropy loss.
  Batch size 32 (EfficientNet) and 16 (ViT). Up to 30 epochs with patience-5 early
  stopping on validation loss.
- **Corruptions:** Brightness scaling (factors 1.10, 1.20, 1.30), contrast reduction
  (factors 0.90, 0.80, 0.70), Gaussian blur (σ ∈ {0.5, 1.0, 1.5}), and additive
  Gaussian noise (σ ∈ {0.01, 0.02, 0.03}). The clean condition (severity 0) is the
  reference point.
- **Robustness metric:** Relative mean Corruption Error (rmCE) per model per corruption,
  averaged across folds. Per-class recall drop and confusion-drift matrices are
  computed in addition to the aggregate metric.

## Reference

Lou, S., Ji, J., Li, H., Zhang, X., Jiang, Y., Hua, M., Chen, K., Ge, K., Zhang, Q.,
Wang, L., Han, P., Cao, L. (2025). *A large histological images dataset of gastric
cancer with tumour microenvironment annotation for AI*. **Scientific Data**, 12, 138.
[https://doi.org/10.1038/s41597-025-04489-9](https://doi.org/10.1038/s41597-025-04489-9)

Hendrycks, D. and Dietterich, T. (2019). *Benchmarking neural network robustness to
common corruptions and perturbations*. International Conference on Learning
Representations.
[https://openreview.net/forum?id=HJz6tiCqYm](https://openreview.net/forum?id=HJz6tiCqYm)

## Citation

If you use this code in academic work, please cite:

```
Zia, A. B., and Foulds, I. G. (in preparation). Robustness evaluation of EfficientNet
and ViT on gastric cancer histopathology images.
```

## Author

**Abdul Basit Zia**, PhD
School of Engineering, University of British Columbia, Okanagan Campus
[abdulbasit.zia@ubc.ca](mailto:abdulbasit.zia@ubc.ca)
ORCID: [0009-0002-1449-9837](https://orcid.org/0009-0002-1449-9837)

## License

MIT. See [`LICENSE`](LICENSE).
