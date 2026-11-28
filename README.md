# Explainable AI for Brain MRI Tumour Classification

A VGG16 model classifies brain MRI slices into four classes: glioma, meningioma, no tumour and pituitary tumour.
Two explanation methods show which image areas the model uses: **LRP** (Layer-wise Relevance Propagation) and **Grad-CAM**.

- Dataset: [SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet) (commit `3ea9f4e`)
- Starter code: `05_lrp.py` from [deepfindr/xai-series](https://github.com/deepfindr/xai-series) (commit `9154241`)

## What was done

1. **Data:** 2870 training and 394 test images in four class folders.
   88 `no_tumor` test images are exact copies of training images, so the results are also given without them.
2. **Training (`05_lrp.py`):** ImageNet-pretrained VGG16, 4 outputs, all layers trained.
   15% of the training images (split by class, copies kept together) select the best epoch. The test set is not used for training or selection.
3. **Fixes to the starter code:** automatic device selection (CUDA, MPS or CPU), correct test folder, evaluation mode,
   seeds, saved checkpoint, selectable target class, z^B rule for the first LRP layer, and safe division to stop `NaN` values.
4. **Evaluation and explanations (`a2_analysis.ipynb`):** test metrics, confusion matrices, LRP and Grad-CAM figures for selected cases,
   and three explanation metrics (share of the map inside the head, LRP and Grad-CAM agreement, and a deletion test).

## Main results

| Test set | Images | Accuracy | Macro F1 |
|---|---|---|---|
| All test images | 394 | 0.754 | 0.730 |
| Without copies of training images | 306 | 0.690 | 0.640 |

- The best validation accuracy is 0.940 (epoch 9), but the test accuracy is lower.
- Glioma is the weakest class (recall 0.31). 39 of 289 tumour images are predicted as "no tumour".
- In the deletion test (306 images, lower is better), LRP (0.348) is better than random (0.413), and Grad-CAM (0.477) is not.

**Confusion matrices** (rows = true class, columns = predicted class)

![Confusion matrices](outputs/figures/confusion_matrices.png)

**Example: correct glioma prediction (case A)**: A = MRI, B = LRP (red = for, blue = against), C = Grad-CAM (red = strong evidence)

![Case A](outputs/figures/case_A_target_glioma_tumor.png)

**Example: missed tumour (case F)**: a meningioma image predicted as "no tumour"

![Case F](outputs/figures/case_F_target_no_tumor.png)

**Deletion test**: the most important image squares are made black step by step. A faster drop means a more truthful map.

<img src="outputs/figures/deletion_curves.png" alt="Deletion curves" width="500">

All figures are in [`outputs/figures/`](outputs/figures/).

The heatmaps show what the model uses. They do not show the tumour location: the dataset has no tumour masks and no clinician reviewed the maps.

## Package contents

```
README.md              this file
requirements.txt       Python packages
05_lrp.py              training script, model, data loading and LRP
a2_analysis.ipynb      evaluation, Grad-CAM, case figures and metrics (saved with all outputs)
make_patient_figure.py patient version of the case A figure, from the saved maps (no model)
checkpoints/           trained model brain_vgg16.pth (537 MB, epoch 9; in the ZIP only)
outputs/               results (CSV, JSON), training log (train_log_colab.txt)
outputs/figures/       all figures used in the report
outputs/heatmaps/      raw LRP and Grad-CAM maps of the report cases (.npy, unscaled)
data/brain_mri/        image folders (empty; see step 2)
```

The ZIP and the GitHub repository have the same files, except the checkpoint:
GitHub does not accept files larger than 100 MB.

To see the results without running anything, open `a2_analysis.ipynb` or the files in `outputs/`.

## How to run

**1. Make the environment** (Python 3.11)

```bash
conda create -n xai-a2 python=3.11 -y
conda activate xai-a2
pip install -r requirements.txt
```

**2. Get the data** (skip this step if `data/brain_mri/training` and `data/brain_mri/testing` already contain the four class folders)

```bash
git clone https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet.git ../dataset
mkdir -p data/brain_mri/training data/brain_mri/testing
cp -r ../dataset/Training/. data/brain_mri/training/
cp -r ../dataset/Testing/.  data/brain_mri/testing/
```

Each of `training/` and `testing/` must contain exactly `glioma_tumor`, `meningioma_tumor`, `no_tumor` and `pituitary_tumor`.

**3. Train (optional)** (about 10 min on an NVIDIA T4, about 30 min on an Apple M4)

The trained checkpoint is included, so this step is only needed to retrain. Retraining overwrites
`checkpoints/brain_vgg16.pth` and the training records in `outputs/`, and GPU differences can give slightly different weights.

```bash
python 05_lrp.py
```

Options: `python 05_lrp.py --help` (defaults: 10 epochs, batch 32, learning rate 1e-5, seed 42).

**4. Evaluate and explain**

Open `a2_analysis.ipynb` from this folder, select the `xai-a2` kernel and run all cells (about 5 minutes).
It loads `checkpoints/brain_vgg16.pth` and writes the results to `outputs/` and the figures to `outputs/figures/`.
Then run `python make_patient_figure.py` for the patient figure (`outputs/figures/patient_case_A.png`).

**Google Colab (alternative):** upload and unzip this package, open `a2_analysis.ipynb`, and add a first cell
`%cd /content/<unzipped folder>` so that the notebook runs inside the package folder. Do step 2 in that folder if the
images are not included, then run all cells. PyTorch and the other packages are already installed in Colab.
