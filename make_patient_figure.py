"""Patient version of the case A figure (report Figure 7), without technical labels.

Uses only saved files: the test image and the raw maps in outputs/heatmaps/ (written by a2_analysis.ipynb).
No model is loaded. Run from this folder after the notebook:  python make_patient_figure.py
"""
import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
lrp = importlib.import_module("05_lrp")  # only for the paths and the image preprocessing

CASE_FILE = lrp.TEST_ROOT / "glioma_tumor" / "image(67).jpg"  # case A
HEAT = lrp.OUTPUT_DIR / "heatmaps"
OUT = lrp.OUTPUT_DIR / "figures" / "patient_case_A.png"

# Same preprocessing and display scaling as the notebook figures
image = lrp.make_transform()(Image.open(CASE_FILE).convert("RGB"))
gray = image.mean(0).numpy()
r = np.load(HEAT / "case_A_target_glioma_tumor_lrp.npy")
s = np.percentile(np.abs(r), 99.5)
view1 = np.clip(r / (s if s > 0 else 1.0), -1, 1)
view2 = np.load(HEAT / "case_A_target_glioma_tumor_gradcam.npy")

fig, ax = plt.subplots(1, 3, figsize=(14, 5.4))
ax[0].imshow(gray, cmap="gray")
ax[0].set_title("Your scan", fontsize=15)

ax[1].imshow(gray, cmap="gray")
im1 = ax[1].imshow(view1, cmap="seismic", vmin=-1, vmax=1, alpha=np.clip(np.abs(view1) * 1.5, 0, 1) * 0.85)
ax[1].set_title("Computer view 1", fontsize=15)
cb1 = fig.colorbar(im1, ax=ax[1], orientation="horizontal", fraction=0.05, pad=0.04, ticks=[-1, 0, 1])
cb1.ax.set_xticklabels(["spoke against\nthe answer", "no effect", "supported\nthe answer"], fontsize=11)

ax[2].imshow(gray, cmap="gray")
im2 = ax[2].imshow(view2, cmap="jet", alpha=0.45, vmin=0, vmax=1)
ax[2].set_title("Computer view 2", fontsize=15)
cb2 = fig.colorbar(im2, ax=ax[2], orientation="horizontal", fraction=0.05, pad=0.04, ticks=[0, 1])
cb2.ax.set_xticklabels(["counted\nvery little", "counted\nthe most"], fontsize=11)

for a in ax:
    a.axis("off")
# Keep the three image panels the same size (the first panel has no colour key)
fig.colorbar(im2, ax=ax[0], orientation="horizontal", fraction=0.05, pad=0.04).ax.set_visible(False)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT)
