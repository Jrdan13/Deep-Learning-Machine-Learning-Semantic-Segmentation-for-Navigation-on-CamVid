"""Constants and helpers shared by the training, evaluation, navigation-metric, figure and demo scripts.

Keeping the class list, the navigation grouping and the driving corridor (ROI) in one place means
the scripts cannot drift apart. This module does not import torch at the top, so scripts that do
not need it (make_figures.py, demo.py --help) stay light."""
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "camvid"
CKPT = ROOT / "checkpoints"
OUT = ROOT / "results"
RUNS = OUT / "runs"
FIG = OUT / "figures"

# ---------------------------------------------------------------- classes
CLASSES = ["Sky", "Building", "Pole", "Road", "Pavement", "Tree",
           "SignSymbol", "Fence", "Car", "Pedestrian", "Bicyclist"]
VOID = len(CLASSES)  # label 11: ignored in the loss and in all metrics
N_CLASSES = len(CLASSES)
ROAD, PAVE, CAR = (CLASSES.index(c) for c in ("Road", "Pavement", "Car"))
ARCH_LABEL = {"unet": "U-Net", "fcn": "FCN-8s", "deeplabv3plus": "DeepLabV3+"}

# ---------------------------------------------------------------- navigation grouping
# 0 = Drivable (Road), 1 = Obstacle (everything else), 2 = Other (Sky, Pavement)
GROUP = np.full(N_CLASSES, 1, dtype=np.int64)
GROUP[ROAD] = 0
GROUP[[CLASSES.index("Sky"), PAVE]] = 2
GROUP_NAMES = ["Drivable", "Obstacle", "Other"]
NAV_COLORS = np.array([[0, 200, 0], [220, 30, 30], [140, 140, 140]], dtype=np.uint8)

# Standard CamVid colors (+ black for Void)
PALETTE = np.array([
    [128, 128, 128], [128, 0, 0], [192, 192, 128], [128, 64, 128],
    [60, 40, 222], [128, 128, 0], [192, 128, 128], [64, 64, 128],
    [64, 0, 128], [64, 64, 0], [0, 128, 192], [0, 0, 0]], dtype=np.uint8)

# ---------------------------------------------------------------- driving corridor (ROI)
H0 = 360          # original CamVid height (the dataset pads to 384)
H, W = 384, 480   # padded network input size


def roi_mask():
    """Trapezoid in front of the vehicle (fractions of the 360x480 image): bottom corners at 5% and
    95% of the width on the bottom row, top corners at 38% and 62% of the width at half the height.
    Returns (boolean mask of size 384x480, polygon points)."""
    import cv2
    pts = np.array([[int(0.05 * W), H0], [int(0.95 * W), H0],
                    [int(0.62 * W), int(0.50 * H0)], [int(0.38 * W), int(0.50 * H0)]], np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [pts], 1)
    return m.astype(bool), pts


# ---------------------------------------------------------------- runs and models
def get_device():
    """CUDA if available, otherwise CPU (works, but training on CPU is very slow)."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_config(name, default=None):
    """Settings of a finished run from results/runs/<name>/config.json (default if it has none)."""
    p = RUNS / name / "config.json"
    return json.loads(p.read_text()) if p.exists() else default


def run_arch(name):
    cfg = run_config(name)
    return cfg.get("arch", "unet") if cfg else "unet"


def load_model(name, device, arch=None):
    """Build the architecture of run <name> and load checkpoints/<name>/best.pt into it."""
    import torch
    from model import build_model
    model = build_model(arch or run_arch(name), pretrained=False).to(device)
    model.load_state_dict(torch.load(CKPT / name / "best.pt", map_location=device))
    return model.eval()
