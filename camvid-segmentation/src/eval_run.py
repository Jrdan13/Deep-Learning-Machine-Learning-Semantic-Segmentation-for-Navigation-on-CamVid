import argparse
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import (CAR, CLASSES, DATA, GROUP, OUT, PAVE, ROAD, RUNS, VOID,
                    get_device, load_model, roi_mask, run_config)
from dataset import CamVidDataset
from model import NUM_CLASSES

TABLE = OUT / "ablation.csv"
N = NUM_CLASSES
COLS = ["name", "aug", "loss", "val_best_miou", "val_last5_miou", "test_miou", "test_dice",
        "road_iou", "roi_obstacle_to_drivable", "roi_pavement_to_road", "car_to_road"]
# Runs made before the run logger existed have no config.json; this is the original model's setup.
LEGACY_CFG = {"aug": "mild", "loss": "ce_dice", "class_weights": True}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    name = ap.parse_args().name

    dev = get_device()
    cfg = run_config(name, LEGACY_CFG)
    model = load_model(name, dev, cfg.get("arch", "unet"))
    dl = DataLoader(CamVidDataset(DATA, "test"), 4, shuffle=False, num_workers=0)

    group = torch.tensor(GROUP, device=dev)
    roi = torch.from_numpy(roi_mask()[0]).to(dev)  # same driving corridor as nav_metrics.py
    conf = torch.zeros(N * N, dtype=torch.long, device=dev)
    c3 = torch.zeros(9, dtype=torch.long, device=dev)    # 3-group matrix inside the ROI
    pav = torch.zeros(2, dtype=torch.long, device=dev)   # ROI pavement pixels, called road
    car = torch.zeros(2, dtype=torch.long, device=dev)   # car pixels, called road
    for x, y in dl:
        x, y = x.to(dev), y.to(dev)
        pred = model(x).argmax(1)
        keep = y != VOID
        conf += torch.bincount(y[keep] * N + pred[keep], minlength=N * N)
        idx = group[y.clamp(max=VOID - 1)] * 3 + group[pred]
        c3 += torch.bincount(idx[keep & roi], minlength=9)
        pv = (y == PAVE) & roi
        pav += torch.stack([pv.sum(), (pv & (pred == ROAD)).sum()])
        cr = y == CAR
        car += torch.stack([cr.sum(), (cr & (pred == ROAD)).sum()])

    c = conf.view(N, N).cpu().numpy().astype(float)
    den = c.sum(0) + c.sum(1)
    iou = np.diag(c) / np.maximum(den - np.diag(c), 1)
    dice = 2 * np.diag(c) / np.maximum(den, 1)
    g = c3.view(3, 3).cpu().numpy().astype(float)
    pav, car = pav.cpu().numpy(), car.cpu().numpy()

    loss_label = cfg["loss"] + ("+w" if cfg.get("class_weights") else "")
    vb = v5 = ""
    log_path = RUNS / name / "log.csv"
    if log_path.exists():
        with open(log_path) as f:
            v = [float(r["val_miou"]) for r in csv.DictReader(f)]
        vb, v5 = f"{max(v):.4f}", f"{np.mean(v[-5:]):.4f}"

    row = dict(zip(COLS, [
        name, cfg["aug"], loss_label, vb, v5, f"{iou.mean():.4f}", f"{dice.mean():.4f}",
        f"{iou[ROAD]:.4f}", f"{100 * g[1, 0] / g[1].sum():.2f}",
        f"{100 * pav[1] / max(pav[0], 1):.2f}", f"{100 * car[1] / max(car[0], 1):.2f}"]))

    rows = []
    if TABLE.exists():
        with open(TABLE, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] != name]
    rows.append(row)
    with open(TABLE, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLS)
        wr.writeheader()
        wr.writerows(rows)

    per_class = [f"  {n:<11} IoU {i:.4f}  Dice {d:.4f}" for n, i, d in zip(CLASSES, iou, dice)]
    (RUNS / name).mkdir(parents=True, exist_ok=True)
    (RUNS / name / "test_per_class.txt").write_text("\n".join(per_class), encoding="utf-8")
    print("| " + " | ".join(COLS) + " |")
    for r in rows:
        print("| " + " | ".join(r[k] for k in COLS) + " |")
    print(f"\nTest per-class ({name}):\n" + "\n".join(per_class))
    print("\nSaved", TABLE)


if __name__ == "__main__":
    main()
