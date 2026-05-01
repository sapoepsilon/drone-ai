"""Evaluate trained YOLO on Anti-UAV-RGBT test split.

For each test sequence: parse visible.json (per-frame bbox + exist), run YOLO
on visible.mp4, match to GT, compute precision/recall/mAP at IoU 0.5.

Anti-UAV-RGBT json format:
  { "exist": [0,1,1,...],   # 1 if drone present
    "gt_rect": [[x,y,w,h], ...]  # GT bbox per frame (top-left, w, h) }
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table
from ultralytics import YOLO

app = typer.Typer(add_completion=False)
console = Console()

ROOT = Path("/root/drone-ai/data/raw/anti-uav-rgbt/test")
WEIGHTS = Path("/root/drone-ai/runs/yolo_drone_v3_ddp/weights/best.pt")


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def eval_seq(model: YOLO, seq_dir: Path, conf_thresh: float, iou_thresh: float) -> dict:
    vid = seq_dir / "visible.mp4"
    ann = json.loads((seq_dir / "visible.json").read_text())
    exist = ann.get("exist", [])
    gts = ann.get("gt_rect", [])

    cap = cv2.VideoCapture(str(vid))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    tp = fp = fn = 0
    iou_sum = 0.0
    iou_count = 0
    confs_for_pr: list[tuple[float, bool]] = []  # (conf, is_tp)
    n_gt_total = 0

    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        gt_present = i < len(exist) and exist[i] and i < len(gts) and gts[i] and len(gts[i]) == 4
        gt_box = gts[i] if gt_present else None
        if gt_present:
            n_gt_total += 1

        results = model.predict(frame, conf=conf_thresh, verbose=False, device="cuda:0")
        boxes = results[0].boxes
        preds: list[tuple[tuple[float, float, float, float], float]] = []
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c in zip(xyxy, confs):
                preds.append(((float(x1), float(y1), float(x2 - x1), float(y2 - y1)), float(c)))

        if gt_present:
            best = (None, 0.0, 0.0)  # (idx, iou, conf)
            for idx, (pb, pc) in enumerate(preds):
                v = iou(pb, gt_box)
                if v > best[1]:
                    best = (idx, v, pc)
            if best[0] is not None and best[1] >= iou_thresh:
                tp += 1
                iou_sum += best[1]; iou_count += 1
                confs_for_pr.append((best[2], True))
                # rest are false positives
                for idx, (_, pc) in enumerate(preds):
                    if idx != best[0]:
                        confs_for_pr.append((pc, False))
                        fp += 1
            else:
                fn += 1
                for _, pc in preds:
                    confs_for_pr.append((pc, False))
                    fp += 1
        else:
            for _, pc in preds:
                confs_for_pr.append((pc, False))
                fp += 1
    cap.release()

    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    miou = iou_sum / iou_count if iou_count else 0.0
    return {
        "frames": n_frames,
        "n_gt": n_gt_total,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": p, "recall": r,
        "mean_iou": miou,
        "confs_for_pr": confs_for_pr,
    }


@app.command()
def run(
    weights: Path = typer.Option(WEIGHTS, "--weights"),
    conf: float = typer.Option(0.25, "--conf"),
    iou_thresh: float = typer.Option(0.5, "--iou"),
    max_seqs: int = typer.Option(0, "--max-seqs", help="0 = all"),
):
    model = YOLO(str(weights))
    seqs = sorted([p for p in ROOT.iterdir() if p.is_dir()])
    if max_seqs > 0:
        seqs = seqs[:max_seqs]
    console.log(f"evaluating on {len(seqs)} test sequences")

    rolled = {"tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0, "iou_count": 0, "n_frames": 0, "n_gt": 0}
    all_confs: list[tuple[float, bool]] = []
    progress = Progress(
        TextColumn("{task.description}"), BarColumn(),
        TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
        console=console,
    )
    with progress:
        tid = progress.add_task("seqs", total=len(seqs))
        for seq in seqs:
            r = eval_seq(model, seq, conf, iou_thresh)
            rolled["tp"] += r["tp"]; rolled["fp"] += r["fp"]; rolled["fn"] += r["fn"]
            rolled["n_frames"] += r["frames"]; rolled["n_gt"] += r["n_gt"]
            rolled["iou_sum"] += r["mean_iou"] * (r["tp"] + r["fn"])
            rolled["iou_count"] += r["tp"]
            all_confs.extend(r["confs_for_pr"])
            progress.advance(tid)

    P = rolled["tp"] / (rolled["tp"] + rolled["fp"]) if (rolled["tp"] + rolled["fp"]) else 0
    R = rolled["tp"] / (rolled["tp"] + rolled["fn"]) if (rolled["tp"] + rolled["fn"]) else 0
    F1 = 2 * P * R / (P + R) if (P + R) else 0
    mIoU = rolled["iou_sum"] / rolled["iou_count"] if rolled["iou_count"] else 0

    # AP@0.5: simple PR-curve AUC
    all_confs.sort(key=lambda x: -x[0])
    n_gt = rolled["tp"] + rolled["fn"]
    cum_tp = cum_fp = 0
    precs, recs = [], []
    for c, is_tp in all_confs:
        if is_tp:
            cum_tp += 1
        else:
            cum_fp += 1
        precs.append(cum_tp / (cum_tp + cum_fp))
        recs.append(cum_tp / n_gt if n_gt else 0)
    ap = 0.0
    if precs:
        for i in range(1, len(recs)):
            ap += precs[i] * (recs[i] - recs[i - 1])

    table = Table(title=f"Anti-UAV-RGBT eval (conf={conf}, IoU={iou_thresh})")
    table.add_column("metric"); table.add_column("value", justify="right")
    table.add_row("sequences", str(len(seqs)))
    table.add_row("frames", str(rolled["n_frames"]))
    table.add_row("frames with GT", str(rolled["n_gt"]))
    table.add_row("TP", str(rolled["tp"]))
    table.add_row("FP", str(rolled["fp"]))
    table.add_row("FN", str(rolled["fn"]))
    table.add_row("Precision", f"{P:.4f}")
    table.add_row("Recall", f"{R:.4f}")
    table.add_row("F1", f"{F1:.4f}")
    table.add_row("mean IoU (TP)", f"{mIoU:.4f}")
    table.add_row("AP@0.5", f"{ap:.4f}")
    console.print(table)


if __name__ == "__main__":
    app()
