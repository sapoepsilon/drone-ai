"""Convert pathikg/drone-detection-dataset (Parquet, COCO-style) to Ultralytics YOLO format.

Output:
  data/yolo/
    images/{train,val}/*.jpg
    labels/{train,val}/*.txt   (cls cx cy w h, normalized 0..1)
    dataset.yaml
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import typer
from PIL import Image
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn

app = typer.Typer(add_completion=False)
console = Console()

SRC = Path("/root/drone-ai/data/raw/drone-yolo/data")
DST = Path("/root/drone-ai/data/yolo")


@app.command()
def run(
    val_frac: float = typer.Option(0.05, "--val-frac"),
    seed: int = typer.Option(42, "--seed"),
):
    img_train = DST / "images/train"; img_val = DST / "images/val"
    lbl_train = DST / "labels/train"; lbl_val = DST / "labels/val"
    for d in (img_train, img_val, lbl_train, lbl_val):
        d.mkdir(parents=True, exist_ok=True)

    train_files = sorted(SRC.glob("train-*.parquet"))
    test_files  = sorted(SRC.glob("test-*.parquet"))
    console.log(f"train parquet files: {len(train_files)}  test: {len(test_files)}")

    import random
    rng = random.Random(seed)

    progress = Progress(
        TextColumn("{task.description}"), BarColumn(),
        TextColumn("{task.completed}"), TimeElapsedColumn(), console=console,
    )
    n_train = n_val = n_skip = 0
    n_bad_box = 0

    def emit(rec, split: str):
        nonlocal n_train, n_val, n_skip, n_bad_box
        img_bytes = rec["image"]["bytes"] if isinstance(rec["image"], dict) else rec["image"]
        try:
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            n_skip += 1
            return
        W, H = img.size
        objs = rec["objects"]
        bboxes = objs.get("bbox") or []
        cats = objs.get("category") or []
        if not bboxes:
            n_skip += 1
            return
        lines = []
        for box, cat in zip(bboxes, cats):
            x, y, bw, bh = box
            if bw <= 0 or bh <= 0:
                n_bad_box += 1
                continue
            cx = (x + bw / 2) / W
            cy = (y + bh / 2) / H
            nw = bw / W
            nh = bh / H
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            nw = max(0.0, min(1.0, nw))
            nh = max(0.0, min(1.0, nh))
            lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
        if not lines:
            n_skip += 1
            return
        img_id = rec["image_id"]
        if split == "train":
            n_train += 1
            (img_train / f"{img_id}.jpg").write_bytes(img_bytes if isinstance(img_bytes, bytes) else img_bytes.tobytes())
            (lbl_train / f"{img_id}.txt").write_text("\n".join(lines))
        else:
            n_val += 1
            (img_val / f"{img_id}.jpg").write_bytes(img_bytes if isinstance(img_bytes, bytes) else img_bytes.tobytes())
            (lbl_val / f"{img_id}.txt").write_text("\n".join(lines))

    with progress:
        for files, default_split in [(train_files, "train"), (test_files, "val")]:
            for fp in files:
                tid = progress.add_task(fp.name, total=None)
                tbl = pq.read_table(fp)
                rows = tbl.to_pylist()
                progress.update(tid, total=len(rows))
                for row in rows:
                    split = "val" if (default_split == "train" and rng.random() < val_frac) else default_split
                    emit(row, split)
                    progress.advance(tid)

    yaml = f"""path: {DST}
train: images/train
val: images/val
nc: 1
names: [drone]
"""
    (DST / "dataset.yaml").write_text(yaml)
    console.log(f"[green]done[/] train={n_train} val={n_val} skipped={n_skip} bad_boxes={n_bad_box}")
    console.log(f"yaml: {DST / 'dataset.yaml'}")


if __name__ == "__main__":
    app()
