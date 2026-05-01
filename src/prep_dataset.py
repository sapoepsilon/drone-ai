"""Build (frame, caption) training pairs from downloaded Dattalion clips.

Caption = cleaned filename. Frames sampled evenly through each video.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import cv2
import typer
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn

app = typer.Typer(add_completion=False, help="Dataset prep")
console = Console()

ROOT = Path("/root/drone-ai")
RAW = ROOT / "data/raw/dattalion_train"
DEST_FRAMES = ROOT / "data/dataset/frames"
DEST_JSONL = ROOT / "data/dataset/train.jsonl"

# Clean noise tokens off the filename to leave a usable caption.
NOISE_RX = [
    re.compile(r"^\d+\s+"),
    re.compile(r"\.(mp4|mov|m4v|MP4|MOV|M4V)$", re.IGNORECASE),
    re.compile(r"\b(BS|ST|Trusted|Official|Not Verified|Verified|Stories?|Video)\b", re.IGNORECASE),
    re.compile(r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\d{1,2}\b"),
    re.compile(r"\b(JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER)\b", re.IGNORECASE),
    re.compile(r"\b20\d{2}\b"),
    re.compile(r"\s+_+\s*"),
]
WS_RX = re.compile(r"\s{2,}")
PUNCT_FIX = re.compile(r"\s+([,.])")


def clean_caption(filename: str) -> str:
    name = Path(filename).name
    for rx in NOISE_RX:
        name = rx.sub(" ", name)
    name = WS_RX.sub(" ", name).strip(" -_,.")
    name = PUNCT_FIX.sub(r"\1", name)
    if name and not name[0].isupper():
        name = name[0].upper() + name[1:]
    if name and not name.endswith("."):
        name = name + "."
    return name


def sample_frames(video: Path, n: int = 4) -> list[tuple[int, "cv2.Mat"]]:
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return []
    skip_pct = 0.10
    start = int(total * skip_pct)
    end = int(total * (1 - skip_pct))
    if end - start < n:
        start, end = 0, max(1, total - 1)
    targets = [int(start + (end - start) * i / max(1, n - 1)) for i in range(n)]
    out: list[tuple[int, "cv2.Mat"]] = []
    for t in targets:
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, frame = cap.read()
        if ok and frame is not None:
            out.append((t, frame))
    cap.release()
    return out


@app.command()
def build(
    frames_per_clip: int = typer.Option(4, "--frames-per-clip"),
    min_caption_words: int = typer.Option(4, "--min-caption-words"),
    max_long_side: int = typer.Option(896, "--max-long-side"),
    val_frac: float = typer.Option(0.05, "--val-frac"),
):
    DEST_FRAMES.mkdir(parents=True, exist_ok=True)
    videos = sorted([p for p in RAW.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".m4v"}])
    console.log(f"videos found: {len(videos)}")

    rows: list[dict] = []
    skipped_short_caption = 0
    skipped_no_frames = 0
    progress = Progress(
        TextColumn("{task.description}"), BarColumn(),
        TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
        console=console,
    )
    with progress:
        tid = progress.add_task("extract", total=len(videos))
        for v in videos:
            progress.advance(tid)
            rel = v.relative_to(RAW)
            caption = clean_caption(rel.as_posix())
            if len(caption.split()) < min_caption_words:
                skipped_short_caption += 1
                continue
            frames = sample_frames(v, frames_per_clip)
            if not frames:
                skipped_no_frames += 1
                continue
            stem = re.sub(r"[^A-Za-z0-9]+", "_", rel.with_suffix("").as_posix()).strip("_")[:120]
            for idx, (frame_idx, frame) in enumerate(frames):
                h, w = frame.shape[:2]
                if max(h, w) > max_long_side:
                    scale = max_long_side / max(h, w)
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
                fname = f"{stem}__f{idx:02d}.jpg"
                fpath = DEST_FRAMES / fname
                cv2.imwrite(str(fpath), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                rows.append({
                    "image": str(fpath),
                    "caption": caption,
                    "video": str(rel),
                    "frame_idx": frame_idx,
                })

    import random
    random.seed(7)
    random.shuffle(rows)
    n_val = max(8, int(len(rows) * val_frac))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    DEST_JSONL.parent.mkdir(parents=True, exist_ok=True)
    train_path = DEST_JSONL
    val_path = DEST_JSONL.with_name("val.jsonl")
    with train_path.open("w") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w") as fh:
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    console.log(f"[green]wrote[/] train={len(train_rows)} val={len(val_rows)}  skip_caption={skipped_short_caption} skip_frames={skipped_no_frames}")
    console.log(f"  {train_path}")
    console.log(f"  {val_path}")
    print("\n=== sample rows ===")
    for r in train_rows[:3]:
        print(f"  caption: {r['caption']}\n  image:   {r['image']}\n")


if __name__ == "__main__":
    app()
