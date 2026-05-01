"""Use Qwen2.5-VL-7B as teacher to caption Anti-UAV-RGBT training frames.

Output: data/dataset_caps/{train,val}.jsonl with (image, caption) pairs.
Captions describe drone scenes — compact, factual, useful for fine-tuning
Gemma 4 31B as the pipeline's captioner stage.
"""
from __future__ import annotations

import io
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import torch
import typer
from PIL import Image
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

app = typer.Typer(add_completion=False)
console = Console()

ROOT = Path("/root/drone-ai/data/raw/anti-uav-rgbt")
OUT_FRAMES = Path("/root/drone-ai/data/dataset_caps/frames")
OUT_DIR = Path("/root/drone-ai/data/dataset_caps")

USER_PROMPT = (
    "This is a still from an anti-UAV surveillance camera. Describe the scene "
    "in one short sentence: drone presence (yes/no), approximate position in "
    "the frame, sky/cloud conditions, and any other visible features."
)


def sample_frames(seq_dir: Path, n_per_seq: int, max_long_side: int) -> list[tuple[Image.Image, dict]]:
    vid = seq_dir / "visible.mp4"
    ann_path = seq_dir / "visible.json"
    if not vid.exists() or not ann_path.exists():
        return []
    ann = json.loads(ann_path.read_text())
    exist = ann.get("exist", [])
    gts = ann.get("gt_rect", [])
    cap = cv2.VideoCapture(str(vid))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_frames <= 0:
        cap.release()
        return []
    n_frames = min(n_frames, len(exist), len(gts))
    drone_frames = [i for i in range(n_frames) if exist[i] and gts[i] and len(gts[i]) == 4]
    nondrone_frames = [i for i in range(n_frames) if not exist[i] or not gts[i]]
    n_drone = max(1, int(n_per_seq * 0.8))
    n_nond = max(0, n_per_seq - n_drone)
    picks = (random.sample(drone_frames, min(n_drone, len(drone_frames))) +
             random.sample(nondrone_frames, min(n_nond, len(nondrone_frames))))
    out: list[tuple[Image.Image, dict]] = []
    for fi in sorted(picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        if max(h, w) > max_long_side:
            scale = max_long_side / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        meta = {"seq": seq_dir.name, "frame": fi, "exist": int(exist[fi]),
                "gt_rect": gts[fi] if exist[fi] else None}
        out.append((img, meta))
    cap.release()
    return out


@app.command()
def run(
    split: str = typer.Option("train", "--split"),
    n_per_seq: int = typer.Option(5, "--n-per-seq"),
    max_long_side: int = typer.Option(896, "--max-long-side"),
    seed: int = typer.Option(42, "--seed"),
    val_frac: float = typer.Option(0.05, "--val-frac"),
    device: str = typer.Option("cuda:0", "--device"),
    quant: str = typer.Option("bf16", "--quant"),
):
    random.seed(seed)
    OUT_FRAMES.mkdir(parents=True, exist_ok=True)
    seqs = sorted([p for p in (ROOT / split).iterdir() if p.is_dir()])
    console.log(f"found {len(seqs)} {split} sequences")

    kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": device, "attn_implementation": "sdpa"}
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        kwargs.pop("dtype", None)
    console.log(f"loading Qwen2.5-VL-7B teacher on {device} ({quant})")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", **kwargs)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

    rows: list[dict] = []
    progress = Progress(
        TextColumn("{task.description}"), BarColumn(),
        TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
        console=console,
    )
    with progress:
        tid = progress.add_task("captioning", total=len(seqs))
        for seq in seqs:
            samples = sample_frames(seq, n_per_seq, max_long_side)
            for img, meta in samples:
                msgs = [{"role": "user", "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": USER_PROMPT},
                ]}]
                inputs = processor.apply_chat_template(
                    msgs, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt",
                ).to(model.device)
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
                trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
                caption = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
                caption = re.sub(r"\s+", " ", caption)
                stem = f"{meta['seq']}_f{meta['frame']:05d}.jpg"
                fpath = OUT_FRAMES / stem
                img.save(fpath, quality=88)
                rows.append({"image": str(fpath), "caption": caption, **{k: v for k, v in meta.items() if k != "seq"}})
            progress.advance(tid)

    random.shuffle(rows)
    n_val = max(8, int(len(rows) * val_frac))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]
    train_path = OUT_DIR / "train.jsonl"; val_path = OUT_DIR / "val.jsonl"
    with train_path.open("w") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w") as fh:
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    console.log(f"[green]wrote[/] train={len(train_rows)} val={len(val_rows)}")
    print("\n=== sample captions ===")
    for r in train_rows[:5]:
        print(f"  caption: {r['caption']}")
        print(f"  image:   {r['image']}\n")


if __name__ == "__main__":
    app()
