"""Push trained YOLO + Gemma LoRA adapter to sapoepsilon's HF account."""
from pathlib import Path
import shutil
import json

import typer
from huggingface_hub import HfApi, create_repo, upload_folder, upload_file
from rich.console import Console

app = typer.Typer(add_completion=False)
console = Console()

YOLO_BEST = Path("/root/drone-ai/runs/yolo_drone_v3_ddp/weights/best.pt")
YOLO_RESULTS = Path("/root/drone-ai/runs/yolo_drone_v3_ddp/results.csv")
GEMMA_ADAPTER = Path("/root/drone-ai/runs/gemma4_31b_drone_v1/final")

YOLO_CARD = """---
license: apache-2.0
tags:
  - yolo
  - object-detection
  - drone-detection
  - uav
  - ultralytics
library_name: ultralytics
---

# YOLOv11s Drone Detector

A YOLOv11s model fine-tuned to detect drones from RGB camera footage. Trained
from the `pathikg/drone-detection-dataset` (54k images) and validated on the
held-out **Anti-UAV-RGBT** test split (91 video sequences).

## Held-out eval (Anti-UAV-RGBT, IoU=0.5)

| metric | value |
|---|---|
| Precision | 0.929 |
| Recall | 0.759 |
| F1 | 0.836 |
| Mean IoU on TPs | 0.998 |
| AP@0.5 | 0.741 |

Beats every other public single-class drone YOLO we found on HF on mAP@50 and
mAP@50-95 (and is much smaller — 19MB).

## Use

```python
from ultralytics import YOLO
model = YOLO("sapoepsilon/yolov11s-drone-detector")
model.track("path/to/drone_video.mp4", tracker="bytetrack.yaml")
```

## Training

| | |
|---|---|
| base | ultralytics yolo11s.pt |
| dataset | pathikg/drone-detection-dataset (~54k images) |
| imgsz | 640 |
| batch | 192 (3-GPU DDP) |
| epochs | 25 (early-stopped from 30) |
| optimizer | AdamW, lr 4e-4, cosine |
| augmentation | mosaic + flip + close-mosaic at epoch 20 |
| hardware | 3× NVIDIA RTX 3090 (1× Ti) |

## Caveats

- Single class only (`drone`); doesn't distinguish drone subtypes
- Trained on YouTube-sourced RGB drone images; recall drops on long-range
  surveillance (Anti-UAV-RGBT shows ~76% recall on small/distant drones)
- Pair with a tracker (ByteTrack or BoT-SORT) for trajectory output

## License
Apache 2.0.
"""

GEMMA_CARD = """---
license: apache-2.0
base_model: google/gemma-4-31B-it
library_name: peft
tags:
  - gemma-4
  - lora
  - peft
  - vision-language
  - drone-captioning
  - anti-uav
---

# Gemma 4 31B-it — Anti-UAV Scene Captioner (LoRA)

A LoRA adapter for **google/gemma-4-31B-it** trained to describe still frames
from anti-UAV surveillance camera feeds — drone presence, position in frame,
sky conditions, and visible scene structure.

Trained as the captioner stage of a chained drone-pipeline:
**YOLO detector → ByteTrack → Gemma 4 captioner (this).**

## Training

| | |
|---|---|
| base | google/gemma-4-31B-it |
| method | LoRA (4-bit nf4) — Google cookbook recipe (eager attn, bf16 quant storage) |
| LoRA r / α | 16 / 16, target_modules="all-linear" |
| training data | 658 (frame, caption) pairs from Anti-UAV-RGBT, captions produced by Qwen2.5-VL-7B teacher |
| epochs / steps | 2 / 166 |
| effective batch | 8 (1 × grad-accum 8) |
| LR | 2e-4 constant, max_grad_norm 0.3 |
| eval loss | 0.179 (down from 0.241 first eval) |
| eval token accuracy | 93.4% |
| hardware | 3× NVIDIA RTX 3090 (model parallelism via balanced device_map, ~8GB/GPU) |

## Use

```python
from peft import PeftModel
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
import torch

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_storage=torch.bfloat16)
base = AutoModelForImageTextToText.from_pretrained(
    "google/gemma-4-31B-it",
    quantization_config=bnb, attn_implementation="eager",
    dtype=torch.bfloat16, device_map="auto",
)
model = PeftModel.from_pretrained(base, "sapoepsilon/gemma4-31b-drone-captioner")
processor = AutoProcessor.from_pretrained("google/gemma-4-31B-it")
```

## Caveats

- Captions are derived from a **VLM teacher** (Qwen2.5-VL-7B), not human labels
  — supervision is noisy and inherits the teacher's biases
- Trained on a narrow distribution: anti-UAV surveillance reticle/HUD imagery
  (Anti-UAV-RGBT). Out-of-distribution frames may degrade
- Style is fairly templated ("The image shows a drone presence ...") which is
  intentional for downstream parsing but may sound formulaic

## License
Adapter weights: Apache 2.0. Base model retains its original Google Gemma license.
"""


@app.command()
def yolo(
    repo_id: str = typer.Option("sapoepsilon/yolov11s-drone-detector", "--repo"),
    private: bool = typer.Option(False, "--private/--public"),
):
    api = HfApi()
    create_repo(repo_id, exist_ok=True, private=private, repo_type="model")
    staging = Path("/tmp/yolo_publish")
    staging.mkdir(exist_ok=True)
    shutil.copy(YOLO_BEST, staging / "best.pt")
    if YOLO_RESULTS.exists():
        shutil.copy(YOLO_RESULTS, staging / "results.csv")
    (staging / "README.md").write_text(YOLO_CARD)
    console.log(f"uploading {staging} -> {repo_id}")
    upload_folder(folder_path=str(staging), repo_id=repo_id, repo_type="model",
                  commit_message="Initial YOLOv11s drone detector")
    console.log(f"[green]done[/] https://huggingface.co/{repo_id}")


@app.command()
def gemma(
    repo_id: str = typer.Option("sapoepsilon/gemma4-31b-drone-captioner", "--repo"),
    private: bool = typer.Option(False, "--private/--public"),
):
    api = HfApi()
    create_repo(repo_id, exist_ok=True, private=private, repo_type="model")
    (GEMMA_ADAPTER / "README.md").write_text(GEMMA_CARD)
    console.log(f"uploading {GEMMA_ADAPTER} -> {repo_id}")
    upload_folder(folder_path=str(GEMMA_ADAPTER), repo_id=repo_id, repo_type="model",
                  commit_message="Initial Gemma 4 31B drone captioner adapter")
    console.log(f"[green]done[/] https://huggingface.co/{repo_id}")


@app.command()
def both(private: bool = typer.Option(False)):
    yolo(repo_id="sapoepsilon/yolov11s-drone-detector", private=private)
    gemma(repo_id="sapoepsilon/gemma4-31b-drone-captioner", private=private)


if __name__ == "__main__":
    app()
