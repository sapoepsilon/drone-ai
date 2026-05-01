# drone-ai

Two-track project on Ukraine war footage from the [DATTALION](https://www.dattalion.com/) archive.

## Track A — drone detection + tracking + captioning pipeline

`src/pipeline.py` — chained:

1. **YOLO drone detector** (Ultralytics, single class `drone`)
2. **ByteTrack / BoT-SORT** for trajectories
3. **Qwen2.5-VL** (4-bit) for event-triggered scene captions

```bash
uv run python src/pipeline.py path/to/video.mp4 \
  --detector doguilmak/Drone-Detection-YOLOv11x \
  --weights weight/best.pt \
  --device cuda:0 \
  --vlm \
  --vlm-model Qwen/Qwen2.5-VL-7B-Instruct \
  --vlm-quant 4bit
```

**Caveat**: existing public drone YOLOs are single-class with no negative class
and trained on small datasets — they false-positive on people/debris/smoke.
Confirmed by running the pipeline on 21 likely-drone DATTALION clips: the
DATTALION archive is overwhelmingly aftermath/damage footage, not
drone-in-flight content. Anti-UAV-410 is the recommended detection eval set.

## Track B — Dattalion war-scene captioner

QLoRA fine-tune of Qwen2.5-VL-7B-Instruct on (frame, caption) pairs derived
from DATTALION filenames.

```bash
# 1) sample clips, prep frames + captions
uv run python src/sample_for_training.py
rclone copy gDrive:DATTALION data/raw/dattalion_train --files-from-raw data/dattalion_train_paths.txt
uv run python src/prep_dataset.py --frames-per-clip 4

# 2) train (3-GPU DDP)
accelerate launch --num_processes 3 --multi_gpu --mixed_precision bf16 src/train_qlora.py

# 3) eval and publish
uv run python src/eval_captioner.py
uv run python src/publish_hf.py --repo sapoepsilon/dattalion-captioner-qwen25vl7b
```

## Hardware

Trained on 3× NVIDIA RTX 3090 (1× Ti) on a Proxmox 9 host with NVIDIA driver
580.119.02 / CUDA 13. The LXC container exposes GPUs via cgroup passthrough
and bind-mounted libraries — see `docs/lxc-setup.md`.

## License

Code: Apache 2.0.
Adapter weights: Apache 2.0 (base model retains its license).
DATTALION footage: governed by Dattalion's End User Instructions and Third Party
Content License — only filename-derived metadata is included here.
