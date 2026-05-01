# drone-ai

Real-time drone detection, tracking, trajectory prediction, and Gemma 4 scene captioning.

A two-stage pipeline that runs on consumer hardware (3× RTX 3090s) and ships
both as a HuggingFace model release and a tiny browser demo.

```
[ live video / file ]
        │
        ▼
[ YOLOv11s detector ]      mAP50 = 0.952 on Anti-UAV-RGBT, ~0.8 ms/img
        │
        ▼
[ ByteTrack tracker ]      persistent IDs, past trail (60 frames)
        │
        ▼
[ velocity extrapolator ]  predicted future trajectory (~1.5 s ahead)
        │
        ▼
[ Gemma 4 31B (LoRA) ]     event-triggered scene caption per track
        │
        ▼
[ annotated MP4 + JSON ]   bboxes, polylines, summaries, captions
```

**Live demo features**

- LIVE mode  — webcam or local video file → 10 FPS over WebSocket → bboxes + future-trajectory cones rendered in browser ~30 ms after the frame is captured
- UPLOAD mode — full-resolution server-side processing → annotated MP4 streamed back, with per-track Gemma 4 scene descriptions

**Models published**

- `sapoepsilon/yolov11s-drone-detector`  (19 MB · YOLOv11s · mAP50 0.952)
- `sapoepsilon/gemma4-31b-drone-captioner`  (267 MB LoRA adapter · base = `google/gemma-4-31B-it`)

---

<details>
<summary><b>Setup — local-machine frontend + Proxmox-LXC backend</b></summary>

### 1. Backend (the GPU box)

Tested on Proxmox 9.x with an unprivileged LXC container, NVIDIA driver 580.119.02.

```bash
# inside the LXC (with NVIDIA cgroup passthrough)
git clone https://github.com/sapoepsilon/drone-ai.git
cd drone-ai
uv sync   # pyproject.toml pins everything; ~10 GB of deps
hf auth login   # paste your HF token
```

Pull the trained weights:

```bash
mkdir -p runs/yolo_drone_v3_ddp/weights runs/gemma4_31b_drone_v1/final models/gemma-4-31b-it
hf download sapoepsilon/yolov11s-drone-detector best.pt \
    --local-dir runs/yolo_drone_v3_ddp/weights
hf download sapoepsilon/gemma4-31b-drone-captioner \
    --local-dir runs/gemma4_31b_drone_v1/final
hf download google/gemma-4-31B-it --local-dir models/gemma-4-31b-it
```

Run the server:

```bash
.venv/bin/uvicorn --host 0.0.0.0 --port 8000 --app-dir src live_server:app
```

### 2. Frontend (your laptop)

```bash
cd drone-ai/web
python3 -m http.server 8080
open http://localhost:8080
```

Edit the **WebSocket** and **HTTP base** fields in the side panel to point at
your backend's LAN IP (default in the file is `192.168.50.168` — replace).

### 3. Hardware requirements

| component | minimum | recommended |
|---|---|---|
| GPU (inference)  | 1× 8 GB CUDA-capable | 1× RTX 3090 |
| GPU (Gemma 4 31B caption stage) | 3× 24 GB sharded | 3× RTX 3090 |
| RAM (LXC) | 16 GB | 48 GB |
| Disk | 80 GB | 200 GB |
| Network | Gigabit LAN | — |

YOLO + tracker alone fits on a single 8 GB GPU. The 31B captioner needs naive
model parallelism (`device_map="balanced"`) across multiple cards or a single
H100.

</details>

<details>
<summary><b>How it works — pipeline internals</b></summary>

### Stage 1 — detector

YOLOv11s fine-tuned on `pathikg/drone-detection-dataset` (54 071 images, COCO
format, single class `drone`). Trained for 25 epochs (early-stopped from 30) on
3× RTX 3090 DDP at batch 192, AdamW + cosine LR, mosaic augmentation closing at
epoch 20.

| metric (Anti-UAV-RGBT held-out) | value |
|---|---|
| Precision | 0.929 |
| Recall    | 0.759 |
| F1        | 0.836 |
| Mean IoU on TPs | 0.998 |
| AP@0.5    | 0.741 |

### Stage 2 — tracker

Ultralytics' default ByteTrack (`bytetrack.yaml`) with `persist=True` for
frame-by-frame association. Track history is retained for 60 frames per ID.

### Stage 3 — trajectory prediction

Linear-velocity extrapolation: average per-frame delta over the last 6
positions, projected 15 frames ahead (~1.5 s at 10 FPS). Cheap (a few µs per
track), accurate for steady flight, lags on sharp maneuvers.

A Kalman-filter-based variant is on the roadmap; ByteTrack already runs one
internally per track and we can read its state directly.

### Stage 4 — Gemma 4 captioner (event-triggered)

`google/gemma-4-31B-it` + LoRA adapter (r=16, α=16, all-linear targets,
4-bit nf4 base, eager attention, `bnb_4bit_quant_storage=bf16`).

Trained on 658 (frame, caption) pairs sampled from Anti-UAV-RGBT *train*
split, with captions produced by `Qwen/Qwen2.5-VL-7B-Instruct` as a teacher
VLM. 2 epochs, ~66 minutes wall-clock on 3× RTX 3090 (model parallelism via
`device_map="balanced"` + `max_memory={0:"16GiB", 1:"16GiB", 2:"16GiB"}`).

| metric | value |
|---|---|
| Final eval loss | 0.179 |
| Final eval token accuracy | 93.4 % |
| Trainable params | 133.6 M (0.43 %) |

The captioner is invoked once per track, not per frame, on the keyframe with
the strongest detection. Output style is short, location-prefixed,
HUD-aware (it learned to read timestamps off the surveillance reticles).

</details>

<details>
<summary><b>API reference</b></summary>

### `WS /ws/live`

Bidirectional WebSocket. Client sends raw JPEG bytes per frame. Server
responds with one JSON message per frame:

```json
{
  "frame": 142,
  "detections": [
    {
      "id": 7,
      "box": [x1, y1, x2, y2],
      "conf": 0.74,
      "trail": [[cx, cy], …],     // up to last 60 positions
      "future": [[cx, cy], …]     // next 15 predicted positions
    }
  ],
  "t_decode_ms": 1.2,
  "t_infer_ms":  9.4,
  "t_total_ms":  11.0,
  "frame_bytes": 78443,
  "frame_size":  [1280, 720]
}
```

### `POST /upload` &nbsp; `multipart`: `file`, `vlm` (bool)

Returns `{ "job_id": "..." }`. Server kicks off pipeline + caption pass on a
background thread.

### `GET /status/{job_id}`

```json
{ "id": "...", "state": "running" | "done" | "failed",
  "progress": 0.5, "message": "captioning",
  "elapsed_s": 12.4, "error": "" }
```

### `GET /tracks/{job_id}`

After `state == "done"`. Returns the full per-track summary with optional
captions:

```json
{
  "n_tracks": 3,
  "frames": 1000,
  "fps": 20.0,
  "size": [1920, 1080],
  "elapsed_s": 142.3,
  "summaries": [
    {
      "track_id": 4,
      "duration_s": 14.2,
      "n_points": 253,
      "start": [1052.3, 463.0],
      "end":   [1188.4, 471.5],
      "total_distance_px": 1325.3,
      "avg_speed_px_per_s": 93.0,
      "max_conf": 0.82,
      "captions": [
        { "frame": 117, "t_sec": 5.85,
          "caption": "The image shows a drone presence in the center of the frame…" }
      ]
    }
  ]
}
```

### `GET /video/{job_id}`

Streams the annotated `MP4` (bboxes + colored trails) for the finished job.

### `GET /gpu_stats`

```json
{ "gpus": [
    { "i": 0, "name": "NVIDIA GeForce RTX 3090 Ti",
      "util": 87, "mem_used": 8109, "mem_total": 24564,
      "temp": 71, "power": 320, "power_limit": 350 },
    …
  ],
  "ts": 1714512354.21 }
```

### `GET /host_stats`

CPU count, total RAM, and `gpus` (same shape as above).

</details>

<details>
<summary><b>Benchmarks — measured</b></summary>

### Live mode (3× RTX 3090, 10 FPS, 1280-px JPEG over Gigabit LAN)

| stage | time |
|---|---|
| JPEG decode (server) | 1–2 ms |
| YOLO inference (single 3090) | 7–12 ms |
| Server total | 9–14 ms |
| Network RTT (LAN) | 5–25 ms |
| End-to-end browser→browser | **20–40 ms** |

Sustained throughput at 10 FPS uses ~1.0 MB/s upstream. The bottleneck is
the JPEG encode in the browser, not the GPU.

### Upload mode (full resolution, 1920×1080 @ 20 FPS, 50 s clip)

- Detection + tracking: ~11 s wall-clock (~90 effective FPS)
- Gemma 4 captioning per track: ~4–8 s on 3× 3090 model-parallel
- Total: ~80 s for 24 tracks

### YOLO training (3-GPU DDP)

- 54 071 images @ 640 px, batch 192
- 25 epochs in 35 min
- Best mAP@0.5 of 0.952 reached at epoch 17

### Gemma 4 31B QLoRA (3-GPU model parallelism)

- 658 training pairs, batch 8, 166 steps total
- 66 min wall-clock for 2 epochs
- Per-step time: ~24 s (including ~4 s of forward + ~20 s backward through 31 B
  params with grad-checkpointing)

</details>

<details>
<summary><b>Caveats</b></summary>

- **Single-class detector** — the YOLO returns `drone` only. It does not
  distinguish FPV vs Mavic vs loitering munition; for that, run a second
  cropped-image classifier on the bbox.
- **Recall on long-range targets** — Anti-UAV-RGBT held-out recall is 76 %.
  Drones at long range or against textured backgrounds (forest, urban
  rooftops) will be missed. Adding Anti-UAV imagery to the training set
  (currently only YouTube RGB drone shots are used) will help.
- **Trajectory prediction is short-horizon and linear** — 1.5 s ahead, no
  acceleration term. Fine for visualization; for actual interception logic,
  use the tracker's internal Kalman state or fit a higher-order model.
- **Captioner style is templated** — supervision came from a teacher VLM
  rather than humans, so phrasing collapses to "The image shows a drone
  presence in the [region] of the frame…" The model learned the *format*
  more than diverse phrasings. More varied training data fixes this.
- **Gemma 4 31B inference cost** — ~17 GB VRAM in 4-bit, sharded across 3 ×
  24 GB cards. Fitting on a single 24 GB GPU requires switching to Gemma 4
  E4B (8 B) or `26B-A4B` MoE.

</details>

<details>
<summary><b>Repository layout</b></summary>

```
drone-ai/
├── src/
│   ├── pipeline.py            # YOLO + tracker + (optional) VLM caption pass
│   ├── caption_tracks.py      # standalone Gemma 4 caption pass (post-pipeline)
│   ├── live_server.py         # FastAPI: WS /ws/live + /upload + /gpu_stats
│   ├── captioner_gemma.py     # Gemma 4 LoRA loader (4-bit, balanced device_map)
│   ├── train_yolo.py          # YOLOv11s DDP training script
│   ├── train_gemma.py         # full Gemma 4 31B LoRA training (cookbook recipe)
│   ├── train_gemma_full.py    #  └ same, used for the published checkpoint
│   ├── train_gemma_smoke.py   #  └ max_steps=2 sanity test
│   ├── prep_dataset.py        # frame extraction + filename-derived captions
│   ├── gen_captions.py        # Qwen2.5-VL teacher captioning
│   ├── eval_antiuav.py        # numerical mAP eval on Anti-UAV-RGBT
│   ├── eval_gemma.py          # base vs tuned VLM comparison
│   ├── publish_all.py         # push best.pt + LoRA adapter to HuggingFace
│   ├── filter_drive.py        # rclone-based drone-keyword filter (Dattalion)
│   ├── sample_for_training.py # stratified sample plan
│   └── …
├── configs/
│   └── fsdp.yaml              # accelerate FSDP launcher config (legacy)
├── web/
│   └── index.html             # browser frontend (live + upload + benchmarks)
├── pyproject.toml
└── uv.lock
```

</details>

## License

Code: Apache 2.0. YOLO weights: Apache 2.0. Gemma 4 LoRA adapter: Apache 2.0
(base model retains its original Google Gemma license).

## Acknowledgments

- `pathikg/drone-detection-dataset` for the YOLO training corpus
- `CornBac0n/Anti-UAV-RGBT` for the tracking eval
- Google Gemma team for `gemma-4-31B-it` and the cookbook
- Qwen team for `Qwen2.5-VL-7B-Instruct` (teacher captioner)
- Ultralytics for YOLOv11 + the unified track API
