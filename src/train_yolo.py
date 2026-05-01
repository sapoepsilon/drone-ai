"""Train YOLOv11s on the drone-yolo dataset using all 3 GPUs (DDP)."""
from pathlib import Path
import torch
from ultralytics import YOLO

DATA = Path("/root/drone-ai/data/yolo/dataset.yaml")
RUN = Path("/root/drone-ai/runs/yolo_drone_v3_ddp")

print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(),
      "device count:", torch.cuda.device_count())

model = YOLO("yolo11s.pt")
results = model.train(
    data=str(DATA),
    epochs=30,
    imgsz=640,
    batch=192,
    device=[0, 1, 2],
    project=str(RUN.parent),
    name=RUN.name,
    cache="disk",
    patience=8,
    save_period=5,
    plots=True,
    workers=3,
    optimizer="AdamW",
    lr0=4e-4,
    cos_lr=True,
    close_mosaic=10,
    mosaic=1.0,
    fliplr=0.5,
    augment=True,
)
print("done:", results)
