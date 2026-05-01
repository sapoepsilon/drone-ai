"""Drone detection + tracking + Gemma 4 captioning pipeline.

  YOLO drone detector  -->  ByteTrack/BoT-SORT  -->  Gemma 4 31B (LoRA) captioner

Output:
  - annotated MP4 (per-frame bboxes + persistent trajectory polyline)
  - JSON event log with full trajectory + per-track captions
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import typer
from huggingface_hub import hf_hub_download
from rich.console import Console
from rich.progress import (
    BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn,
)
from ultralytics import YOLO

app = typer.Typer(add_completion=False, help="Drone detection + tracking + Gemma 4 captioning")
console = Console()


@dataclass
class TrackPoint:
    frame: int
    t_sec: float
    cx: float
    cy: float
    w: float
    h: float
    conf: float


@dataclass
class Track:
    track_id: int
    first_frame: int
    last_frame: int
    cls_id: int
    points: list[TrackPoint] = field(default_factory=list)
    captions: list[dict[str, Any]] = field(default_factory=list)


def load_detector(model_id: str, weights: str = "best.pt", device: str = "cuda:0") -> YOLO:
    p = Path(model_id)
    if p.exists():
        path = str(p)
        console.log(f"[cyan]loading local YOLO[/] {path}")
    elif "/" in model_id and not model_id.endswith(".pt"):
        console.log(f"[cyan]hf hub[/] {model_id}/{weights}")
        path = hf_hub_download(repo_id=model_id, filename=weights)
    else:
        path = model_id
        console.log(f"[cyan]ultralytics builtin[/] {path}")
    model = YOLO(path)
    model.to(device)
    return model


def grab_frame(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def crop_with_context(frame: np.ndarray, cx: float, cy: float, w: float, h: float,
                       pad: float = 1.5, min_side: int = 224) -> np.ndarray:
    H, W = frame.shape[:2]
    side = max(w, h) * pad
    side = max(side, min_side)
    x0 = max(0, int(cx - side / 2)); y0 = max(0, int(cy - side / 2))
    x1 = min(W, int(cx + side / 2)); y1 = min(H, int(cy + side / 2))
    return frame[y0:y1, x0:x1].copy()


@app.command()
def run(
    video: Path = typer.Argument(..., exists=True),
    output_dir: Path = typer.Option(Path("output"), "--out"),
    detector: str = typer.Option("/root/drone-ai/runs/yolo_drone_v3_ddp/weights/best.pt", "--detector"),
    detector_weights: str = typer.Option("best.pt", "--weights"),
    tracker: str = typer.Option("bytetrack.yaml", "--tracker"),
    conf: float = typer.Option(0.25, "--conf"),
    iou: float = typer.Option(0.5, "--iou"),
    device: str = typer.Option("cuda:0", "--device"),
    save_video: bool = typer.Option(True, "--save-video/--no-save-video"),
    enable_vlm: bool = typer.Option(False, "--vlm/--no-vlm"),
    captions_per_track: int = typer.Option(2, "--captions-per-track"),
    draw_trajectory: bool = typer.Option(True, "--draw-traj/--no-draw-traj"),
):
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    yolo = load_detector(detector, detector_weights, device)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    console.log(f"video {video.name} {width}x{height} fps={fps:.1f} frames={n_frames}")

    writer = None; out_path = None
    if save_video:
        out_path = output_dir / f"{stem}.annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    tracks: dict[int, Track] = {}
    history: dict[int, list[tuple[int, int]]] = defaultdict(list)  # tid -> [(cx, cy), ...]
    frame_idx = -1
    progress = Progress(
        TextColumn("[bold blue]{task.description}"), BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(), TimeRemainingColumn(), console=console,
    )
    with progress:
        tid = progress.add_task("track", total=n_frames or 1)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            progress.advance(tid)
            results = yolo.track(
                frame, persist=True, tracker=tracker, conf=conf, iou=iou,
                verbose=False, device=device,
            )
            r = results[0]
            annotated = r.plot()

            if r.boxes is not None and r.boxes.id is not None:
                ids = r.boxes.id.int().cpu().tolist()
                xywh = r.boxes.xywh.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                cls_ids = r.boxes.cls.int().cpu().tolist()
                t_sec = frame_idx / fps
                for tk, (cx, cy, w, h), cf, cls_id in zip(ids, xywh, confs, cls_ids):
                    tr = tracks.get(tk)
                    if tr is None:
                        tr = Track(track_id=tk, first_frame=frame_idx,
                                   last_frame=frame_idx, cls_id=cls_id)
                        tracks[tk] = tr
                    tr.last_frame = frame_idx
                    tr.points.append(TrackPoint(
                        frame=frame_idx, t_sec=round(t_sec, 3),
                        cx=float(cx), cy=float(cy), w=float(w), h=float(h),
                        conf=float(cf),
                    ))
                    history[tk].append((int(cx), int(cy)))

            if draw_trajectory and history:
                for tk, pts in history.items():
                    if len(pts) < 2:
                        continue
                    color = ((tk * 50) % 255, (tk * 80) % 255, (tk * 110 + 100) % 255)
                    for i in range(1, len(pts)):
                        cv2.line(annotated, pts[i - 1], pts[i], color, 2)

            if writer is not None:
                writer.write(annotated)
    cap.release()
    if writer is not None:
        writer.release()

    json_path = output_dir / f"{stem}.tracks.json"
    early_payload = {
        "video": str(video), "fps": fps, "size": [width, height], "frames": n_frames,
        "n_tracks": len(tracks),
        "tracks": [asdict(t) for t in tracks.values()],
    }
    json_path.write_text(json.dumps(early_payload, indent=2))
    console.log(f"[yellow]wrote early JSON[/] {json_path}")

    if enable_vlm and tracks:
        del yolo
        torch.cuda.empty_cache()
        import gc; gc.collect()
        from captioner_gemma import GemmaCaptioner
        console.log(f"[cyan]vlm caption pass[/] {len(tracks)} tracks × {captions_per_track} keyframes")
        captioner = GemmaCaptioner()
        for tr in tracks.values():
            if not tr.points:
                continue
            picks = sorted(set(np.linspace(0, len(tr.points) - 1, captions_per_track, dtype=int).tolist()))
            for idx in picks:
                tp = tr.points[idx]
                frame = grab_frame(video, tp.frame)
                if frame is None:
                    continue
                crop = crop_with_context(frame, tp.cx, tp.cy, tp.w, tp.h)
                try:
                    caption = captioner.caption_frame(crop)
                except Exception as e:
                    caption = f"[error: {e!r}]"
                tr.captions.append({"frame": tp.frame, "t_sec": tp.t_sec, "caption": caption})

    track_summaries = []
    for tr in tracks.values():
        if not tr.points:
            continue
        first = tr.points[0]; last = tr.points[-1]
        dist = 0.0
        for i in range(1, len(tr.points)):
            dx = tr.points[i].cx - tr.points[i - 1].cx
            dy = tr.points[i].cy - tr.points[i - 1].cy
            dist += float(np.hypot(dx, dy))
        duration_s = last.t_sec - first.t_sec
        avg_speed_pxs = (dist / duration_s) if duration_s > 0 else 0.0
        track_summaries.append({
            "track_id": tr.track_id,
            "duration_s": round(duration_s, 2),
            "n_points": len(tr.points),
            "start": [round(first.cx, 1), round(first.cy, 1)],
            "end": [round(last.cx, 1), round(last.cy, 1)],
            "total_distance_px": round(dist, 1),
            "avg_speed_px_per_s": round(avg_speed_pxs, 1),
            "max_conf": round(max(p.conf for p in tr.points), 3),
        })

    payload = {
        "video": str(video), "fps": fps, "size": [width, height], "frames": n_frames,
        "n_tracks": len(tracks),
        "track_summaries": track_summaries,
        "tracks": [asdict(t) for t in tracks.values()],
    }
    json_path.write_text(json.dumps(payload, indent=2))
    console.log(f"[green]done[/] tracks={len(tracks)}  json={json_path}  video={out_path}")


if __name__ == "__main__":
    app()
