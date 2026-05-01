"""Add captions to a tracks.json by sampling keyframes and calling Gemma 4."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

from captioner_gemma import GemmaCaptioner, GemmaCaptionerConfig

app = typer.Typer(add_completion=False)
console = Console()


def grab_frame(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def crop_with_context(frame, cx, cy, w, h, pad=1.5, min_side=224):
    H, W = frame.shape[:2]
    side = max(max(w, h) * pad, min_side)
    x0 = max(0, int(cx - side / 2)); y0 = max(0, int(cy - side / 2))
    x1 = min(W, int(cx + side / 2)); y1 = min(H, int(cy + side / 2))
    return frame[y0:y1, x0:x1].copy()


@app.command()
def run(
    json_path: Path = typer.Argument(..., exists=True),
    video: Path = typer.Argument(..., exists=True),
    captions_per_track: int = typer.Option(2, "--captions-per-track"),
    adapter: Path = typer.Option(Path("/root/drone-ai/runs/gemma4_31b_drone_v1/final"), "--adapter"),
):
    data = json.loads(json_path.read_text())
    tracks = data.get("tracks", [])
    console.log(f"loaded {len(tracks)} tracks from {json_path}")

    if not tracks:
        return

    captioner = GemmaCaptioner(GemmaCaptionerConfig(adapter_path=str(adapter)))

    progress = Progress(
        TextColumn("{task.description}"), BarColumn(),
        TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
        console=console,
    )
    with progress:
        n_total = sum(min(captions_per_track, max(1, len(t.get("points", [])))) for t in tracks)
        tid = progress.add_task("captions", total=n_total)
        for tr in tracks:
            pts = tr.get("points", [])
            if not pts:
                continue
            picks = sorted(set(np.linspace(0, len(pts) - 1, captions_per_track, dtype=int).tolist()))
            tr.setdefault("captions", [])
            for idx in picks:
                tp = pts[idx]
                frame = grab_frame(video, tp["frame"])
                if frame is None:
                    progress.advance(tid)
                    continue
                crop = crop_with_context(frame, tp["cx"], tp["cy"], tp["w"], tp["h"])
                try:
                    caption = captioner.caption_frame(crop)
                except Exception as e:
                    caption = f"[error: {e!r}]"
                tr["captions"].append({"frame": tp["frame"], "t_sec": tp["t_sec"], "caption": caption})
                progress.advance(tid)

    # Per-track summary
    summaries = []
    for tr in tracks:
        pts = tr.get("points", [])
        if not pts:
            continue
        first = pts[0]; last = pts[-1]
        dist = 0.0
        for i in range(1, len(pts)):
            dx = pts[i]["cx"] - pts[i - 1]["cx"]
            dy = pts[i]["cy"] - pts[i - 1]["cy"]
            dist += float(np.hypot(dx, dy))
        duration_s = last["t_sec"] - first["t_sec"]
        avg_speed_pxs = (dist / duration_s) if duration_s > 0 else 0.0
        summaries.append({
            "track_id": tr["track_id"],
            "duration_s": round(duration_s, 2),
            "n_points": len(pts),
            "start": [round(first["cx"], 1), round(first["cy"], 1)],
            "end": [round(last["cx"], 1), round(last["cy"], 1)],
            "total_distance_px": round(dist, 1),
            "avg_speed_px_per_s": round(avg_speed_pxs, 1),
            "max_conf": round(max(p["conf"] for p in pts), 3),
            "captions": tr.get("captions", []),
        })
    data["track_summaries"] = summaries
    json_path.write_text(json.dumps(data, indent=2))
    console.log(f"[green]done[/] {json_path}")


if __name__ == "__main__":
    app()
