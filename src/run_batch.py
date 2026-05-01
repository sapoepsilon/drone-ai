"""Run pipeline on a directory of videos, summarize detections per clip."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()

ROOT = Path("/root/drone-ai")
SRC = ROOT / "src"
DATA = ROOT / "data/raw/dattalion"
OUT = ROOT / "output/dattalion_pass1"
OUT.mkdir(parents=True, exist_ok=True)

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
videos = sorted([p for p in DATA.rglob("*") if p.suffix.lower() in VIDEO_EXTS])
console.log(f"found {len(videos)} videos")

results = []
for v in videos:
    rel = v.relative_to(DATA)
    safe = rel.as_posix().replace("/", "__").replace(" ", "_")
    json_path = OUT / f"{safe}.tracks.json"
    if not json_path.exists():
        console.rule(f"[cyan]{rel}")
        cmd = [
            "/root/drone-ai/.venv/bin/python", str(SRC / "pipeline.py"), str(v),
            "--out", str(OUT / safe),
            "--detector", "doguilmak/Drone-Detection-YOLOv11x",
            "--weights", "weight/best.pt",
            "--tracker", "bytetrack.yaml",
            "--conf", "0.25",
            "--device", "cuda:0",
            "--no-save-video",
            "--no-vlm",
        ]
        subprocess.run(cmd, check=False)
        produced = next((OUT / safe).glob("*.tracks.json"), None)
        if produced:
            produced.rename(json_path)
            (OUT / safe).rmdir()
    if json_path.exists():
        data = json.loads(json_path.read_text())
        results.append({
            "video": str(rel),
            "n_tracks": data.get("n_tracks", 0),
            "frames": data.get("frames", 0),
            "fps": data.get("fps", 0),
            "max_track_len": max((len(t.get("points", [])) for t in data.get("tracks", [])), default=0),
            "tracks_over_15f": sum(1 for t in data.get("tracks", []) if len(t.get("points", [])) >= 15),
        })

table = Table(title="Dattalion drone-detector pass 1 (drone YOLOv11x, conf=0.25)")
table.add_column("video", overflow="fold", max_width=80)
table.add_column("frames", justify="right")
table.add_column("tracks", justify="right")
table.add_column("max_len", justify="right")
table.add_column(">=15f", justify="right")
results.sort(key=lambda r: -r["tracks_over_15f"])
for r in results:
    table.add_row(r["video"], str(r["frames"]), str(r["n_tracks"]),
                  str(r["max_track_len"]), str(r["tracks_over_15f"]))
console.print(table)

summary = OUT / "summary.json"
summary.write_text(json.dumps(results, indent=2))
print(f"summary: {summary}")
