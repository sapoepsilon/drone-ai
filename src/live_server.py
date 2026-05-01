"""drone-ai backend: live WebSocket + batch upload + benchmarks."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from ultralytics import YOLO

ROOT = Path("/root/drone-ai")
WEIGHTS = ROOT / "runs/yolo_drone_v3_ddp/weights/best.pt"
ADAPTER = ROOT / "runs/gemma4_31b_drone_v1/final"
PYTHON = ROOT / ".venv/bin/python"
JOB_ROOT = ROOT / "server_jobs"
JOB_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="drone-ai")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _gpu_stats() -> list[dict]:
    try:
        out = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ], text=True, timeout=2)
    except Exception as e:
        return [{"error": str(e)}]
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        try:
            rows.append({
                "i": int(parts[0]),
                "name": parts[1],
                "util": float(parts[2]),
                "mem_used": float(parts[3]),
                "mem_total": float(parts[4]),
                "temp": float(parts[5]),
                "power": float(parts[6]) if parts[6] not in ("", "[N/A]") else None,
                "power_limit": float(parts[7]) if parts[7] not in ("", "[N/A]") else None,
            })
        except (ValueError, IndexError):
            continue
    return rows


@app.get("/")
def root():
    return {"ok": True, "weights": str(WEIGHTS), "exists": WEIGHTS.exists()}


@app.get("/gpu_stats")
def gpu_stats():
    return {"gpus": _gpu_stats(), "ts": time.time()}


@app.get("/host_stats")
def host_stats():
    cpu_count = 0
    try:
        cpu_count = int(subprocess.check_output(["nproc"], text=True).strip())
    except Exception:
        pass
    mem_total_kb = 0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
                break
    except Exception:
        pass
    return {
        "cpu_count": cpu_count,
        "mem_total_gb": round(mem_total_kb / 1024 / 1024, 1),
        "gpus": _gpu_stats(),
    }


def predict_future(trail, n_future: int = 15, k_recent: int = 6) -> list[list[int]]:
    """Linear-velocity extrapolation from the last `k_recent` track points."""
    if len(trail) < 3:
        return []
    k = min(k_recent, len(trail))
    pts = trail[-k:]
    # Average per-step delta
    dx = sum(pts[i][0] - pts[i - 1][0] for i in range(1, k)) / (k - 1)
    dy = sum(pts[i][1] - pts[i - 1][1] for i in range(1, k)) / (k - 1)
    cx, cy = pts[-1]
    return [[int(cx + dx * (i + 1)), int(cy + dy * (i + 1))] for i in range(n_future)]



# ---- LIVE WebSocket with per-frame timing ----------------------------------

@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    model = YOLO(str(WEIGHTS))
    model.to("cuda:0")
    history: dict[int, list[tuple[int, int]]] = {}
    frame_idx = 0
    try:
        while True:
            data = await ws.receive_bytes()
            t0 = time.perf_counter()
            arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            t_decode = time.perf_counter() - t0
            frame_idx += 1
            t1 = time.perf_counter()
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                lambda: model.track(frame, persist=True, tracker="bytetrack.yaml",
                                    conf=0.25, iou=0.5, verbose=False, device="cuda:0"),
            )
            t_infer = time.perf_counter() - t1
            r = results[0]
            dets = []
            if r.boxes is not None and r.boxes.id is not None:
                ids = r.boxes.id.int().cpu().tolist()
                xyxy = r.boxes.xyxy.cpu().numpy()
                xywh = r.boxes.xywh.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                for tid, (x1, y1, x2, y2), (cx, cy, _, _), cf in zip(ids, xyxy, xywh, confs):
                    history.setdefault(tid, []).append((int(cx), int(cy)))
                    if len(history[tid]) > 60:
                        history[tid] = history[tid][-60:]
                    future = predict_future(history[tid], n_future=15)
                    dets.append({
                        "id": int(tid),
                        "box": [float(x1), float(y1), float(x2), float(y2)],
                        "conf": float(cf),
                        "trail": history[tid],
                        "future": future,
                    })
            await ws.send_json({
                "frame": frame_idx,
                "detections": dets,
                "t_decode_ms": round(t_decode * 1000, 2),
                "t_infer_ms": round(t_infer * 1000, 2),
                "t_total_ms": round((time.perf_counter() - t0) * 1000, 2),
                "frame_bytes": len(data),
                "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
            })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_json({"error": str(e)})
        except Exception:
            pass


# ---- UPLOAD ----------------------------------------------------------------

@dataclass
class Job:
    id: str
    state: str = "queued"
    progress: float = 0.0
    message: str = ""
    video_path: str = ""
    output_dir: str = ""
    error: str = ""
    t_start: float = 0.0
    t_end: float = 0.0
    elapsed_s: float = 0.0

JOBS: dict[str, Job] = {}
LOCK = threading.Lock()


def _run_job(job: Job, with_vlm: bool):
    out_dir = Path(job.output_dir)
    try:
        with LOCK:
            job.state = "running"; job.progress = 0.05; job.message = "detector + tracker"
            job.t_start = time.time()
        cmd = [
            str(PYTHON), str(ROOT / "src/pipeline.py"), job.video_path,
            "--out", str(out_dir),
            "--detector", str(WEIGHTS),
            "--conf", "0.25", "--device", "cuda:0",
            "--save-video", "--no-vlm",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"pipeline failed: {proc.stderr[-500:]}")
        stem = Path(job.video_path).stem
        json_path = out_dir / f"{stem}.tracks.json"
        if not json_path.exists():
            raise RuntimeError(f"no JSON: {proc.stderr[-300:]}")
        with LOCK:
            job.progress = 0.5; job.message = "captioning"
        if with_vlm:
            cmd2 = [
                str(PYTHON), str(ROOT / "src/caption_tracks.py"),
                str(json_path), job.video_path,
                "--captions-per-track", "1",
                "--adapter", str(ADAPTER),
            ]
            proc2 = subprocess.run(cmd2, capture_output=True, text=True)
            if proc2.returncode != 0:
                with LOCK:
                    job.message = f"captions failed: {proc2.stderr[-200:]}"
        with LOCK:
            job.state = "done"; job.progress = 1.0; job.message = "done"
            job.t_end = time.time(); job.elapsed_s = round(job.t_end - job.t_start, 2)
    except Exception as e:
        with LOCK:
            job.state = "failed"; job.error = str(e); job.message = str(e)
            job.t_end = time.time(); job.elapsed_s = round(job.t_end - (job.t_start or time.time()), 2)


@app.post("/upload")
async def upload(file: UploadFile = File(...), vlm: bool = Form(True)):
    jid = uuid.uuid4().hex[:12]
    jdir = JOB_ROOT / jid; jdir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    vp = jdir / f"input{suffix}"
    with vp.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    job = Job(id=jid, video_path=str(vp), output_dir=str(jdir))
    JOBS[jid] = job
    threading.Thread(target=_run_job, args=(job, vlm), daemon=True).start()
    return {"job_id": jid}


@app.get("/status/{job_id}")
def status(job_id: str):
    job = JOBS.get(job_id)
    if not job: raise HTTPException(404, "not found")
    return asdict(job)


@app.get("/tracks/{job_id}")
def tracks(job_id: str):
    job = JOBS.get(job_id)
    if not job: raise HTTPException(404, "not found")
    if job.state != "done": raise HTTPException(409, f"state={job.state}")
    out_dir = Path(job.output_dir)
    stem = Path(job.video_path).stem
    p = out_dir / f"{stem}.tracks.json"
    if not p.exists(): raise HTTPException(404, "no tracks")
    data = json.loads(p.read_text())
    return {
        "n_tracks": data.get("n_tracks", 0),
        "frames": data.get("frames", 0),
        "fps": data.get("fps", 0),
        "size": data.get("size", []),
        "summaries": data.get("track_summaries") or [],
        "elapsed_s": job.elapsed_s,
    }


@app.get("/video/{job_id}")
def video(job_id: str):
    job = JOBS.get(job_id)
    if not job or job.state != "done":
        raise HTTPException(404, "no video")
    out_dir = Path(job.output_dir)
    stem = Path(job.video_path).stem
    mp4 = out_dir / f"{stem}.annotated.mp4"
    if not mp4.exists():
        raise HTTPException(404, "no annotated video")
    return FileResponse(mp4, media_type="video/mp4")
