"""Download YOLO-train + tracking-eval drone datasets + Gemma 3 27B."""
import sys
from huggingface_hub import snapshot_download

target = sys.argv[1] if len(sys.argv) > 1 else "all"

if target in ("yolo", "all"):
    print("=== pathikg/drone-detection-dataset ===")
    p = snapshot_download(
        repo_id="pathikg/drone-detection-dataset",
        repo_type="dataset",
        local_dir="/root/drone-ai/data/raw/drone-yolo",
    )
    print("done:", p)

if target in ("track", "all"):
    print("=== CornBac0n/Anti-UAV-RGBT ===")
    p = snapshot_download(
        repo_id="CornBac0n/Anti-UAV-RGBT",
        repo_type="dataset",
        local_dir="/root/drone-ai/data/raw/anti-uav-rgbt",
    )
    print("done:", p)

if target in ("gemma", "all"):
    print("=== google/gemma-3-27b-it ===")
    p = snapshot_download(
        repo_id="google/gemma-3-27b-it",
        local_dir="/root/drone-ai/models/gemma-3-27b-it",
    )
    print("done:", p)
