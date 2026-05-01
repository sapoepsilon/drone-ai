"""Pull Anti-UAV-410 (RGB drone-in-flight tracking) from HF datasets."""
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="harpreetsahota/anti-uav-410",
    repo_type="dataset",
    local_dir="/root/drone-ai/data/raw/anti-uav-410",
)
print(p)
