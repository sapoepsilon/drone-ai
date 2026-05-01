from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="google/gemma-4-31B-it",
    local_dir="/root/drone-ai/models/gemma-4-31b-it",
)
print(p)
