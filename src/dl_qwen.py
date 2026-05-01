from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.py", "merges.txt", "vocab.json"],
)
print(p)
