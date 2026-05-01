"""Push trained LoRA adapter + model card to HuggingFace Hub."""
from __future__ import annotations

import json
import os
from pathlib import Path

import typer
from huggingface_hub import HfApi, create_repo, upload_folder
from rich.console import Console

app = typer.Typer(add_completion=False)
console = Console()


MODEL_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen2.5-VL-7B-Instruct
library_name: peft
tags:
  - qwen2-vl
  - lora
  - peft
  - vision-language
  - captioning
  - ukraine
  - osint
language:
  - en
datasets:
  - dattalion-derived
---

# {model_name}

A LoRA adapter for **Qwen/Qwen2.5-VL-7B-Instruct** fine-tuned to describe scenes
from Ukraine war documentary footage. Trained on **{n_train}** (frame, caption)
pairs sampled from the [DATTALION archive](https://www.dattalion.com/) with
captions derived from the source filenames.

This model is intended for OSINT, journalism, and humanitarian-monitoring use
cases — not military targeting. It outputs short single-sentence descriptions
of war damage, drone-attack aftermath, fire/rescue scenes, and similar imagery.

## Use

```python
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
import torch

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct", quantization_config=bnb, torch_dtype=torch.bfloat16,
)
model = PeftModel.from_pretrained(base, "{repo_id}")
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
```

## Training

| | |
|---|---|
| base | Qwen/Qwen2.5-VL-7B-Instruct |
| method | QLoRA (4-bit nf4) |
| LoRA r / α | 16 / 32 |
| target modules | q_proj, k_proj, v_proj, o_proj |
| epochs | {epochs} |
| batch | per-device 1 × grad-accum 8 × 3 GPUs = 24 |
| optimizer | AdamW |
| lr | 1e-4 cosine, 3% warmup |
| hardware | 3× NVIDIA RTX 3090 (1× Ti) |
| train pairs | {n_train} |
| val pairs | {n_val} |

## Caveats

- Captions are derived from filenames — supervision is noisy and English is
  occasionally Slavic-influenced ("Occupants attacked apartment building").
- The model can describe drone-attack aftermath, fire/rescue scenes, and
  damaged buildings. It is **not** a drone detector — for that, see the
  separate detector pipeline in the linked GitHub repo.
- The training set is heavily skewed toward eastern/southern Ukraine cities
  most affected by strikes 2022-2024; performance on out-of-distribution
  imagery will degrade.

## License

Adapter weights: Apache 2.0. Base model retains its original license.
"""


@app.command()
def push(
    adapter_dir: Path = typer.Option(Path("/root/drone-ai/runs/qwen25vl7b_dattalion_v1/final"), "--adapter", exists=True),
    repo_id: str = typer.Option("sapoepsilon/dattalion-captioner-qwen25vl7b", "--repo"),
    private: bool = typer.Option(False, "--private/--public"),
    train_jsonl: Path = typer.Option(Path("/root/drone-ai/data/dataset/train.jsonl"), "--train"),
    val_jsonl: Path = typer.Option(Path("/root/drone-ai/data/dataset/val.jsonl"), "--val"),
    epochs: int = typer.Option(2, "--epochs"),
):
    if not os.environ.get("HF_TOKEN") and not (Path.home() / ".cache/huggingface/token").exists():
        console.log("[red]No HF token set.[/] Run `huggingface-cli login` or export HF_TOKEN")
        raise typer.Exit(1)
    api = HfApi()
    create_repo(repo_id, exist_ok=True, private=private, repo_type="model")
    n_train = sum(1 for _ in train_jsonl.open())
    n_val = sum(1 for _ in val_jsonl.open())
    card = MODEL_CARD.format(
        model_name=repo_id.split("/")[-1],
        repo_id=repo_id,
        n_train=n_train,
        n_val=n_val,
        epochs=epochs,
    )
    (adapter_dir / "README.md").write_text(card)
    console.log(f"uploading {adapter_dir} → {repo_id}")
    upload_folder(
        folder_path=str(adapter_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Initial Dattalion captioner adapter",
    )
    console.log(f"[green]done[/] https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    app()
