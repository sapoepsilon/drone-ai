"""Compare base vs tuned Gemma 4 31B on held-out drone frames."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import typer
from PIL import Image
from peft import PeftModel
from rich.console import Console
from rich.table import Table
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)

app = typer.Typer(add_completion=False)
console = Console()

USER_PROMPT = "This is a still from an anti-UAV surveillance camera. Describe the scene in one short sentence."


def load_model(model_path: str, adapter_path: Path | None):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )
    base = AutoModelForImageTextToText.from_pretrained(
        model_path, quantization_config=bnb, attn_implementation="eager",
        dtype=torch.bfloat16, device_map="balanced",
        max_memory={0: "16GiB", 1: "16GiB", 2: "16GiB"},
    )
    if adapter_path is not None:
        base = PeftModel.from_pretrained(base, str(adapter_path))
    proc = AutoProcessor.from_pretrained(model_path)
    return base, proc


def generate(model, proc, img: Image.Image) -> str:
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": USER_PROMPT},
    ]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[[img]], return_tensors="pt", padding=True).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return proc.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


@app.command()
def run(
    model_path: str = typer.Option("/root/drone-ai/models/gemma-4-31b-it", "--model"),
    adapter: Path = typer.Option(Path("/root/drone-ai/runs/gemma4_31b_drone_v1/final"), "--adapter"),
    val_jsonl: Path = typer.Option(Path("/root/drone-ai/data/dataset_caps/val.jsonl"), "--val"),
    n: int = typer.Option(6, "--n"),
):
    rows = [json.loads(l) for l in val_jsonl.open()]
    random.seed(0); random.shuffle(rows); rows = rows[:n]

    console.log("loading TUNED")
    tuned, proc = load_model(model_path, adapter)
    tuned_caps = []
    for r in rows:
        img = Image.open(r["image"]).convert("RGB")
        tuned_caps.append(generate(tuned, proc, img))
    del tuned
    torch.cuda.empty_cache()

    console.log("loading BASE")
    base, _ = load_model(model_path, None)
    base_caps = []
    for r in rows:
        img = Image.open(r["image"]).convert("RGB")
        base_caps.append(generate(base, proc, img))

    table = Table(title="Gemma 4 31B  base vs tuned (Anti-UAV held-out)", show_lines=True)
    table.add_column("teacher caption (truth)", overflow="fold", max_width=35)
    table.add_column("BASE Gemma 4 31B", overflow="fold", max_width=45)
    table.add_column("TUNED (LoRA)", overflow="fold", max_width=45)
    for r, b, t in zip(rows, base_caps, tuned_caps):
        table.add_row(r["caption"][:200], b[:300], t[:300])
    console.print(table)


if __name__ == "__main__":
    app()
