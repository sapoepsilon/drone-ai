"""Run the trained captioner on held-out frames; print before/after captions."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import typer
from PIL import Image
from peft import PeftModel
from rich.console import Console
from rich.table import Table
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
)

app = typer.Typer(add_completion=False)
console = Console()

USER_PROMPT = "Describe this still from Ukraine war documentary footage in one sentence."


def load(model_id: str, adapter: Path | None, device: str) -> tuple:
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, quantization_config=bnb, attn_implementation="sdpa", torch_dtype=torch.bfloat16,
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(base, str(adapter))
    else:
        model = base
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def generate(model, processor, img: Image.Image) -> str:
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": USER_PROMPT},
    ]}]
    inputs = processor.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=80, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()


@app.command()
def run(
    val_jsonl: Path = typer.Option(Path("/root/drone-ai/data/dataset/val.jsonl"), "--val"),
    adapter: Path = typer.Option(Path("/root/drone-ai/runs/qwen25vl7b_dattalion_v1/final"), "--adapter"),
    base_model: str = typer.Option("Qwen/Qwen2.5-VL-7B-Instruct", "--base"),
    n: int = typer.Option(8, "--n"),
    compare_base: bool = typer.Option(True, "--compare/--no-compare"),
):
    rows = [json.loads(l) for l in val_jsonl.open()]
    random.seed(0)
    random.shuffle(rows)
    rows = rows[:n]

    console.log(f"loading tuned model + adapter")
    tuned, proc = load(base_model, adapter, "cuda:0")
    base_model_obj = None
    if compare_base:
        console.log(f"loading base model for comparison")
        base_model_obj, _ = load(base_model, None, "cuda:0")

    table = Table(show_lines=True, title=f"eval on {n} held-out frames")
    table.add_column("ground truth (filename)", overflow="fold", max_width=40)
    if compare_base:
        table.add_column("base model", overflow="fold", max_width=50)
    table.add_column("tuned", overflow="fold", max_width=50)

    for r in rows:
        img = Image.open(r["image"]).convert("RGB")
        tuned_cap = generate(tuned, proc, img)
        if compare_base:
            base_cap = generate(base_model_obj, proc, img)
            table.add_row(r["caption"], base_cap, tuned_cap)
        else:
            table.add_row(r["caption"], tuned_cap)
    console.print(table)


if __name__ == "__main__":
    app()
