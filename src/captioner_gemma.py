"""Gemma 4 31B captioner for the drone pipeline (LoRA-merged with bnb 4-bit)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from peft import PeftModel
from rich.console import Console
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

console = Console()


@dataclass
class GemmaCaptionerConfig:
    model_path: str = "/root/drone-ai/models/gemma-4-31b-it"
    adapter_path: str | None = "/root/drone-ai/runs/gemma4_31b_drone_v1/final"
    max_new_tokens: int = 80


SYSTEM_PROMPT = "This is a still from an anti-UAV surveillance camera. Describe the scene in one short sentence."


class GemmaCaptioner:
    def __init__(self, cfg: GemmaCaptionerConfig = GemmaCaptionerConfig()) -> None:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        )
        console.log(f"[cyan]loading Gemma 4 31B[/] (4-bit, eager attn, balanced 3-GPU)")
        base = AutoModelForImageTextToText.from_pretrained(
            cfg.model_path,
            quantization_config=bnb,
            attn_implementation="eager",
            dtype=torch.bfloat16,
            device_map="balanced",
            max_memory={0: "16GiB", 1: "16GiB", 2: "16GiB"},
        )
        if cfg.adapter_path:
            console.log(f"[cyan]loading adapter[/] {cfg.adapter_path}")
            self.model = PeftModel.from_pretrained(base, cfg.adapter_path)
        else:
            self.model = base
        self.processor = AutoProcessor.from_pretrained(cfg.model_path)
        self.cfg = cfg

    def caption_frame(self, frame_bgr: np.ndarray, prompt: str | None = None) -> str:
        rgb = frame_bgr[..., ::-1]
        img = Image.fromarray(rgb)
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": prompt or SYSTEM_PROMPT},
        ]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[[img]], return_tensors="pt", padding=True).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
