"""VLM-based scene captioner for drone events.

Loads Qwen2.5-VL once. For each track event, samples a representative crop
(or whole frame around the bbox) and produces a short scene description.

Memory-aware: defaults to 4-bit quantization so it fits alongside YOLO+other.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from rich.console import Console

console = Console()


@dataclass
class CaptionerConfig:
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    device: str = "cuda:1"
    quant: str = "bf16"  # "bf16" | "4bit"
    max_new_tokens: int = 80


SYSTEM = (
    "You are a vision analyst. Given a frame from drone-related footage, "
    "describe the scene in one short sentence: drone type if visible "
    "(FPV, quadcopter recon, loitering munition, fixed-wing), action "
    "(observing, attacking, descending), environment, and any target."
)


class Captioner:
    def __init__(self, cfg: CaptionerConfig = CaptionerConfig()) -> None:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": cfg.device,
                                   "attn_implementation": "sdpa"}
        if cfg.quant == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            )
            kwargs.pop("dtype", None)
        console.log(f"[cyan]loading vlm[/] {cfg.model_id} on {cfg.device} ({cfg.quant})")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(cfg.model_id, **kwargs)
        self.processor = AutoProcessor.from_pretrained(cfg.model_id)
        self.cfg = cfg

    def caption_frame(self, frame_bgr: np.ndarray, prompt: str | None = None) -> str:
        rgb = frame_bgr[..., ::-1]
        img = Image.fromarray(rgb)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt or "Describe this drone scene in one sentence."},
            ]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=self.cfg.max_new_tokens, do_sample=False,
            )
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, output_ids)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
