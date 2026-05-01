"""QLoRA fine-tune of Qwen2.5-VL-7B-Instruct on Dattalion (frame, caption) pairs.

Multi-GPU via accelerate DDP. Each rank loads its own 4-bit base + tiny LoRA.
Loss masks the user prompt; computed only on assistant response tokens.

Launch:
    accelerate launch --num_processes=3 --multi_gpu src/train_qlora.py
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from rich.console import Console
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

console = Console()


@dataclass
class Args:
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    train_jsonl: Path = Path("/root/drone-ai/data/dataset/train.jsonl")
    val_jsonl: Path = Path("/root/drone-ai/data/dataset/val.jsonl")
    out_dir: Path = Path("/root/drone-ai/runs/qwen25vl7b_dattalion_v1")
    epochs: int = 2
    per_device_batch: int = 1
    grad_accum: int = 8
    lr: float = 1e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    warmup_ratio: float = 0.03
    seed: int = 42
    save_steps: int = 200
    eval_steps: int = 200
    logging_steps: int = 10
    user_prompt: str = "Describe this still from Ukraine war documentary footage in one sentence."


USER_PROMPT_DEFAULT = (
    "Describe this still from Ukraine war documentary footage in one sentence."
)


def build_messages(image: Image.Image, caption: str | None, user_prompt: str) -> list[dict]:
    msgs = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text": user_prompt},
        ]},
    ]
    if caption is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": caption}]})
    return msgs


def make_collator(processor, user_prompt: str):
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    def collate(batch: list[dict]) -> dict[str, Any]:
        texts = []
        images_per_example: list[list[Image.Image]] = []
        prompt_token_lens: list[int] = []

        for b in batch:
            img = Image.open(b["image"]).convert("RGB")
            full_msgs = build_messages(img, b["caption"], user_prompt)
            prompt_msgs = build_messages(img, None, user_prompt)

            full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

            prompt_inputs = processor(
                text=[prompt_text], images=[[img]], padding=False, return_tensors="pt"
            )
            prompt_token_lens.append(int(prompt_inputs["input_ids"].shape[1]))

            texts.append(full_text)
            images_per_example.append([img])

        inputs = processor(
            text=texts,
            images=images_per_example,
            padding=True,
            return_tensors="pt",
        )
        labels = inputs["input_ids"].clone()
        # mask pad tokens
        labels[labels == pad_id] = -100
        # mask user prompt tokens (left-padded — but processor pads right by default; safe to mask first N)
        for i, n in enumerate(prompt_token_lens):
            labels[i, :n] = -100
        inputs["labels"] = labels
        return inputs

    return collate


def main() -> None:
    args = Args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    console.log(f"loading {args.model_id} (4-bit)")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        device_map={"": int(os.environ.get("LOCAL_RANK", 0))},
    )
    processor = AutoProcessor.from_pretrained(args.model_id)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds_train = load_dataset("json", data_files=str(args.train_jsonl), split="train")
    ds_val = load_dataset("json", data_files=str(args.val_jsonl), split="train")
    console.log(f"train={len(ds_train)} val={len(ds_val)}")

    training_args = TrainingArguments(
        output_dir=str(args.out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=make_collator(processor, args.user_prompt),
    )
    trainer.train()
    trainer.save_model(str(args.out_dir / "final"))
    console.log(f"[green]done[/] adapter saved to {args.out_dir / 'final'}")


if __name__ == "__main__":
    main()
