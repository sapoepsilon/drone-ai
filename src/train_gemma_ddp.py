"""QLoRA fine-tune of Gemma 4 31B-it (8B) on (frame, caption) pairs.

Single-GPU. Recipe from Google Gemma cookbook (huggingface_vision_finetune_qlora):
- attn_implementation="eager"  (avoids fused_dropout-on-Byte bug in sdpa)
- bnb_4bit_quant_storage=bf16  (avoids storage dtype mismatches)
- device_map="auto"
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from rich.console import Console
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

console = Console()


@dataclass
class Args:
    model_path: str = "/root/drone-ai/models/gemma-4-31b-it"
    train_jsonl: Path = Path("/root/drone-ai/data/dataset_caps/train.jsonl")
    val_jsonl: Path = Path("/root/drone-ai/data/dataset_caps/val.jsonl")
    out_dir: Path = Path("/root/drone-ai/runs/gemma4_31b_drone_v1")
    epochs: int = 2
    per_device_batch: int = 1
    grad_accum: int = 8
    lr: float = 1e-4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    warmup_ratio: float = 0.03
    seed: int = 42
    save_steps: int = 50
    eval_steps: int = 50
    logging_steps: int = 5
    user_prompt: str = (
        "This is a still from an anti-UAV surveillance camera. Describe the "
        "scene in one short sentence."
    )


def build_messages(image: Image.Image, caption: str | None, user_prompt: str) -> list[dict]:
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": user_prompt},
    ]}]
    if caption is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": caption}]})
    return msgs


def make_collator(processor, user_prompt: str):
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

    def collate(batch: list[dict]) -> dict[str, Any]:
        full_texts, prompt_lens, images_list = [], [], []
        for b in batch:
            img = Image.open(b["image"]).convert("RGB")
            full_text = processor.apply_chat_template(
                build_messages(img, b["caption"], user_prompt),
                tokenize=False, add_generation_prompt=False,
            )
            prompt_text = processor.apply_chat_template(
                build_messages(img, None, user_prompt),
                tokenize=False, add_generation_prompt=True,
            )
            prompt_inputs = processor(text=[prompt_text], images=[[img]], padding=False, return_tensors="pt")
            prompt_lens.append(int(prompt_inputs["input_ids"].shape[1]))
            full_texts.append(full_text)
            images_list.append([img])
        inputs = processor(text=full_texts, images=images_list, padding=True, return_tensors="pt")
        labels = inputs["input_ids"].clone()
        labels[labels == pad_id] = -100
        for i, n in enumerate(prompt_lens):
            labels[i, :n] = -100
        inputs["labels"] = labels
        return inputs

    return collate


def main() -> None:
    args = Args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )
    console.log("loading Gemma 4 31B-it (4-bit, eager attn)")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        quantization_config=bnb,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules="all-linear",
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
