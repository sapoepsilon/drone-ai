"""QLoRA fine-tune of Gemma 4 31B-it (or any Gemma 4 variant) on (image, caption) pairs.

Recipe from Google Gemma cookbook (huggingface_vision_finetune_qlora.ipynb):
- attn_implementation="eager"     # avoids fused_dropout-on-Byte sdpa bug
- device_map="auto"               # naive model parallelism across all GPUs
- bnb_4bit_quant_storage=bfloat16
- SFTTrainer + skip_prepare_dataset=True
- modules_to_save=["lm_head","embed_tokens"], ensure_weight_tying=True
- mask image tokens in labels

Launch (single process, model spreads across all visible GPUs):
    /root/drone-ai/.venv/bin/python src/train_gemma.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import load_dataset
from PIL import Image
from peft import LoraConfig
from rich.console import Console
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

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
    lr: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    seed: int = 42
    save_steps: int = 50
    eval_steps: int = 50
    logging_steps: int = 5
    user_prompt: str = (
        "This is a still from an anti-UAV surveillance camera. Describe the "
        "scene in one short sentence."
    )


def to_messages(image_path: str, caption: str, user_prompt: str) -> list[dict]:
    return [
        {"role": "user", "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": user_prompt},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": caption}]},
    ]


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
    console.log(f"loading {args.model_path} (4-bit, eager attn, device_map=auto)")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        quantization_config=bnb,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        device_map="balanced",
        max_memory={0: "16GiB", 1: "16GiB", 2: "16GiB"},
    )
    processor = AutoProcessor.from_pretrained(args.model_path)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    ds_train_raw = load_dataset("json", data_files=str(args.train_jsonl), split="train")
    ds_val_raw = load_dataset("json", data_files=str(args.val_jsonl), split="train")
    console.log(f"raw train={len(ds_train_raw)} val={len(ds_val_raw)}")

    def to_msg_record(ex):
        return {"messages": to_messages(ex["image"], ex["caption"], args.user_prompt)}

    ds_train = ds_train_raw.map(to_msg_record, remove_columns=ds_train_raw.column_names)
    ds_val = ds_val_raw.map(to_msg_record, remove_columns=ds_val_raw.column_names)

    boi = getattr(processor.tokenizer, "boi_token_id", None)
    eoi = getattr(processor.tokenizer, "eoi_token_id", None)
    img_tok = getattr(processor.tokenizer, "image_token_id", None)
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

    def collate_fn(examples):
        texts = []
        images_per = []
        for ex in examples:
            msgs = ex["messages"]
            imgs = []
            for m in msgs:
                for c in m["content"]:
                    if c.get("type") == "image":
                        path = c.get("image") or c.get("path")
                        imgs.append(Image.open(path).convert("RGB"))
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            texts.append(text.strip())
            images_per.append(imgs)
        batch = processor(text=texts, images=images_per, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        labels[labels == pad_id] = -100
        if boi is not None:
            labels[labels == boi] = -100
        if eoi is not None:
            labels[labels == eoi] = -100
        if img_tok is not None:
            labels[labels == img_tok] = -100
        batch["labels"] = labels
        return batch

    sft_args = SFTConfig(
        output_dir=str(args.out_dir),
        num_train_epochs=1,
        max_steps=2,
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        max_grad_norm=0.3,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch_fused",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        peft_config=peft_config,
        processing_class=processor,
        data_collator=collate_fn,
    )
    trainer.train()
    trainer.save_model(str(args.out_dir / "final"))
    console.log(f"[green]done[/] adapter saved to {args.out_dir / 'final'}")


if __name__ == "__main__":
    main()
