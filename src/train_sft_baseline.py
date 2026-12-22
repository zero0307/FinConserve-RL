"""
SFT Baseline Trainer (B2a: Standard SFT, B2b: Magnitude-Weighted SFT, B2c: Dual-Period Ledger SFT).
Converts training split ground truth directly into gold <ledger> JSON targets (zero external LLM synthesis).
"""
import argparse
import inspect
import json
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from src.prompts import build_single_row_prompt


def build_gold_ledger_sft_dataset(train_parquet: Path, magnitude_weighted: bool = False) -> Dataset:
    df = pd.read_parquet(train_parquet)
    records = []
    for _, row in df.iterrows():
        gt = json.loads(row["reward_model"]["ground_truth"])
        gold_ledger = {
            "prev": [{"row_id": r["row_id"], "category": r["gt_category"]} for r in gt["gt_prev_full"]],
            "curr": [{"row_id": r["row_id"], "category": r["gt_category"]} for r in gt["gt_curr_full"]],
        }
        assistant_msg = (
            "<think>Aligning prior-year and current-year tax reconciliation line items into canonical economic categories "
            "while preserving full row partition conservation.</think>\n"
            f"<ledger>{json.dumps(gold_ledger)}</ledger>"
        )
        msgs = list(row["prompt"]) + [{"role": "assistant", "content": assistant_msg}]
        gross_mag = sum(abs(float(v)) for v in gt["gt_factor_deltas"].values())
        repeat = max(1, min(4, int(round(1.0 + gross_mag / 5.0)))) if magnitude_weighted else 1
        for _ in range(repeat):
            records.append({"messages": msgs})
    return Dataset.from_list(records)


def build_single_row_sft_dataset(train_parquet: Path) -> Dataset:
    records = []
    seen = set()
    for reward in pd.read_parquet(train_parquet, columns=["reward_model"])["reward_model"]:
        gt = json.loads(reward["ground_truth"])
        for period in ("prev", "curr"):
            for row in gt[f"gt_{period}_full"]:
                # A filing can appear in two adjacent pairs. Count each row once.
                key = (gt["cik"], row["filing_id"], int(row["row_id"][1:]))
                if key in seen:
                    continue
                seen.add(key)
                records.append({
                    "prompt": build_single_row_prompt(row, gt["allowed_categories"]),
                    "completion": [{"role": "assistant", "content": row["gt_category"]}],
                })
    if not records:
        raise ValueError("No single-period SFT training rows")
    return Dataset.from_list(records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--train-parquet", type=Path, default=Path("data/verl_etr/ledger_pot_train.parquet"))
    ap.add_argument("--output-dir", type=Path, default=Path("checkpoints/b2_sft_7b"))
    agreement = ap.add_mutually_exclusive_group()
    agreement.add_argument("--magnitude-weighted", action="store_true")
    agreement.add_argument("--single-period", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()

    if args.single_period:
        ds = build_single_row_sft_dataset(args.train_parquet)
    else:
        ds = build_gold_ledger_sft_dataset(args.train_parquet, args.magnitude_weighted)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, trust_remote_code=False
    )
    peft_cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    length_field = "max_length" if "max_length" in inspect.signature(SFTConfig).parameters else "max_seq_length"
    sft_cfg = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=20,
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="epoch",
        **{length_field: 2048},
    )
    trainer = SFTTrainer(
        model=model, args=sft_cfg, train_dataset=ds, processing_class=tokenizer, peft_config=peft_cfg
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "final"))


if __name__ == "__main__":
    main()
