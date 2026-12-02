import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from common import ROOT, build_messages, load_config, pick_device


def load_split(dataset_id: str, split: str, limit: int | None = None, keep_label: bool = False) -> Dataset:
    ds = load_dataset(dataset_id, split=split)
    if limit is not None:
        ds = ds.select(range(limit))
    return ds.map(
        lambda row: {"messages": build_messages(row["text"], row["label"])},
        remove_columns=["text"] if keep_label else ["text", "label"],
    )


def build_trainer(cfg: dict, train_ds: Dataset, out: Path) -> SFTTrainer:
    train_cfg, lora_cfg = cfg["train"], cfg["lora"]
    # transformers 5 takes the TensorBoard directory only from the environment
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(out / "tensorboard")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.float32)

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        task_type="CAUSAL_LM",
    )
    args = SFTConfig(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["batch_size"],
        learning_rate=train_cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_steps=train_cfg["warmup_ratio"],
        max_length=train_cfg["max_length"],
        assistant_only_loss=True,
        logging_steps=train_cfg["logging_steps"],
        save_strategy="no",
        report_to="tensorboard",
        seed=train_cfg["seed"],
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"device: {pick_device()}")
    train_ds = load_split(cfg["dataset_id"], "train", args.limit)
    print(f"train examples: {len(train_ds):,}")

    args.out.mkdir(parents=True, exist_ok=True)
    trainer = build_trainer(cfg, train_ds, args.out)
    trainer.model.print_trainable_parameters()
    trainer.train()

    adapter_dir = args.out / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    (args.out / "train_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print(f"saved adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
