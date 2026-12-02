import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import LABELS, ROOT, build_messages, load_config, parse_prediction, pick_device

INVALID = len(LABELS)


@torch.no_grad()
def predict(model, tokenizer, texts: list[str], batch_size: int, max_new_tokens: int) -> list[str]:
    # decoder-only generation continues from the last position, so pad on the left
    tokenizer.padding_side = "left"
    outputs = []
    for start in range(0, len(texts), batch_size):
        prompts = [
            tokenizer.apply_chat_template(build_messages(t), tokenize=False, add_generation_prompt=True)
            for t in texts[start : start + batch_size]
        ]
        batch = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        # Qwen's default generation config samples and penalises repeats
        generated = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = generated[:, batch["input_ids"].shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return outputs


def score(preds: list[str], gold: list[int]) -> dict:
    pred_ids = [INVALID if (p := parse_prediction(raw)) is None else p for raw in preds]
    class_ids = list(range(len(LABELS)))
    confusion = [[0] * (len(LABELS) + 1) for _ in LABELS]
    for g, p in zip(gold, pred_ids):
        confusion[g][p] += 1
    per_class = f1_score(gold, pred_ids, labels=class_ids, average=None, zero_division=0)
    return {
        "accuracy": sum(g == p for g, p in zip(gold, pred_ids)) / len(gold),
        "macro_f1": float(per_class.mean()),
        "invalid": pred_ids.count(INVALID),
        "per_class_f1": dict(zip(LABELS, map(float, per_class))),
        "confusion": confusion,
    }


def plot_confusion(metrics: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    columns = [*LABELS, "invalid"]
    for ax, (name, title) in zip(axes, [("base", "Base model"), ("lora", "Base model + LoRA adapter")]):
        matrix = metrics[name]["confusion"]
        ax.imshow(matrix, cmap="Blues")
        ax.set(
            title=f"{title}: accuracy {metrics[name]['accuracy']:.3f}",
            xlabel="predicted",
            ylabel="true",
            xticks=range(len(columns)),
            yticks=range(len(LABELS)),
            xticklabels=columns,
            yticklabels=LABELS,
        )
        ax.tick_params(axis="x", rotation=45)
        peak = max(map(max, matrix))
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, value, ha="center", va="center", color="white" if value > peak / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved plot to {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    adapter_dir = args.adapter or args.out / "adapter"
    if not (adapter_dir / "adapter_config.json").exists():
        raise SystemExit(f"no adapter in {adapter_dir}: run train.py first")
    device = pick_device()
    print(f"device: {device}")

    test = load_dataset(cfg["dataset_id"], split="test")
    if args.limit is not None:
        test = test.select(range(args.limit))
    texts, gold = test["text"], test["label"]

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.float32).to(device).eval()

    def run(m) -> list[str]:
        return predict(m, tokenizer, texts, cfg["eval"]["batch_size"], cfg["eval"]["max_new_tokens"])

    base_preds = run(model)
    lora_preds = run(PeftModel.from_pretrained(model, adapter_dir).eval())
    if base_preds == lora_preds:
        raise SystemExit(f"adapter from {adapter_dir} changed no prediction: it was not applied")

    metrics = {"test_examples": len(gold), "base": score(base_preds, gold), "lora": score(lora_preds, gold)}
    for name in ("base", "lora"):
        m = metrics[name]
        print(f"{name:4s} | accuracy {m['accuracy']:.4f} | macro-F1 {m['macro_f1']:.4f} | invalid {m['invalid']}")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    plot_confusion(metrics, args.out / "confusion_matrix.png")


if __name__ == "__main__":
    main()
