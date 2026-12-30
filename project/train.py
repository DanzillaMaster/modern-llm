"""Train one configuration; keep the checkpoint with the best validation EM."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import arith
import calc_model as cm

ROOT = Path(__file__).parent


def load_config(name: str) -> dict:
    base = json.loads((ROOT / "configs" / "base.json").read_text())
    return {**base, **json.loads((ROOT / "configs" / f"{name}.json").read_text()), "name": name}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def tokenize_split(items: list[dict], reverse: bool, max_len: int) -> tuple[list[np.ndarray], list[int]]:
    """Token IDs of prompt+trace+EOS and the prompt length of each kept example."""
    trace = arith.Trace(reverse)
    seqs, starts = [], []
    for item in items:
        prompt = cm.encode(item["prompt"])
        full = prompt + cm.encode(trace.render(item["expression"])) + [cm.VOCAB[cm.EOS]]
        if len(full) <= max_len:
            seqs.append(np.array(full, dtype=np.int8))
            starts.append(len(prompt))
    return seqs, starts


def make_batches(lengths: list[int], batch_tokens: int, rng: random.Random,
                 attn_budget: int | None = None) -> list[list[int]]:
    """Length-sorted batches whose padded size fits the token budget (and rows·L² the attention budget)."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], rng.random()))
    batches, current = [], []
    for i in order:
        rows = len(current) + 1
        if current and (lengths[i] * rows > batch_tokens
                        or (attn_budget and lengths[i] ** 2 * rows > attn_budget)):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    rng.shuffle(batches)
    return batches


def collate(seqs, starts, batch, device):
    width = max(len(seqs[i]) for i in batch)
    ids = torch.full((len(batch), width), cm.VOCAB[cm.PAD], dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, i in enumerate(batch):
        seq = torch.from_numpy(seqs[i].astype(np.int64))
        ids[row, : len(seq)] = seq
        mask[row, : len(seq)] = 1
        labels[row, starts[i] : len(seq)] = seq[starts[i] :]
    return ids.to(device), mask.to(device), labels.to(device)


@torch.inference_mode()
def generate(model, tokenizer, prompts: list[str], max_new: int, batch_size: int, device) -> list[dict]:
    """Benchmark protocol: left padding, greedy, raw prompt without special tokens."""
    model.eval()
    out = []
    for k in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[k : k + batch_size], add_special_tokens=False, padding=True, return_tensors="pt")
        width = enc["input_ids"].shape[1]
        seqs = model.generate(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        for seq in seqs.tolist():
            cont = seq[width:]
            stop = next((i for i, t in enumerate(cont) if t == tokenizer.eos_token_id), None)
            body = cont if stop is None else cont[:stop]
            out.append({"text": tokenizer.decode(body), "terminated": stop is not None})
    model.train()
    return out


def score(items: list[dict], outputs: list[dict]) -> dict:
    groups = defaultdict(list)
    for item, o in zip(items, outputs, strict=True):
        ok = o["terminated"] and arith.answer_of(o["text"]) == item["answer"]
        groups[item["operation"]].append(ok)
        groups["all"].append(ok)
    return {k: sum(v) / len(v) for k, v in sorted(groups.items())}


def lr_at(step: int, total: int, cfg: dict) -> float:
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / max(1, total - cfg["warmup_steps"])
    floor = cfg["min_lr_ratio"]
    return cfg["lr"] * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=None, help="stop early, then run the final eval")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.out / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    device = torch.device(args.device)

    t0 = time.time()
    seqs, starts = tokenize_split(read_jsonl(args.data / "train.jsonl"), cfg["reverse"], cfg["max_len"])
    val = read_jsonl(args.data / "val.jsonl")
    val_small = [v for i, v in enumerate(val) if i % 25 < cfg["val_per_cell_during_training"]]
    lengths = [len(s) for s in seqs]
    print(f"train examples {len(seqs)} tokens {sum(lengths)} prep {time.time() - t0:.0f}s", flush=True)

    tokenizer = cm.build_tokenizer()
    if cfg.get("init"):
        from transformers import LlamaForCausalLM

        model = LlamaForCausalLM.from_pretrained(ROOT / cfg["init"]).to(device)
    else:
        model = cm.build_model(cfg["dim"], cfg["layers"], cfg["heads"], cfg["ffn"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params}", flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "embed" not in n]
    other = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "embed" not in n)]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": other, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.95), fused=False,
    )

    batches = make_batches(lengths, cfg["batch_tokens"], rng, cfg.get("attn_budget"))
    steps_per_epoch = len(batches)
    total = args.max_steps or int(steps_per_epoch * cfg["epochs"])
    print(f"steps/epoch {steps_per_epoch} total {total}", flush=True)
    log = (out / "train_log.jsonl").open("w")
    best, step, seen_tokens, seen_examples, train_time = -1.0, 0, 0, 0, 0.0
    epoch_batches = iter(batches)
    model.train()
    # T4 has no fast bf16, so CUDA without bf16 trains in fp16 with loss scaling
    fp16 = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    amp_dtype = torch.float16 if fp16 else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    deadline = time.time() + args.max_hours * 3600 if args.max_hours else math.inf
    while step < total:
        if time.time() > deadline:
            print(f"time limit: stopping at step {step}", flush=True)
            break
        try:
            batch = next(epoch_batches)
        except StopIteration:
            epoch_batches = iter(make_batches(lengths, cfg["batch_tokens"], rng, cfg.get("attn_budget")))
            batch = next(epoch_batches)
        tick = time.time()
        ids, mask, labels = collate(seqs, starts, batch, device)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, total, cfg)
        with torch.autocast(device.type, dtype=amp_dtype):
            # right padding under a causal mask: pads never reach real tokens, and CUDA SDPA skips O(L²) memory
            loss = model(input_ids=ids, attention_mask=None if device.type == "cuda" else mask, labels=labels).loss
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        seen_tokens += int(mask.sum())
        seen_examples += len(batch)
        if step % cfg["log_every"] == 0:
            loss_value = loss.item()
            train_time += time.time() - tick
            rec = {
                "step": step, "loss": loss_value, "grad_norm": float(grad_norm), "lr": lr_at(step, total, cfg),
                "tokens": seen_tokens, "examples": seen_examples, "time": train_time,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % (cfg["log_every"] * 10) == 0:
                print(json.dumps(rec), flush=True)
        else:
            train_time += time.time() - tick
        if step % cfg["eval_every"] == 0 or step == total or time.time() > deadline:
            tick = time.time()
            outputs = generate(model, tokenizer, [v["prompt"] for v in val_small], cfg["eval_max_new"], cfg["eval_batch"], device)
            em = score(val_small, outputs)
            rec = {"step": step, "tokens": seen_tokens, "time": train_time, "val": em, "eval_seconds": time.time() - tick}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            if em["all"] >= best:
                best = em["all"]
                model.save_pretrained(out / "model")
                tokenizer.save_pretrained(out / "model")
                (out / "best.json").write_text(json.dumps(rec, indent=1))
    summary = {"params": n_params, "steps": step, "tokens": seen_tokens, "examples": seen_examples,
               "train_seconds": train_time, "best_val_em": best, "device": str(device), "torch": torch.__version__}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    sys.exit(main())
