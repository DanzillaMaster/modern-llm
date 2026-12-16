import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from data import get_batch, load_bin, make_order, n_windows
from model import ModelConfig, Transformer

ROOT = Path(__file__).parent
CONFIGS = ROOT / "configs"
RUNS = ("baseline", "post_norm", "layernorm", "qk_norm", "relu2", "muon")
GROUPS = ("attn", "ffn", "embed", "norm")
# steps skipped at the start of the tokens/s measurement
SPEED_WARMUP_STEPS = 10


def load_config(name: str) -> dict:
    cfg = json.loads((CONFIGS / "base.json").read_text())
    override = json.loads((CONFIGS / f"{name}.json").read_text())
    for section, values in override.items():
        cfg[section].update(values)
    return cfg


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def param_group(name: str) -> str:
    if ".attention." in name and name.endswith(".weight"):
        return "attn"
    if ".feed_forward." in name:
        return "ffn"
    if name.startswith("tok_embeddings"):
        return "embed"
    return "norm"


def group_params(model: Transformer) -> dict[str, list[torch.nn.Parameter]]:
    groups = {g: [] for g in GROUPS}
    for name, param in model.named_parameters():
        groups[param_group(name)].append(param)
    return groups


def build_optimizers(model: Transformer, cfg: dict) -> list[torch.optim.Optimizer]:
    groups = group_params(model)
    matrices = groups["attn"] + groups["ffn"]
    rest = groups["embed"] + groups["norm"]
    lr, wd, betas = cfg["lr"], cfg["weight_decay"], tuple(cfg["betas"])
    if cfg["optimizer"] == "adamw":
        return [
            torch.optim.AdamW(
                [{"params": matrices, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}],
                lr=lr,
                betas=betas,
            )
        ]
    if cfg["optimizer"] == "muon":
        return [
            torch.optim.Muon(
                matrices,
                lr=lr,
                weight_decay=wd,
                momentum=cfg["muon_momentum"],
                adjust_lr_fn=cfg["muon_adjust_lr_fn"],
            ),
            torch.optim.AdamW(rest, lr=lr, betas=betas, weight_decay=0.0),
        ]
    raise ValueError(f"unknown optimizer {cfg['optimizer']}")


def lr_at(step: int, cfg: dict) -> float:
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / max(1, cfg["max_steps"] - 1 - cfg["warmup_steps"])
    floor = cfg["lr"] * cfg["min_lr_ratio"]
    return floor + 0.5 * (cfg["lr"] - floor) * (1 + math.cos(math.pi * min(progress, 1.0)))


def group_norms(groups: dict[str, list[torch.Tensor]]) -> dict[str, float]:
    return {g: math.sqrt(sum(p.float().pow(2).sum().item() for p in ps)) for g, ps in groups.items()}


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device.type == "mps":
        # MPS keeps no peak counter, so the caller takes the max over polls
        return torch.mps.driver_allocated_memory() / 2**20
    return 0.0


@torch.no_grad()
def evaluate(model, data, cfg: dict, device, autocast, max_batches: int | None = None) -> float:
    model.eval()
    order = make_order(data, cfg["seq_len"], seed=None)
    micro = cfg["micro_batch_size"]
    batches = len(order) // micro
    if max_batches is not None:
        batches = min(batches, max_batches * cfg["batch_size"] // micro)
    total = 0.0
    for i in range(batches):
        x, y = get_batch(data, order, i, micro, cfg["seq_len"], device)
        with autocast():
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / batches


def train(name: str, cfg: dict, data_dir: Path, out_dir: Path, device: torch.device) -> dict:
    tcfg = cfg["train"]
    torch.manual_seed(tcfg["seed"])
    model = Transformer(ModelConfig(**cfg["model"])).to(device)
    optimizers = build_optimizers(model, tcfg)
    groups = group_params(model)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def autocast():
        return torch.autocast("cuda", dtype=torch.float16, enabled=use_amp)

    splits = {s: load_bin(data_dir / f"{s}.bin") for s in ("train", "val", "test")}
    order = make_order(splits["train"], tcfg["seq_len"], tcfg["seed"])
    needed = tcfg["max_steps"] * tcfg["batch_size"]
    micro = tcfg["micro_batch_size"]
    if tcfg["batch_size"] % micro:
        raise ValueError("batch_size must be a multiple of micro_batch_size")
    accum = tcfg["batch_size"] // micro
    if needed > len(order):
        raise ValueError(f"need {needed} train windows, have {len(order)}")

    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    log = open(run_dir / "log.jsonl", "w")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tokens_per_step = tcfg["batch_size"] * tcfg["seq_len"]
    train_time = speed_time = 0.0
    speed_steps = 0
    peak_mb = 0.0
    diverged_at = None
    print(f"[{name}] {model.num_params():,} params on {device}", flush=True)

    for step in range(tcfg["max_steps"]):
        diag = step % tcfg["diag_interval"] == 0
        record = {"step": step, "tokens": step * tokens_per_step, "time": train_time}
        if step % tcfg["eval_interval"] == 0:
            record["val_loss"] = evaluate(model, splits["val"], tcfg, device, autocast, tcfg["eval_batches"])

        sync(device)
        started = time.perf_counter()
        lr = lr_at(step, tcfg)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = lr

        x, y = get_batch(splits["train"], order, step, tcfg["batch_size"], tcfg["seq_len"], device)
        loss = 0.0
        for m in range(accum):
            part = slice(m * micro, (m + 1) * micro)
            with autocast():
                _, micro_loss = model(x[part], y[part], record=diag and m == 0)
            scaler.scale(micro_loss / accum).backward()
            loss += micro_loss.item() / accum
        if not math.isfinite(loss):
            diverged_at = step
            print(f"[{name}] loss is not finite at step {step}", flush=True)
            break
        for opt in optimizers:
            scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"]).item()

        if diag:
            before = {g: [p.detach().clone() for p in ps] for g, ps in groups.items()}
        for opt in optimizers:
            scaler.step(opt)
        scaler.update()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        record.update(loss=loss, grad_norm=grad_norm, lr=lr)
        if diag:
            weight = group_norms(groups)
            delta = group_norms({g: [p - b for p, b in zip(ps, before[g])] for g, ps in groups.items()})
            record["update_ratio"] = {g: delta[g] / weight[g] for g in GROUPS}
            record.update(model.stats)
            del before
            peak_mb = max(peak_mb, memory_mb(device))

        sync(device)
        elapsed = time.perf_counter() - started
        train_time += elapsed
        if not diag and step >= SPEED_WARMUP_STEPS:
            speed_time += elapsed
            speed_steps += 1
        log.write(json.dumps(record) + "\n")
        if step % 100 == 0:
            log.flush()
            print(f"[{name}] step {step} loss {loss:.4f} grad {grad_norm:.2f} {train_time:.0f}s", flush=True)
    log.close()

    metrics = {
        "name": name,
        "params": model.num_params(),
        "diverged_at": diverged_at,
        "steps": tcfg["max_steps"] if diverged_at is None else diverged_at,
        "train_tokens": (tcfg["max_steps"] if diverged_at is None else diverged_at) * tokens_per_step,
        "train_time_s": train_time,
        "tokens_per_s": speed_steps * tokens_per_step / speed_time if speed_time else None,
        "peak_memory_mb": max(peak_mb, memory_mb(device)),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
        "torch": torch.__version__,
    }
    for split in ("val", "test"):
        loss = evaluate(model, splits[split], tcfg, device, autocast) if diverged_at is None else None
        metrics[f"{split}_loss"] = loss
        metrics[f"{split}_ppl"] = math.exp(loss) if loss is not None else None
        metrics[f"{split}_tokens"] = n_windows(splits[split], tcfg["seq_len"]) // micro * micro * tcfg["seq_len"]
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"[{name}] {json.dumps(metrics)}", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=RUNS, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    np.random.seed(cfg["train"]["seed"])
    train(args.config, cfg, args.data, args.out, pick_device())


if __name__ == "__main__":
    main()
