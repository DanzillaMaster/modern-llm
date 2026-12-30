"""Plots and markdown tables from outputs/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import arith  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
SETS = {"val": "validation ID", "val_ood": "validation OOD", "public": "public"}
DATA = {"val": ROOT / "data/val.jsonl", "val_ood": ROOT / "data/val_ood.jsonl",
        "public": ROOT / "benchmark/data/public.jsonl"}
OPS = ("add", "sub", "mul", "div", "mixed")


def runs() -> list[str]:
    return sorted(p.name for p in OUT.iterdir() if (p / "train_log.jsonl").exists())


def log(run: str) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in (OUT / run / "train_log.jsonl").open()]
    return [r for r in rows if "loss" in r], [r for r in rows if "val" in r]


def metrics(run: str, split: str) -> dict | None:
    path = OUT / run / f"eval_{split}" / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def smooth(values: list[float], k: int = 20) -> list[float]:
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc = v if i == 0 else acc + (v - acc) / k
        out.append(acc)
    return out


def plot_curves(names: list[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for run in names:
        train, val = log(run)
        axes[0].plot([r["tokens"] / 1e6 for r in train], smooth([r["loss"] for r in train]), label=run)
        axes[1].plot([r["time"] / 60 for r in train], smooth([r["loss"] for r in train]), label=run)
        axes[2].plot([r["tokens"] / 1e6 for r in val], [r["val"]["all"] for r in val], marker="o", label=run)
    for ax, (x, y) in zip(axes, [("train tokens, M", "loss"), ("train time, min", "loss"),
                                  ("train tokens, M", "validation EM (200 examples)")]):
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=120)


def plot_lengths(names: list[str]) -> None:
    fig, axes = plt.subplots(1, len(OPS), figsize=(18, 3.8), sharey=True)
    for ax, op in zip(axes, OPS):
        for run in names:
            xs, ys = [], []
            for split in ("val", "val_ood"):
                m = metrics(run, split)
                if not m:
                    continue
                items = [json.loads(line) for line in DATA[split].open()]
                preds = {json.loads(line)["id"]: json.loads(line) for line in (OUT / run / f"eval_{split}" / "predictions.jsonl").open()}
                for lo in range(0, 100, 8):
                    sel = [i for i in items if i["operation"] == op and lo < i["n_chars"] <= lo + 8]
                    if len(sel) >= 3:
                        xs.append(lo + 4)
                        ys.append(sum(preds[i["id"]]["correct"] for i in sel) / len(sel))
            ax.plot(xs, ys, marker="o", label=run)
        cap = arith_cap(op)
        ax.axvline(cap + 0.5, color="gray", ls="--", lw=1)
        ax.set_title(op)
        ax.set_xlabel("characters")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("EM")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "em_by_length.png", dpi=120)


def arith_cap(op: str) -> int:
    return json.loads((ROOT / "benchmark/spec.json").read_text())["operations"][op]["max_chars"]


def first_divergence(expression: str, prediction: str, reverse: bool) -> str:
    """Reference step where the generation first differs."""
    ref = arith.Trace(reverse).render(expression)
    i = next((k for k, (a, b) in enumerate(zip(ref, prediction)) if a != b), min(len(ref), len(prediction)))
    start = max(ref.rfind(";", 0, i), ref.rfind("|", 0, i), ref.rfind("[", 0, i)) + 1
    end = min([p for p in (ref.find(c, i) for c in ";|]") if p != -1] or [len(ref)])
    return f"ref `{ref[start:end + 1]}` / got `{prediction[start:end + 1]}`"


def table(names: list[str]) -> str:
    lines = []
    for split, title in SETS.items():
        rows = [(run, metrics(run, split)) for run in names]
        rows = [(r, m) for r, m in rows if m]
        if not rows:
            continue
        lines += [f"### {title}", "", "| run | EM | " + " | ".join(OPS) + " | invalid | unfinished |",
                  "|---|---:|" + "---:|" * len(OPS) + "---:|---:|"]
        for run, m in rows:
            o = m["overall"]
            ops = " | ".join(f"{m['by_operation'][op]['exact_match']:.1%}" for op in OPS)
            lines.append(f"| {run} | {o['exact_match']:.1%} | {ops} | {o['invalid_format']} | {o['unfinished']} |")
        lines += ["", "| run | " + " | ".join(["simple", "chain", "grouped", "nested"]) + " |", "|---|" + "---:|" * 4]
        for run, m in rows:
            lines.append(f"| {run} | " + " | ".join(f"{m['by_structure'][s]['exact_match']:.1%}" for s in ("simple", "chain", "grouped", "nested")) + " |")
        lines.append("")
    lines += ["### Обучение", "", "| run | params | steps | tokens | examples | time, min | device | best val EM |",
              "|---|---:|---:|---:|---:|---:|---|---:|"]
    for run in names:
        p = OUT / run / "summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            lines.append(f"| {run} | {s['params']:,} | {s['steps']} | {s['tokens']:,} | {s['examples']:,} | "
                         f"{s['train_seconds'] / 60:.0f} | {s['device']} | {s['best_val_em']:.1%} |")
    return "\n".join(lines) + "\n"


def errors(run: str, split: str, k: int = 10) -> str:
    cfg = json.loads((OUT / run / "config.json").read_text())
    items = {json.loads(line)["id"]: json.loads(line) for line in DATA[split].open()}
    preds = [json.loads(line) for line in (OUT / run / f"eval_{split}" / "predictions.jsonl").open()]
    wrong = [p for p in preds if not p["correct"]]
    picked = []
    for op in OPS:
        picked += [p for p in wrong if items[p["id"]]["operation"] == op][: max(1, k // len(OPS))]
    lines = [f"### Ошибки {run}, {SETS[split]}", "", "| выражение | эталон | ответ | первое расхождение |", "|---|---|---|---|"]
    for p in picked[:k]:
        item = items[p["id"]]
        lines.append(f"| `{item['expression']}` | {item['answer']} | `{p['extracted_answer'][:30]}` | "
                     f"{first_divergence(item['expression'], p['prediction'], cfg['reverse'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    names = runs()
    plot_curves(names)
    plot_lengths(names)
    text = table(names)
    for run in names:
        for split in ("val", "val_ood"):
            if metrics(run, split):
                text += "\n" + errors(run, split)
    (OUT / "results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
