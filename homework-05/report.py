import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import GROUPS, RUNS

ROOT = Path(__file__).parent
LABELS = {
    "baseline": "baseline",
    "post_norm": "Post-Norm",
    "layernorm": "LayerNorm",
    "qk_norm": "QK-Norm",
    "relu2": "ReLU²",
    "muon": "Muon",
}
# color follows the run, in this fixed order
COLORS = dict(zip(RUNS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
EMA = 0.98
TAIL_DIAGS = 5


def load_run(out: Path, name: str) -> dict | None:
    run = out / name
    if not (run / "metrics.json").exists():
        return None
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    return {"metrics": json.loads((run / "metrics.json").read_text()), "rows": rows}


def ema(values: list[float], beta: float = EMA) -> list[float]:
    out, avg = [], 0.0
    for i, v in enumerate(values, 1):
        avg = beta * avg + (1 - beta) * v
        out.append(avg / (1 - beta**i))
    return out


def series(rows: list[dict], x: str, y) -> tuple[list, list]:
    get = y if callable(y) else (lambda r: r.get(y))
    pairs = [(r[x], get(r)) for r in rows if get(r) is not None]
    scale = 1e6 if x == "tokens" else 60
    return [p[0] / scale for p in pairs], [p[1] for p in pairs]


def style(ax, title: str, xlabel: str, log: bool = False) -> None:
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    if log:
        ax.set_yscale("log")


def finish(fig, path: Path) -> None:
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_lines(ax, runs: dict, x: str, y, smooth: bool = False) -> None:
    for name, run in runs.items():
        xs, ys = series(run["rows"], x, y)
        ax.plot(xs, ema(ys) if smooth else ys, color=COLORS[name], linewidth=1.6, label=LABELS[name])


def tail_by_layer(rows: list[dict], key: str) -> list[float]:
    diags = [r[key] for r in rows if key in r][-TAIL_DIAGS:]
    return [statistics.fmean(layer) for layer in zip(*diags)]


def plot_loss(runs: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for col, (x, xlabel) in enumerate([("tokens", "training tokens, M"), ("time", "training time, min")]):
        plot_lines(axes[0][col], runs, x, "loss", smooth=True)
        style(axes[0][col], "Train loss (EMA 0.98)", xlabel)
        plot_lines(axes[1][col], runs, x, "val_loss")
        style(axes[1][col], "Validation loss (20 batches)", xlabel)
        for row in (0, 1):
            axes[row][col].set_ylim(top=8)
    finish(fig, path)


def plot_diagnostics(runs: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    tokens = "training tokens, M"
    plot_lines(axes[0][0], runs, "tokens", "grad_norm", smooth=True)
    style(axes[0][0], "Gradient norm before clipping (EMA 0.98)", tokens, log=True)
    plot_lines(axes[0][1], runs, "tokens", lambda r: r["resid_rms"][-1] if "resid_rms" in r else None)
    style(axes[0][1], "Residual stream RMS after the last block", tokens, log=True)
    plot_lines(axes[1][0], runs, "tokens", lambda r: statistics.fmean(r["attn_logit_std"]) if "attn_logit_std" in r else None)
    style(axes[1][0], "Attention logit std, mean over layers", tokens)
    plot_lines(axes[1][1], runs, "tokens", lambda r: max(r["attn_logit_max"]) if "attn_logit_max" in r else None)
    style(axes[1][1], "Largest |attention logit|", tokens, log=True)
    for ax, key, title in [
        (axes[0][2], "resid_rms", "Residual stream RMS by layer, end of training"),
        (axes[1][2], "attn_logit_std", "Attention logit std by layer, end of training"),
    ]:
        for name, run in runs.items():
            values = tail_by_layer(run["rows"], key)
            ax.plot(range(1, len(values) + 1), values, color=COLORS[name], linewidth=1.6, marker="o", markersize=4)
        style(ax, title, "layer", log=key == "resid_rms")
        ax.set_xticks(range(1, len(values) + 1))
    finish(fig, path)


def plot_updates(runs: dict, path: Path) -> None:
    titles = {"attn": "attention matrices", "ffn": "FFN matrices", "embed": "embedding", "norm": "norm gains"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, group in zip(axes, GROUPS):
        plot_lines(ax, runs, "tokens", lambda r, g=group: r["update_ratio"][g] if "update_ratio" in r else None)
        style(ax, f"‖ΔW‖/‖W‖ per step: {titles[group]}", "training tokens, M", log=True)
    finish(fig, path)


def fmt(value, digits: int = 3) -> str:
    return "нет" if value is None else f"{value:.{digits}f}".replace(".", ",")


def thousands(value) -> str:
    return "нет" if value is None else f"{value:,.0f}".replace(",", " ")


def results_table(runs: dict) -> str:
    lines = [
        "| Конфигурация | Параметры | Val loss | Val PPL | Test loss | Test PPL | Токенов/с | Пик памяти GPU, ГБ | Время, мин |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, run in runs.items():
        m = run["metrics"]
        lines.append(
            f"| {LABELS[name]} | {thousands(m['params'])} | {fmt(m['val_loss'])} | {fmt(m['val_ppl'], 1)} "
            f"| {fmt(m['test_loss'])} | {fmt(m['test_ppl'], 1)} | {thousands(m['tokens_per_s'])} "
            f"| {fmt(m['peak_memory_mb'] / 1024, 2)} | {fmt(m['train_time_s'] / 60, 1)} |"
        )
    return "\n".join(lines)


def diagnostics_table(runs: dict) -> str:
    lines = [
        "| Конфигурация | Норма градиента, медиана | Норма градиента, максимум | Шагов с клиппингом, % | RMS после последнего блока "
        "| Std логитов attention | Макс. логит attention | ‖ΔW‖/‖W‖ attention | ‖ΔW‖/‖W‖ FFN |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, run in runs.items():
        rows = run["rows"]
        grads = [r["grad_norm"] for r in rows]
        clip = run_clip(run)
        diags = [r for r in rows if "update_ratio" in r][-TAIL_DIAGS:]
        mean = lambda f: statistics.fmean(f(r) for r in diags)
        lines.append(
            f"| {LABELS[name]} | {fmt(statistics.median(grads), 2)} | {fmt(max(grads), 1)} "
            f"| {fmt(100 * sum(g > clip for g in grads) / len(grads), 1)} | {fmt(mean(lambda r: r['resid_rms'][-1]), 2)} "
            f"| {fmt(mean(lambda r: statistics.fmean(r['attn_logit_std'])), 2)} | {fmt(max(max(r['attn_logit_max']) for r in diags), 1)} "
            f"| {mean(lambda r: r['update_ratio']['attn']):.1e} | {mean(lambda r: r['update_ratio']['ffn']):.1e} |"
        )
    return "\n".join(lines)


def run_clip(run: dict) -> float:
    return run.get("clip", 1.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    runs = {name: run for name in RUNS if (run := load_run(args.out, name))}
    missing = [name for name in RUNS if name not in runs]
    if missing:
        raise SystemExit(f"no results for: {missing}")
    for name, run in runs.items():
        run["clip"] = json.loads((args.out / name / "config.json").read_text())["train"]["grad_clip"]

    plot_loss(runs, args.out / "loss.png")
    plot_diagnostics(runs, args.out / "diagnostics.png")
    plot_updates(runs, args.out / "updates.png")
    tables = results_table(runs) + "\n\n" + diagnostics_table(runs) + "\n"
    (args.out / "results.md").write_text(tables)
    print(tables)


if __name__ == "__main__":
    main()
