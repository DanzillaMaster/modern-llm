import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
DRAFTS = {"c": ("draft как CUDA graph", BLUE), "k": ("draft eager", ORANGE)}
GB = 2**30


def load(out: Path) -> dict:
    read = lambda p: json.loads(p.read_text())
    eager = out / "eager_draft" / "train_0of1.json"
    return {
        "train": [read(out / "train_0of1.json")],
        "eager": [read(eager)] if eager.exists() else [],
        "test": [read(p) for p in sorted(out.glob("test_*of2.json"))],
    }


def k_of(method: str) -> int:
    return 0 if method == "greedy" else int(method[1:])


def label(method: str) -> str:
    return "greedy" if method == "greedy" else f"K = {method[1:]}, {DRAFTS[method[0]][0]}"


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def summarize(parts: list[dict], method: str) -> dict:
    recs = [r for part in parts for r in part["records"][method]]
    base = [r for part in parts for r in part["records"]["greedy"]]
    repeats = len(recs[0]["runs"])
    seconds = [sum(r["runs"][i]["seconds"] for r in recs) for i in range(repeats)]
    greedy_seconds = [sum(r["runs"][i]["seconds"] for r in base) for i in range(repeats)]
    tokens = sum(len(r["tokens"]) for r in recs)
    first = [r["runs"][0] for r in recs]
    calls, proposed, accepted = (sum(f[key] for f in first) for key in ("target_calls", "proposed", "accepted"))
    return {
        "method": method,
        "draft": None if method == "greedy" else method[0],
        "k": k_of(method),
        "examples": len(recs),
        "tokens": tokens,
        "seconds": mean_std(seconds),
        "tokens_per_s": mean_std([tokens / s for s in seconds]),
        "speedup": mean_std([g / s for g, s in zip(greedy_seconds, seconds)]),
        "target_calls": calls,
        "draft_calls": sum(f["draft_calls"] for f in first),
        "tokens_per_target_call": tokens / calls,
        "acceptance": accepted / proposed if proposed else None,
        "peak_gb": max(max(part["peak_bytes"][method]) for part in parts) / GB,
        "match_greedy": sum(r["tokens"] == b["tokens"] for r, b in zip(recs, base)),
        "stable_across_repeats": all(run["same_tokens"] for r in recs for run in r["runs"]),
        "gsm8k_accuracy": sum(r["prediction"] == r["gold"] for r in recs) / len(recs),
    }


def cost_ratio(parts: list[dict], rows: list[dict]) -> float:
    """Draft step cost over target step cost, by least squares over the speculative runs."""
    greedy = next(r for r in rows if r["method"] == "greedy")
    step = greedy["seconds"][0] / greedy["target_calls"]
    # seconds - target_calls * step = draft_calls * t_draft
    xs = [(r["draft_calls"], r["seconds"][0] - r["target_calls"] * step) for r in rows if r["k"]]
    t_draft = sum(x * y for x, y in xs) / sum(x * x for x, _ in xs)
    return t_draft / step


def row(s: dict) -> str:
    fmt = lambda pair, d: f"{pair[0]:.{d}f} ± {pair[1]:.{d}f}"
    acc = f"{100 * s['acceptance']:.1f} %" if s["acceptance"] is not None else "—"
    return (
        f"| {label(s['method'])} | {fmt(s['tokens_per_s'], 1)} | {fmt(s['speedup'], 2)} "
        f"| {acc} | {s['tokens_per_target_call']:.2f} | {s['target_calls']} | {s['draft_calls']} "
        f"| {s['peak_gb']:.2f} | {s['match_greedy']}/{s['examples']} | {100 * s['gsm8k_accuracy']:.1f} % |"
    )


HEADER = (
    "| Метод | Токенов/с | Ускорение | Принято черновых | Токенов на вызов target | Вызовов target | Вызовов draft "
    "| Пик памяти, ГБ | Совпало с greedy | Точность GSM8K |\n|---|---|---|---|---|---|---|---|---|---|"
)


def style(ax, title: str, xlabel: str) -> None:
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def plot_sweep(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panels = [
        ("Ускорение относительно greedy", lambda r: r["speedup"][0], lambda r: r["speedup"][1]),
        ("Доля принятых черновых токенов, %", lambda r: 100 * r["acceptance"], None),
        ("Токенов на один вызов target", lambda r: r["tokens_per_target_call"], None),
    ]
    for draft, (name, color) in DRAFTS.items():
        spec = [r for r in rows if r["draft"] == draft]
        if not spec:
            continue
        ks = [r["k"] for r in spec]
        for ax, (title, get, err) in zip(axes, panels):
            ys = [get(r) for r in spec]
            ax.errorbar(ks, ys, yerr=[err(r) for r in spec] if err else None, color=color, linewidth=2,
                        marker="o", markersize=6, capsize=3, label=name)
            if ax is axes[0]:
                for k, y in zip(ks, ys):
                    ax.annotate(f"{y:.2f}", (k, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=TEXT)
            ax.set_xscale("log", base=2)
            ax.set_xticks(ks, [str(k) for k in ks])
            style(ax, title, "K, длина черновика")
    axes[0].axhline(1, color=MUTED, linewidth=1, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    if len(labels) > 1:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if len(labels) > 1 else 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_accepted(parts: list[dict], rows: list[dict], path: Path) -> None:
    spec = [r for r in rows if r["k"]]
    fig, axes = plt.subplots(1, len(spec), figsize=(3 * len(spec), 3), squeeze=False)
    for ax, r in zip(axes[0], spec):
        counts = [0] * (r["k"] + 1)
        for rec in parts[0]["records"][r["method"]]:
            for m in rec["runs"][0]["accepted_per_call"]:
                counts[m] += 1
        total = sum(counts)
        ax.bar(range(r["k"] + 1), [100 * c / total for c in counts], color=BLUE, width=0.7)
        ax.set_xticks(range(r["k"] + 1))
        style(ax, label(r["method"]), "принято токенов за вызов")
    axes[0][0].set_ylabel("% вызовов target", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_examples(parts: list[dict], method: str, path: Path) -> None:
    xs, ys = [], []
    for part in parts:
        for spec, base in zip(part["records"][method], part["records"]["greedy"]):
            runs = spec["runs"]
            xs.append(100 * sum(r["accepted"] for r in runs) / max(1, sum(r["proposed"] for r in runs)))
            ys.append(statistics.mean(b["seconds"] for b in base["runs"]) / statistics.mean(r["seconds"] for r in runs))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.scatter(xs, ys, s=18, color=BLUE, alpha=0.7, edgecolors="white", linewidths=0.6)
    ax.axhline(1, color=MUTED, linewidth=1, linestyle="--")
    style(ax, f"Ускорение по примерам test, {label(method)}", "принято черновых токенов, %")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def train_section(parts: list[dict], title: str) -> tuple[list[dict], list[str], float]:
    rows = [summarize(parts, m) for m in parts[0]["meta"]["methods"]]
    ratio = cost_ratio(parts, rows)
    lines = ["", f"## {title}, {rows[0]['examples']} примеров, повторов: {parts[0]['meta']['repeats']}", "", HEADER, *map(row, rows),
             "", f"Шаг draft стоит {ratio:.3f} шага target (МНК по времени запусков)."]
    return rows, lines, ratio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    data = load(args.out)

    meta = data["train"][0]["meta"]
    lines = [
        f"Устройство: {meta['device']}, {meta['dtype']}, torch {meta['versions']['torch']}, transformers {meta['versions']['transformers']}.",
        f"Веса: target {meta['weights_bytes']['target'] / GB:.2f} ГБ, draft {meta['weights_bytes']['draft'] / GB:.2f} ГБ.",
        f"Максимум |hidden state| на первом промпте: target {meta['activations']['target']['max_abs_hidden']:.0f}, "
        f"draft {meta['activations']['draft']['max_abs_hidden']:.0f} (предел fp16 65504).",
    ]
    train_rows, section, ratio = train_section(data["train"], "Train, draft как CUDA graph")
    lines += section
    best = min((r for r in train_rows if r["k"]), key=lambda r: r["seconds"][0])
    lines.append(f"Лучшее K по суммарному времени на train: {best['k']}.")
    summary = {"train": train_rows, "best": best["method"], "draft_to_target_cost": ratio}
    sweep_rows = list(train_rows)
    if data["eager"]:
        eager_rows, section, eager_ratio = train_section(data["eager"], "Train, draft eager (абляция, вторая T4)")
        lines += section
        summary.update(train_eager=eager_rows, draft_to_target_cost_eager=eager_ratio)
        sweep_rows += [r for r in eager_rows if r["k"]]

    if data["test"]:
        method = next(m for m in data["test"][0]["meta"]["methods"] if m != "greedy")
        test_rows = [summarize(data["test"], m) for m in ("greedy", method)]
        summary["test"] = test_rows
        lines += ["", f"## Test, {test_rows[0]['examples']} примеров, повторов: {data['test'][0]['meta']['repeats']}, "
                  "по половине на каждой T4", "", HEADER, *map(row, test_rows)]
        per_gpu = [summarize([part], method)["speedup"][0] for part in data["test"]]
        lines.append("Ускорение по половинам: " + ", ".join(f"{x:.2f}" for x in per_gpu) + ".")
        plot_examples(data["test"], method, args.out / "test_examples.png")

    parts = data["train"] + data["eager"] + data["test"]
    divergences = [d for part in parts for d in part["divergences"]]
    summary["divergences"] = divergences
    lines += ["", f"Расхождений speculative decoding со своим greedy: {len(divergences)}."]
    for d in divergences:
        lines.append(f"- {d['method']}, пример {d['index']}, токен {d['position']}: greedy {d['greedy_token']}, "
                     f"speculative {d['spec_token']}, зазор top-1/top-2 в шаге greedy {d['greedy_step']['gap']:.3f}")

    hf = [h for part in data["test"] for h in part["hf_check"]]
    if hf:
        ours = [r for part in data["test"] for r in part["records"]["greedy"]]
        hf_tps = sum(h["tokens"] for h in hf) / sum(h["seconds"] for h in hf)
        own_tps = sum(len(r["tokens"]) for r in ours) / sum(r["runs"][0]["seconds"] for r in ours)
        summary["hf_check"] = {"match": sum(h["match"] for h in hf), "n": len(hf), "generate_tps": hf_tps, "own_tps": own_tps}
        lines += ["", "## Свой greedy против target.generate() на test", "",
                  f"Совпало последовательностей: {summary['hf_check']['match']}/{len(hf)}. "
                  f"generate(): {hf_tps:.1f} токенов/с, свой цикл: {own_tps:.1f} токенов/с."]
        lines += [f"- пример {h['index']}: расхождение с токена {h['position']}" for h in hf if not h["match"]]

    plot_sweep(sweep_rows, args.out / "sweep.png")
    plot_accepted(data["train"], train_rows, args.out / "accepted.png")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    (args.out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
