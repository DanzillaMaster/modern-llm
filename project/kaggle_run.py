import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).parent
BUILD = ROOT / "build" / "kernel"
SLUG = "modern-llm-calculator"
SOURCES = [
    "arith.py", "calc_model.py", "gen_data.py", "train.py", "bench.py",
    "benchmark/evaluate.py", "benchmark/split_guard.py", "benchmark/spec.json", "benchmark/data/public.jsonl",
    *sorted(f"configs/{p.name}" for p in (ROOT / "configs").glob("*.json")),
]

KERNEL_TEMPLATE = '''import json, os, pathlib, queue, subprocess, sys, threading

FILES = json.loads({files!r})
work = pathlib.Path("/kaggle/working")
src = work / "src"
for name, text in FILES.items():
    (src / name).parent.mkdir(parents=True, exist_ok=True)
    (src / name).write_text(text)

# same versions as the benchmark
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.16.1"], check=True)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "gen_data.py", "--out", "/kaggle/temp/data", "--train-per-cell", "{per_cell}"], cwd=src, check=True)

EVAL_SETS = {{"val": "/kaggle/temp/data/val.jsonl", "val_ood": "/kaggle/temp/data/val_ood.jsonl",
             "public": "benchmark/data/public.jsonl"}}
runs = queue.Queue()
for run in {runs!r}:
    runs.put(run)
failed = []


def worker(gpu):
    while True:
        try:
            run = runs.get_nowait()
        except queue.Empty:
            return
        cmd = [sys.executable, "train.py", "--config", run, "--data", "/kaggle/temp/data",
               "--out", str(work / "outputs"), "--device", "cuda", "--max-hours", "{hours}"]
        with open(work / f"{{run}}.log", "w") as log:
            code = subprocess.run(cmd, cwd=src, stdout=log, stderr=subprocess.STDOUT,
                                  env={{**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}}).returncode
        if code:
            failed.append(run)
            continue
        for name, data in EVAL_SETS.items():
            out = work / "outputs" / run / f"eval_{{name}}"
            cmd = [sys.executable, "bench.py", "--model", str(work / "outputs" / run / "model"),
                   "--data", data, "--output", str(out), "--device", "cuda"]
            with open(work / f"{{run}}_eval_{{name}}.log", "w") as log:
                if subprocess.run(cmd, cwd=src, stdout=log, stderr=subprocess.STDOUT,
                                  env={{**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}}).returncode:
                    failed.append(f"{{run}}/{{name}}")


threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in range(torch.cuda.device_count())]
for t in threads:
    t.start()
for t in threads:
    t.join()
if failed:
    sys.exit(f"failed runs: {{failed}}")
'''


def kernel_ref() -> str:
    api = KaggleApi()
    api.authenticate()
    return f"{api.get_config_value('username')}/{SLUG}"


def kaggle(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "kaggle", *args], check=True)


def push(runs: list[str], hours: float, per_cell: int) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    files = {name: (ROOT / name).read_text() for name in SOURCES}
    script = KERNEL_TEMPLATE.format(files=json.dumps(files), runs=runs, hours=hours, per_cell=per_cell)
    (BUILD / "main.py").write_text(script)
    metadata = {
        "id": kernel_ref(),
        "title": SLUG,
        "code_file": "main.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
    }
    (BUILD / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1))
    kaggle("kernels", "push", "-p", str(BUILD))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    push_parser = sub.add_parser("push")
    push_parser.add_argument("--runs", nargs="+", default=["exp_reverse", "exp_normal"])
    push_parser.add_argument("--hours", type=float, default=1.0)
    push_parser.add_argument("--per-cell", type=int, default=25_000)
    sub.add_parser("status")
    pull_parser = sub.add_parser("pull")
    pull_parser.add_argument("--to", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    if args.command == "push":
        push(args.runs, args.hours, args.per_cell)
    elif args.command == "status":
        kaggle("kernels", "status", kernel_ref())
    else:
        download = BUILD / "output"
        kaggle("kernels", "output", kernel_ref(), "-p", str(download), "-o")
        shutil.copytree(download / "outputs", args.to, dirs_exist_ok=True)
        for log in download.glob("*.log"):
            shutil.copy(log, args.to / f"kaggle_{log.name}")


if __name__ == "__main__":
    main()
