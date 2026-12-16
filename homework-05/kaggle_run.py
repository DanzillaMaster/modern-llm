import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).parent
BUILD = ROOT / "build" / "kernel"
SLUG = "modern-llm-hw5"
SOURCES = ["model.py", "data.py", "train.py", *sorted(f"configs/{p.name}" for p in (ROOT / "configs").glob("*.json"))]
SMOKE = {"train_tokens": 7_000_000, "holdout_tokens": 300_000, "max_steps": 200}

KERNEL_TEMPLATE = '''import json, os, pathlib, queue, subprocess, sys, threading
import torch

FILES = json.loads({files!r})
SETTINGS = json.loads({settings!r})
work = pathlib.Path("/kaggle/working")
src = work / "src"
for name, text in FILES.items():
    (src / name).parent.mkdir(parents=True, exist_ok=True)
    (src / name).write_text(text)

print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
if not hasattr(torch.optim, "Muon"):
    sys.exit("torch.optim.Muon is missing: this image needs torch >= 2.9")
subprocess.run(["nvidia-smi"], check=False)

# /kaggle/temp is not saved with the kernel output
data = ["--out", "/kaggle/temp/data"]
if SETTINGS:
    data += ["--train-tokens", str(SETTINGS["train_tokens"]), "--holdout-tokens", str(SETTINGS["holdout_tokens"])]
subprocess.run([sys.executable, "data.py", *data], cwd=src, check=True)

runs = queue.Queue()
for run in {runs!r}:
    runs.put(run)
failed = []


def worker(gpu):
    # one run at a time per GPU
    while True:
        try:
            run = runs.get_nowait()
        except queue.Empty:
            return
        cmd = [sys.executable, "train.py", "--config", run, "--data", "/kaggle/temp/data", "--out", str(work / "outputs")]
        if SETTINGS:
            cmd += ["--max-steps", str(SETTINGS["max_steps"])]
        if subprocess.run(cmd, cwd=src, env={{**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}}).returncode:
            failed.append(run)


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


def push(runs: list[str], smoke: bool) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    files = {name: (ROOT / name).read_text() for name in SOURCES}
    script = KERNEL_TEMPLATE.format(
        files=json.dumps(files), settings=json.dumps(SMOKE if smoke else None), runs=runs
    )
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
    from train import RUNS

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    push_parser = sub.add_parser("push")
    push_parser.add_argument("--smoke", action="store_true")
    push_parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    sub.add_parser("status")
    pull_parser = sub.add_parser("pull")
    pull_parser.add_argument("--to", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    if args.command == "push":
        push(args.runs, args.smoke)
    elif args.command == "status":
        kaggle("kernels", "status", kernel_ref())
    else:
        download = BUILD / "output"
        kaggle("kernels", "output", kernel_ref(), "-p", str(download), "-o")
        shutil.copytree(download / "outputs", args.to, dirs_exist_ok=True)
        shutil.copy(download / f"{SLUG}.log", args.to / "kaggle_log.json")


if __name__ == "__main__":
    main()
