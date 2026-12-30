import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import transformers
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).parent
BUILD = ROOT / "build" / "kernel"
SLUG = "modern-llm-hw6"
SOURCES = ["data.py", "decoding.py", "bench.py", "test_decoding.py"]
SMOKE = ["--limit", "4", "--max-new-tokens", "64", "--repeats", "1"]

KERNEL_TEMPLATE = '''import json, os, pathlib, subprocess, sys, threading

FILES = json.loads({files!r})
EXTRA = {extra!r}
work = pathlib.Path("/kaggle/working")
src = work / "src"
out = work / "outputs"
src.mkdir(parents=True, exist_ok=True)
for name, text in FILES.items():
    (src / name).write_text(text)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers=={transformers}", "datasets", "pytest"], check=True)
import torch
print("torch", torch.__version__, "gpus", torch.cuda.device_count(), flush=True)
subprocess.run(["nvidia-smi"], check=False)
from huggingface_hub import snapshot_download
for name in ("Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B"):
    snapshot_download(name)
from datasets import load_dataset
load_dataset("openai/gsm8k", "main")

failed = []


def bench(gpu, *args):
    cmd = [sys.executable, "bench.py", *args, *EXTRA]
    print("gpu", gpu, " ".join(cmd), flush=True)
    if subprocess.run(cmd, cwd=src, env={{**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}}).returncode:
        failed.append(args)


def parallel(*jobs):
    threads = [threading.Thread(target=bench, args=job) for job in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


# the CUDA-graph drafter test only runs on a GPU
subprocess.run([sys.executable, "-m", "pytest", "-q", "test_decoding.py"], cwd=src, check=False)

# one GPU holds both models; the second GPU runs an independent job
parallel(
    (0, "--split", "train", "--methods", "greedy,k1,k2,k4,k8", "--repeats", "1", "--out", str(out / "eager_draft")),
    (1, "--split", "train", "--methods", "greedy,c1,c2,c4,c8", "--out", str(out)),
)
# K is chosen on the CUDA-graph sweep; the eager sweep is the fallback if that one failed
sweep = out / "train_0of1.json"
train = json.loads((sweep if sweep.exists() else out / "eager_draft" / "train_0of1.json").read_text())
times = {{m: sum(sum(r["seconds"] for r in rec["runs"]) for rec in recs) for m, recs in train["records"].items()}}
best = min((m for m in times if m != "greedy"), key=times.get)
print("train seconds", times, "best", best, flush=True)
parallel(
    (0, "--split", "test", "--methods", f"greedy,{{best}}", "--shard", "0/2", "--hf-check", "--out", str(out)),
    (1, "--split", "test", "--methods", f"greedy,{{best}}", "--shard", "1/2", "--hf-check", "--out", str(out)),
)
if failed:
    sys.exit(f"failed: {{failed}}")
'''


def kernel_ref() -> str:
    api = KaggleApi()
    api.authenticate()
    return f"{api.get_config_value('username')}/{SLUG}"


def kaggle(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "kaggle", *args], check=True)


def push(smoke: bool) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    files = {name: (ROOT / name).read_text() for name in SOURCES}
    script = KERNEL_TEMPLATE.format(
        files=json.dumps(files), extra=SMOKE if smoke else [], transformers=transformers.__version__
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
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("push").add_argument("--smoke", action="store_true")
    sub.add_parser("status")
    pull_parser = sub.add_parser("pull")
    pull_parser.add_argument("--to", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    if args.command == "push":
        push(args.smoke)
    elif args.command == "status":
        kaggle("kernels", "status", kernel_ref())
    else:
        download = BUILD / "output"
        kaggle("kernels", "output", kernel_ref(), "-p", str(download), "-o")
        shutil.copytree(download / "outputs", args.to, dirs_exist_ok=True)
        shutil.copy(download / f"{SLUG}.log", args.to / "kaggle_log.json")


if __name__ == "__main__":
    main()
