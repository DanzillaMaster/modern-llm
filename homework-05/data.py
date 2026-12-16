import argparse
import json
import os
from collections.abc import Callable, Iterable, Iterator
from itertools import batched
from pathlib import Path

import numpy as np
import torch

DATASET_ID = "HuggingFaceFW/fineweb-edu"
DATASET_CONFIG = "sample-10BT"
EOT = 50256
SPLITS = ("train", "val", "test")
# every 20th document is offered to val, the next one to test
HOLDOUT_PERIOD = 20
ENCODE_BATCH = 1024


def assign_split(doc_index: int, full: dict[str, bool]) -> str | None:
    slot = doc_index % HOLDOUT_PERIOD
    wanted = "val" if slot == 0 else "test" if slot == 1 else "train"
    for split in (wanted, "train"):
        if not full[split]:
            return split
    return None


def gpt2_encode_batch(texts: list[str]) -> list[list[int]]:
    import tiktoken

    return tiktoken.get_encoding("gpt2").encode_ordinary_batch(texts)


def pack(
    docs: Iterable[str],
    out_dir: Path,
    quotas: dict[str, int],
    encode_batch: Callable[[list[str]], list[list[int]]] = gpt2_encode_batch,
) -> dict:
    """Split by document, then write each split as one uint16 token stream."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {s: open(out_dir / f"{s}.bin", "wb") for s in SPLITS}
    tokens = dict.fromkeys(SPLITS, 0)
    n_docs = dict.fromkeys(SPLITS, 0)
    full = dict.fromkeys(SPLITS, False)
    doc_index = 0
    try:
        for texts in batched(docs, ENCODE_BATCH):
            for ids in encode_batch(list(texts)):
                split = assign_split(doc_index, full)
                doc_index += 1
                if split is None:
                    continue
                np.array(ids + [EOT], dtype=np.uint16).tofile(files[split])
                tokens[split] += len(ids) + 1
                n_docs[split] += 1
                full[split] = tokens[split] >= quotas[split]
            if all(full.values()):
                break
    finally:
        for f in files.values():
            f.close()
    if not all(full.values()):
        raise RuntimeError(f"stream ended early: {tokens} of {quotas}")
    meta = {"tokens": tokens, "docs": n_docs, "docs_read": doc_index, "dataset": f"{DATASET_ID}/{DATASET_CONFIG}"}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def fineweb_docs() -> Iterator[str]:
    from datasets import load_dataset

    for row in load_dataset(DATASET_ID, name=DATASET_CONFIG, split="train", streaming=True):
        yield row["text"]


def load_bin(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


def n_windows(data: np.ndarray, seq_len: int) -> int:
    # the last window still needs one more token for its target
    return (len(data) - 1) // seq_len


def make_order(data: np.ndarray, seq_len: int, seed: int | None) -> np.ndarray:
    order = np.arange(n_windows(data, seq_len))
    if seed is not None:
        np.random.default_rng(seed).shuffle(order)
    return order


def get_batch(data: np.ndarray, order: np.ndarray, step: int, batch_size: int, seq_len: int, device) -> tuple:
    starts = order[step * batch_size : (step + 1) * batch_size] * seq_len
    if len(starts) < batch_size:
        raise IndexError(f"step {step} is past the end of the data")
    chunk = np.stack([data[s : s + seq_len + 1] for s in starts]).astype(np.int64)
    chunk = torch.from_numpy(chunk).to(device, non_blocking=True)
    return chunk[:, :-1], chunk[:, 1:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--train-tokens", type=int, default=100_100_000)
    parser.add_argument("--holdout-tokens", type=int, default=2_000_000)
    args = parser.parse_args()
    quotas = {"train": args.train_tokens, "val": args.holdout_tokens, "test": args.holdout_tokens}
    print(json.dumps(pack(fineweb_docs(), args.out, quotas), indent=1), flush=True)
    # the abandoned streaming iterator blocks a normal interpreter exit
    os._exit(0)


if __name__ == "__main__":
    main()
