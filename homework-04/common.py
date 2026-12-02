import json
import re
from pathlib import Path

import torch

ROOT = Path(__file__).parent

# dataset label ids index this list
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]

SYSTEM_PROMPT = (
    "Classify the emotion of the user's message. "
    f"Answer with exactly one word from this list: {', '.join(LABELS)}."
)


def build_messages(text: str, label: int | None = None) -> list[dict]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    if label is not None:
        messages.append({"role": "assistant", "content": LABELS[label]})
    return messages


def parse_prediction(generated: str) -> int | None:
    words = re.findall(r"[a-z]+", generated.lower())
    if words and words[0] in LABELS:
        return LABELS.index(words[0])
    return None


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: Path) -> dict:
    return json.loads(path.read_text())
