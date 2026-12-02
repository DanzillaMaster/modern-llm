import pytest
from transformers import AutoTokenizer

from common import LABELS, ROOT, load_config
from train import build_trainer, load_split


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "config.json")


def test_loss_only_on_label_and_stop_token(cfg, tmp_path):
    raw = load_split(cfg["dataset_id"], "train", limit=4, keep_label=True)
    label_ids = raw["label"]
    trainer = build_trainer(cfg, raw.remove_columns("label"), tmp_path)
    tokenizer = trainer.processing_class
    batch = trainer.data_collator([trainer.train_dataset[i] for i in range(4)])
    for ids, labels, label_id in zip(batch["input_ids"], batch["labels"], label_ids):
        kept = tokenizer.decode(ids[labels != -100])
        # Qwen's template closes the turn with a newline after <|im_end|>
        assert kept == LABELS[label_id] + "<|im_end|>\n"


def test_max_length_covers_longest_train_example(cfg):
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    messages = load_split(cfg["dataset_id"], "train")["messages"]
    longest = max(len(tokenizer.apply_chat_template(m, tokenize=True)["input_ids"]) for m in messages)
    assert longest <= cfg["train"]["max_length"]
