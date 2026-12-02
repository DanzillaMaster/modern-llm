import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import ROOT, load_config, pick_device
from eval import predict, score

SHORT = "i feel great"
LONG = "i am so tired of everything going wrong at work and at home and i do not know what to do about it " * 3


@pytest.fixture(scope="module")
def base():
    cfg = load_config(ROOT / "config.json")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=torch.float32).to(pick_device()).eval()
    return model, tokenizer


def test_score_counts_invalid_as_wrong():
    s = score(["joy", "banana", "anger"], [1, 1, 3])
    assert s["accuracy"] == pytest.approx(2 / 3)
    assert s["invalid"] == 1
    # last column of the confusion matrix collects invalid answers
    assert s["confusion"][1] == [0, 1, 0, 0, 0, 0, 1]


def test_score_macro_f1_averages_over_all_six_classes():
    s = score(["joy", "joy"], [1, 1])
    assert s["accuracy"] == 1.0
    assert s["macro_f1"] == pytest.approx(1 / 6)


def test_predict_is_independent_of_batch_composition(base):
    model, tok = base
    alone = predict(model, tok, [SHORT], 1, 4)[0]
    batched = predict(model, tok, [SHORT, LONG], 2, 4)[0]
    assert alone == batched


def test_predict_returns_only_new_text(base):
    model, tok = base
    out = predict(model, tok, [SHORT], 1, 4)[0]
    assert "system" not in out and SHORT not in out
