import json
import random
from pathlib import Path

import pytest
import torch

import arith
import calc_model as cm
import gen_data
import train
from split_guard import canonical_key, partition

ROOT = Path(__file__).parent
PUBLIC = [json.loads(line) for line in (ROOT / "benchmark/data/public.jsonl").open()]


def test_evaluate_matches_public_answers():
    assert all(str(arith.evaluate(r["expression"])) == r["answer"] for r in PUBLIC)


@pytest.mark.parametrize("reverse", [True, False])
def test_trace_ends_with_answer(reverse):
    trace = arith.Trace(reverse)
    for r in PUBLIC:
        text = trace.render(r["expression"])
        assert arith.answer_of(text) == r["answer"]
        assert set(text) <= set(cm.CHARS)


def test_inexact_division_rejected():
    with pytest.raises(arith.InexactDivision):
        arith.evaluate("(3/2)*2")


def test_reduction_drops_parentheses_and_keeps_precedence():
    history = arith.steps("12*(7-3)+24/6")
    assert [arith.Trace(False).expr(t) for t, _ in history] == ["12*4+24/6", "48+24/6", "48+4", "52"]


def test_reversed_trace_example():
    assert arith.Trace(True).render("15-(27-4)") == "51-(72-4);[72-4:72>4,32]51-32;[51-32:51<32,8]=-8"


def test_generated_examples_respect_limits():
    items = gen_data.generate(40, "train", seed=1)
    keys = set()
    for item in items:
        rule = gen_data.SPEC["operations"][item["operation"]]
        assert item["n_chars"] <= rule["max_chars"]
        assert item["n_operands"] <= rule["max_operands"]
        assert item["parenthesis_depth"] <= gen_data.MAX_DEPTH
        assert partition(item["expression"]) == "train"
        assert str(arith.evaluate(item["expression"])) == item["answer"]
        keys.add(canonical_key(item["expression"]))
    assert len(keys) == len(items)
    assert not keys & {canonical_key(r["expression"]) for r in PUBLIC}


def test_ood_examples_are_longer():
    for item in gen_data.generate(5, "validation", seed=2, ood=True):
        assert item["n_chars"] > gen_data.SPEC["operations"][item["operation"]]["max_chars"]


def test_mixed_uses_two_operations():
    for item in gen_data.generate(30, "train", seed=3):
        if item["operation"] == "mixed":
            assert len({ch for ch in item["expression"] if ch in "+-*/"}) >= 2


def test_tokenizer_roundtrip_without_unk(tmp_path):
    cm.build_tokenizer().save_pretrained(tmp_path)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tmp_path)
    text = arith.Trace(True).render("12*(7-3)+24/6")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    assert ids == cm.encode(text) and tok.unk_token_id not in ids
    assert tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == text
    assert tok.eos_token_id == cm.VOCAB[cm.EOS] and tok.bos_token_id is None


def test_labels_start_after_equals():
    item = {"prompt": "12+3=", "expression": "12+3"}
    seqs, starts = train.tokenize_split([item], reverse=False, max_len=512)
    _, _, labels = train.collate(seqs, starts, [0], "cpu")
    first = labels[0].tolist().index(next(t for t in labels[0].tolist() if t != -100))
    assert first == len("12+3=")
    assert labels[0, :first].eq(-100).all()
    assert labels[0, len(seqs[0]) - 1] == cm.VOCAB[cm.EOS]


def test_batches_fit_budget():
    lengths = [random.Random(i).randint(5, 300) for i in range(500)]
    batches = train.make_batches(lengths, 2048, random.Random(0))
    assert sorted(i for b in batches for i in b) == list(range(500))
    assert all(max(lengths[i] for i in b) * len(b) <= 2048 for b in batches)


def test_tiny_model_generates_to_eos():
    model = cm.build_model(32, 1, 2, 64)
    tok = cm.build_tokenizer()
    out = train.generate(model, tok, ["1+2=", "10*3="], max_new=4, batch_size=2, device="cpu")
    assert len(out) == 2 and all(isinstance(o["text"], str) for o in out)
    assert model.config.max_position_embeddings >= 16384 + 100
    assert torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)
