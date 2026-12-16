import json

import numpy as np
import pytest
import torch

from model import ModelConfig, Transformer
from train import CONFIGS, GROUPS, RUNS, build_optimizers, group_params, load_config, lr_at, train

TINY_MODEL = {"vocab_size": 97, "dim": 32, "n_layers": 2, "n_heads": 2, "max_seq_len": 16, "ffn_hidden": 48}


def test_each_run_changes_one_factor():
    base = load_config("baseline")
    assert base == json.loads((CONFIGS / "base.json").read_text())
    changed = {}
    for name in RUNS[1:]:
        cfg = load_config(name)
        diff = {(s, k) for s in cfg for k in cfg[s] if cfg[s][k] != base[s][k]}
        changed[name] = diff
        assert cfg["train"] == base["train"] or name == "muon"
    assert changed == {
        "post_norm": {("model", "norm_position")},
        "layernorm": {("model", "norm_type")},
        "qk_norm": {("model", "qk_norm")},
        # the hidden size moves with the activation to keep the parameter count
        "relu2": {("model", "ffn_type"), ("model", "ffn_hidden")},
        "muon": {("train", "optimizer")},
    }


@pytest.mark.parametrize("name", RUNS)
def test_every_parameter_is_optimized_once(name):
    cfg = load_config(name)
    model = Transformer(ModelConfig(**{**cfg["model"], **TINY_MODEL}))
    optimizers = build_optimizers(model, cfg["train"])
    seen = [id(p) for opt in optimizers for g in opt.param_groups for p in g["params"]]
    assert sorted(seen) == sorted(id(p) for p in model.parameters())


def test_muon_gets_only_attention_and_ffn_matrices():
    cfg = load_config("muon")
    model = Transformer(ModelConfig(**{**cfg["model"], **TINY_MODEL, "qk_norm": True}))
    muon, adamw = build_optimizers(model, cfg["train"])
    assert isinstance(muon, torch.optim.Muon) and isinstance(adamw, torch.optim.AdamW)
    assert muon.defaults["adjust_lr_fn"] == "match_rms_adamw"
    assert muon.defaults["lr"] == adamw.defaults["lr"] == 1e-3
    names = {id(p): n for n, p in model.named_parameters()}
    muon_names = {names[id(p)] for g in muon.param_groups for p in g["params"]}
    adamw_names = {names[id(p)] for g in adamw.param_groups for p in g["params"]}
    assert all(".attention.w" in n or ".feed_forward.w" in n for n in muon_names)
    assert len(muon_names) == 2 * (4 + 3)
    assert "tok_embeddings.weight" in adamw_names
    assert "layers.0.attention.qk_scale" in adamw_names
    assert "layers.0.attention_norm.weight" in adamw_names


def test_groups_cover_expected_names():
    model = Transformer(ModelConfig(**TINY_MODEL))
    sizes = {g: len(ps) for g, ps in group_params(model).items()}
    assert sizes == {"attn": 8, "ffn": 6, "embed": 1, "norm": 5}


def test_schedule_warms_up_then_decays_to_floor():
    cfg = load_config("baseline")["train"]
    assert lr_at(0, cfg) == pytest.approx(cfg["lr"] / cfg["warmup_steps"])
    assert lr_at(cfg["warmup_steps"] - 1, cfg) == pytest.approx(cfg["lr"])
    assert lr_at(cfg["warmup_steps"], cfg) == pytest.approx(cfg["lr"])
    assert lr_at(cfg["max_steps"] - 1, cfg) == pytest.approx(cfg["lr"] * cfg["min_lr_ratio"])
    rates = [lr_at(s, cfg) for s in range(cfg["warmup_steps"], cfg["max_steps"])]
    assert rates == sorted(rates, reverse=True)


@pytest.mark.parametrize("name", RUNS)
def test_short_run_learns_and_logs(name, tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        # a repeating pattern is learnable in a few steps
        np.tile(rng.integers(0, 97, 64), 41).astype(np.uint16).tofile(tmp_path / f"{split}.bin")
    cfg = load_config(name)
    cfg["model"].update(TINY_MODEL)
    cfg["train"].update(batch_size=4, micro_batch_size=2, seq_len=16, max_steps=40, warmup_steps=5, eval_interval=20, eval_batches=2, diag_interval=10)
    metrics = train(name, cfg, tmp_path, tmp_path / "out", torch.device("cpu"))

    rows = [json.loads(line) for line in (tmp_path / "out" / name / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 40
    assert rows[-1]["loss"] < rows[0]["loss"] - 0.5
    assert metrics["diverged_at"] is None
    assert metrics["val_ppl"] == pytest.approx(np.exp(metrics["val_loss"]))
    diag = rows[10]
    assert set(diag["update_ratio"]) == set(GROUPS)
    assert all(v > 0 for v in diag["update_ratio"].values())
    assert len(diag["resid_rms"]) == len(diag["attn_logit_std"]) == 2
    assert "val_loss" in rows[20] and "update_ratio" not in rows[11]


def test_too_little_data_is_rejected(tmp_path):
    for split in ("train", "val", "test"):
        np.zeros(200, dtype=np.uint16).tofile(tmp_path / f"{split}.bin")
    cfg = load_config("baseline")
    cfg["model"].update(TINY_MODEL)
    cfg["train"].update(batch_size=4, micro_batch_size=4, seq_len=16, max_steps=40)
    with pytest.raises(ValueError, match="train windows"):
        train("baseline", cfg, tmp_path, tmp_path / "out", torch.device("cpu"))


def test_accumulation_matches_full_batch(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        rng.integers(0, 97, 3000).astype(np.uint16).tofile(tmp_path / f"{split}.bin")
    losses = {}
    for micro in (4, 1):
        cfg = load_config("baseline")
        cfg["model"].update(TINY_MODEL)
        cfg["train"].update(batch_size=4, micro_batch_size=micro, seq_len=16, max_steps=6, warmup_steps=2, eval_batches=2)
        train("baseline", cfg, tmp_path, tmp_path / f"out{micro}", torch.device("cpu"))
        rows = (tmp_path / f"out{micro}" / "baseline" / "log.jsonl").read_text().splitlines()
        losses[micro] = [json.loads(r)[key] for r in rows for key in ("loss", "grad_norm")]
    # later steps only agree if the accumulated gradients did
    assert losses[4] == pytest.approx(losses[1], rel=1e-4)
