from dataclasses import replace

import pytest
import torch

from model import QK_SCALE_INIT, ModelConfig, Transformer

SMALL = ModelConfig(vocab_size=101, dim=48, n_layers=2, n_heads=4, max_seq_len=32, ffn_hidden=64)
VARIANTS = {
    "baseline": {},
    "post_norm": {"norm_position": "post"},
    "layernorm": {"norm_type": "layer"},
    "qk_norm": {"qk_norm": True},
    "relu2": {"ffn_type": "relu2", "ffn_hidden": 96},
}


def test_baseline_is_about_30m_params():
    assert 29e6 < Transformer(ModelConfig()).num_params() < 31e6


def test_relu2_matches_swiglu_param_count():
    swiglu = Transformer(ModelConfig(ffn_type="swiglu", ffn_hidden=1024))
    relu2 = Transformer(ModelConfig(ffn_type="relu2", ffn_hidden=1536))
    assert swiglu.num_params() == relu2.num_params()


@pytest.mark.parametrize("name", VARIANTS)
def test_no_future_leak(name):
    torch.manual_seed(0)
    model = Transformer(replace(SMALL, **VARIANTS[name])).eval()
    tokens = torch.randint(0, SMALL.vocab_size, (2, 16))
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % SMALL.vocab_size
    a, _ = model(tokens)
    b, _ = model(changed)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5)
    assert not torch.allclose(a[:, -1], b[:, -1], atol=1e-5)


@pytest.mark.parametrize("name", VARIANTS)
def test_recording_does_not_change_loss(name):
    torch.manual_seed(0)
    model = Transformer(replace(SMALL, **VARIANTS[name]))
    tokens = torch.randint(0, SMALL.vocab_size, (2, 16))
    _, plain = model(tokens, tokens)
    _, recorded = model(tokens, tokens, record=True)
    assert plain.item() == recorded.item()
    for key in ("resid_rms", "attn_logit_std", "attn_logit_max"):
        assert len(model.stats[key]) == SMALL.n_layers


def test_qk_norm_bounds_logits():
    torch.manual_seed(0)
    model = Transformer(replace(SMALL, qk_norm=True))
    # inflate projections: without QK-Norm the logits would grow with them
    for layer in model.layers:
        layer.attention.wq.weight.data.mul_(100)
        layer.attention.wk.weight.data.mul_(100)
    tokens = torch.randint(0, SMALL.vocab_size, (2, 16))
    model(tokens, record=True)
    assert max(model.stats["attn_logit_max"]) <= QK_SCALE_INIT + 1e-3


def test_post_norm_has_no_final_norm():
    model = Transformer(replace(SMALL, norm_position="post"))
    assert isinstance(model.norm, torch.nn.Identity)
