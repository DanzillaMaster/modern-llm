import pytest
import torch
from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM

from decoding import Drafter, greedy_decode, speculative_decode

VOCAB = 64
EOS = {VOCAB - 1}


def tiny(seed: int, layers: int = 2) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=256,
    )
    # float64 keeps block and single-token forwards bit-identical in argmax
    return Qwen3ForCausalLM(config).to(torch.float64).eval()


@pytest.fixture(scope="module")
def models():
    target = tiny(0, layers=3)
    # a draft that agrees often: the target with noise, plus an unrelated one
    close = tiny(0, layers=3)
    torch.manual_seed(7)
    with torch.no_grad():
        for p in close.parameters():
            p.add_(0.005 * torch.randn_like(p))
    return target, close, tiny(1)


def prompt(seed: int, length: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB - 1, (1, length), generator=g)


def test_greedy_matches_generate(models):
    target = models[0]
    for seed in range(3):
        ids = prompt(seed)
        config = GenerationConfig(do_sample=False, max_new_tokens=40, eos_token_id=sorted(EOS), pad_token_id=0)
        reference = target.generate(ids, generation_config=config)[0, ids.shape[1] :].tolist()
        assert greedy_decode(target, ids, 40, EOS).tokens == reference


@pytest.mark.parametrize("k", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("which", [0, 1, 2])
def test_speculative_matches_greedy(models, k, which):
    target, draft = models[0], models[which]
    for seed in range(4):
        ids = prompt(seed)
        reference = greedy_decode(target, ids, 50, EOS)
        result = speculative_decode(target, draft, ids, k, 50, EOS)
        assert result.tokens == reference.tokens
        assert result.target_calls == 1 + len(result.accepted_per_call)
        assert result.accepted == sum(result.accepted_per_call) <= result.proposed


def test_drafts_cover_partial_and_no_acceptance(models):
    """The fixtures exercise rejection mid-block, not only all-or-nothing."""
    target, close, other = models
    runs = {name: [speculative_decode(target, d, prompt(s), 4, 50, EOS) for s in range(4)] for name, d in (("close", close), ("other", other))}
    blocks = [m for r in runs["close"] for m in r.accepted_per_call]
    assert any(0 < m < 4 for m in blocks) and 4 in blocks and 0 in blocks
    assert sum(r.accepted for r in runs["other"]) / sum(r.proposed for r in runs["other"]) < 0.1


def test_identical_draft_accepts_everything(models):
    target = models[0]
    ids = prompt(0)
    result = speculative_decode(target, target, ids, 4, 41, set())
    assert len(result.tokens) == 41
    assert result.accepted == result.proposed
    # 1 prefill + 40 tokens in blocks of 5
    assert result.target_calls == 1 + 8


def test_eos_inside_accepted_block_stops(models):
    target = models[0]
    ids = prompt(2)
    free = greedy_decode(target, ids, 30, set()).tokens
    stop = {free[5]}
    expected = free[: free.index(free[5]) + 1]
    assert greedy_decode(target, ids, 30, stop).tokens == expected
    for k in (1, 4, 8):
        assert speculative_decode(target, target, ids, k, 30, stop).tokens == expected


@pytest.mark.parametrize("budget", [1, 2, 3, 9])
def test_budget_is_exact(models, budget):
    target, draft = models[0], models[1]
    ids = prompt(3)
    reference = greedy_decode(target, ids, budget, set()).tokens
    assert len(reference) == budget
    for k in (1, 4, 8):
        assert speculative_decode(target, draft, ids, k, budget, set()).tokens == reference


def test_matches_cache_free_recompute(models):
    """Cropped caches leave no stale entries: output equals greedy without any cache."""
    target, draft = models[0], models[2]
    ids = prompt(5)
    tokens = speculative_decode(target, draft, ids, 4, 30, set()).tokens
    full = torch.cat([ids, torch.tensor([tokens])], dim=1)
    with torch.no_grad():
        expected = target(input_ids=full).logits[0, ids.shape[1] - 1 : -1].argmax(-1).tolist()
    assert tokens == expected


@pytest.mark.parametrize("k", [1, 3, 8])
def test_static_cache_drafter_matches_greedy(models, k):
    """One StaticCache reused across prompts: rollback and reset leave no stale state."""
    target, close = models[0], models[1]
    drafter = Drafter(close, static_len=128)
    for seed in range(4):
        ids = prompt(seed)
        assert speculative_decode(target, drafter, ids, k, 50, EOS).tokens == greedy_decode(target, ids, 50, EOS).tokens


def test_static_drafter_proposes_like_dynamic(models):
    target, close = models[0], models[1]
    ids = prompt(1)
    dynamic = speculative_decode(target, close, ids, 4, 50, EOS)
    static = speculative_decode(target, Drafter(close, static_len=128), ids, 4, 50, EOS)
    assert dynamic.accepted_per_call == static.accepted_per_call
    assert dynamic.draft_calls == static.draft_calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_compiled_drafter_matches_greedy(models):
    target, close = (m.to("cuda", torch.float32) for m in models[:2])
    drafter = Drafter(close, static_len=128, compile=True)
    for seed in range(3):
        ids = prompt(seed).to("cuda")
        assert speculative_decode(target, drafter, ids, 4, 50, EOS).tokens == greedy_decode(target, ids, 50, EOS).tokens
