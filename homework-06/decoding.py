from dataclasses import dataclass, field

import torch
from transformers import DynamicCache, StaticCache


@dataclass
class Result:
    tokens: list[int]
    target_calls: int = 0
    draft_calls: int = 0
    proposed: int = 0
    accepted: int = 0
    accepted_per_call: list[int] = field(default_factory=list)


def _finish(new: list[int], eos: set[int], max_new_tokens: int) -> tuple[list[int], bool]:
    """Cut at the first EOS (kept) and at the token budget."""
    for i, token in enumerate(new):
        if token in eos:
            return new[: i + 1], True
    return new[:max_new_tokens], len(new) >= max_new_tokens


@torch.inference_mode()
def greedy_decode(model, input_ids: torch.Tensor, max_new_tokens: int, eos: set[int]) -> Result:
    cache = DynamicCache(config=model.config)
    logits = model(input_ids=input_ids, cache=cache, logits_to_keep=1).logits
    result = Result(tokens=[], target_calls=1)
    token = logits[:, -1].argmax(-1, keepdim=True)
    while True:
        value = token.item()
        result.tokens.append(value)
        if value in eos or len(result.tokens) >= max_new_tokens:
            return result
        token = model(input_ids=token, cache=cache).logits[:, -1].argmax(-1, keepdim=True)
        result.target_calls += 1


class Drafter:
    """Greedy draft model with a rollback-able cache.

    `static_len` switches to a preallocated StaticCache; with `compile` the
    single-token step runs as a CUDA graph, removing per-kernel launch overhead.
    """

    def __init__(self, model, static_len: int | None = None, compile: bool = False):
        self.model = model
        self.static_len = static_len
        self.cache = StaticCache(config=model.config, max_cache_len=static_len) if static_len else None
        self.step = torch.compile(model.forward, mode="reduce-overhead", dynamic=False) if compile else None
        self.length = 0

    def start(self) -> None:
        if self.static_len:
            self.cache.reset()
        else:
            self.cache = DynamicCache(config=self.model.config)
        self.length = 0

    def _forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.step is not None and ids.shape[1] == 1:
            torch.compiler.cudagraph_mark_step_begin()
            logits = self.step(input_ids=ids, cache=self.cache, logits_to_keep=1).logits
        else:
            logits = self.model(input_ids=ids, cache=self.cache, logits_to_keep=1).logits
        self.length += ids.shape[1]
        return logits[0, -1].argmax(-1)

    def propose(self, seq: list[int], block: int, device) -> tuple[list[int], int]:
        """Catch up on unseen tokens of `seq`, then draft `block` tokens; returns tokens and forward calls."""
        pending = seq[self.length :]
        if self.static_len and len(seq) + block > self.static_len:
            raise ValueError("draft StaticCache is too short")
        calls = 0
        if self.step is not None and self.length:
            # keep a single graph shape: replay pending tokens one at a time
            for token in pending[:-1]:
                self._forward(torch.tensor([[token]], device=device))
                calls += 1
            pending = pending[-1:]
        token = self._forward(torch.tensor([pending], device=device))
        drafted = [token]
        for _ in range(block - 1):
            token = self._forward(token.view(1, 1))
            drafted.append(token)
        return torch.stack(drafted).tolist(), calls + block

    def rollback(self, keep: int) -> None:
        """Drop cached positions past `keep`."""
        if self.length > keep:
            self.cache.crop(-(self.length - keep))
            self.length = keep


@torch.inference_mode()
def speculative_decode(
    target, draft, input_ids: torch.Tensor, k: int, max_new_tokens: int, eos: set[int]
) -> Result:
    """Greedy speculative decoding; output equals greedy decoding of `target` up to numerics.

    Invariant: the target cache holds every token of `seq` except the last one.
    The draft cache holds a prefix of that and is topped up before proposing.
    `draft` is a model or a Drafter.
    """
    drafter = draft if isinstance(draft, Drafter) else Drafter(draft)
    drafter.start()
    device = input_ids.device
    target_cache = DynamicCache(config=target.config)
    logits = target(input_ids=input_ids, cache=target_cache, logits_to_keep=1).logits
    first = logits[:, -1].argmax(-1).item()
    result = Result(tokens=[first], target_calls=1)
    if first in eos or max_new_tokens == 1:
        return result
    seq = input_ids[0].tolist() + [first]

    while True:
        block = min(k, max_new_tokens - len(result.tokens) - 1)
        drafted = []
        if block > 0:
            drafted, calls = drafter.propose(seq, block, device)
            result.draft_calls += calls

        verify = torch.tensor([seq[-1:] + drafted], device=device)
        predicted = target(input_ids=verify, cache=target_cache).logits[0].argmax(-1).tolist()
        result.target_calls += 1
        # accept the longest prefix where draft == target, then one target token
        matches = 0
        while matches < block and drafted[matches] == predicted[matches]:
            matches += 1
        new = drafted[:matches] + [predicted[matches]]
        result.proposed += block
        result.accepted += matches
        result.accepted_per_call.append(matches)

        if block > matches:
            target_cache.crop(-(block - matches))
        drafter.rollback(len(seq) + matches)

        budget = max_new_tokens - len(result.tokens)
        new, done = _finish(new, eos, budget)
        result.tokens.extend(new)
        seq.extend(new)
        if done:
            return result
