import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

QK_SCALE_INIT = 10.0
# sequences per batch used for attention-logit statistics
STATS_SEQS = 4


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    dim: int = 384
    n_layers: int = 6
    n_heads: int = 6
    max_seq_len: int = 512
    norm_position: str = "pre"  # pre | post
    norm_type: str = "rms"  # rms | layer
    qk_norm: bool = False
    ffn_type: str = "swiglu"  # swiglu | relu2
    ffn_hidden: int = 1024
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # float32 like RMSNorm, so fp16 autocast treats both norms the same
        return super().forward(x.float()).type_as(x)


def make_norm(cfg: ModelConfig) -> nn.Module:
    if cfg.norm_type == "rms":
        return RMSNorm(cfg.dim, cfg.norm_eps)
    if cfg.norm_type == "layer":
        return LayerNorm(cfg.dim, eps=cfg.norm_eps)
    raise ValueError(f"unknown norm_type {cfg.norm_type}")


def precompute_rope(head_dim: int, max_seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_seq_len).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_pairs = x.float().unflatten(-1, (-1, 2))
    x_even, x_odd = x_pairs[..., 0], x_pairs[..., 1]
    rotated = torch.stack((x_even * cos - x_odd * sin, x_even * sin + x_odd * cos), dim=-1)
    return rotated.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.qk_norm = cfg.qk_norm
        self.wq = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)
        if cfg.qk_norm:
            self.qk_scale = nn.Parameter(torch.full((cfg.n_heads, 1, 1), QK_SCALE_INIT))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, stats: dict | None) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        shape = (batch, seq_len, self.n_heads, self.head_dim)
        q = self.wq(x).view(shape).transpose(1, 2)
        k = self.wk(x).view(shape).transpose(1, 2)
        v = self.wv(x).view(shape).transpose(1, 2)

        if self.qk_norm:
            q = F.normalize(q.float(), dim=-1).type_as(x) * self.qk_scale.type_as(x)
            k = F.normalize(k.float(), dim=-1).type_as(x)
            scale = 1.0
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if stats is not None:
            self._record_logits(q, k, scale, stats)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.wo(out)

    @staticmethod
    @torch.no_grad()
    def _record_logits(q: torch.Tensor, k: torch.Tensor, scale: float, stats: dict) -> None:
        q, k = q[:STATS_SEQS].float(), k[:STATS_SEQS].float()
        logits = (q @ k.transpose(-2, -1)) * scale
        seq_len = logits.size(-1)
        causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=logits.device).tril()
        visible = logits[..., causal]
        stats["attn_logit_std"].append(visible.std().item())
        stats["attn_logit_max"].append(visible.abs().max().item())


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ffn_type = cfg.ffn_type
        if cfg.ffn_type not in ("swiglu", "relu2"):
            raise ValueError(f"unknown ffn_type {cfg.ffn_type}")
        self.w1 = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)
        self.w2 = nn.Linear(cfg.ffn_hidden, cfg.dim, bias=False)
        if cfg.ffn_type == "swiglu":
            self.w3 = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ffn_type == "swiglu":
            return self.w2(F.silu(self.w1(x)) * self.w3(x))
        return self.w2(F.relu(self.w1(x)).square())


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.pre_norm = cfg.norm_position == "pre"
        if cfg.norm_position not in ("pre", "post"):
            raise ValueError(f"unknown norm_position {cfg.norm_position}")
        self.attention_norm = make_norm(cfg)
        self.attention = Attention(cfg)
        self.ffn_norm = make_norm(cfg)
        self.feed_forward = FeedForward(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, stats: dict | None) -> torch.Tensor:
        if self.pre_norm:
            x = x + self.attention(self.attention_norm(x), cos, sin, stats)
            return x + self.feed_forward(self.ffn_norm(x))
        x = self.attention_norm(x + self.attention(x, cos, sin, stats))
        return self.ffn_norm(x + self.feed_forward(x))


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        # post-norm blocks already end with a norm
        self.norm = make_norm(cfg) if cfg.norm_position == "pre" else nn.Identity()
        self.output = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.output.weight = self.tok_embeddings.weight

        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.stats: dict = {}

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith(("wo.weight", "w2.weight")):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor | None = None, record: bool = False):
        seq_len = tokens.shape[1]
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}")
        stats = {"resid_rms": [], "attn_logit_std": [], "attn_logit_max": []} if record else None

        cos, sin = self.rope_cos[:seq_len], self.rope_sin[:seq_len]
        h = self.tok_embeddings(tokens)
        for layer in self.layers:
            h = layer(h, cos, sin, stats)
            if record:
                stats["resid_rms"].append(h.detach().float().pow(2).mean().sqrt().item())
        logits = self.output(self.norm(h)).float()
        if record:
            self.stats = stats

        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
