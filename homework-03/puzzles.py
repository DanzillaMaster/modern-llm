"""Triton-ядра для девяти задач ДЗ3 и их эталоны на PyTorch."""

import os

import torch

# без CUDA ядра исполняет numpy-интерпретатор Triton
if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _f32(*tensors):
    return [t.contiguous().to(torch.float32) for t in tensors]


# --- Task 1: constant add, B0 == N0 ---


def add_torch(x, const_val):
    return x + const_val


@triton.jit
def add_kernel(x_ptr, z_ptr, const_val, B0: tl.constexpr):
    offs = tl.arange(0, B0)
    x = tl.load(x_ptr + offs)
    tl.store(z_ptr + offs, x + const_val)


def add_triton(x, const_val):
    (x,) = _f32(x)
    z = torch.empty_like(x)
    add_kernel[(1,)](x, z, float(const_val), B0=x.numel())
    return z


# --- Task 2: constant add, B0 < N0 ---


@triton.jit
def add_block_kernel(x_ptr, z_ptr, const_val, N0, B0: tl.constexpr):
    offs = tl.program_id(0) * B0 + tl.arange(0, B0)
    mask = offs < N0
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(z_ptr + offs, x + const_val, mask=mask)


def add_block_triton(x, const_val, B0=32):
    (x,) = _f32(x)
    N0 = x.numel()
    z = torch.empty_like(x)
    add_block_kernel[(triton.cdiv(N0, B0),)](x, z, float(const_val), N0, B0=B0)
    return z


# --- Task 3: outer vector add, B0 == N0, B1 == N1 ---


def add_vec_torch(x, y):
    return x[None, :] + y[:, None]


@triton.jit
def add_vec_kernel(x_ptr, y_ptr, z_ptr, B0: tl.constexpr, B1: tl.constexpr):
    cols = tl.arange(0, B0)
    rows = tl.arange(0, B1)
    x = tl.load(x_ptr + cols)
    y = tl.load(y_ptr + rows)
    z = x[None, :] + y[:, None]
    tl.store(z_ptr + rows[:, None] * B0 + cols[None, :], z)


def add_vec_triton(x, y):
    x, y = _f32(x, y)
    N0, N1 = x.numel(), y.numel()
    z = torch.empty((N1, N0), device=x.device, dtype=torch.float32)
    add_vec_kernel[(1,)](x, y, z, B0=N0, B1=N1)
    return z


# --- Task 4: outer vector add, B0 < N0, B1 < N1 ---


def add_vec_block_torch(x, y):
    return x[None, :] + y[:, None]


@triton.jit
def add_vec_block_kernel(
    x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr
):
    cols = tl.program_id(0) * B0 + tl.arange(0, B0)
    rows = tl.program_id(1) * B1 + tl.arange(0, B1)
    col_mask = cols < N0
    row_mask = rows < N1
    x = tl.load(x_ptr + cols, mask=col_mask)
    y = tl.load(y_ptr + rows, mask=row_mask)
    z = x[None, :] + y[:, None]
    mask = row_mask[:, None] & col_mask[None, :]
    tl.store(z_ptr + rows[:, None] * N0 + cols[None, :], z, mask=mask)


def add_vec_block_triton(x, y, B0=32, B1=32):
    x, y = _f32(x, y)
    N0, N1 = x.numel(), y.numel()
    z = torch.empty((N1, N0), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(N0, B0), triton.cdiv(N1, B1))
    add_vec_block_kernel[grid](x, y, z, N0, N1, B0=B0, B1=B1)
    return z


# --- Task 5: fused outer multiplication + ReLU ---


def mul_relu_block_torch(x, y):
    return torch.relu(x[None, :] * y[:, None])


@triton.jit
def mul_relu_block_kernel(
    x_ptr, y_ptr, z_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr
):
    cols = tl.program_id(0) * B0 + tl.arange(0, B0)
    rows = tl.program_id(1) * B1 + tl.arange(0, B1)
    col_mask = cols < N0
    row_mask = rows < N1
    x = tl.load(x_ptr + cols, mask=col_mask)
    y = tl.load(y_ptr + rows, mask=row_mask)
    z = tl.maximum(x[None, :] * y[:, None], 0.0)
    mask = row_mask[:, None] & col_mask[None, :]
    tl.store(z_ptr + rows[:, None] * N0 + cols[None, :], z, mask=mask)


def mul_relu_block_triton(x, y, B0=32, B1=32):
    x, y = _f32(x, y)
    N0, N1 = x.numel(), y.numel()
    z = torch.empty((N1, N0), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(N0, B0), triton.cdiv(N1, B1))
    mul_relu_block_kernel[grid](x, y, z, N0, N1, B0=B0, B1=B1)
    return z


# --- Task 6: backward of relu(x * y[:, None]) w.r.t. x ---


def mul_relu_block_back_torch(x, y, dz):
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    z = torch.relu(x * y[:, None])
    z.backward(dz)
    return x.grad


@triton.jit
def mul_relu_block_back_kernel(
    x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr
):
    """x is (N0,): tiles of one column block accumulate into the same dx."""
    cols = tl.program_id(0) * B0 + tl.arange(0, B0)
    rows = tl.program_id(1) * B1 + tl.arange(0, B1)
    col_mask = cols < N0
    row_mask = rows < N1
    mask = row_mask[:, None] & col_mask[None, :]
    x = tl.load(x_ptr + cols, mask=col_mask, other=0.0)
    y = tl.load(y_ptr + rows, mask=row_mask, other=0.0)
    dz = tl.load(dz_ptr + rows[:, None] * N0 + cols[None, :], mask=mask, other=0.0)
    u = x[None, :] * y[:, None]
    grad = tl.where(u > 0, y[:, None] * dz, 0.0)
    # row tiles run as separate programs, so the column sum must be atomic
    tl.atomic_add(dx_ptr + cols, tl.sum(grad, axis=0), mask=col_mask)


@triton.jit
def mul_relu_block_back_2d_kernel(
    x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr
):
    """x is (N1, N0): the gradient is elementwise, no reduction."""
    cols = tl.program_id(0) * B0 + tl.arange(0, B0)
    rows = tl.program_id(1) * B1 + tl.arange(0, B1)
    row_mask = rows < N1
    mask = row_mask[:, None] & (cols < N0)[None, :]
    offs = rows[:, None] * N0 + cols[None, :]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + rows, mask=row_mask, other=0.0)
    dz = tl.load(dz_ptr + offs, mask=mask, other=0.0)
    dx = tl.where(x * y[:, None] > 0, y[:, None] * dz, 0.0)
    tl.store(dx_ptr + offs, dx, mask=mask)


def mul_relu_block_back_triton(x, y, dz, B0=32, B1=32):
    x, y, dz = _f32(x, y, dz)
    N1, N0 = dz.shape
    grid = (triton.cdiv(N0, B0), triton.cdiv(N1, B1))
    if x.ndim == 2:
        dx = torch.empty_like(x)
        mul_relu_block_back_2d_kernel[grid](x, y, dz, dx, N0, N1, B0=B0, B1=B1)
    else:
        dx = torch.zeros_like(x)
        mul_relu_block_back_kernel[grid](x, y, dz, dx, N0, N1, B0=B0, B1=B1)
    return dx


# --- Task 7: long sum ---


def sum_torch(x):
    return x.sum(1)


@triton.jit
def sum_kernel(x_ptr, z_ptr, N0, T, B0: tl.constexpr, B1: tl.constexpr):
    rows = tl.program_id(0) * B0 + tl.arange(0, B0)
    row_mask = rows < N0
    acc = tl.zeros((B0,), dtype=tl.float32)
    for start in range(0, T, B1):
        cols = start + tl.arange(0, B1)
        mask = row_mask[:, None] & (cols < T)[None, :]
        x = tl.load(x_ptr + rows[:, None] * T + cols[None, :], mask=mask, other=0.0)
        acc += tl.sum(x, axis=1)
    tl.store(z_ptr + rows, acc, mask=row_mask)


def sum_triton(x, B0=4, B1=32):
    (x,) = _f32(x)
    N0, T = x.shape
    z = torch.empty(N0, device=x.device, dtype=torch.float32)
    sum_kernel[(triton.cdiv(N0, B0),)](x, z, N0, T, B0=B0, B1=B1)
    return z


# --- Task 8: long softmax, two loops ---


def softmax_torch(x):
    x_max = x.max(1, keepdim=True)[0]
    x = x - x_max
    x_exp = x.exp()
    return x_exp / x_exp.sum(1, keepdim=True)


@triton.jit
def softmax_kernel(x_ptr, z_ptr, N0, T, B0: tl.constexpr, B1: tl.constexpr):
    log2_e = 1.4426950408889634
    rows = tl.program_id(0) * B0 + tl.arange(0, B0)
    row_mask = rows < N0
    # padded rows read as 0 so their running max stays finite
    m = tl.where(row_mask, -float("inf"), 0.0)
    l = tl.zeros((B0,), dtype=tl.float32)
    for start in range(0, T, B1):
        cols = start + tl.arange(0, B1)
        col_mask = (cols < T)[None, :]
        offs = rows[:, None] * T + cols[None, :]
        x = tl.load(x_ptr + offs, mask=row_mask[:, None] & col_mask, other=0.0)
        x = tl.where(col_mask, x * log2_e, -float("inf"))
        m_new = tl.maximum(m, tl.max(x, axis=1))
        l = l * tl.exp2(m - m_new) + tl.sum(tl.exp2(x - m_new[:, None]), axis=1)
        m = m_new
    for start in range(0, T, B1):
        cols = start + tl.arange(0, B1)
        mask = row_mask[:, None] & (cols < T)[None, :]
        offs = rows[:, None] * T + cols[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        z = tl.exp2(x * log2_e - m[:, None]) / l[:, None]
        tl.store(z_ptr + offs, z, mask=mask)


def softmax_triton(x, B0=4, B1=32):
    (x,) = _f32(x)
    N0, T = x.shape
    z = torch.empty_like(x)
    softmax_kernel[(triton.cdiv(N0, B0),)](x, z, N0, T, B0=B0, B1=B1)
    return z


# --- Task 9: scalar FlashAttention, one loop ---


def flashatt_torch(q, k, v):
    x = q[:, None] * k[None, :]
    x_max = x.max(1, keepdim=True)[0]
    x = x - x_max
    x_exp = x.exp()
    soft = x_exp / x_exp.sum(1, keepdim=True)
    return (v[None, :] * soft).sum(1)


@triton.jit
def flashatt_kernel(
    q_ptr, k_ptr, v_ptr, z_ptr, N0, T, B0: tl.constexpr, B1: tl.constexpr
):
    log2_e = 1.4426950408889634
    q_offs = tl.program_id(0) * B0 + tl.arange(0, B0)
    q_mask = q_offs < N0
    q = tl.load(q_ptr + q_offs, mask=q_mask, other=0.0) * log2_e
    m = tl.full((B0,), -float("inf"), dtype=tl.float32)
    l = tl.zeros((B0,), dtype=tl.float32)
    acc = tl.zeros((B0,), dtype=tl.float32)
    for start in range(0, T, B1):
        kv_offs = start + tl.arange(0, B1)
        kv_mask = kv_offs < T
        k = tl.load(k_ptr + kv_offs, mask=kv_mask, other=0.0)
        v = tl.load(v_ptr + kv_offs, mask=kv_mask, other=0.0)
        s = tl.where(kv_mask[None, :], q[:, None] * k[None, :], -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        scale = tl.exp2(m - m_new)
        p = tl.exp2(s - m_new[:, None])
        l = l * scale + tl.sum(p, axis=1)
        acc = acc * scale + tl.sum(p * v[None, :], axis=1)
        m = m_new
    tl.store(z_ptr + q_offs, acc / l, mask=q_mask)


def flashatt_triton(q, k, v, B0=32, B1=32):
    q, k, v = _f32(q, k, v)
    N0, T = q.numel(), k.numel()
    z = torch.empty(N0, device=q.device, dtype=torch.float32)
    flashatt_kernel[(triton.cdiv(N0, B0),)](q, k, v, z, N0, T, B0=B0, B1=B1)
    return z
