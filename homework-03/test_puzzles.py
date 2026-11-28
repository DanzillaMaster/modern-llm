import pytest
import torch

import puzzles as p

DEVICE = p.DEVICE


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def rand(*shape):
    return torch.randn(*shape, device=DEVICE)


def test_task1_add():
    x = rand(32)
    assert torch.allclose(p.add_torch(x, 3.5), p.add_triton(x, 3.5))


@pytest.mark.parametrize("n0", [200, 64, 7])
def test_task2_add_block(n0):
    x = rand(n0)
    assert torch.allclose(p.add_torch(x, 3.5), p.add_block_triton(x, 3.5))


def test_task3_add_vec():
    x, y = rand(32), rand(16)
    assert torch.allclose(p.add_vec_torch(x, y), p.add_vec_triton(x, y))


@pytest.mark.parametrize("n0,n1", [(100, 90), (64, 32), (5, 70)])
def test_task4_add_vec_block(n0, n1):
    x, y = rand(n0), rand(n1)
    assert torch.allclose(p.add_vec_block_torch(x, y), p.add_vec_block_triton(x, y))


@pytest.mark.parametrize("n0,n1", [(100, 90), (64, 32), (5, 70)])
def test_task5_mul_relu_block(n0, n1):
    x, y = rand(n0), rand(n1)
    expected = p.mul_relu_block_torch(x, y)
    assert (expected == 0).any() and (expected > 0).any()
    assert torch.allclose(expected, p.mul_relu_block_triton(x, y))


@pytest.mark.parametrize("n0,n1", [(100, 90), (64, 32), (5, 70)])
@pytest.mark.parametrize("x_2d", [False, True])
def test_task6_mul_relu_block_back(n0, n1, x_2d):
    x = rand(n1, n0) if x_2d else rand(n0)
    y, dz = rand(n1), rand(n1, n0)
    assert torch.allclose(
        p.mul_relu_block_back_torch(x, y, dz),
        p.mul_relu_block_back_triton(x, y, dz),
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.parametrize("n0,t", [(4, 200), (6, 64), (3, 10)])
def test_task7_sum(n0, t):
    x = rand(n0, t)
    assert torch.allclose(p.sum_torch(x), p.sum_triton(x), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n0,t", [(4, 200), (6, 64), (3, 10)])
@pytest.mark.parametrize("scale", [1.0, 50.0])
def test_task8_softmax(n0, t, scale):
    x = rand(n0, t) * scale
    out = p.softmax_triton(x)
    assert torch.allclose(p.softmax_torch(x), out, rtol=1e-4, atol=1e-6)
    assert torch.allclose(out.sum(1), torch.ones(n0, device=DEVICE), atol=1e-5)


@pytest.mark.parametrize("t", [200, 64, 10])
def test_task9_flashatt(t):
    q, k, v = rand(t), rand(t), rand(t)
    assert torch.allclose(
        p.flashatt_torch(q, k, v), p.flashatt_triton(q, k, v), rtol=1e-4, atol=1e-5
    )


def test_task9_flashatt_running_max_grows():
    # ascending keys force a renormalisation on every tile
    t = 200
    q = torch.full((t,), 2.0, device=DEVICE)
    k = torch.linspace(-20, 20, t, device=DEVICE)
    v = rand(t)
    assert torch.allclose(
        p.flashatt_torch(q, k, v), p.flashatt_triton(q, k, v), rtol=1e-4, atol=1e-5
    )
