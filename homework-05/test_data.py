import numpy as np
import pytest

from data import EOT, HOLDOUT_PERIOD, get_batch, load_bin, make_order, n_windows, pack

DOC_LEN = 7


def fake_encode(texts: list[str]) -> list[list[int]]:
    # each document becomes its own id repeated, so tokens identify documents
    return [[int(t)] * DOC_LEN for t in texts]


def docs(n: int):
    return (str(i) for i in range(n))


def test_documents_never_span_splits(tmp_path):
    quotas = {"train": 2000, "val": 200, "test": 200}
    meta = pack(docs(5000), tmp_path, quotas, encode_batch=fake_encode)
    ids = {s: set(load_bin(tmp_path / f"{s}.bin").tolist()) - {EOT} for s in quotas}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]
    for split, quota in quotas.items():
        assert quota <= meta["tokens"][split] < quota + DOC_LEN + 1
        assert len(ids[split]) == meta["docs"][split]


def test_holdout_documents_are_interleaved(tmp_path):
    pack(docs(5000), tmp_path, {"train": 2000, "val": 200, "test": 200}, encode_batch=fake_encode)
    val = load_bin(tmp_path / "val.bin")
    test = load_bin(tmp_path / "test.bin")
    assert val[0] == 0 and val[DOC_LEN + 1] == HOLDOUT_PERIOD
    assert test[0] == 1 and test[DOC_LEN + 1] == HOLDOUT_PERIOD + 1


def test_short_stream_raises(tmp_path):
    with pytest.raises(RuntimeError, match="stream ended early"):
        pack(docs(10), tmp_path, {"train": 2000, "val": 200, "test": 200}, encode_batch=fake_encode)


def test_batches_are_deterministic_and_shifted():
    data = np.arange(1000, dtype=np.uint16)
    order = make_order(data, seq_len=16, seed=42)
    assert sorted(order) == list(range(n_windows(data, 16)))
    x, y = get_batch(data, order, step=1, batch_size=4, seq_len=16, device="cpu")
    x2, _ = get_batch(data, make_order(data, 16, 42), 1, 4, 16, "cpu")
    assert x.shape == (4, 16)
    assert (x == x2).all()
    assert (y == x + 1).all()
    assert x[0, 0].item() == order[4] * 16


def test_batch_past_the_end_raises():
    data = np.arange(100, dtype=np.uint16)
    with pytest.raises(IndexError):
        get_batch(data, make_order(data, 16, None), step=2, batch_size=4, seq_len=16, device="cpu")
