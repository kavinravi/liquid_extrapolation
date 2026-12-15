import torch
import pytest
from extension.measured import split_windows, regressors, features, summarize, load_arrays


def test_phase_and_window_boundaries():
    level = torch.arange(5)[:, None, None]
    phase = torch.arange(20)[None, :, None]
    time = torch.arange(16384)[None, None, :]
    ids = level * 20 + phase
    x = (ids + 0 * time).float()
    y = (time + 0 * ids).float()
    a = torch.stack((x, y), -1)
    data = split_windows(a, 5, 512, 992)
    train_x, train_y = data["train"]
    labels = (train_x[:, 0, 0] * 0.55).round().long()
    assert (labels % 20 < 16).all() and (labels // 20 < 3).all()
    assert (train_y >= 512).all() and (train_y < 16384).all()
    assert (train_y.diff(dim=1) == 1).all()
    for level, k in enumerate(("low", "mid", "id", "a4", "a5")):
        x, y = data[k]
        v = (x[:, 0, 0] * 0.55).round().long()
        assert torch.equal(v.unique(), torch.arange(16, 20) + 20 * level)
        assert torch.equal(y[:248].flatten(), torch.arange(512, 16384))
    out = {k: y.numpy() for k, (_, y) in data.items() if k != "train"}
    assert summarize(out, out)["a5"]["rmse"] == 0
    with pytest.raises(ValueError):
        split_windows(a, 5, 512, 993)


def test_fir_no_lookahead_and_corrupt_download(tmp_path):
    series = torch.arange(64).reshape(1, 64, 1)
    w, t = regressors((series, series))
    assert t[0] == 32 and torch.equal(w[0], torch.arange(1, 33))
    assert torch.equal(t.flatten(), w[:, -1])
    assert features(w, 3).shape == (32, 97)
    bad = tmp_path / "bogus.zip"
    bad.write_bytes(b"no data")
    with pytest.raises(ValueError, match="checksum"):
        load_arrays(str(bad))
