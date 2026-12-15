import pytest

from scripts.resume_silver import verify
from scripts.resumed_study import interrupted
from study.run import file_hash


def test_external_interruption_requires_an_intact_last_trial():
    prior = dict(attempt=1, status="interrupted", files={"training.npy": "abc"})
    rec = dict(key="t/1/m", status="ok", previous=[prior])
    assert interrupted([rec]) == [dict(key=rec["key"], attempt=1, files=prior["files"])]
    with pytest.raises(ValueError):
        interrupted([rec | {"status": "interrupted"}])
    with pytest.raises(ValueError):
        interrupted([rec | {"previous": [prior | {"status": "failed"}]}])


def test_silver_interruption_snapshot(tmp_path):
    p = tmp_path / "saved"
    p.write_bytes(b"test")
    hashes = {p.name: file_hash(p)}
    verify(tmp_path, hashes)
    p.write_bytes(b"test2")
    with pytest.raises(ValueError):
        verify(tmp_path, hashes)
    with pytest.raises(ValueError):
        verify(tmp_path, {"../elsewhere": "abc"})
