"""A9 storage interruption, continuation, and immutable-completion checks."""

import pytest
import torch

from vlm_jspace.position_storage import ready, save_numerical


def test_interrupted_checkpoint_is_preserved_then_recomputed(tmp_path, monkeypatch):
    import vlm_jspace.position_storage as storage

    path = tmp_path / "rows.pt"
    actual = storage._save_numerical

    def interrupted(path, payload):
        torch.save(payload, path)
        raise KeyboardInterrupt("simulated provider loss between tensor and checksum")

    monkeypatch.setattr(storage, "_save_numerical", interrupted)
    with pytest.raises(KeyboardInterrupt):
        save_numerical(path, {"rows": torch.eye(3)})
    assert not ready(path)
    assert list((tmp_path / ".interrupted").glob("*/rows.pt"))
    monkeypatch.setattr(storage, "_save_numerical", actual)
    save_numerical(path, {"rows": torch.eye(3)})
    assert ready(path)
    save_numerical(path, {"rows": torch.eye(3)})
    with pytest.raises(ValueError, match="immutable"):
        save_numerical(path, {"rows": torch.zeros(3, 3)})


def test_unexplained_partial_artifact_is_rejected(tmp_path):
    path = tmp_path / "rows.pt"
    torch.save({"rows": torch.eye(3)}, path)
    with pytest.raises(ValueError, match="investigation"):
        ready(path)
