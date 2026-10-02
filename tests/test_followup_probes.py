"""Small checks for grouping, tied metrics and the actual production scoring audit."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from vlm_jspace.analysis import production_logits
from vlm_jspace.artifacts import sha256_file
from vlm_jspace.followup_probes import (
    LAYERS,
    average_precision,
    fit_probe,
    group_folds,
    permute_group_labels,
    predict_probe,
    scoring_audit,
    select_regularization,
)


def test_ties_groups_and_frozen_image_label_permutation():
    assert average_precision([True, False, True, False], [1, 1, 0, 0]) == 0.5
    assert average_precision([False, False], [1, 2]) is None
    groups = [f"train:{index}" for index in range(18) for _ in range(2)]
    folds = group_folds(groups)
    assert np.array_equal(folds[::2], folds[1::2])
    assert len(set(folds)) == 3
    labels = torch.arange(36).reshape(18, 2).repeat_interleave(2, dim=0)
    permuted = permute_group_labels(labels, groups)
    assert torch.equal(permuted[::2], permuted[1::2])
    assert set(map(tuple, labels.tolist())) == set(map(tuple, permuted.tolist()))
    assert not torch.equal(labels, permuted)
    assert torch.equal(permuted, permute_group_labels(labels, groups))
    labels[1, 0] = -1
    with pytest.raises(ValueError, match="disagree"):
        permute_group_labels(labels, groups)


def test_linear_probe_train_only_cv_and_saved_scaling():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(17)
    features = torch.randn(60, 4, generator=generator).repeat_interleave(2, dim=0)
    target = (features[:, :2] > 0).float()
    groups = [f"train:{index}" for index in range(60) for _ in range(2)]
    regularization, cv = select_regularization(features, target, groups, max_iter=30)
    assert regularization in (0.0001, 0.01, 1)
    assert len(cv) == 3 and all(len(row["fold_convergence"]) == 3 for row in cv)
    model = fit_probe(features, target, regularization, max_iter=30)
    original_mean = model["mean"].clone()
    predictions = predict_probe(model, features)
    assert float(((predictions > 0) == target.bool()).float().mean()) > 0.95
    predict_probe(model, features + 1000)
    assert torch.equal(model["mean"], original_mean)


def test_actual_reference_audit_and_transpose_detection(tmp_path, monkeypatch):
    pytest.importorskip("jlens")
    pytest.importorskip("transformers")
    from jlens.lens import JacobianLens

    import vlm_jspace.followup_probes as probes

    torch.manual_seed(17)
    width, vocab = 3, 11
    norm, head = torch.randn(width), torch.randn(vocab, width)
    matrices = {layer: torch.randn(width, width) for layer in LAYERS}
    path = tmp_path / "lens-100.pt"
    JacobianLens(matrices, n_prompts=100, d_model=width).save(str(path))
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "sha256": sha256_file(path),
                "protocol": {"model_revision": probes.REVISION},
            }
        )
    )
    monkeypatch.setattr(probes, "load_unembedding", lambda *args: (norm, head, 1e-6, 28))
    residuals = torch.randn(2, len(LAYERS), 2, width)
    result = scoring_audit(path, residuals, tmp_path / "audit.json", "cpu")
    assert result["passed"] and result["frozen_recall_at_10_unchanged"]
    assert max(row["fp32_unembed_max_abs_error"] for row in result["layers"]) == 0
    assert any(row["bf16_vs_fp32_max_abs_difference"] > 0 for row in result["layers"])
    sample, matrix = residuals[:, 0, 0], matrices[LAYERS[0]]
    correct = production_logits(sample, norm, head, 1e-6, matrix)
    wrong = production_logits(sample, norm, head, 1e-6, matrix.T)
    assert not torch.allclose(correct, wrong)
    monkeypatch.setattr(
        probes,
        "production_logits",
        lambda h, n, w, e, j=None: production_logits(h, n, w, e, j.T if j is not None else None),
    )
    with pytest.raises(ValueError, match="mathematical audit failed"):
        scoring_audit(path, residuals, tmp_path / "bad.json", "cpu")
