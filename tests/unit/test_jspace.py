from __future__ import annotations

import pytest
import torch
from PIL import Image

from vlm_jspace.jspace import (
    actual_additive_norm,
    build_token_dictionary,
    degrade_image,
    eligible_token_ids,
    match_actual_norm,
    nonnegative_gradient_pursuit,
)


def test_full_dictionary_identity_and_special_token_exclusion() -> None:
    unembedding = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0], [-1.0, 0.0]])
    gain = torch.tensor([2.0, 0.5])
    ids = eligible_token_ids(4, 4, {3})
    ordinary = build_token_dictionary(
        unembedding, gain, ids, jacobian=None, device="cpu", chunk_size=2
    )
    identity = build_token_dictionary(
        unembedding, gain, ids, jacobian=torch.eye(2), device="cpu", chunk_size=1
    )

    assert ids.tolist() == [0, 1, 2]
    torch.testing.assert_close(identity, ordinary, rtol=0, atol=0)
    torch.testing.assert_close(torch.linalg.vector_norm(identity, dim=1), torch.ones(3))


def test_nonnegative_gradient_pursuit_is_sparse_and_reconstructs_toy_target() -> None:
    dictionary = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [2**-0.5, 2**-0.5, 0.0]]
    )
    result = nonnegative_gradient_pursuit(
        torch.tensor([2.0, 1.0, 0.0]),
        dictionary,
        torch.tensor([10, 11, 12, 13]),
        k=2,
        scan_chunk_size=2,
    )

    assert len(result.token_ids) <= 2
    assert all(value >= 0 for value in result.coefficients)
    assert result.relative_error < 1e-5
    torch.testing.assert_close(result.component + result.remainder, torch.tensor([2.0, 1.0, 0.0]))


def test_norm_matching_accounts_for_model_dtype_rounding() -> None:
    source = torch.linspace(-2, 2, 64, dtype=torch.bfloat16).reshape(1, -1)
    matched, actual = match_actual_norm(source, torch.arange(1, 65, dtype=torch.float32), 3.0)

    assert matched.dtype == torch.bfloat16
    assert actual == pytest.approx(3.0, rel=0.02)
    assert actual_additive_norm(source, matched) == actual

    source = torch.tensor([0.1, 100.0], dtype=torch.bfloat16)
    delta = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)
    traced_change = float(((source + delta).float() - source.float()).norm())
    assert actual_additive_norm(source, delta) == traced_change
    assert traced_change != float(((source + delta) - source).float().norm())


def test_degradation_restores_exact_geometry_and_changes_pixels() -> None:
    image = Image.effect_noise((101, 79), 32).convert("RGB")
    degraded = degrade_image(image, 8)

    assert degraded.size == image.size
    assert degraded.mode == "RGB"
    assert degraded.tobytes() != image.tobytes()
