"""Offline checks for frozen concepts, exact prefixes, and image-paired analysis."""

from __future__ import annotations

import json
from argparse import Namespace
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vlm_jspace.analysis import (
    _bootstrap_auc,
    _load_cells,
    _records,
    auc,
    summarize,
    unembedding_keys,
)
from vlm_jspace.artifacts import stable_hash
from vlm_jspace.concepts import concept_scores, freeze_concepts, validate_spec
from vlm_jspace.lens.runner import (
    atomic_torch_save,
    save_checkpoint,
    source_layers,
    validate_corpus,
    validate_resume,
)


class Tokenizer:
    all_special_ids: list[int] = []

    def __init__(self):
        self.words = {}

    def encode(self, text, add_special_tokens=False):
        return [self.words.setdefault(word, len(self.words)) for word in text.split()]

    def decode(self, ids):
        return next(word for word, token in self.words.items() if token == ids[0])


def test_frozen_concepts_and_multitoken_proxy():
    tokenizer = Tokenizer()
    spec = freeze_concepts(tokenizer, "a" * 40)
    validate_spec(spec, "a" * 40)
    assert "not a phrase probability" in spec["interpretation"]
    logits = torch.zeros(2, len(tokenizer.words))
    logits[:, spec["concepts"]["dent"]["token_ids"]] = 10
    scored = concept_scores(logits, spec)
    assert scored["dent"]["rank"].tolist() == [1, 1]
    assert torch.all(scored["dent"]["score"] > scored["glass shatter"]["score"])
    corrupted = deepcopy(spec)
    corrupted["concepts"]["dent"]["token_ids"][0] += 1
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_spec(corrupted)
    with pytest.raises(ValueError, match="revision mismatch"):
        validate_spec(spec, "b" * 40)


def test_resume_rejects_all_protocol_changes_and_nonprefixes(tmp_path):
    protocol = {
        "source_layers": [0],
        "d_model": 3,
        "sample_ids": ["a", "b"],
        "model_revision": "a" * 40,
        "tokenizer_revision": "a" * 40,
        "corpus_sha256": "c" * 64,
        "max_seq_len": 128,
        "target_layer": 1,
    }
    state = {
        "protocol": protocol,
        "protocol_sha256": stable_hash(protocol),
        "n_done": 1,
        "sample_ids": ["a"],
        "jacobian_sum": {0: torch.eye(3)},
    }
    path = tmp_path / "resume.pt"
    atomic_torch_save(path, state)
    loaded = torch.load(path, weights_only=True)
    validate_resume(loaded, protocol)
    for field, replacement in (
        ("model_revision", "b" * 40),
        ("tokenizer_revision", "b" * 40),
        ("corpus_sha256", "d" * 64),
        ("sample_ids", ["b", "a"]),
        ("max_seq_len", 64),
        ("target_layer", 2),
    ):
        changed = {**protocol, field: replacement}
        with pytest.raises(ValueError, match="incompatible resume"):
            validate_resume(loaded, changed)
    loaded["sample_ids"] = ["b"]
    with pytest.raises(ValueError, match="exact frozen corpus prefix"):
        validate_resume(loaded, protocol)


def test_checkpoint_roundtrip_and_architecture_layers(tmp_path):
    assert source_layers(28) == [0, 4, 7, 11, 15, 19, 22, 26]
    assert len(set(source_layers(36))) == 8
    with pytest.raises(ValueError):
        source_layers(8)
    pytest.importorskip("jlens")
    from jlens.lens import JacobianLens

    protocol = {"d_model": 3, "source_layers": [0], "target_layer": 1}
    state = {"n_done": 5, "sample_ids": list("abcde"), "jacobian_sum": {0: torch.eye(3) * 5}}
    metadata = save_checkpoint(tmp_path, state, protocol)
    lens = JacobianLens.load(str(tmp_path / metadata["file"]))
    assert lens.n_prompts == 5
    assert torch.equal(lens.jacobians[0], torch.eye(3))
    assert metadata["prefix_sample_ids"] == list("abcde")


def test_fit_timing_includes_checkpoint_writes_and_discloses_resume(tmp_path, monkeypatch):
    hf = pytest.importorskip("jlens.hf")
    transformers = pytest.importorskip("transformers")
    import vlm_jspace.lens.runner as runner
    import vlm_jspace.models.qwen_vl as qwen

    clock = [0.0]
    tokenizer = Tokenizer()
    monkeypatch.setattr(runner.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(runner, "_check_upstream_revision", lambda: None)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(qwen, "load_qwen_model", lambda *a, **kw: object())
    monkeypatch.setattr(hf, "from_hf", lambda *a, **kw: SimpleNamespace(n_layers=9, d_model=3))
    monkeypatch.setattr(
        runner,
        "freeze_corpus",
        lambda *a: {
            "corpus_sha256": "c" * 64,
            "samples": [
                {"id": str(i), "text": "text", "text_sha256": "d" * 64} for i in range(100)
            ],
        },
    )
    save = runner.atomic_torch_save
    checkpoint = runner.save_checkpoint

    def write(path, value):
        save(path, value)
        clock[0] += 3

    def write_checkpoint(*args):
        result = checkpoint(*args)
        clock[0] += 7
        return result

    def compute(model, text, layers, batch, target):
        clock[0] += 10
        return {layer: torch.eye(3) for layer in layers}, batch, []

    monkeypatch.setattr(runner, "atomic_torch_save", write)
    monkeypatch.setattr(runner, "save_checkpoint", write_checkpoint)
    monkeypatch.setattr(runner, "_prompt_jacobian", compute)
    args = Namespace(
        command="benchmark",
        artifact_root=tmp_path,
        revision="a" * 40,
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        deadline=None,
        resume=None,
        corpus=None,
        device="cpu",
        dim_batch=8,
        max_prompts=5,
        expected_prompt_seconds=0,
    )
    benchmark = runner.run(args)
    args.command, args.resume = "fit", benchmark
    fit = runner.run(args)
    timings = [json.loads(line) for line in (fit / "timings.jsonl").read_text().splitlines()]
    assert [row["n_prompts"] for row in timings] == [2, 3, 4, 5]
    assert all(row["seconds"] == row["jacobian_compute_seconds"] == 10 for row in timings)
    assert all(row["resumed_from_prompts"] == 1 for row in timings)
    assert all(row["wall_includes_cpu_writes"] for row in timings)
    assert timings[-1]["wall_elapsed_since_run_start"] == 72
    assert (
        timings[-1]["wall_elapsed_since_run_start"] - timings[-2]["wall_elapsed_since_run_start"]
        == 23
    )


def test_frozen_corpus_rejects_content_or_order_changes():
    class FixedTokenizer:
        def encode(self, text, add_special_tokens=True):
            return [1] * 128

    samples = [
        {
            "id": str(index),
            "text": f"text {index}",
            "text_sha256": stable_hash(f"text {index}"),
            "token_ids_sha256": stable_hash([1] * 128),
        }
        for index in range(100)
    ]
    corpus = {
        "tokenizer_revision": "a" * 40,
        "max_seq_len": 128,
        "skip_first": 16,
        "force_bos": False,
        "samples": samples,
    }
    corpus["corpus_sha256"] = stable_hash(corpus)
    validate_corpus(corpus, FixedTokenizer(), "a" * 40)
    changed = deepcopy(corpus)
    changed["samples"].reverse()
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_corpus(changed, FixedTokenizer(), "a" * 40)


def test_auroc_ties_and_bootstrap_weights():
    labels = np.array([True, False, True, False])
    scores = np.array([1.0, 1.0, 3.0, 2.0])
    assert auc(labels, scores) == 0.625
    assert auc([True], [1.0]) is None
    counts = np.array([[1, 1, 1, 1], [2, 0, 1, 1], [0, 2, 0, 2]])
    boot = _bootstrap_auc(labels, scores, counts)
    for index, weights in enumerate(counts[:2]):
        expected = auc(np.repeat(labels, weights), np.repeat(scores, weights))
        assert boot[index] == expected
    assert np.isnan(boot[2])


def test_summary_pairs_by_base_image_and_retains_incorrect_cases():
    records = []
    for method in ("ordinary", "jacobian"):
        for index in range(4):
            records.append(
                {
                    "split": "validation",
                    "protocol": "label_free",
                    "prompt_id": "label_free_v1",
                    "condition": "original",
                    "layer": 0,
                    "position": "final_user",
                    "class_name": "dent",
                    "method": method,
                    "lens_prompts": 0 if method == "ordinary" else 5,
                    "lens_hash": None if method == "ordinary" else "f" * 64,
                    "base_image_id": str(index),
                    "score": float(4 - index),
                    "rank": 20 + index if method == "ordinary" else index + 1,
                    "is_positive": index < 2,
                    "class_predicted": index == 0,
                    "label_count": 1,
                }
            )
    result = summarize(records + records, bootstrap=100)
    assert all(group["n_base_images"] == 4 for group in result["groups"])
    assert result["groups"][0]["correct_true_class"]["n"] == 1
    assert result["groups"][0]["incorrect_true_class"]["n"] == 1
    pair = result["paired_ordinary_jacobian"][0]
    assert pair["recall_at_10_difference"] == 1.0
    assert pair["recall_at_10_difference_ci95"] == [1.0, 1.0]
    assert pair["n_base_images"] == 4
    assert result["bootstrap"]["unit"] == "base image"
    assert result["multilabel"][0]["one"]["zero_true_labels_recovered_at_10"] == 1.0
    assert result["multilabel"][1]["one"]["exactly_one_true_labels_recovered_at_10"] == 1.0
    partial = summarize(
        [
            {
                **records[0],
                "base_image_id": "multiple",
                "label_count": 2,
                "class_name": label,
                "rank": rank,
                "is_positive": positive,
            }
            for label, rank, positive in (
                ("dent", 1, True),
                ("scratch", 20, True),
                ("crack", 5, False),
            )
        ]
    )["multilabel"][0]["two"]
    assert partial["zero_true_labels_recovered_at_10"] == 0.0
    assert partial["exactly_one_true_labels_recovered_at_10"] == 1.0
    assert partial["partial_true_labels_recovered_at_10"] == 1.0
    assert partial["all_true_labels_recovered_at_10"] == 0.0
    assert partial["mean_true_label_recall_at_10"] == 0.5
    assert partial["false_extra_concepts_at_10_mean"] == 1.0


def test_official_checkpoint_keys_and_runtime_renaming():
    assert unembedding_keys({"model.norm.weight": "a", "lm_head.weight": "b"}) == (
        "model.norm.weight",
        "lm_head.weight",
    )
    assert unembedding_keys({"model.language_model.norm.weight": "a", "lm_head.weight": "b"}) == (
        "model.language_model.norm.weight",
        "lm_head.weight",
    )
    with pytest.raises(ValueError, match="unambiguous"):
        unembedding_keys({"unexpected.norm.weight": "a", "lm_head.weight": "b"})


def test_visual_control_pairs_keep_original_targets_when_donor_labels_change():
    records = []
    for condition, scores, ranks in (
        ("original", [4.0, 0.0], [2, 80]),
        ("blank", [0.0, -1.0], [52, 90]),
        ("shuffled", [6.0, -2.0], [32, 50]),
    ):
        for index in range(2):
            records.append(
                {
                    "split": "validation",
                    "protocol": "label_free",
                    "prompt_id": "label_free_v1",
                    "condition": condition,
                    "layer": 7,
                    "position": "pre_generation",
                    "class_name": "dent",
                    "method": "jacobian",
                    "lens_prompts": 100,
                    "lens_hash": "f" * 64,
                    "base_image_id": str(index),
                    "score": scores[index],
                    "rank": ranks[index],
                    # Blank targets retain references; shuffled targets describe the donor.
                    "is_positive": index == (1 if condition == "shuffled" else 0),
                    "class_predicted": False,
                    "label_count": 1,
                }
            )
    result = summarize(records + records, bootstrap=2000)
    pairs = {row["condition"]: row for row in result["visual_control_pairs"]}
    assert set(pairs) == {"blank", "shuffled"}
    assert all(row["n_pairs"] == 2 for row in pairs.values())
    assert all(row["n_original_positive"] == 1 for row in pairs.values())
    assert pairs["blank"]["all_score_change_mean"] == -2.5
    assert pairs["blank"]["original_positive_score_change_mean"] == -4.0
    assert pairs["blank"]["original_positive_rank_change_ci95"] == [50.0, 50.0]
    assert pairs["shuffled"]["all_rank_change_mean"] == 0.0
    assert pairs["shuffled"]["original_positive_score_change_ci95"] == [2.0, 2.0]
    assert pairs["shuffled"]["original_positive_rank_change_mean"] == 30.0


def _source_run(tmp_path):
    directory = tmp_path / "source-run"
    directory.mkdir()
    revision = "a" * 40
    tokenizer = Tokenizer()
    spec = freeze_concepts(tokenizer, revision)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "resources": {"model_revision": revision},
                "run_id": directory.name,
            }
        )
    )
    (directory / "concept-spec.json").write_text(json.dumps(spec))
    compact = {
        "layers": list(range(9)),
        "positions": ["image_pooled", "final_user", "pre_generation"],
        "residuals": torch.arange(81).reshape(9, 3, 3).float() + 1,
        "model_revision": revision,
        "processor_revision": revision,
        "hook_location": "post_decoder_block_pre_rmsnorm",
        "prompt_id": "closed_v1",
        "condition": "original",
    }
    atomic_torch_save(directory / "compact.pt", compact)
    original = {
        "image_id": "validation:1",
        "base_image_id": "validation:1",
        "split": "validation",
        "prompt_id": "closed_v1",
        "condition": "original",
        "true_labels": ["dent"],
        "reference_labels": ["dent"],
        "predicted_labels": [],
        "parse_success": False,
        "activation_file": "compact.pt",
    }
    rows = [
        original,
        {**original, "condition": "blank", "true_labels": []},
        {**original, "condition": "shuffled", "true_labels": ["crack"]},
    ]
    (directory / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return directory, spec, rows, len(tokenizer.words)


def test_cached_donor_context_does_not_override_experimental_cells(tmp_path):
    directory, spec, rows, _ = _source_run(tmp_path)
    cells = _load_cells([directory], "a" * 40, spec)
    assert {cell["condition"] for cell in cells} == {"original", "blank", "shuffled"}
    assert len(cells) == 3
    (directory / "predictions.jsonl").write_text(json.dumps({**rows[0], "split": "test"}) + "\n")
    with pytest.raises(ValueError, match="forbidden"):
        _load_cells([directory], "a" * 40, spec)
    (directory / "predictions.jsonl").write_text(
        json.dumps({**rows[0], "activation_file": "../outside.pt"}) + "\n"
    )
    with pytest.raises(ValueError, match="escapes"):
        _load_cells([directory], "a" * 40, spec)


def test_analysis_gzip_roundtrip_blank_reference_and_full_schema(tmp_path, monkeypatch):
    pytest.importorskip("jlens")
    import vlm_jspace.analysis as analysis

    directory, _, _, vocabulary = _source_run(tmp_path)
    head = torch.arange(vocabulary * 3).reshape(vocabulary, 3).float() / 20
    monkeypatch.setattr(analysis, "load_unembedding", lambda *args: (torch.ones(3), head, 1e-6, 9))
    args = Namespace(
        runs=[directory],
        lens=[],
        artifact_root=tmp_path / "outputs",
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        revision="a" * 40,
        concept_spec=None,
        device="cpu",
        batch_size=32,
        torch_threads=1,
        bootstrap=2,
    )
    output = analysis.run(args)
    assert (output / "readouts.jsonl.gz").is_file()
    assert not (output / "readouts.jsonl").exists()
    rows = list(_records(output))
    assert len(rows) == 3 * 8 * 3 * 6
    blank_dent = next(
        row for row in rows if row["condition"] == "blank" and row["class_name"] == "dent"
    )
    assert blank_dent["true_labels"] == []
    assert blank_dent["analysis_target_labels"] == ["dent"]
    assert blank_dent["is_positive"]
    assert blank_dent["correct"] is None
    shuffled_crack = next(
        row for row in rows if row["condition"] == "shuffled" and row["class_name"] == "crack"
    )
    assert shuffled_crack["is_positive"]
    assert shuffled_crack["true_labels"] == ["crack"]
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["n_activation_cells"] == 3
    assert metrics["readouts_file"] == "readouts.jsonl.gz"
    assert metrics["elapsed_seconds"] > 0
    shuffled_dent_pair = next(
        row
        for row in metrics["visual_control_pairs"]
        if row["condition"] == "shuffled" and row["class_name"] == "dent"
    )
    assert shuffled_dent_pair["n_original_positive"] == 1
    assert shuffled_dent_pair["original_positive_rank_change_mean"] == 0.0
