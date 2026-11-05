"""Stage 6b: does masking a patch actually change the model's forced-choice
prediction, not just its continuous neuron activation? Owns the
prediction-shift classification and the patch-masking-accuracy
orchestration (B2). Depends only on stage6a's pure grid/overlap helpers
(Task 1), never on stage6a's GPU-bound attention extraction, so this
script is independently runnable even if that one has trouble. Runs on
Colab; nothing GPU-bound here runs locally.
"""

from __future__ import annotations


def classify_prediction_shift(
    *, baseline_predicted: str, masked_predicted: str, true_class: str
) -> str:
    """How a masked-cell's prediction relates to the baseline (unmasked)
    prediction and the true class -- a bare "did it change" boolean is
    ambiguous when the baseline prediction is already wrong for that
    image/class, so this resolves that ambiguity explicitly instead of
    leaving it unstated."""
    if masked_predicted == baseline_predicted:
        return "unchanged"
    if masked_predicted == true_class and baseline_predicted != true_class:
        return "changed_to_correct"
    if baseline_predicted == true_class and masked_predicted != true_class:
        return "changed_to_incorrect"
    return "changed_other"
