# Qwen2.5-VL hook contract

This contract defines the engineering boundary required before fitting a multimodal
J-Lens. It is not a J-Space result and makes no claim that a residual coordinate is
semantically or spatially localized.

## Model and revision

The bounded integration target is `Qwen/Qwen2.5-VL-3B-Instruct` at immutable model,
tokenizer, and processor revision
`66285546d2b821cf421d4f5eb2576359d3770cd3`. Its text decoder has 36 blocks and
hidden width 2,048; its vision encoder has 32 blocks, width 1,280, output width
2,048, and spatial merge size 2. These values are checked from the loaded config
and modules rather than used by the adapter as architectural constants.

The two safetensors shards total 7,509,337,976 bytes. This is the smallest official
Qwen2.5-VL checkpoint that preserves the target architecture and is therefore the
plumbing target on the 16 GiB Apple-silicon development host. The future research
checkpoint remains an issue #1 decision. The 3B weights are governed by the Qwen
Research License and are restricted to non-commercial research/evaluation; project
code remains Apache-2.0 and does not redistribute the weights.

## Official processor path

Transformers 5.17.0 `AutoProcessor.apply_chat_template` receives the structured
conversation and optional in-memory PIL image with `tokenize=True`,
`add_generation_prompt=True`, `return_dict=True`, and `return_tensors="pt"`.
The adapter never fabricates chat or image placeholder IDs. A second official
preparation without the generation prompt supplies the exact assistant-prefix
boundary; an optional teacher-forced preparation supplies response positions.

`qwen-vl-utils` is not required by this path. `torchvision==0.29.0` is required to
construct the official processor in Transformers 5.17.0, and `accelerate==1.15.0`
allows the large checkpoint to load directly on the selected device instead of
temporarily duplicating it in host memory. Model loading is explicit and opt-in;
module import and unit tests do not access the network.

## Prepared input fields

Text-only preparation returns `input_ids`, `attention_mask`, and
`mm_token_type_ids`. One-image preparation additionally returns `pixel_values` and
`image_grid_thw`. The adapter preserves every tensor returned by the official
processor. This processor version does not return `position_ids` or a RoPE delta:
the model derives three-axis multimodal positions from `input_ids`,
`mm_token_type_ids`, `attention_mask`, and `image_grid_thw` during a full prefill.

Only batch size one, text-only, and one image followed by one text segment are
supported initially. Empty text, video, multiple images, and caller-built batched
arrangements are rejected.

## Multimodal sequence structure

For the pinned template and image-first user content, the observed order is:

```text
system message and delimiters
user header
vision-start
repeated image-pad tokens
vision-end
user text
user end delimiter
assistant header and newline
[optional teacher-forced response and end delimiter]
```

This is the verified order, not the looser schematic in which user text precedes
the image. The last user-text token is earlier than the final pre-generation token
because the user close and assistant prefix follow it.

## Visual-token position identification

Image positions are the intersection of the active attention mask and official
`mm_token_type_ids == 1`. Every such token must equal the configured image token
ID. For one image, the count must also equal

```text
prod(image_grid_thw) / spatial_merge_size².
```

User text is located by its exact tokenizer-ID subsequence inside the user-only
template and must occur exactly once. Assistant-prefix positions are the suffix
added between the user-only and generation-prompt preparations. Teacher-response
positions begin at the exact generation-prompt length and must match the response
token IDs. Padding comes from `attention_mask == 0`; special tokens come from the
tokenizer's registered special-token IDs. These masks may overlap—for example,
image-pad positions are both image and special positions.

## Residual hook location and shape

Language block `l` is `model.model.language_model.layers[l]`. Its output is the
post-block residual after both attention and MLP residual additions and before
block `l + 1` applies its input RMSNorm. The hook contract requires a floating
tensor shaped `[batch, multimodal_sequence, language_hidden]`.

The final J-Lens target is the output of block 35 for the pinned 3B checkpoint,
before `model.model.language_model.norm`. The native language model applies that
final RMSNorm once and the conditional-generation wrapper then applies `lm_head`.
This matches the pre-final-normalization target defined in
[`jlens-contract.md`](jlens-contract.md).

## Observer and replacement semantics

Scoped forward hooks are registered in request order and removed in `finally`,
including on exceptions. An observer reads the post-block output and stores only
the selected positions, detached on CPU. It returns the original output unchanged.
The replacement callback receives selected residual rows and must return the same
shape, dtype, device, and finite values. The adapter reconstructs a new tensor,
tuple/namedtuple, or supported mapping output without modifying the original
residual in place. A zero callback must be an identity; a nonzero callback is only
a low-level mechanism, not the steering policy planned in issue #16.

## Inference and gradient modes

Ordinary inference uses `torch.inference_mode()` and `use_cache=False`. Gradient
mode requires global gradient tracking, verifies that every model parameter is
frozen, and makes the selected post-block source residual a new differentiable
root. Computation after that source remains differentiable while earlier
computation and model weights do not become training targets. Live captured tensors
are cleared when the scope exits so a graph cannot leak into a later run.

## Cache policy

Initial checks always use a complete prefill with `use_cache=False`. A KV cache was
computed from a particular hidden-state history, so it cannot be reused after an
intervention changes that history. Generation and beam search are outside this
correctness contract.

## Image-grid mapping

For a still image, `image_grid_thw = [T,H,W]` describes the processor's vision-patch
grid. Multiplying `H` and `W` by the configured patch size recovers the selected
processor geometry. The vision merger groups `2 × 2` spatial states before they
replace language-sequence image pads, which explains the count formula above.
Attention then mixes information across sequence positions. Neither the merged
token order nor an annotation polygon alone proves causal or semantic locality;
issue #17 must handle that mapping explicitly.

## Numerical checks

Before execution, the engineering script declares maximum absolute no-op logit
error `1e-3` for BF16 accelerator runs. A `0.25` one-coordinate perturbation must
produce a finite nonzero logit change. Gradient sanity compares autograd with a
central finite difference for one same-position coordinate between the selected
source block and final post-block residual, using epsilon `0.5`, relative tolerance
`0.25`, and absolute tolerance `0.01`. The relatively large BF16 epsilon avoids
rounding a nominal perturbation away. Results must report actual errors rather than
only pass or fail.

## Known limitations

- The adapter intentionally rejects videos, multiple images, and external batches.
- Position mapping rejects ambiguous repeated user-token subsequences.
- No generation/KV-cache intervention path is validated.
- No residual is interpreted as a concept, annotation region, or J-Space direction.
- CUDA remains unvalidated on this local host; issue #1 stays open.

Run the offline tests with the `qwen` group, then invoke the model-backed check
explicitly:

```console
UV_PROJECT_ENVIRONMENT=venv uv sync --locked --extra cpu --group dev --group lens --group qwen
venv/bin/pytest -q tests/unit/test_qwen_positions.py tests/unit/test_qwen_hooks.py
venv/bin/python scripts/verify_qwen_adapter.py --device auto
```

## Engineering integration evidence

The completed opt-in run is summarized in
[`results/qwen-adapter-integration.json`](../../results/qwen-adapter-integration.json).
On Apple arm64 MPS with BF16, the cached model load plus all checks took 26.22
seconds. Peak process RSS was 3,127,033,856 bytes, and MPS driver allocation at
the end was 8,705,277,952 bytes; MPS does not expose a resettable peak-allocation
counter. CUDA was absent and is not claimed as validated.

Text-only, square-image, and wide-image observer/zero-replacement full logits had
maximum absolute error `0.0`. The square and wide grids were `[1,8,8]` and
`[1,6,12]`, producing 16 and 18 language visual tokens as predicted by the merge
formula. A norm-`0.25` coordinate perturbation changed full logits by `0.125` for
both images. Autograd derivatives `1.0546875` and `1.0390625` agreed with central
differences `1.046875` and `1.0625`; absolute errors were `0.0078125` and
`0.0234375`, within the predeclared BF16 tolerance. No hook handles remained.
