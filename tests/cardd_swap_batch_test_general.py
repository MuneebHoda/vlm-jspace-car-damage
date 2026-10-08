# -*- coding: utf-8 -*-
"""General J-Lens swap test on CarDD -- ALL SIX categories in one run (Plan A).

Unifies the two earlier batch scripts (cardd_swap_batch_test.py for the
single-token categories, cardd_swap_batch_test_multiword.py for the
multi-word ones) into one combined benchmark: 200 images total, sampled
across all six CarDD categories, each swapped toward every OTHER label.

Key difference from the two earlier scripts: the label excluded from a given
image's target set is whatever the MODEL ITSELF predicted as its default
answer (`default_matched_label`), not the image's ground-truth category. So
if the model's baseline prediction is already wrong, this tests whether swap
can push it toward (among other things) the correct ground-truth label --
ground truth is still recorded for every row for that analysis, just not
used to decide which targets get tested.

Each of the 6 labels is resolved once at startup: dent/scratch/crack are
single tokens (injected cleanly); glass shatter/lamp broken/tire flat are
not, so only their first token is injected (is_proxy=True), exactly as in
cardd_swap_batch_test_multiword.py -- both the strict (full label must
appear) and loose (just the first word) success metrics are recorded so the
two cases stay comparable.

Run in the same Colab runtime that already has the CarDD Drive cache mounted:

    !python cardd_swap_batch_test_general.py

Outputs (written under OUTPUT_DIR):
  - swap_batch_general_detailed.csv
  - swap_batch_general_summary.json
  - swap_batch_general_summary.txt
"""
import glob
import json
import os
import random
import subprocess
import sys
import time
from contextlib import contextmanager

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
CACHE_ROOT = '/content/drive/MyDrive/CS598'
CARDD_DIR = os.path.join(CACHE_ROOT, 'CarDD_release')
COCO_SPLIT = 'train2017'
VLM_MODEL_ID = 'Qwen/Qwen2.5-VL-3B-Instruct'
OUTPUT_DIR = os.path.join(CACHE_ROOT, 'swap_batch_results')

N_TOTAL_IMAGES = 200            # stratified across all 6 real categories
RANDOM_SEED = 2                 # independent of the two earlier scripts' samples
# Cap how many of the (up to 5) remaining labels get tested per image. None =
# test all of them (up to 1,000 swap attempts for 200 images) -- set to e.g. 2
# or 3 to cut runtime if a full run doesn't fit in one Colab session.
MAX_TARGETS_PER_IMAGE = None
EMPTY_CACHE_EVERY = 10
CHECKPOINT_EVERY = 10
LAYER_TOPK = 5


def _ensure_dependencies():
    """Unconditional, not a try/import-first shortcut: a shallow `import transformers`
    check can succeed even when a DEEPER submodule import is broken (e.g. transformers
    newer than the installed huggingface_hub, which raises
    `ImportError: cannot import name 'resolve_revision' from 'transformers.utils'`
    only once something actually pulls in that code path) -- so the old check silently
    skipped reinstalling a broken environment. Always pinning the install here is a few
    extra seconds when everything's already fine, but it is actually reliable."""
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', '-U',
         'transformers>=4.51', 'huggingface_hub', 'qwen-vl-utils', 'accelerate', 'bitsandbytes', 'pandas'],
        check=True,
    )


_ensure_dependencies()

import pandas as pd  # noqa: E402
import qwen_vl_utils  # noqa: E402
import torch  # noqa: E402
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration  # noqa: E402

GREEDY_KWARGS = dict(do_sample=False, temperature=None, top_p=None, top_k=None)


# --------------------------------------------------------------------------- #
# Setup: Drive, CarDD index, model
# --------------------------------------------------------------------------- #
def mount_drive_if_colab():
    try:
        from google.colab import drive  # noqa: PLC0415
        drive.mount('/content/drive')
    except ImportError:
        print('Not running in Colab -- assuming CACHE_ROOT is already reachable locally.')


def load_cardd_index():
    coco_root_candidates = glob.glob(os.path.join(CARDD_DIR, '**', 'CarDD_COCO'), recursive=True)
    if not coco_root_candidates:
        raise FileNotFoundError(f'No CarDD_COCO folder found under {CARDD_DIR}')
    coco_root = coco_root_candidates[0]
    coco_json_path = os.path.join(coco_root, 'annotations', f'instances_{COCO_SPLIT}.json')
    coco_images_dir = os.path.join(coco_root, COCO_SPLIT)

    with open(coco_json_path) as f:
        coco = json.load(f)

    category_names = {c['id']: c['name'] for c in coco['categories']}
    images_by_id = {im['id']: im for im in coco['images']}
    annotations_by_image = {}
    for ann in coco['annotations']:
        annotations_by_image.setdefault(ann['image_id'], []).append(ann)

    print(f'{COCO_SPLIT}: {len(coco["images"])} images, {len(coco["annotations"])} instances')
    return category_names, images_by_id, annotations_by_image, coco_images_dir


def load_model():
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type='nf4',
    )
    processor = AutoProcessor.from_pretrained(VLM_MODEL_ID)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        VLM_MODEL_ID,
        quantization_config=quant_config,
        dtype=torch.bfloat16,
        device_map='cuda',
    )
    model.eval()
    print('Loaded', VLM_MODEL_ID)
    return processor, model


def find_decoder_layers(m):
    candidates = ['model.language_model.layers', 'language_model.model.layers',
                  'language_model.layers', 'model.model.layers', 'model.layers']
    for path in candidates:
        obj = m
        try:
            for attr in path.split('.'):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, torch.nn.ModuleList) and len(obj) > 0:
            print(f'Found decoder layers at `{path}`: {len(obj)} layers')
            return obj
    best_name, best_list = None, None
    for name, module in m.named_modules():
        if isinstance(module, torch.nn.ModuleList) and (best_list is None or len(module) > len(best_list)):
            best_name, best_list = name, module
    if best_list is not None:
        print(f'No known path matched -- falling back to the longest ModuleList: `{best_name}` '
              f'({len(best_list)} modules). VERIFY this is the text decoder.')
        return best_list
    raise RuntimeError('Could not locate the decoder layer stack.')


# --------------------------------------------------------------------------- #
# J-Lens swap machinery -- identical to the two earlier scripts
# --------------------------------------------------------------------------- #
def resolve_target_token(processor, label):
    """Unified resolver for ALL 6 labels: dent/scratch/crack resolve to a
    single token (is_proxy=False); glass shatter/lamp broken/tire flat do
    not, so only the first piece is injected (is_proxy=True) -- same
    approximation as cardd_swap_batch_test_multiword.py, now applied
    uniformly instead of being decided per-script."""
    token_ids = processor.tokenizer.encode(' ' + label, add_special_tokens=False)
    if not token_ids:
        raise ValueError(f'Could not tokenize {label!r}')
    first_piece = processor.tokenizer.decode([token_ids[0]])
    is_proxy = len(token_ids) > 1
    return {'token_id': token_ids[0], 'is_proxy': is_proxy, 'n_pieces': len(token_ids), 'first_piece': first_piece}


def unembed_direction_for_word(lm_head, token_id):
    w = lm_head.weight[token_id].detach().float()
    return w / w.norm()


def apply_swap(tensor, src, tgt):
    s_hat = src.to(device=tensor.device, dtype=tensor.dtype)
    t_hat = tgt.to(device=tensor.device, dtype=tensor.dtype)
    coeff = (tensor * s_hat).sum(dim=-1, keepdim=True)
    return tensor - coeff * s_hat + coeff * t_hat


@contextmanager
def jlens_swap(decoder_layers, lm_head, source_token_id, target_token_id, layers):
    src = unembed_direction_for_word(lm_head, source_token_id)
    tgt = unembed_direction_for_word(lm_head, target_token_id)

    def make_hook(src, tgt):
        def _hook(_module, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            swapped = apply_swap(h, src, tgt)
            return (swapped, *out[1:]) if isinstance(out, tuple) else swapped
        return _hook

    handles = [decoder_layers[layer].register_forward_hook(make_hook(src, tgt)) for layer in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def true_final_topk_and_logits(model, inputs, token_ids_of_interest, top_k=5, position=-1):
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0, position].float()
    topk = logits.topk(top_k)
    token_logits = {tid: logits[tid].item() for tid in token_ids_of_interest}
    return topk, token_logits


def decode_topk(processor, topk):
    return [(processor.tokenizer.decode([tid]), round(val.item(), 3))
            for val, tid in zip(topk.values, topk.indices)]


# --------------------------------------------------------------------------- #
# CarDD sampling -- all 6 categories this time
# --------------------------------------------------------------------------- #
def build_single_category_pool(category_names, annotations_by_image, categories):
    name_to_id = {name: cid for cid, name in category_names.items()}
    wanted_ids = {name_to_id[c] for c in categories if c in name_to_id}
    pool = {c: [] for c in categories}
    for image_id, anns in annotations_by_image.items():
        cat_ids = {a['category_id'] for a in anns}
        if len(cat_ids) == 1:
            (only_id,) = cat_ids
            if only_id in wanted_ids:
                pool[category_names[only_id]].append(image_id)
    for c in categories:
        print(f'  {c}: {len(pool[c])} single-category images available')
    return pool


def stratified_sample(pool_by_category, n_total, seed):
    rng = random.Random(seed)
    categories = list(pool_by_category.keys())
    base = n_total // len(categories)
    remainder = n_total - base * len(categories)
    counts = {c: base + (1 if i < remainder else 0) for i, c in enumerate(categories)}

    sampled = {}
    for c in categories:
        available = pool_by_category[c]
        want = counts[c]
        if len(available) < want:
            print(f'WARNING: only {len(available)} images available for {c!r}, wanted {want} -- using all of them.')
            want = len(available)
        sampled[c] = rng.sample(available, want)
    return sampled


# --------------------------------------------------------------------------- #
# Per-image VQA + swap
# --------------------------------------------------------------------------- #
def ask_vqa(processor, model, image_path, cardd_labels):
    label_list_str = ', '.join(f'"{label}"' for label in cardd_labels)
    question = (
        f'Look at the damage on the car in this image. Choose exactly ONE label from this '
        f'list that best describes it: {label_list_str}. '
        f'Respond with ONLY that exact label, copied verbatim from the list -- no extra words, '
        f'no punctuation, no explanation.'
    )
    messages = [{
        'role': 'user',
        'content': [
            {'type': 'image', 'image': image_path},
            {'type': 'text', 'text': question},
        ],
    }]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = qwen_vl_utils.process_vision_info(messages)
    inputs = processor(text=[chat_text], images=image_inputs, videos=video_inputs,
                        padding=True, return_tensors='pt').to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=16, **GREEDY_KWARGS)
    generated_ids_trimmed = [out[len(inp):] for inp, out in zip(inputs['input_ids'], generated_ids)]
    answer = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)[0].strip()
    matched_label = next((label for label in cardd_labels if label.lower() in answer.lower()), None)
    source_token_id = int(generated_ids_trimmed[0][0])
    return inputs, answer, matched_label, source_token_id


def run_one_swap(processor, model, decoder_layers, lm_head, inputs, swap_layers,
                  source_token_id, target_token_id, cardd_labels):
    with jlens_swap(decoder_layers, lm_head, source_token_id, target_token_id, swap_layers):
        with torch.no_grad():
            swapped_ids = model.generate(**inputs, max_new_tokens=40, **GREEDY_KWARGS)
        swapped_ids_trimmed = [out[len(inp):] for inp, out in zip(inputs['input_ids'], swapped_ids)]
        swapped_answer = processor.batch_decode(
            swapped_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0].strip()
        topk, token_logits = true_final_topk_and_logits(
            model, inputs, [source_token_id, target_token_id], top_k=LAYER_TOPK,
        )
    swapped_matched_label = next((label for label in cardd_labels if label.lower() in swapped_answer.lower()), None)
    return swapped_answer, swapped_matched_label, decode_topk(processor, topk), token_logits


# --------------------------------------------------------------------------- #
# Main batch loop
# --------------------------------------------------------------------------- #
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    detailed_path = os.path.join(OUTPUT_DIR, 'swap_batch_general_detailed.csv')
    summary_json_path = os.path.join(OUTPUT_DIR, 'swap_batch_general_summary.json')
    summary_txt_path = os.path.join(OUTPUT_DIR, 'swap_batch_general_summary.txt')

    # mount_drive_if_colab()
    category_names, images_by_id, annotations_by_image, coco_images_dir = load_cardd_index()
    cardd_labels = sorted(category_names.values())  # all 6

    processor, model = load_model()
    decoder_layers = find_decoder_layers(model)
    lm_head = model.get_output_embeddings()
    n_layers = len(decoder_layers)
    range_lo = int(n_layers * 0.29)
    swap_layers = list(range(range_lo, n_layers))
    print(f'Swap layers (deepest ~71% of {n_layers}, unconditional): {swap_layers}')

    target_info_by_label = {label: resolve_target_token(processor, label) for label in cardd_labels}
    for label, info in target_info_by_label.items():
        tag = 'PROXY (first token only)' if info['is_proxy'] else 'clean single token'
        print(f'  {label!r} -> {tag}: injecting {info["first_piece"]!r} ({info["n_pieces"]} token(s) total)')

    print('Building single-category image pool (all 6 categories)...')
    pool = build_single_category_pool(category_names, annotations_by_image, cardd_labels)
    sampled = stratified_sample(pool, N_TOTAL_IMAGES, RANDOM_SEED)
    total_images = sum(len(v) for v in sampled.values())
    max_targets_per_image = len(cardd_labels) - 1 if MAX_TARGETS_PER_IMAGE is None else MAX_TARGETS_PER_IMAGE
    print(f'Sampled {total_images} images across {cardd_labels} '
          f'({ {c: len(v) for c, v in sampled.items()} })')
    print(f'Up to {max_targets_per_image} target(s) tested per image -> up to '
          f'{total_images * max_targets_per_image} swap attempts total.')

    rng = random.Random(RANDOM_SEED + 1)  # separate stream from the image sampler
    rows = []
    image_count = 0
    t_start = time.time()

    all_image_ids = [(cat, iid) for cat, ids in sampled.items() for iid in ids]

    for ground_truth_category, image_id in all_image_ids:
        image_count += 1
        info = images_by_id[image_id]
        image_path = os.path.join(coco_images_dir, info['file_name'])

        try:
            inputs, default_answer, default_matched_label, source_token_id = ask_vqa(
                processor, model, image_path, cardd_labels,
            )
            source_word = processor.tokenizer.decode([source_token_id])

            # Exclude whatever the MODEL ITSELF said, not the ground truth --
            # if the model's answer didn't cleanly match any of the 6 labels,
            # there's nothing to exclude, so every label is a valid target.
            if default_matched_label is not None:
                target_labels = [c for c in cardd_labels if c != default_matched_label]
            else:
                target_labels = list(cardd_labels)

            if MAX_TARGETS_PER_IMAGE is not None and len(target_labels) > MAX_TARGETS_PER_IMAGE:
                target_labels = rng.sample(target_labels, MAX_TARGETS_PER_IMAGE)

            for target_label in target_labels:
                target_token_id = target_info_by_label[target_label]['token_id']
                target_is_proxy = target_info_by_label[target_label]['is_proxy']
                target_first_word = target_label.split()[0]

                swapped_answer, swapped_matched_label, after_topk, token_logits = run_one_swap(
                    processor, model, decoder_layers, lm_head, inputs, swap_layers,
                    source_token_id, target_token_id, cardd_labels,
                )
                flip_success_full_label = (swapped_matched_label == target_label)
                flip_success_first_word_only = target_first_word.lower() in swapped_answer.lower()
                corrected_to_ground_truth = flip_success_full_label and (target_label == ground_truth_category)

                rows.append({
                    'image_id': image_id,
                    'file_name': info['file_name'],
                    'ground_truth_category': ground_truth_category,
                    'default_answer': default_answer,
                    'default_matched_label': default_matched_label,
                    'default_correct': default_matched_label == ground_truth_category,
                    'source_word_raw_token': source_word,
                    'source_category_excluded_from_targets': default_matched_label,
                    'target_label': target_label,
                    'target_is_proxy': target_is_proxy,
                    'swapped_answer': swapped_answer,
                    'swapped_matched_label': swapped_matched_label,
                    'flip_success_full_label': flip_success_full_label,
                    'flip_success_first_word_only': flip_success_first_word_only,
                    'corrected_to_ground_truth': corrected_to_ground_truth,
                    'source_token_logit_after': token_logits[source_token_id],
                    'target_token_logit_after': token_logits[target_token_id],
                    'true_final_top5_after': after_topk,
                    'error': None,
                })
        except Exception as exc:  # noqa: BLE001
            print(f'  [image {image_id}] FAILED: {exc}')
            rows.append({
                'image_id': image_id,
                'file_name': info.get('file_name'),
                'ground_truth_category': ground_truth_category,
                'error': str(exc),
            })

        if image_count % EMPTY_CACHE_EVERY == 0:
            torch.cuda.empty_cache()
        if image_count % CHECKPOINT_EVERY == 0 or image_count == total_images:
            pd.DataFrame(rows).to_csv(detailed_path, index=False)
            elapsed = time.time() - t_start
            print(f'[{image_count}/{total_images}] checkpointed -> {detailed_path} '
                  f'({elapsed:.0f}s elapsed, {len(rows)} swap rows so far)')

    df = pd.DataFrame(rows)
    df.to_csv(detailed_path, index=False)

    attempts = df[df['error'].isna()] if 'error' in df.columns else df
    n_failed_images = int(df['error'].notna().sum()) if 'error' in df.columns else 0
    attempts_with_source = attempts[attempts['default_matched_label'].notna()] if len(attempts) else attempts
    n_unmatched_baseline = int(len(attempts) - len(attempts_with_source)) if len(attempts) else 0

    summary = {
        'n_images_sampled': total_images,
        'n_images_failed': n_failed_images,
        'n_swap_attempts': int(len(attempts)),
        'n_swap_attempts_excluded_unmatched_baseline': n_unmatched_baseline,
        'overall_success_rate_full_label': float(attempts['flip_success_full_label'].mean()) if len(attempts) else None,
        'overall_success_rate_first_word_only': float(attempts['flip_success_first_word_only'].mean()) if len(attempts) else None,
        'overall_rate_corrected_to_ground_truth': float(attempts['corrected_to_ground_truth'].mean()) if len(attempts) else None,
        'success_rate_full_label_by_source_category': {
            cat: float(g['flip_success_full_label'].mean())
            for cat, g in attempts_with_source.groupby('default_matched_label')
        } if len(attempts_with_source) else {},
        'success_rate_full_label_by_directed_pair': {
            f'{src}->{tgt}': float(g['flip_success_full_label'].mean())
            for (src, tgt), g in attempts_with_source.groupby(['default_matched_label', 'target_label'])
        } if len(attempts_with_source) else {},
        'baseline_accuracy_by_ground_truth_category': {
            cat: float(g['default_correct'].mean())
            for cat, g in attempts.groupby('ground_truth_category')
        } if len(attempts) else {},
        'overall_baseline_accuracy': float(attempts['default_correct'].mean()) if len(attempts) else None,
        'config': {
            'model': VLM_MODEL_ID,
            'n_total_images_requested': N_TOTAL_IMAGES,
            'categories': cardd_labels,
            'random_seed': RANDOM_SEED,
            'coco_split': COCO_SPLIT,
            'swap_layers': swap_layers,
            'max_targets_per_image': MAX_TARGETS_PER_IMAGE,
            'target_resolution': {c: {'is_proxy': v['is_proxy'], 'first_piece': v['first_piece']}
                                   for c, v in target_info_by_label.items()},
        },
    }

    with open(summary_json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    lines = [
        f'Images sampled: {summary["n_images_sampled"]}  (failed to process: {summary["n_images_failed"]})',
        f'Swap attempts: {summary["n_swap_attempts"]}  '
        f'(excluded {summary["n_swap_attempts_excluded_unmatched_baseline"]} rows where the baseline '
        f'answer did not cleanly match any label)',
        '',
        f'Overall baseline (pre-swap) accuracy: {summary["overall_baseline_accuracy"]:.1%}'
        if summary['overall_baseline_accuracy'] is not None else 'n/a',
        '',
        f'Overall swap success rate (full label):   {summary["overall_success_rate_full_label"]:.1%}'
        if summary['overall_success_rate_full_label'] is not None else 'n/a',
        f'Overall swap success rate (first word):   {summary["overall_success_rate_first_word_only"]:.1%}'
        if summary['overall_success_rate_first_word_only'] is not None else 'n/a',
        f'Overall rate swap corrected TO ground truth: {summary["overall_rate_corrected_to_ground_truth"]:.1%}'
        if summary['overall_rate_corrected_to_ground_truth'] is not None else 'n/a',
        '',
        'Success rate (full label) by SOURCE = model\'s own baseline prediction:',
    ]
    for cat, rate in summary['success_rate_full_label_by_source_category'].items():
        lines.append(f'  {cat:>15s}: {rate:.1%}')
    lines.append('')
    lines.append('Success rate (full label) by directed pair (model\'s prediction -> target):')
    for pair, rate in summary['success_rate_full_label_by_directed_pair'].items():
        lines.append(f'  {pair:>35s}: {rate:.1%}')
    lines.append('')
    lines.append('Baseline accuracy by GROUND TRUTH category (for reference):')
    for cat, rate in summary['baseline_accuracy_by_ground_truth_category'].items():
        lines.append(f'  {cat:>15s}: {rate:.1%}')

    summary_text = '\n'.join(lines)
    with open(summary_txt_path, 'w') as f:
        f.write(summary_text)

    print('\n' + '=' * 60)
    print(summary_text)
    print('=' * 60)
    print(f'\nDetailed results: {detailed_path}')
    print(f'Summary (json):   {summary_json_path}')
    print(f'Summary (text):   {summary_txt_path}')


if __name__ == '__main__':
    main()
