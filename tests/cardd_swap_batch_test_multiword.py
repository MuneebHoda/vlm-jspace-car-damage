# -*- coding: utf-8 -*-
"""Batch J-Lens swap test on CarDD's THREE MULTI-WORD categories.

Companion to cardd_swap_batch_test.py, which covered the three single-token
categories (dent, scratch, crack). This script covers the remaining three --
"glass shatter", "lamp broken", "tire flat" -- which do NOT tokenize to a
single vocabulary token, so the swap can only ever inject the label's FIRST
token as a proxy for the whole concept (the same single-token constraint
documented throughout qwen_vl_3B_swap_demo.ipynb: Neuronpedia's own swap
formula has no multi-token version either).

This is deliberately an empirical test of how much that approximation costs:
does injecting just the first token's direction still make the model's
SUBSEQUENT autoregressive generation complete the FULL correct multi-word
label, or does it only get partway there? Both a strict metric (the complete
label string appears in the answer) and a loose one (just the first word
does) are recorded so the two can be told apart.

Run in the same Colab runtime that already has the CarDD Drive cache mounted:

    !python cardd_swap_batch_test_multiword.py

Outputs (written under OUTPUT_DIR):
  - swap_batch_multiword_detailed.csv
  - swap_batch_multiword_summary.json
  - swap_batch_multiword_summary.txt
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
CACHE_ROOT = '/content/drive/MyDrive/qwen-sae-colab-cache'
CARDD_DIR = os.path.join(CACHE_ROOT, 'CarDD_release')
COCO_SPLIT = 'train2017'
VLM_MODEL_ID = 'Qwen/Qwen2.5-VL-3B-Instruct'
OUTPUT_DIR = os.path.join(CACHE_ROOT, 'swap_batch_results')

N_PER_CATEGORY = 100  # "各选100个" -- 100 for EACH category, not split across them
CATEGORIES = ['glass shatter', 'lamp broken', 'tire flat']
RANDOM_SEED = 1  # different from the single-token script's seed -- independent sample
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
# Setup: Drive, CarDD index, model -- identical to cardd_swap_batch_test.py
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
# J-Lens swap machinery -- identical to cardd_swap_batch_test.py
# --------------------------------------------------------------------------- #
def resolve_first_token_id(processor, word):
    """Unlike the single-token script's strict resolver, this NEVER raises --
    multi-word labels are expected to split into several tokens. Returns
    (first_token_id, n_pieces, decoded_first_piece) so the caller can log
    exactly what fragment ends up being injected as the swap target."""
    token_ids = processor.tokenizer.encode(word, add_special_tokens=False)
    if not token_ids:
        raise ValueError(f'Could not tokenize {word!r}')
    first_piece = processor.tokenizer.decode([token_ids[0]])
    return token_ids[0], len(token_ids), first_piece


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
# CarDD sampling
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


def sample_n_per_category(pool_by_category, n_per_category, seed):
    rng = random.Random(seed)
    sampled = {}
    for c, available in pool_by_category.items():
        want = n_per_category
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
            # A bit more headroom than the single-token script (max_new_tokens=32)
            # since completing a full two-word label from a one-token injection
            # may need a few extra tokens to catch up.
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
    detailed_path = os.path.join(OUTPUT_DIR, 'swap_batch_multiword_detailed.csv')
    summary_json_path = os.path.join(OUTPUT_DIR, 'swap_batch_multiword_summary.json')
    summary_txt_path = os.path.join(OUTPUT_DIR, 'swap_batch_multiword_summary.txt')

    # mount_drive_if_colab()
    category_names, images_by_id, annotations_by_image, coco_images_dir = load_cardd_index()
    cardd_labels = sorted(category_names.values())

    processor, model = load_model()
    decoder_layers = find_decoder_layers(model)
    lm_head = model.get_output_embeddings()
    n_layers = len(decoder_layers)
    range_lo = int(n_layers * 0.29)
    swap_layers = list(range(range_lo, n_layers))
    print(f'Swap layers (deepest ~71% of {n_layers}, unconditional): {swap_layers}')

    # These labels are multi-word, so they will NOT be single tokens -- only
    # the first piece can be injected. Logged clearly here since it's central
    # to interpreting the results below.
    target_info_by_label = {}
    for label in CATEGORIES:
        token_id, n_pieces, first_piece = resolve_first_token_id(processor, ' ' + label)
        target_info_by_label[label] = {'token_id': token_id, 'n_pieces': n_pieces, 'first_piece': first_piece}
        print(f'  {label!r} -> {n_pieces} tokens; injecting only the first piece: {first_piece!r}')

    print('Building single-category image pool...')
    pool = build_single_category_pool(category_names, annotations_by_image, CATEGORIES)
    sampled = sample_n_per_category(pool, N_PER_CATEGORY, RANDOM_SEED)
    total_images = sum(len(v) for v in sampled.values())
    print(f'Sampled {total_images} images across {CATEGORIES} '
          f'({ {c: len(v) for c, v in sampled.items()} })')

    rows = []
    image_count = 0
    t_start = time.time()

    for ground_truth_category, image_ids in sampled.items():
        target_labels_for_this_category = [c for c in CATEGORIES if c != ground_truth_category]

        for image_id in image_ids:
            image_count += 1
            info = images_by_id[image_id]
            image_path = os.path.join(coco_images_dir, info['file_name'])

            try:
                inputs, default_answer, default_matched_label, source_token_id = ask_vqa(
                    processor, model, image_path, cardd_labels,
                )
                source_word = processor.tokenizer.decode([source_token_id])

                for target_label in target_labels_for_this_category:
                    target_token_id = target_info_by_label[target_label]['token_id']
                    target_first_piece = target_info_by_label[target_label]['first_piece']
                    target_first_word = target_label.split()[0]

                    swapped_answer, swapped_matched_label, after_topk, token_logits = run_one_swap(
                        processor, model, decoder_layers, lm_head, inputs, swap_layers,
                        source_token_id, target_token_id, cardd_labels,
                    )
                    # Strict: the model's generation completed the FULL correct
                    # label on its own, starting from a one-token nudge.
                    flip_success_full_label = (swapped_matched_label == target_label)
                    # Loose: at least the first word of the target shows up --
                    # tells "got partway there" apart from "did nothing at all".
                    flip_success_first_word = target_first_word.lower() in swapped_answer.lower()

                    rows.append({
                        'image_id': image_id,
                        'file_name': info['file_name'],
                        'ground_truth_category': ground_truth_category,
                        'default_answer': default_answer,
                        'default_matched_label': default_matched_label,
                        'default_correct': default_matched_label == ground_truth_category,
                        'source_word_raw_token': source_word,
                        'target_label': target_label,
                        'target_first_piece_injected': target_first_piece,
                        'swapped_answer': swapped_answer,
                        'swapped_matched_label': swapped_matched_label,
                        'flip_success_full_label': flip_success_full_label,
                        'flip_success_first_word_only': flip_success_first_word,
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
                      f'({elapsed:.0f}s elapsed)')

    df = pd.DataFrame(rows)
    df.to_csv(detailed_path, index=False)

    attempts = df[df['error'].isna()] if 'error' in df.columns else df
    n_failed_images = int(df['error'].notna().sum()) if 'error' in df.columns else 0

    summary = {
        'n_images_sampled': total_images,
        'n_images_failed': n_failed_images,
        'n_swap_attempts': int(len(attempts)),
        'overall_success_rate_full_label': float(attempts['flip_success_full_label'].mean()) if len(attempts) else None,
        'overall_success_rate_first_word_only': float(attempts['flip_success_first_word_only'].mean()) if len(attempts) else None,
        'success_rate_full_label_by_source_category': {
            cat: float(g['flip_success_full_label'].mean())
            for cat, g in attempts.groupby('ground_truth_category')
        } if len(attempts) else {},
        'success_rate_first_word_by_source_category': {
            cat: float(g['flip_success_first_word_only'].mean())
            for cat, g in attempts.groupby('ground_truth_category')
        } if len(attempts) else {},
        'success_rate_full_label_by_directed_pair': {
            f'{src}->{tgt}': float(g['flip_success_full_label'].mean())
            for (src, tgt), g in attempts.groupby(['ground_truth_category', 'target_label'])
        } if len(attempts) else {},
        'baseline_accuracy_by_category': {
            cat: float(g['default_correct'].mean())
            for cat, g in attempts.groupby('ground_truth_category')
        } if len(attempts) else {},
        'config': {
            'model': VLM_MODEL_ID,
            'n_per_category_requested': N_PER_CATEGORY,
            'categories': CATEGORIES,
            'random_seed': RANDOM_SEED,
            'coco_split': COCO_SPLIT,
            'swap_layers': swap_layers,
            'target_first_piece_injected': {c: v['first_piece'] for c, v in target_info_by_label.items()},
            'target_n_tokens': {c: v['n_pieces'] for c, v in target_info_by_label.items()},
        },
    }

    with open(summary_json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    lines = [
        f'Images sampled: {summary["n_images_sampled"]}  (failed to process: {summary["n_images_failed"]})',
        f'Swap attempts: {summary["n_swap_attempts"]}',
        '',
        'Injected target fragment per category (first token only):',
    ]
    for c, v in target_info_by_label.items():
        lines.append(f'  {c!r}: {v["n_pieces"]} tokens total, injecting {v["first_piece"]!r}')
    lines.append('')
    ov_full = summary['overall_success_rate_full_label']
    ov_first = summary['overall_success_rate_first_word_only']
    lines.append(f'Overall success rate (full correct label): {ov_full:.1%}' if ov_full is not None else 'n/a')
    lines.append(f'Overall success rate (first word only):    {ov_first:.1%}' if ov_first is not None else 'n/a')
    lines.append('')
    lines.append('Success rate (full label) by source category:')
    for cat, rate in summary['success_rate_full_label_by_source_category'].items():
        lines.append(f'  {cat:>15s}: {rate:.1%}')
    lines.append('')
    lines.append('Success rate (first word only) by source category:')
    for cat, rate in summary['success_rate_first_word_by_source_category'].items():
        lines.append(f'  {cat:>15s}: {rate:.1%}')
    lines.append('')
    lines.append('Success rate (full label) by directed pair (source -> target):')
    for pair, rate in summary['success_rate_full_label_by_directed_pair'].items():
        lines.append(f'  {pair:>35s}: {rate:.1%}')
    lines.append('')
    lines.append('Baseline (pre-swap) accuracy by category:')
    for cat, rate in summary['baseline_accuracy_by_category'].items():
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
