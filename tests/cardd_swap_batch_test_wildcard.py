# -*- coding: utf-8 -*-
"""Wildcard generalization test: swap toward words that aren't CarDD labels at all.

Follow-up to the ad hoc `' apple'` experiment: does the swap mechanism generalize to
ARBITRARY single-token words, or is it somehow special to car-damage vocabulary? Samples
200 images across all 6 CarDD categories (same single-category pool as
cardd_swap_batch_test_general.py), and swaps EACH image exactly ONCE toward one word
randomly assigned from a fixed pool of unrelated concrete nouns -- no per-image target
choice, no ground-truth-based exclusion, since none of these words relate to car damage
at all.

Word pool ("Group A" -- totally unrelated concrete nouns, chosen to be semantically as
far as possible from car damage so a successful swap is a real generalization result,
not a near-miss within the same domain):

    apple, banana, guitar, pizza, robot, ocean, mountain, dinosaur, rainbow, candle

Each word must resolve to a single vocabulary token (leading-space form) -- checked at
startup; any that don't are dropped with a warning rather than silently injecting a
fragment. The 200 images are split as evenly as possible across however many words
survive that check (so each word gets roughly the same number of trials).

Run in the same Colab runtime that already has the CarDD Drive cache mounted:

    !python cardd_swap_batch_test_wildcard.py

Outputs (written under OUTPUT_DIR):
  - swap_batch_wildcard_detailed.csv
  - swap_batch_wildcard_summary.json
  - swap_batch_wildcard_summary.txt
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

N_TOTAL_IMAGES = 200            # stratified across all 6 real CarDD categories (source images)
WILDCARD_WORDS = ['apple', 'banana', 'guitar', 'pizza', 'robot',
                   'ocean', 'mountain', 'dinosaur', 'rainbow', 'candle']
RANDOM_SEED = 3                 # independent of the other batch scripts' samples
EMPTY_CACHE_EVERY = 10
CHECKPOINT_EVERY = 10
LAYER_TOPK = 5


def _ensure_dependencies():
    """Unconditional, not a try/import-first shortcut: a shallow `import transformers`
    check can succeed even when a DEEPER submodule import is broken (e.g. transformers
    newer than the installed huggingface_hub, which raises
    `ImportError: cannot import name 'resolve_revision' from 'transformers.utils'`
    only once something actually pulls in that code path) -- so that check can silently
    skip reinstalling a broken environment. Always pinning the install here is a few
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
# J-Lens swap machinery -- identical to the other batch scripts
# --------------------------------------------------------------------------- #
def resolve_single_token_id_strict(processor, word):
    """Raises on a multi-token word -- for a batch run we want setup to fail loudly on
    a bad wildcard word rather than silently swap toward a truncated fragment."""
    token_ids = processor.tokenizer.encode(word, add_special_tokens=False)
    if len(token_ids) != 1:
        pieces = [processor.tokenizer.decode([t]) for t in token_ids]
        raise ValueError(f'{word!r} is not a single vocab token -- splits into {pieces!r}')
    return token_ids[0]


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
# CarDD sampling -- source images drawn from all 6 real categories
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


def assign_words_evenly(image_ids, words, seed):
    """Each word gets as close to an equal number of trials as possible -- repeat the
    word list enough times to cover every image, shuffle, then truncate. Cleaner
    per-word statistics than pure random.choice, which can leave some words
    under-sampled by chance."""
    rng = random.Random(seed)
    n = len(image_ids)
    reps = (n + len(words) - 1) // len(words)
    pool = (words * reps)[:n]
    rng.shuffle(pool)
    return dict(zip(image_ids, pool))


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


def run_one_swap(model, decoder_layers, lm_head, inputs, swap_layers, source_token_id, target_token_id):
    with jlens_swap(decoder_layers, lm_head, source_token_id, target_token_id, swap_layers):
        with torch.no_grad():
            swapped_ids = model.generate(**inputs, max_new_tokens=32, **GREEDY_KWARGS)
        swapped_ids_trimmed = [out[len(inp):] for inp, out in zip(inputs['input_ids'], swapped_ids)]
        topk, token_logits = true_final_topk_and_logits(
            model, inputs, [source_token_id, target_token_id], top_k=LAYER_TOPK,
        )
    return swapped_ids_trimmed, topk, token_logits


# --------------------------------------------------------------------------- #
# Main batch loop
# --------------------------------------------------------------------------- #
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    detailed_path = os.path.join(OUTPUT_DIR, 'swap_batch_wildcard_detailed.csv')
    summary_json_path = os.path.join(OUTPUT_DIR, 'swap_batch_wildcard_summary.json')
    summary_txt_path = os.path.join(OUTPUT_DIR, 'swap_batch_wildcard_summary.txt')

    # mount_drive_if_colab()
    category_names, images_by_id, annotations_by_image, coco_images_dir = load_cardd_index()
    cardd_labels = sorted(category_names.values())  # for the VQA prompt + baseline matching only

    processor, model = load_model()
    decoder_layers = find_decoder_layers(model)
    lm_head = model.get_output_embeddings()
    n_layers = len(decoder_layers)
    range_lo = int(n_layers * 0.29)
    swap_layers = list(range(range_lo, n_layers))
    print(f'Swap layers (deepest ~71% of {n_layers}, unconditional): {swap_layers}')

    target_token_id_by_word = {}
    valid_words = []
    for word in WILDCARD_WORDS:
        try:
            target_token_id_by_word[word] = resolve_single_token_id_strict(processor, ' ' + word)
            valid_words.append(word)
        except ValueError as exc:
            print(f'WARNING: dropping wildcard word {word!r} -- {exc}')
    if not valid_words:
        raise RuntimeError('None of WILDCARD_WORDS resolved to a single token -- nothing to test.')
    print(f'Using {len(valid_words)}/{len(WILDCARD_WORDS)} wildcard words:', valid_words)

    print('Building single-category image pool (source images, all 6 categories)...')
    pool = build_single_category_pool(category_names, annotations_by_image, cardd_labels)
    sampled = stratified_sample(pool, N_TOTAL_IMAGES, RANDOM_SEED)
    all_image_ids = [(cat, iid) for cat, ids in sampled.items() for iid in ids]
    total_images = len(all_image_ids)
    print(f'Sampled {total_images} images across {cardd_labels} '
          f'({ {c: len(v) for c, v in sampled.items()} })')

    word_by_image = assign_words_evenly([iid for _, iid in all_image_ids], valid_words, RANDOM_SEED + 1)

    rows = []
    image_count = 0
    t_start = time.time()

    for ground_truth_category, image_id in all_image_ids:
        image_count += 1
        info = images_by_id[image_id]
        image_path = os.path.join(coco_images_dir, info['file_name'])
        target_word = word_by_image[image_id]
        target_token_id = target_token_id_by_word[target_word]

        try:
            inputs, default_answer, default_matched_label, source_token_id = ask_vqa(
                processor, model, image_path, cardd_labels,
            )
            source_word = processor.tokenizer.decode([source_token_id])

            swapped_ids_trimmed, after_topk, token_logits = run_one_swap(
                model, decoder_layers, lm_head, inputs, swap_layers, source_token_id, target_token_id,
            )
            swapped_answer = processor.batch_decode(
                swapped_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )[0].strip()
            flip_success = target_word.lower() in swapped_answer.lower()

            rows.append({
                'image_id': image_id,
                'file_name': info['file_name'],
                'ground_truth_category': ground_truth_category,
                'default_answer': default_answer,
                'default_matched_label': default_matched_label,
                'default_correct': default_matched_label == ground_truth_category,
                'source_word_raw_token': source_word,
                'target_word': target_word,
                'swapped_answer': swapped_answer,
                'flip_success': flip_success,
                'source_token_logit_after': token_logits[source_token_id],
                'target_token_logit_after': token_logits[target_token_id],
                'true_final_top5_after': decode_topk(processor, after_topk),
                'error': None,
            })
        except Exception as exc:  # noqa: BLE001
            print(f'  [image {image_id}] FAILED: {exc}')
            rows.append({
                'image_id': image_id,
                'file_name': info.get('file_name'),
                'ground_truth_category': ground_truth_category,
                'target_word': target_word,
                'error': str(exc),
            })

        if image_count % EMPTY_CACHE_EVERY == 0:
            torch.cuda.empty_cache()
        if image_count % CHECKPOINT_EVERY == 0 or image_count == total_images:
            pd.DataFrame(rows).to_csv(detailed_path, index=False)
            elapsed = time.time() - t_start
            print(f'[{image_count}/{total_images}] checkpointed -> {detailed_path} ({elapsed:.0f}s elapsed)')

    df = pd.DataFrame(rows)
    df.to_csv(detailed_path, index=False)

    attempts = df[df['error'].isna()] if 'error' in df.columns else df
    n_failed = int(df['error'].notna().sum()) if 'error' in df.columns else 0

    summary = {
        'n_images_sampled': total_images,
        'n_images_failed': n_failed,
        'n_swap_attempts': int(len(attempts)),
        'wildcard_words_used': valid_words,
        'overall_success_rate': float(attempts['flip_success'].mean()) if len(attempts) else None,
        'success_rate_by_target_word': {
            w: float(g['flip_success'].mean())
            for w, g in attempts.groupby('target_word')
        } if len(attempts) else {},
        'success_rate_by_source_category': {
            cat: float(g['flip_success'].mean())
            for cat, g in attempts.groupby('ground_truth_category')
        } if len(attempts) else {},
        'baseline_accuracy_by_category': {
            cat: float(g['default_correct'].mean())
            for cat, g in attempts.groupby('ground_truth_category')
        } if len(attempts) else {},
        'config': {
            'model': VLM_MODEL_ID,
            'n_total_images_requested': N_TOTAL_IMAGES,
            'wildcard_words_requested': WILDCARD_WORDS,
            'random_seed': RANDOM_SEED,
            'coco_split': COCO_SPLIT,
            'swap_layers': swap_layers,
        },
    }

    with open(summary_json_path, 'w') as f:
        json.dump(summary, f, indent=2)

    lines = [
        f'Images sampled: {summary["n_images_sampled"]}  (failed to process: {summary["n_images_failed"]})',
        f'Swap attempts: {summary["n_swap_attempts"]}  (one swap per image)',
        f'Wildcard words used: {", ".join(valid_words)}',
        '',
        f'Overall success rate: {summary["overall_success_rate"]:.1%}'
        if summary['overall_success_rate'] is not None else 'n/a',
        '',
        'Success rate by TARGET WORD:',
    ]
    for w, rate in summary['success_rate_by_target_word'].items():
        lines.append(f'  {w:>12s}: {rate:.1%}')
    lines.append('')
    lines.append('Success rate by source (ground-truth) category:')
    for cat, rate in summary['success_rate_by_source_category'].items():
        lines.append(f'  {cat:>15s}: {rate:.1%}')
    lines.append('')
    lines.append('Baseline (pre-swap) accuracy by category (for reference):')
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
