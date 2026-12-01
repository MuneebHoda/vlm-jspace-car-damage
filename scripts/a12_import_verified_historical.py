"""Import checksum-verified October 2 closed captures into a new private A12 workspace."""
import json
import os
import sys
from pathlib import Path

import torch

from vlm_jspace.a12_capture import (
    ROLE_PROMPTS,
    _capture_state,
    _input_fingerprint,
    _read_cell,
    load_plan,
    load_role,
)
from vlm_jspace.artifacts import atomic_write_json, sha256_file, stable_hash
from vlm_jspace.experiments import DECODING, REVISION
from vlm_jspace.followup_sparse import tensor_material_sha256
from vlm_jspace.lens.runner import atomic_torch_save
from vlm_jspace.restoration_sites_run import CellStore
from vlm_jspace.reusable_run import private

archive, plan, output = map(Path, sys.argv[1:])
private(archive, plan, output)
os.umask(0o077)
protocol = load_plan(plan)
backup = archive / 'backup-sha256.json'
receipt = {row['name']: row for row in json.loads(backup.read_text())}


def verified(p):
    p = p.resolve(strict=True)
    row = receipt[p.relative_to(archive.resolve()).as_posix()]
    assert p.stat().st_size == row['size'] and sha256_file(p) == row['sha256']
    return p


runs = dict(train='baseline-20261001T214015Z-e8b2a672',
            validation='baseline-20261001T212817Z-b3557c0e')
indexed = {}
for split, name in runs.items():
    root = archive / name
    manifest = json.loads(verified(root / 'manifest.json').read_text())
    assert manifest['status'] == 'completed' and manifest['resources']['model_revision'] == REVISION
    rows = [json.loads(s) for s in verified(root / 'predictions.jsonl').read_text().splitlines()]
    i = {(r['base_image_id'], r['prompt_id']): r for r in rows}
    assert len(i) == len(rows) == (5560 if split == 'train' else 1620)
    assert all(r['split'] == split for r in rows)
    indexed[split] = i
output.mkdir(mode=0o700)
binding = {'protocol_sha256': stable_hash(protocol)}
atomic_write_json(output / 'protocol.json', binding)
for role in ('train', 'calibration', 'scoring'):
    directory = output / role
    store = CellStore(directory / 'cells')
    groups = load_role(plan, protocol, role)
    digests = []
    for row in groups:
        split = row['split']
        for prompt in ROLE_PROMPTS[role]:
            key = [row['identity'], prompt]
            old = indexed[split][tuple(key)]
            assert old['condition'] == 'original'
            assert old['image_sha256'] == row['source_content_sha256']
            assert set(old['true_labels']) == set(row['labels'])
            assert old['input_fingerprint'] == _input_fingerprint(row, prompt, 'original')
            assert stable_hash(old['decoding_config']) == stable_hash(DECODING)
            root = (archive / runs[split]).resolve()
            source = (root / old['activation_file']).resolve(strict=True)
            assert source.is_relative_to(root)
            compact = torch.load(verified(source), map_location='cpu', weights_only=True)
            identity = (compact['base_image_id'], compact['prompt_id'], compact['condition'])
            assert identity == (*key, 'original')
            assert compact['input_fingerprint'] == old['input_fingerprint']
            vector = _capture_state(compact)

            atomic_torch_save(store.path(key).with_suffix('.pt'), vector)
            store.put(key, old | {'status': 'completed',
                                  'activation_material_sha256': tensor_material_sha256(vector)})
            digests.append(_read_cell(store, row, prompt)[0])
    atomic_write_json(directory / 'manifest.json', binding | {
        'role': role, 'status': 'completed', 'planned_cells': len(digests),
        'completed_cells': len(digests), 'cells_sha256': stable_hash(digests),
        'origin': 'verified historical captures; no new inference',
        'backup_catalog_sha256': sha256_file(backup),
        'source_run': runs[groups[0]['split']],
    })
    print(role, len(digests), flush=True)
