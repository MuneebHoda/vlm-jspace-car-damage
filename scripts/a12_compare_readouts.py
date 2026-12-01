"""Compare pinned vocabulary proxies and a prespecified sparse coefficient gate."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from jlens.lens import JacobianLens
from transformers import AutoTokenizer

from vlm_jspace.a12_capture import load_plan, load_role, read_captures
from vlm_jspace.a12_metrics import calibrate, eligible_omissions, label_matrix, paired_report
from vlm_jspace.analysis import load_unembedding, production_logits
from vlm_jspace.artifacts import atomic_write_json, sha256_file
from vlm_jspace.concepts import concept_scores, validate_spec
from vlm_jspace.experiments import MODEL_ID, REVISION
from vlm_jspace.followup_sparse import tensor_material_sha256
from vlm_jspace.jspace import build_token_dictionary, eligible_token_ids, nonnegative_gradient_pursuit
from vlm_jspace.reusable_run import private

root, archive, out = map(Path, sys.argv[1:])
private(root, archive, out)
os.umask(0o077)
plan = root / 'plan-resumable'
protocol = load_plan(plan)
out.mkdir(mode=0o700)
torch.set_num_threads(6)
checkpoint = archive / 'lens-fit-20261001T222224Z-c9072f74/lens-100.pt'
assert sha256_file(checkpoint) == '0f4816c45bbe3ee01cc1cc5ffc6744c2de44500f749394643a4db60a8e830ae1'
reference = json.loads(Path('results/h100-followup-2026-10-02/sparse-dictionaries.json').read_text())
reference = reference['jacobian-layer22']
spec = json.loads((archive / 'baseline-20261001T214015Z-e8b2a672/concept-spec.json').read_text())
validate_spec(spec, REVISION)
gain, head, eps, _ = load_unembedding(MODEL_ID, REVISION, 'cpu')
j = JacobianLens.load(str(checkpoint)).jacobians[22]
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
ids = eligible_token_ids(head.shape[0], len(tokenizer), set(tokenizer.all_special_ids))
materials = {key + '_material_sha256': tensor_material_sha256(tensor) for key, tensor in
             [('unembedding', head), ('rms_gain', gain), ('eligible_ids', ids), ('jacobian', j)]}
assert all(reference[k] == v for k, v in materials.items()), materials
# Use the existing TRAIN-frozen lamp alias tokens; never select atoms on validation.
lamps = set(spec['concepts']['lamp broken']['token_ids']) & set(ids.tolist())
assert lamps
atomic_write_json(out / 'definition.json', materials | {'eligible_lamp_ids': sorted(lamps),
                  'sparse_score': 'sum of nonnegative K25 pursuit coefficients on frozen lamp alias IDs'})
roles = {}
for role in ('calibration', 'scoring'):
    rows = load_role(plan, protocol, role)
    features, baseline, _ = read_captures(root / 'historical-import', protocol, role, rows)
    roles[role] = (rows, features, baseline)


def evaluate(name, values):
    a, b = (roles[k] for k in ('calibration', 'scoring'))
    ok = eligible_omissions(a[2]); truth = np.array(['lamp broken' in r['labels'] for r in a[0]])
    threshold, curve = calibrate(truth[ok], values[0][ok])
    def report(role, scores):
        rows, _, baseline = role
        return paired_report(label_matrix([r['labels'] for r in rows]), baseline, scores,
                             [r['photo_group'] for r in rows], threshold)
    result = dict(method=name, threshold=threshold, curve=curve,
                  calibration=report(a, values[0]), scoring=report(b, values[1]))
    atomic_write_json(out / (name + '.json'), result)
    atomic_write_json(out / (name + '-private-scores.json'), {
        role: [{'identity': row['identity'], 'score': float(score)}
               for row, score in zip(inventory[0], scores, strict=True)]
        for (role, inventory), scores in zip(roles.items(), values, strict=True)
    })
    print(name, threshold, result['scoring']['eligible_discrimination'], flush=True)


with torch.inference_mode():
    for name, matrix in [('ordinary', None), ('jacobian', j)]:
        values = []
        for _, x, _ in roles.values():
            values.append(torch.cat([concept_scores(production_logits(z, gain, head, eps, matrix),
                                                    spec)['lamp broken']['score']
                                     for z in x.split(32)]).numpy())
        evaluate(name, values)
    start = time.monotonic()
    dictionary = build_token_dictionary(head, gain, ids, jacobian=j, device='cpu')
    print('CPU dictionary seconds', round(time.monotonic()-start, 1), flush=True)
    digest = tensor_material_sha256(dictionary)
    atomic_write_json(out / 'dictionary.json', materials | dict(dictionary_material_sha256=digest,
                       exact_historical_dictionary=reference['dictionary_material_sha256'] == digest,
                       device='cpu', shape=list(dictionary.shape)))
    values = []
    for role, (_, x, _) in roles.items():
        result = []
        for vec in x:
            fit = nonnegative_gradient_pursuit(vec, dictionary, ids, k=25, scan_chunk_size=len(ids))
            result.append(sum(v for token, v in zip(fit.token_ids, fit.coefficients, strict=True)
                              if token in lamps))
        print(role, len(result), 'sparse scores', flush=True)
        values.append(np.asarray(result, dtype=float))
    evaluate('sparse-jspace', values)
