"""Verify replayed A12 readouts and publish paired uncertainty without exporting private rows."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


from vlm_jspace.a12_capture import load_plan, load_role
from vlm_jspace.a12_metrics import calibrate
from vlm_jspace.analysis import auc
from vlm_jspace.artifacts import atomic_write_json, sha256_file
from vlm_jspace.followup_probes import average_precision
from vlm_jspace.reusable_run import private

root, out = map(Path, sys.argv[1:])
private(root)
plan = root / 'plan-resumable'
replay = root / 'readouts-private-replay'
historical = root / 'readouts-historical-v2'
protocol = load_plan(plan)
methods = ('probe', 'ordinary', 'jacobian', 'sparse-jspace')
for name in (*methods[1:], 'dictionary', 'definition'):
    assert sha256_file(replay / f'{name}.json') == sha256_file(historical / f'{name}.json'), name
probe = [json.loads(row) for row in (root / 'probe-private-per-image-verified.jsonl').read_text().splitlines()]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
results = {}
for ax, role in zip(axes, ('calibration', 'scoring'), strict=True):
    rows = load_role(plan, protocol, role)
    ids = [r['identity'] for r in rows]
    prows = [r for r in probe if r['role'] == role]
    assert [r['identity'] for r in prows] == ids
    eligible = np.array([r['baseline'] is not None and 'lamp broken' not in r['baseline'] for r in prows])
    y = np.array(['lamp broken' in r['labels'] for r in rows])[eligible]
    groups = [r['photo_group'] for r, keep in zip(rows, eligible, strict=True) if keep]
    assert len(groups) == len(set(groups))
    scores = {'probe': np.array([r['score'] for r in prows])[eligible]}
    for method in methods[1:]:
        data = json.loads((replay / f'{method}-private-scores.json').read_text())[role]
        assert [r['identity'] for r in data] == ids
        scores[method] = np.array([r['score'] for r in data])[eligible]
    def metrics(y, score):
        return np.array([auc(y, score), average_precision(y, score)])
    point = {m: metrics(y, v) for m, v in scores.items()}
    draws = {m: [] for m in methods}
    rng = np.random.default_rng(17)
    for i in rng.integers(0, len(y), size=(2000, len(y))):
        if y[i].all() or not y[i].any():
            continue
        for m, v in scores.items():
            draws[m].append(metrics(y[i], v[i]))
    def interval(v):
        return np.percentile(v, [2.5, 97.5], axis=0).T.tolist()
    results[role] = dict(n=len(y), positives=int(y.sum()), ap_reference=float(y.mean()),
                         completed_draws=len(draws['probe']), methods={})
    for m, v in scores.items():
        ref = (json.loads((root / 'report-historical/report.json').read_text()) if role == 'scoring'
               else json.loads((root / 'lock-historical/lock.json').read_text())['calibration'])
        if m != 'probe':
            ref = json.loads((replay / f'{m}.json').read_text())[role]
        expected = ref['eligible_discrimination']
        np.testing.assert_allclose(point[m], [expected['auroc'], expected['average_precision']], atol=1e-12)
        delta = np.asarray(draws['probe']) - np.asarray(draws[m])
        results[role]['methods'][m] = dict(point=point[m].tolist(), ci95=interval(draws[m]),
                                          probe_minus= (point['probe']-point[m]).tolist(),
                                          probe_minus_ci95=interval(delta))
        _, curve = calibrate(y, v)
        ax.step([0, *[p['recall'] for p in curve]],
                [1, *[p['precision'] for p in curve]], where='pre', label=m)
    ax.axhline(y.mean(), color='gray', linestyle=':')
    ax.set(title=f'{role.title()} · {len(y)} valid omissions', xlabel='Recall', ylabel='Precision', ylim=(0, 1.04))
    ax.legend(fontsize=8)
fig.suptitle('A12 exploratory readouts · previously examined validation photos')
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / 'matched-readout-pr.png', dpi=160)
atomic_write_json(out / 'paired-readout-bootstrap.json', dict(
    method='2000 identical photo-level bootstrap draws per partition, seed 17, percentile 95% intervals',
    metric_order=['auroc', 'average_precision'], partitions=results, test_split_used=False,
))
print(json.dumps(results['scoring']['methods']))
