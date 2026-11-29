"""Summarize the immutable historical A12-relevant aggregate; no private data."""
from hashlib import sha256
from json import dumps, loads
from pathlib import Path

import matplotlib.pyplot as plt

source = Path('results/h100-followup-2026-10-02')
out = Path('results/experiment-a12-offline-preflight')
release = loads((source / 'release-sha256.json').read_text())['files']
names = ('probes-refined-omitted-lamp-comparators.json', 'probes-refined-aggregate-provenance.json',
         'sparse-dictionaries.json', 'archive-verification.json', 'study-provenance.json')
verified = {}
for name in names:
    raw = (source / name).read_bytes()
    digest = sha256(raw).hexdigest()
    assert len(raw) == release[name]['bytes'] and digest == release[name]['sha256'], name
    verified[name] = digest
x = loads((source / names[0]).read_text())
assert x['n_omitted_positive'] + x['n_class_negative'] == x['n_original_images']
prevalence = x['n_omitted_positive'] / x['n_original_images']
assert abs(prevalence - x['ap_prevalence_reference']) < 1e-12
methods = ['probe', 'jacobian', 'ordinary']
labels = ['Supervised probe', 'Jacobian vocabulary proxy', 'Ordinary vocabulary proxy']
metrics = {m: dict(x['methods'][m], ap_minus_prevalence=x['methods'][m]['average_precision'] - prevalence) for m in methods}
pairs = {m: {k: metrics['probe'][k] - metrics[m][k] for k in ('auroc', 'average_precision')} for m in methods[1:]}
(out / 'historical-screen.json').write_text(dumps(dict(
    scope='historical matched aggregate; not independent A12 evaluation', verified_release_digests=verified,
    reference_scores_sha256=x['source_scores_sha256'], n=x['n_original_images'], omitted=x['n_omitted_positive'],
    annotation_negative=x['n_class_negative'], prevalence=prevalence, metrics=metrics,
    same_cohort_point_differences_probe_minus=pairs, paired_intervals=None,
    threshold_and_direct_correction_metrics=None, sparse_score=None,
), indent=2) + '\n')
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True, layout='constrained')
for ax, key, ref, title in zip(axes, ('auroc', 'average_precision'), (.5, prevalence), ('AUROC', 'Average precision'), strict=True):
    values = [metrics[m][key] for m in methods]
    bars = ax.barh(labels, values, color=['#0F2A55', '#0097D6', '#697C86'])
    ax.axvline(ref, color='#F26722', linestyle='--', label='No-skill reference')
    ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set(xlim=(0, 1.12), title=title)
    ax.legend(loc='lower right', fontsize=8)
axes[0].invert_yaxis()
fig.suptitle('Historical matched lamp subset · 112 omitted positives / 671 annotation negatives')
plt.rcParams['svg.hashsalt'] = 'a12-historical-screen'
figure = out / 'historical-gate-comparison.svg'
fig.savefig(figure, metadata={'Date': None})
figure.write_text('\n'.join(line.rstrip() for line in figure.read_text().splitlines()) + '\n')
