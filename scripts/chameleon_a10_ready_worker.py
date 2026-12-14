"""Reuse one verified CPU preparation without changing the frozen GPU pipeline."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import signal
from pathlib import Path
from typing import Any

import chameleon_a10_worker as shared

SHARED_SHA256 = "0925b95e32bf4305c8acec9fad4fbb723c0d09a7c31f7d70c91e7f9cf380dde2"
LABEL_AUDIT_SHA256 = "e43b2cefd607ce0e6655e6deef604c869a3c0425ad87fd74c9f15a6bca623538"
JOIN_FILES = frozenset(
    f"{prefix}-aggregate.{extension}"
    for prefix in ("a8", "a9", "a8-on-a9-cohort", "a8-a9-matched")
    for extension in ("json", "svg")
)


def verify_cpu_manifest(
    manifest: dict[str, Any], reuse: dict[str, Any], cfg: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    expected = {
        "study": shared.STUDY,
        "role": "cpu_preparation",
        "status": "completed",
        "producer_source_sha256": cfg["producer_source_sha256"],
        "config_sha256": cfg["config_sha256"],
        "raw_artifact_downloads_allowed": False,
        "model_inference_performed": False,
        "test_split_used": False,
        "gpu_count": 0,
        "cpu_worker_count": 1,
        "vcpu_count": 16,
        "memory_gib": 32,
        "max_cpu_hours": 2,
        "max_service_units": 0.6,
        "prepared_manifest_sha256": reuse["prepared_manifest_sha256"],
    }
    if (
        any(manifest.get(key) != value for key, value in expected.items())
        or manifest.get("derived_preservation") != reuse["archive"]
        or not manifest.get("lease_id")
    ):
        raise ValueError("CPU preparation is incomplete or its source/input lineage differs")
    files = {row["name"]: row for row in manifest["files"]}
    if len(files) != len(manifest["files"]) or set(files) != JOIN_FILES:
        raise ValueError("all eight verified saved-record aggregate reports are required")
    if any(not 0 < row["bytes"] <= 10 * 1024**2 for row in files.values()):
        raise ValueError("CPU aggregate size differs from the approved limit")
    return files


def verify_publication(
    images: shared.Images, record: dict[str, Any], kind: str, lease_id: str
) -> None:
    meta = images.metadata(record["id"])
    images.verify_metadata(meta, record)
    if (
        meta.get("vlm_study") != shared.STUDY
        or meta.get("vlm_kind") != kind
        or meta.get("vlm_lease_id") != lease_id
    ):
        raise ValueError("CPU publication belongs to a different study, role or lease")


def recover(cfg: dict[str, Any], root: Path, images: shared.Images) -> dict[str, Any]:
    reuse = cfg["cpu_preparation"]
    if shared.remaining(cfg) <= 0:
        raise TimeoutError("preservation cutoff before CPU preparation reuse")
    if not 0 < reuse["manifest"]["bytes"] <= 10 * 1024**2:
        raise ValueError("CPU result manifest exceeds the approved limit")
    directory = root / "reuse"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest_path = directory / "cpu-result-manifest.json"
    images.fetch(reuse["manifest"], manifest_path)
    manifest = dict(json.loads(manifest_path.read_text()))
    files = verify_cpu_manifest(manifest, reuse, cfg)
    verify_publication(images, reuse["manifest"], "cpu-derived-manifest", manifest["lease_id"])
    verify_publication(images, reuse["archive"], "cpu-derived-archive", manifest["lease_id"])
    if cfg.get("label_audit_code") is not None:
        record = cfg["label_audit_code"]
        if record["sha256"] != LABEL_AUDIT_SHA256 or not 0 < record["bytes"] <= 1024**2:
            raise ValueError("the separately tested label-audit code identity differs")
        verify_publication(images, record, "label-audit-code", manifest["lease_id"])
        images.fetch(record, directory / "label-audit.py")
    if reuse["archive"]["bytes"] + shared.RESERVE > shutil.disk_usage(root).free:
        raise OSError("CPU preparation recovery would cross the durable disk reserve")
    archive = directory / "cpu-derived-results.tar.gz"
    images.fetch(reuse["archive"], archive)
    if shared.remaining(cfg) <= 0:
        raise TimeoutError("preservation cutoff before CPU preparation extraction")
    extracted = directory / "extracted"
    shared.safe_extract(archive, extracted)
    source = extracted / "derived"
    if shared.digest(source / "prepared/manifest.json") != reuse["prepared_manifest_sha256"]:
        raise ValueError("CPU prepared manifest bytes differ")
    for name, record in files.items():
        path = source / "saved-record-join" / name
        if (
            not path.is_file()
            or path.stat().st_size != record["bytes"]
            or shared.digest(path) != record["sha256"]
        ):
            raise ValueError("CPU saved-record aggregate bytes differ")
    derived = root / "derived"
    if derived.exists() and any(derived.iterdir()):
        raise ValueError("CPU reuse requires otherwise empty current derived storage")
    derived.mkdir(exist_ok=True, mode=0o700)
    for name in ("prepared", "saved-record-join"):
        shutil.copytree(source / name, derived / name)
    shared.save(
        root / "control/cpu-preparation-reuse.json",
        {
            "manifest": reuse["manifest"],
            "archive": reuse["archive"],
            "prepared_manifest_sha256": reuse["prepared_manifest_sha256"],
            "producer_source_sha256": cfg["producer_source_sha256"],
            "config_sha256": cfg["config_sha256"],
            "aggregate_files": files,
            "old_phase_markers_copied": False,
            "label_audit_code": cfg.get("label_audit_code"),
        },
    )
    return manifest


LABEL_IMPORT = """import copy, importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('verified_label_audit', sys.argv[1])
assert spec and spec.loader
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
"""
LABEL_READINESS = (
    LABEL_IMPORT
    + """def parsed(labels):
    return {'status':'completed','parse_valid':True,'predicted_labels':labels}
conditions = ['natural_j','natural_remainder','matched_remainder','matched_full']
row = {'base_image_id':'train:synthetic-readiness','prompt_id':'closed_v1',
       'focal_class':'lamp broken','true_labels':['lamp broken','scratch'],
       'conditional_eligible':True,'baseline_stratum':'clean_positive_masked_negative',
       'native_stratum':'native_failure',
       'references':{'clean':parsed(['lamp broken','scratch','dent']),
                     'masked':parsed(['scratch','tire flat'])},
       'methods':{c:parsed(['lamp broken','dent','tire flat','glass shatter']) for c in conditions}}
other = copy.deepcopy(row)
other['prompt_id'] = 'closed_v2'
summary, _ = audit.audit_photographs([{'base_image_id':row['base_image_id'],
                                      'prompts':[row,other]}],
                                    reference_policy='synthetic readiness')
tables = [t for t in summary['tables'] if t['class']==t['stratum']=='all']
assert {t['condition'] for t in tables} == set(conditions)
assert all(t['counts']['recovery_with_correct_other_loss']==2 and
           t['counts']['new_neither_label_instances']==2 for t in tables)
assert 'train:synthetic-readiness' not in json.dumps(summary)
"""
)
LABEL_COMPRESSION = """import gzip, hashlib
payload = (json.dumps(result,allow_nan=False,separators=(',',':'))+'\\n').encode()
if len(payload) > 100*1024**2:
    raise ValueError('label aggregate exceeds the 100 MiB uncompressed bound')
private_path = private_dir/'label-audit-aggregate.json'
with private_path.open('xb') as stream:
    stream.write(payload)
public_path = analysis/'label-audit-aggregate.json.gz'
with public_path.open('xb') as stream:
    with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0,compresslevel=6) as packed:
        packed.write(payload)
if public_path.stat().st_size > 10*1024**2:
    public_path.unlink()
    raise ValueError('label aggregate exceeds the 10 MiB compressed bound')
export = {'file':public_path.name,'bytes':public_path.stat().st_size,
          'sha256':hashlib.sha256(public_path.read_bytes()).hexdigest(),
          'uncompressed_bytes':len(payload),'uncompressed_sha256':hashlib.sha256(payload).hexdigest(),
          'compression':'gzip','gzip_mtime':0,'safe_aggregate_only':True}
export_metadata.parent.mkdir(parents=True,exist_ok=True)
with export_metadata.open('x') as stream:
    stream.write(json.dumps(export,sort_keys=True)+'\\n')
"""
LABEL_RESULTS = (
    LABEL_IMPORT
    + """analysis, private_dir = Path(sys.argv[2]), Path(sys.argv[3])
metadata = json.loads(sys.argv[4])
export_metadata = Path(sys.argv[5])
reports, private_rows = {}, []
for prefix in ('a8','a9','a8-on-a9-cohort','a8-a9-matched','remainder'):
    path = analysis / (prefix+'-perphoto-private.jsonl')
    with path.open() as stream:
        photos = [json.loads(line) for line in stream if line.strip()]
    assert len(photos) == (200 if prefix in ('a8','remainder') else 60)
    policy = ('cross-study: A8 baseline shared' if prefix=='a8-a9-matched'
              else 'original own-run clean/masked baselines')
    reports[prefix], enriched = audit.audit_photographs(photos, reference_policy=policy)
    private_rows.extend({'report':prefix,**row} for row in enriched)
private_dir.mkdir(parents=True)
with (private_dir/'label-audit-perphoto-private.jsonl').open('x') as stream:
    for row in private_rows:
        stream.write(json.dumps(row,allow_nan=False)+'\\n')
result = {**metadata,'reports':reports,'model_inference_performed':False,'test_split_used':False,
          'new_conditions':['natural_j','natural_remainder','matched_remainder','matched_full'],
          'measurement_status':'derived from saved predictions; no inference'}
"""
    + LABEL_COMPRESSION
)


def run(cfg: dict[str, Any]) -> None:
    if shared.digest(Path(shared.__file__)) != SHARED_SHA256:
        raise ValueError("the original staged GPU worker differs from its pinned checksum")
    original_pipeline, original_command, original_safe = (
        shared.pipeline,
        shared.command,
        shared.SAFE_FILES,
    )
    cpu_manifest: dict[str, Any] = {}

    def command(
        cfg: dict[str, Any],
        root: Path,
        phase: str,
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
    ) -> None:
        if phase not in ("saved_record_join", "preparation"):
            original_command(cfg, root, phase, argv, cwd=cwd, env=env)
            if cfg.get("label_audit_code") is not None and phase == "source_verification":
                original_command(
                    cfg,
                    root,
                    "label_audit_readiness",
                    [argv[0], "-c", LABEL_READINESS, str(root / "reuse/label-audit.py")],
                    cwd=cwd,
                    env=env,
                )
            if cfg.get("label_audit_code") is not None and phase == "result_analysis":
                analysis = Path(argv[argv.index("--output") + 1])
                if analysis != root / "derived/result-analysis":
                    raise ValueError("the original result-analysis output path changed")
                metadata = {
                    "study": shared.STUDY,
                    "producer_source_sha256": cfg["producer_source_sha256"],
                    "config_sha256": cfg["config_sha256"],
                    "source_label_audit_code": cfg["label_audit_code"],
                    "source_cpu_manifest": cfg["cpu_preparation"]["manifest"],
                }
                original_command(
                    cfg,
                    root,
                    "label_audit_results",
                    [
                        argv[0],
                        "-c",
                        LABEL_RESULTS,
                        str(root / "reuse/label-audit.py"),
                        str(analysis),
                        str(root / "derived/label-audit"),
                        json.dumps(metadata),
                        str(root / "control/label-audit-export.json"),
                    ],
                    cwd=cwd,
                    env=env,
                )
            return
        output = Path(argv[argv.index("--output") + 1])
        expected_output = (
            root / "derived" / ("saved-record-join" if phase == "saved_record_join" else "prepared")
        )
        if output != expected_output:
            raise ValueError("the original GPU pipeline output path changed")
        if phase == "saved_record_join":
            for record in cpu_manifest["files"]:
                path = output / record["name"]
                if (
                    path.stat().st_size != record["bytes"]
                    or shared.digest(path) != record["sha256"]
                ):
                    raise ValueError("copied CPU aggregate changed before reuse")
        else:
            validation = (
                "import sys; from pathlib import Path; "
                "from vlm_jspace.remainder_run import validate_preparation,source_inventory; "
                "from vlm_jspace.artifacts import sha256_file,stable_hash; "
                "p,a,m,c,h,s,k=sys.argv[1:]; "
                "validate_preparation(Path(p),Path(a),Path(m),Path(c)); "
                "assert sha256_file(Path(p)/'manifest.json')==h; "
                "assert stable_hash(source_inventory())==s; assert sha256_file(Path(c))==k"
            )
            original_command(
                cfg,
                root,
                "reused_preparation_verification",
                [
                    argv[0],
                    "-c",
                    validation,
                    str(output),
                    argv[argv.index("--a8-run") + 1],
                    argv[argv.index("--materials") + 1],
                    argv[argv.index("--config") + 1],
                    cfg["cpu_preparation"]["prepared_manifest_sha256"],
                    cfg["producer_source_sha256"],
                    cfg["config_sha256"],
                ],
                cwd=cwd,
                env=env,
            )
        shared.save(
            root / "control" / ("reused-" + phase + ".json"),
            {
                "status": "verified_reuse",
                "source": "completed_cpu_preparation",
                "new_inference_performed": False,
            },
        )
        shared.event(phase, "verified_reuse")

    def pipeline(cfg: dict[str, Any], root: Path, images: shared.Images) -> None:
        seconds = shared.remaining(cfg)
        if seconds <= 0:
            raise TimeoutError("preservation cutoff before CPU preparation reuse")
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            cpu_manifest.update(recover(cfg, root, images))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        original_pipeline(cfg, root, images)

    shared.command, shared.pipeline = command, pipeline
    if cfg.get("label_audit_code") is not None:
        shared.SAFE_FILES = original_safe | {"label-audit-aggregate.json.gz"}
    try:
        shared.run(cfg)
    finally:
        shared.command, shared.pipeline = original_command, original_pipeline
        shared.SAFE_FILES = original_safe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/root/a10-cloud.json"))
    args = parser.parse_args()
    if platform.system() != "Linux":
        raise RuntimeError("private CPU artifacts stay on the approved Chameleon GPU host")
    os.umask(0o077)

    def interrupted(_signal: int, _frame: Any) -> None:
        raise InterruptedError("bounded GPU worker shutdown")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGALRM, interrupted)
    run(dict(json.loads(args.config.read_text())))


if __name__ == "__main__":
    main()
