"""Build a private, file://-compatible findings demo from saved H100 follow-up evidence."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PIL import Image

from .artifacts import atomic_write_json, redact_sensitive, sha256_file, stable_hash
from .checkpoints import PINNED_QWEN_7B
from .data.cardd import load_cardd_split
from .data.manifest import _inside_git_worktree

FIGURES = ("readability", "sparse-reconstruction", "region-grounding", "restoration")
REGION_CONDITIONS = (
    "clean",
    "target_gray",
    "target_mean",
    "control_gray",
    "control_mean",
    "brightness",
    "blur",
)
RESTORATION_CONDITIONS = (
    "clean",
    "corrupted",
    "no_op",
    "zero",
    "full_clean_state",
    "jspace",
    "ordinary",
    "remainder",
    "wrong_image",
    "random_101",
    "random_202",
    "random_303",
)


def embed_json(value: Any) -> str:
    """Prevent tokenizer/model text from terminating the inert JSON script element."""
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _saved_cells(directory: Path | None, allowed: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    path = directory / "predictions.jsonl" if directory else None
    if path is None or not path.exists():
        return result
    for line in path.read_text().splitlines():
        row = json.loads(line)
        identity, prompt, condition = row["base_image_id"], row["prompt_id"], row["condition"]
        if (
            identity not in allowed
            or not identity.startswith("validation:")
            or row.get("split") != "validation"
        ):
            raise ValueError("demo causal cases must belong to their frozen validation cohort")
        if prompt not in ("closed_v1", "closed_v2") or row.get("cache") is not False:
            raise ValueError("causal demo requires the two closed prompts and cache-free records")
        if row.get("model_revision") != PINNED_QWEN_7B.model_revision:
            raise ValueError("causal demo requires the pinned7B model revision")
        key = f"{prompt}:{condition}"
        image = result.setdefault(identity, {})
        if key in image:
            raise ValueError("duplicate saved causal demo cell")
        safe = {
            field: row[field]
            for field in (
                "condition",
                "prompt_id",
                "status",
                "focal_class",
                "continuations",
                "predicted_labels",
                "parse_success",
                "source_norm",
                "actual_applied_norms",
                "actual_applied_norm_fractions",
                "actual_applied_norm",
                "actual_norm_fraction",
                "norm_matching_eligible",
                "norm_error_fraction",
                "all_forward_norms_eligible",
                "privileged_reference",
                "privileged_wrong_image_donor",
                "clean_lamp_reported",
                "corrupted_lamp_reported",
                "j_token_ids",
                "j_coefficients",
                "j_relative_reconstruction_error",
                "component_plus_remainder_error",
            )
            if field in row
        }
        if "reason" in row:
            safe["reason"] = redact_sensitive(str(row["reason"]))
        image[key] = safe
    return result


def _sparse_cells(directory: Path | None, allowed: set[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    path = directory / "cells.jsonl" if directory else None
    if path is None or not path.exists():
        return result
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if manifest.get("model_revision") != PINNED_QWEN_7B.model_revision:
        raise ValueError("sparse demo requires the pinned7B model revision")
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if not row["base_image_id"].startswith("train:"):
                raise ValueError("sparse inspector must never read test or validation states")
            if row["base_image_id"] not in allowed:
                continue
            if (
                row["prompt_id"] not in ("label_free_v1", "label_free_v2")
                or row["layer"] not in (19, 22, 26)
                or row["k"] not in (5, 10, 25)
                or row["method"] not in ("ordinary", "jacobian")
                or row["position"] != "pre_generation"
            ):
                raise ValueError("sparse inspector received an unfrozen analysis setting")
            key = f"{row['prompt_id']}:{row['method']}:{row['layer']}:{row['k']}"
            image = result.setdefault(row["base_image_id"], {})
            if key in image:
                raise ValueError("duplicate saved sparse demo cell")
            image[key] = {
                field: row[field]
                for field in (
                    "status",
                    "relative_error_l2",
                    "target_component_cosine",
                    "support_size",
                    "token_ids",
                    "decoded_tokens",
                    "coefficients",
                    "positive_damage_token_hits",
                    "positive_damage_token_enrichment",
                    "coefficient_l1",
                )
                if field in row
            }
            if row.get("solver"):
                image[key]["solver_converged"] = row["solver"]["all_corrections_converged"]
            if "error" in row:
                image[key]["reason"] = redact_sensitive(str(row["error"]))
    return result


def _thumbnail(image: Image.Image, destination: Path) -> None:
    resized = image.convert("RGB")
    resized.thumbnail((640, 480), Image.Resampling.LANCZOS)
    resized.save(destination, format="JPEG", quality=85, optimize=True)


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    aggregate = json.loads((args.report / "aggregate.json").read_text())
    if aggregate.get("test_split_used") is not False:
        raise ValueError("demo requires the explicit frozen-test study policy")
    for stage in ("regions", "restoration", "sparse"):
        directory = getattr(args, stage)
        if directory is not None:
            expected = aggregate.get("sources", {}).get(stage, {}).get("manifest_sha256")
            if expected is None or sha256_file(directory / "manifest.json") != expected:
                raise ValueError(f"{stage} demo source differs from the aggregate source manifest")
    protocol = json.loads(args.protocol.read_text())
    if protocol["protocol_sha256"] != stable_hash(
        {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    ):
        raise ValueError("demo requires the intact frozen cohort protocol")
    for stage in ("regions", "restoration"):
        directory = getattr(args, stage)
        if (
            directory is not None
            and json.loads((directory / "manifest.json").read_text()).get("protocol_sha256")
            != protocol["protocol_sha256"]
        ):
            raise ValueError(f"{stage} demo source differs from the supplied frozen protocol")
    region_ids = protocol["cohorts"]["region"]["image_ids"]
    restoration_ids = protocol["cohorts"]["restoration"]["image_ids"]
    sparse_ids = protocol["cohorts"]["development"]["image_ids"][:12]
    regions = _saved_cells(args.regions, set(region_ids))
    restoration = _saved_cells(args.restoration, set(restoration_ids))
    sparse = _sparse_cells(args.sparse, set(sparse_ids))
    payload: dict[str, Any] = {
        "aggregate": aggregate,
        "region_conditions": REGION_CONDITIONS,
        "restoration_conditions": RESTORATION_CONDITIONS,
        "figures": {},
        "regions": [
            {
                "identity": identity,
                "focal_class": protocol["region_focal_classes"][identity],
                "cells": regions.get(identity, {}),
                "images": {},
            }
            for identity in region_ids
        ],
        "restoration": [
            {
                "identity": identity,
                "focal_class": "lamp broken",
                "cells": restoration.get(identity, {}),
                "images": {},
            }
            for identity in restoration_ids
        ],
        "sparse": [
            {"identity": identity, "cells": sparse.get(identity, {}), "images": {}}
            for identity in sparse_ids
        ],
        "private_photos": args.dataset_root is not None,
    }
    assets = args.output / "assets"
    assets.mkdir()
    shutil.copyfile(args.report / "aggregate.json", assets / "aggregate.json")
    for figure in FIGURES:
        for extension in ("png", "svg", "pdf"):
            source = args.report / f"{figure}.{extension}"
            if source.exists():
                shutil.copyfile(source, assets / source.name)
                payload["figures"].setdefault(figure, {})[extension] = "assets/" + source.name
    if args.dataset_root is not None:
        from .experiments import _read_image
        from .followup_regions import make_region_conditions

        manifest = json.loads(args.manifest.read_text())
        records = {row["identity"]: row for row in manifest["images"]}
        if (
            manifest.get("test_policy") == "unfrozen"
            or stable_hash(manifest) != protocol["cohorts"]["region"]["source_manifest_sha256"]
        ):
            raise ValueError("private photographs require the original audited source manifest")
        annotations = {}
        for split in ("train", "validation"):
            annotations.update(
                {
                    image.identity: image
                    for image in load_cardd_split(args.dataset_root, split).images
                }
            )
        for stage in ("regions", "restoration", "sparse"):
            for index, case in enumerate(payload[stage]):
                identity = case["identity"]
                record = records[identity]
                expected_split = "train" if stage == "sparse" else "validation"
                if record["split"] != expected_split or not record["eligible"]:
                    raise ValueError("demo cannot open test or ineligible photographs")
                if shutil.disk_usage(args.output).free < 2 * 1024**3 + 16 * 1024**2:
                    raise ValueError("private demo reached the2GiB disk reserve")
                image = _read_image(args.dataset_root, record)
                variants: Mapping[str, Image.Image | None]
                metadata: dict[str, Any]
                if stage == "sparse":
                    variants = {"clean": image}
                    metadata = {}
                else:
                    variants, metadata = make_region_conditions(
                        image, annotations[identity], case["focal_class"]
                    )
                conditions = (
                    ("clean", "target_gray", "control_gray")
                    if stage == "regions"
                    else ("clean", "target_gray")
                    if stage == "restoration"
                    else ("clean",)
                )
                for condition in conditions:
                    variant = variants[condition]
                    if variant is None:
                        continue
                    name = f"{stage}-{index:04d}-{condition}.jpg"
                    _thumbnail(variant, assets / name)
                    case["images"][condition] = "assets/" + name
                case["annotation_labels"] = record["labels"]
                case["mask_metadata"] = {
                    field: metadata[field]
                    for field in (
                        "target_mask_fraction",
                        "target_mask_area_pixels",
                        "control_matched",
                        "control_annotation_overlap_pixels",
                        "geometry_failure",
                        "control_geometry_failure",
                    )
                    if field in metadata
                }
    return payload


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CarDD · From damage readouts to causal evidence</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2016%2016'%3E%3Crect%20width='16'%20height='16'%20rx='4'%20fill='%23102e3c'/%3E%3C/svg%3E">
<style>
:root{color-scheme:light;--ink:#142c39;--muted:#526675;--line:#d5e0e5;--blue:#006e8a;--pale:#edf5f7;--orange:#925212}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,-apple-system,sans-serif;color:var(--ink);background:#f5f8fa}
a{color:var(--blue)}button,select{font:inherit}button,a,select{touch-action:manipulation}button:focus-visible,a:focus-visible,select:focus-visible{outline:3px solid #eead45;outline-offset:3px}
header{background:#102e3c;color:white;padding:32px max(24px,calc((100vw - 1240px)/2));border-bottom:5px solid #34a3ba}header p{color:#c6dce4;margin:10px 0 0;max-width:850px}
h1{font-size:clamp(26px,3.1vw,40px);line-height:1.18;margin:10px 0 0;letter-spacing:-.025em}h2{font-size:25px;line-height:1.25;margin:0 0 10px}h3{font-size:18px;margin:0 0 12px}
.eyebrow{font-size:12px;font-weight:750;letter-spacing:.15em;text-transform:uppercase;color:#6cd0e0}.pill{display:inline-block;border:1px solid var(--line);border-radius:30px;padding:3px 10px;font-size:12px;font-weight:650;background:white;color:var(--muted)}
main{max-width:1288px;padding:24px;margin:auto}.notice{padding:14px 18px;background:#fff4df;border:1px solid #edcb8c;border-radius:12px;color:#70460b;font-size:14px}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:22px 0}.metric,.panel{background:white;border:1px solid var(--line);border-radius:14px;padding:20px}.metric b{display:block;font-size:27px;line-height:1.2;margin:4px 0}.metric span,.subtle{font-size:13px;color:var(--muted)}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin-bottom:22px;overflow:auto}.tabs button{border:0;background:transparent;padding:14px 18px;white-space:nowrap;color:var(--muted);font-weight:650;cursor:pointer;border-bottom:3px solid transparent}.tabs button[aria-selected=true]{border-color:var(--blue);color:var(--blue);background:white;border-radius:8px 8px 0 0}
[hidden]{display:none!important}.panel{margin-bottom:18px}.intro{display:flex;gap:20px;justify-content:space-between;align-items:flex-start}.intro p{margin:0;max-width:840px;color:var(--muted)}.chart{width:100%;display:block;background:white;border-radius:8px}.downloads{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;margin-top:10px}.controls{display:flex;gap:15px;flex-wrap:wrap;margin:18px 0}.controls label{display:flex;flex-direction:column;gap:5px;font-size:13px;font-weight:650}select{border:1px solid #acbdc7;border-radius:8px;min-height:42px;padding:8px 12px;color:var(--ink);background:white;max-width:100%}
.photos{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:16px 0}.photos.two{grid-template-columns:repeat(2,1fr)}figure{margin:0;background:var(--pale);border:1px solid var(--line);border-radius:10px;overflow:hidden}figure img{display:block;width:100%;height:250px;object-fit:contain;background:#e6eef2}figcaption{padding:10px 12px;font-size:13px;font-weight:650}.empty-photo{height:250px;display:flex;align-items:center;justify-content:center;text-align:center;padding:24px;color:var(--muted);font-size:14px}
.table-scroll{overflow:auto;max-height:660px;border:1px solid var(--line);border-radius:9px}table{width:100%;border-collapse:collapse;font-size:13px;text-align:left}th{position:sticky;top:0;background:#edf4f7;color:var(--ink);font-weight:700;white-space:nowrap;z-index:1}th,td{padding:11px 12px;border-bottom:1px solid #e3eaee;vertical-align:top}tbody tr:last-child td{border-bottom:0}td.num{font-variant-numeric:tabular-nums;white-space:nowrap}tbody tr[data-eligible=false]{color:#806550;background:#fff9ee}code,.token{font:13px ui-monospace,SFMono-Regular,Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere}.case-note{background:var(--pale);border-radius:9px;padding:12px 14px;font-size:14px;margin:12px 0}.legend{font-size:13px;color:var(--muted);margin:12px 0}.stats-line{display:flex;gap:20px;flex-wrap:wrap;color:var(--muted);font-size:14px;margin:16px 0}.stats-line b{color:var(--ink)}details{border-top:1px solid var(--line);padding-top:14px;margin-top:16px;font-size:13px;color:var(--muted)}summary{cursor:pointer;font-weight:650;color:var(--ink)}.wide-note{margin-bottom:18px}.result-good{color:#007156}.result-null{color:var(--orange)}
@media(max-width:760px){main{padding:16px}.metrics{grid-template-columns:repeat(2,1fr)}.metric{padding:14px}.photos,.photos.two{grid-template-columns:1fr}.intro{display:block}.controls label{width:100%}.tabs button{padding:12px}.panel{padding:16px}header{padding:25px 20px}}
</style></head><body>
<header><div class="eyebrow">Qwen2.5-VL-7B · Real CarDD · H100 follow-up</div><h1>From damage readouts<br>to causal evidence</h1><p>Does the model retain visually grounded damage information it fails to report—and does its J-Space component help determine the answer?</p></header>
<main><div class="notice" id="global-notice">Saved experimental evidence. Validation is exploratory; the 374 test images remain frozen. Clean-reference restoration uses privileged information.</div>
<div class="metrics" id="metrics"></div>
<nav class="tabs" role="tablist" aria-label="Experiment findings">
<button role="tab" id="tab-readability" aria-controls="readability" aria-selected="true" tabindex="0">1 · Readability</button>
<button role="tab" id="tab-sparse" aria-controls="sparse" aria-selected="false" tabindex="-1">2 · Sparse structure</button>
<button role="tab" id="tab-region" aria-controls="region" aria-selected="false" tabindex="-1">3 · Region grounding</button>
<button role="tab" id="tab-restoration" aria-controls="restoration" aria-selected="false" tabindex="-1">4 · Restoration</button></nav>
<section id="readability" role="tabpanel" aria-labelledby="tab-readability">
<div class="panel intro"><div><h2>Is damage readable when the answer omits it?</h2><p>Train-only linear probes inspect image-pooled and pre-generation states. Closed-set omission measurements use answers from the exact captured inputs. Label-free probes are fitted separately.</p></div><span class="pill">Readability ≠ causal use</span></div>
<div class="panel" id="figure-readability"></div>
<div class="panel"><h3>Readability, omitted labels and blank controls</h3><div class="controls"><label>Prompt family<select id="probe-family"><option value="closed_set">Closed-set: exact answer linkage</option><option value="label_free">Label-free: no stored generated answer</option></select></label><label>Position<select id="probe-position"><option value="image_pooled">Image pooled</option><option value="pre_generation">Pre-generation</option></select></label><label>Damage category<select id="probe-class"></select></label></div><div class="case-note" id="probe-cohorts"></div><div class="table-scroll" id="probe-table"></div><p class="legend">Omitted-label AUROC compares omitted positive cases with negative cases. Negative cases are other CarDD images without this class annotation; they are not verified undamaged. Blank captures measure content sensitivity using original reference labels; blank images are out of distribution. Permuted-label controls preserve original-image grouping.</p></div>
</section>
<section id="sparse" role="tabpanel" aria-labelledby="tab-sparse" hidden>
<div class="panel intro"><div><h2>What does an actual sparse decomposition contain?</h2><p>J100 and ordinary dictionaries use the same full eligible vocabulary and unit-row normalization. Curves summarize the admitted train cohort; the inspector shows the first 12 images in its frozen ordering. Enrichment counts the frozen English category tokens; it does not test every multilingual or general damage word.</p></div><span class="pill">Greedy heuristic</span></div>
<div class="panel" id="figure-sparse-reconstruction"></div>
<div class="panel"><h3>Saved token-direction support</h3><div class="controls"><label>Frozen train example<select id="sparse-case"></select></label><label>Label-free prompt<select id="sparse-prompt"><option value="label_free_v1">Prompt 1</option><option value="label_free_v2">Prompt 2</option></select></label><label>Dictionary<select id="sparse-method"><option value="jacobian">J100</option><option value="ordinary">Ordinary</option></select></label><label>Layer<select id="sparse-layer"><option>19</option><option selected>22</option><option>26</option></select></label><label>Sparsity k<select id="sparse-k"><option>5</option><option>10</option><option selected>25</option></select></label></div><div id="sparse-info" class="case-note"></div><div id="sparse-photo" class="photos two"></div><div class="table-scroll" id="sparse-table"></div><p class="legend">These are selected tokenizer pieces and coefficients, not verified damage concepts. Nonspecial code/tool pieces remain eligible. Pairwise coherence is geometric; the remainder is not guaranteed orthogonal or outside J-Space.</p></div>
</section>
<section id="region" role="tabpanel" aria-labelledby="tab-region" hidden>
<div class="panel intro"><div><h2>Does the damaged region supply evidence?</h2><p>Gray and image-mean fills hide real annotation polygons. Matched controls translate the exact mask away from every annotated damage region. Brightness and blur provide additional sensitivity checks.</p></div><span class="pill">Matched region controls</span></div>
<div class="panel" id="region-geometry" hidden><h3>What the matched comparison covers</h3><p id="region-geometry-note"></p><div class="table-scroll" id="region-geometry-table"></div><p class="legend">Primary effects apply to cases with feasible matched controls and complete prompt/fill pairs. Large damage regions often have no equal-shape annotation-negative location. Target masks can also overlap other annotated damage.</p></div>
<div class="panel" id="figure-region-grounding"></div>
<div class="panel"><h3>Frozen region cases</h3><div class="controls"><label>Validation example<select id="region-case"></select></label><label>Closed-set prompt<select id="region-prompt"><option value="closed_v1">Prompt 1</option><option value="closed_v2">Prompt 2</option></select></label></div><div id="region-info" class="case-note"></div><div id="region-photos" class="photos"></div><div class="table-scroll" id="region-table"></div><p class="legend">Thumbnails show clean, gray target occlusion and gray control occlusion. Likelihood rows include both fills, brightness and blur. LL scores a fixed single-label JSON continuation, not a calibrated label probability or the total probability of every multilabel answer containing that label. Occlusion tests evidence sensitivity; unchanged accuracy is not its target. Annotation-negative locations are not verified damage-free.</p></div>
</section>
<section id="restoration" role="tabpanel" aria-labelledby="tab-restoration" hidden>
<div class="panel intro"><div><h2>Can clean-reference patches restore the lamp signal?</h2><p>Clean minus lamp-occluded states are decomposed at layer 22/pre-generation. Component and control edits use the same corrupted input, a 2% norm cap and strict 1% matching in actual BF16 arithmetic.</p></div><span class="pill">Privileged clean reference</span></div>
<div class="panel" id="figure-restoration"></div>
<div class="panel"><h3>All 120 frozen lamp-positive cases</h3><div class="controls"><label>Validation example<select id="restore-case"></select></label><label>Closed-set prompt<select id="restore-prompt"><option value="closed_v1">Prompt 1</option><option value="closed_v2">Prompt 2</option></select></label></div><div id="restore-info" class="case-note"></div><div id="restore-photos" class="photos two"></div><div class="table-scroll" id="restore-table"></div><p class="legend">The full clean-state patch is an uncapped privileged reference. J100, ordinary, remainder, wrong-image and random arms are bounded controls. Wrong-image patches also use a privileged donor reference. Random effects are averaged across the three seeds within each image. LL scores the fixed lamp-only JSON continuation, not calibrated lamp probability or all multilabel answers containing lamp damage. This is an oracle restoration experiment, not autonomous repair.</p></div>
</section>
<div class="panel wide-note"><h3>Four predeclared comparisons</h3><div class="table-scroll" id="primary-table"></div><p class="legend">2,000 original-image bootstrap resamples, seed 17. Prompts and fills or random seeds are averaged within image. Holm correction keeps the four-comparison family, including unavailable contrasts. All validation findings remain exploratory.</p><div class="downloads"><a href="assets/aggregate.json" download="cardd-followup-aggregate.json">Download aggregate evidence JSON</a></div><details><summary>Evidence, interpretation and privacy</summary><div id="provenance"></div><p>Private licensed photographs stay in this local demo folder. Download buttons export aggregate figures and metrics only. Missing, failed and norm-ineligible rows remain visible; no live model runs or invented measurements are shown.</p></details></div>
</main><script type="application/json" id="evidence">__DATA__</script><script>
"use strict";
const DATA=JSON.parse(document.getElementById("evidence").textContent), A=DATA.aggregate;
const $=id=>document.getElementById(id), fmt=(n,d=3)=>typeof n==="number"&&Number.isFinite(n)?n.toFixed(d):"—";
const labels=["dent","scratch","crack","glass shatter","lamp broken","tire flat"];
function node(tag,text,className){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(className)e.className=className;return e;}
function option(select,value,text){const e=node("option",text);e.value=value;select.append(e);}
function table(target,headers,rows){const t=node("table"),head=node("thead"),tr=node("tr");headers.forEach(h=>{const c=node("th",h);c.scope="col";tr.append(c);});head.append(tr);t.append(head);const body=node("tbody");rows.forEach(item=>{const r=node("tr");if(item.eligible===false)r.dataset.eligible="false";item.cells.forEach((v,i)=>{const c=node("td",v===null||v===undefined?"—":String(v));if(i>0)c.className="num";r.append(c);});body.append(r);});if(!rows.length){const r=node("tr"),c=node("td","No saved measurements available for this setting.");c.colSpan=headers.length;r.append(c);body.append(r);}t.append(body);$(target).replaceChildren(t);}
function status(row){if(!row)return"Not measured";if(row.status!=="completed")return row.status+(row.reason?" · "+row.reason:"");if(row.norm_matching_eligible===false||row.all_forward_norms_eligible===false)return"Ineligible norm";return"Measured";}
function eligible(row){return row&&row.status==="completed"&&row.norm_matching_eligible!==false&&row.all_forward_norms_eligible!==false;}
function reported(row){return !row?"—":row.parse_success===false?"Invalid structured answer":row.predicted_labels?.length?row.predicted_labels.join(", "):row.parse_success?"No labels":"—";}
function ll(row,label){return row?.continuations?.[label]?.log_likelihood??null;}
function delta(n,b){return typeof n==="number"&&typeof b==="number"?fmt(n-b):"—";}
function photo(container,caseData,key,title){const f=node("figure"),path=caseData.images[key];if(path){const img=node("img");img.src=path;img.alt=title+" for "+caseData.identity;img.loading="lazy";f.append(img);}else f.append(node("div",DATA.private_photos?"No matched photograph available":"Photographs were not included in this demo","empty-photo"));f.append(node("figcaption",title));container.append(f);}
function setupCases(id,cases){cases.forEach((c,i)=>option($(id),String(i),`${i+1} / ${cases.length} · ${c.identity}${c.focal_class?" · "+c.focal_class:""}`));if(!cases.length)option($(id),"0","No frozen cases available");}
function metric(title,value,detail){const card=node("div",undefined,"metric");card.append(node("span",title),node("b",value),node("span",detail));$("metrics").append(card);}
const p=A.probes||{},s=A.sparse||{},g=A.regions||{},r=A.restoration||{};
metric("Readability settings",`${p.completed_settings??0} / ${p.planned_settings??32}`,A.sources?.probes?.status??"Unavailable");
metric("Sparse result cells",`${s.completed_cells??0} / ${s.expected_cells??4320}`,`${s.selected_images??120} train images · ${s.failed_cells??0} failures`);
metric("Region primary pairs",`${g.primary?.n_images??0} / ${g.planned_images??240}`,`${g.recorded_images??0} images with recorded cells`);
metric("Restoration primary pairs",`${r.primary?.jspace_minus_random_mean?.n_images??0} / ${r.planned_images??120}`,"J100 vs within-image random mean");
const geometry=g.mask_geometry;if(geometry?.recorded_images){$("region-geometry").hidden=false;const percent=group=>typeof group?.target_mask_fraction?.mean==="number"?fmt(group.target_mask_fraction.mean*100,1)+"%":"—";$("region-geometry-note").textContent=`Matched controls: ${geometry.matched.n_images} / ${geometry.recorded_images} recorded images. Average target area: ${percent(geometry.matched)} for matched cases, ${percent(geometry.unmatched)} for unmatched cases.`;table("region-geometry-table",["Focal category","Matched images","Unmatched images"],labels.map(label=>({cells:[label,geometry.matched.focal_class_counts?.[label]??0,geometry.unmatched.focal_class_counts?.[label]??0]})));}
if(["probes","sparse","regions","restoration"].some(stage=>A.sources?.[stage]?.status!=="completed"))$("global-notice").append(document.createTextNode(" Some stages are partial or unavailable; coverage and exclusions are retained."));
Object.entries(DATA.figures).forEach(([name,formats])=>{const box=$("figure-"+name);if(!box)return;if(formats.png){const img=node("img");img.src=formats.png;img.alt=name.replaceAll("-"," ")+" aggregate research figure";img.className="chart";box.append(img);}const links=node("div",undefined,"downloads");["png","svg","pdf"].forEach(ext=>{if(formats[ext]){const a=node("a","Download "+ext.toUpperCase());a.href=formats[ext];a.download=name+"."+ext;links.append(a);}});box.append(links);});
const FIGURE_IDS=["readability","sparse-reconstruction","region-grounding","restoration"];
FIGURE_IDS.forEach(name=>{if(!DATA.figures[name])$("figure-"+name).append(node("p","Aggregate figure not available in this saved package.","subtle"));});
const tabs=[...document.querySelectorAll('[role="tab"]')];function activate(tab,focus=false){tabs.forEach(button=>{const selected=button===tab;button.setAttribute("aria-selected",String(selected));button.tabIndex=selected?0:-1;$(button.getAttribute("aria-controls")).hidden=!selected;});if(focus)tab.focus();}
tabs.forEach((tab,i)=>{tab.addEventListener("click",()=>activate(tab));tab.addEventListener("keydown",event=>{let index=i;if(event.key==="ArrowRight")index=(i+1)%tabs.length;else if(event.key==="ArrowLeft")index=(i+tabs.length-1)%tabs.length;else if(event.key==="Home")index=0;else if(event.key==="End")index=tabs.length-1;else return;event.preventDefault();activate(tabs[index],true);});});
labels.forEach(label=>option($("probe-class"),label,label));$("probe-class").value="lamp broken";$("probe-position").value="pre_generation";
function probes(){const family=$("probe-family").value,position=$("probe-position").value,label=$("probe-class").value;const rows=(p.groups||[]).filter(row=>row.family===family&&row.position===position&&row.class_name===label).sort((a,b)=>a.layer-b.layer||a.prompt_id.localeCompare(b.prompt_id));const cohorts=[...new Map(rows.map(row=>[row.prompt_id,row])).values()];$("probe-cohorts").textContent=cohorts.map(row=>`${row.prompt_id}: ${row.probe.n_positive} / ${row.probe.n} annotated positives`+(row.omitted_analysis?`; ${row.omitted_analysis.n_positive} omitted positives versus ${row.omitted_analysis.n-row.omitted_analysis.n_positive} class-negative images.`:"; no label-free generated answers stored.")).join(" ");table("probe-table",["Layer / prompt","Probe AUROC","AP","Permuted AUROC","Ordinary AUROC","J100 AUROC","Omitted AUROC","Blank AUROC","Positive blank score Δ"],rows.map(row=>({cells:[`L${row.layer} · ${row.prompt_id}`,fmt(row.probe.auroc),fmt(row.probe.average_precision),fmt(row.permuted_label_control.auroc),fmt(row.readout_comparators?.ordinary?.auroc),fmt(row.readout_comparators?.jacobian?.auroc),fmt(row.omitted_analysis?.auroc),fmt(row.blank?.original_reference_classification?.auroc),fmt(row.blank?.positive_paired_score_change)]})));}
function sparse(){const c=DATA.sparse[Number($("sparse-case").value)];if(!c)return;const key=`${$("sparse-prompt").value}:${$("sparse-method").value}:${$("sparse-layer").value}:${$("sparse-k").value}`,row=c.cells[key];$("sparse-info").textContent=`${status(row)} · relative L2 error ${fmt(row?.relative_error_l2)} · target/component cosine ${fmt(row?.target_component_cosine)} · NNLS corrections ${row?.solver_converged===true?"converged":row?.solver_converged===false?"included capped corrections":"not recorded"}`;$("sparse-photo").replaceChildren();photo($("sparse-photo"),c,"clean","Original train photograph");const rows=(row?.token_ids||[]).map((token,i)=>({cells:[token,row.decoded_tokens?.[i]??"Not stored",fmt(row.coefficients?.[i],5)]}));table("sparse-table",["Token ID","Decoded tokenizer piece","Nonnegative coefficient"],rows);}
function region(){const c=DATA.regions[Number($("region-case").value)];if(!c)return;const prompt=$("region-prompt").value,baseline=c.cells[prompt+":clean"],meta=c.mask_metadata||{};$("region-info").textContent=`Focal class: ${c.focal_class} · target polygon mask ${typeof meta.target_mask_fraction==="number"?fmt(meta.target_mask_fraction*100,2)+"% of image":"geometry not included"} · matched control ${meta.control_matched===true?"zero annotation overlap":meta.control_matched===false?"unmatched":"not included"}. All frozen cases remain selectable.`;$("region-photos").replaceChildren();photo($("region-photos"),c,"clean","Clean");photo($("region-photos"),c,"target_gray","Annotated target hidden · gray");photo($("region-photos"),c,"control_gray","Matched annotation-negative control · gray");table("region-table",["Condition","Status","Focal continuation LL","Change from clean","Generated labels"],DATA.region_conditions.map(condition=>{const row=c.cells[prompt+":"+condition];return{eligible:eligible(row),cells:[condition,status(row),fmt(ll(row,c.focal_class)),delta(ll(row,c.focal_class),ll(baseline,c.focal_class)),reported(row)]};}));}
function restore(){const c=DATA.restoration[Number($("restore-case").value)];if(!c)return;const prompt=$("restore-prompt").value,clean=c.cells[prompt+":clean"],baseline=c.cells[prompt+":corrupted"];const recognition=clean?.parse_success===false?"invalid structured answer":clean?clean.predicted_labels?.includes("lamp broken")?"reported":"omitted":"not measured";$("restore-info").textContent=`Clean lamp label in this prompt: ${recognition}. Clean reference supplies privileged information; all 12 arms and their exclusions are shown.`;$("restore-photos").replaceChildren();photo($("restore-photos"),c,"clean","Clean reference · privileged information");photo($("restore-photos"),c,"target_gray","Lamp polygons hidden · same corrupted input for patches");table("restore-table",["Arm","Status / eligibility","Lamp continuation LL","Change from corrupted","Generated labels","Max actual edit / source norm"],DATA.restoration_conditions.map(arm=>{const row=c.cells[prompt+":"+arm];const norms=row?.actual_applied_norms||[],fractions=row?.actual_applied_norm_fractions||[];const fraction=fractions.length?Math.max(...fractions):typeof row?.actual_norm_fraction==="number"?row.actual_norm_fraction:norms.length&&row?.source_norm?Math.max(...norms)/row.source_norm:null;return{eligible:eligible(row),cells:[arm+(arm==="full_clean_state"?" · privileged reference":arm==="wrong_image"?" · privileged donor":""),status(row),fmt(ll(row,"lamp broken")),delta(ll(row,"lamp broken"),ll(baseline,"lamp broken")),reported(row),typeof fraction==="number"?fmt(fraction*100,3)+"%":"—"]};}));}
setupCases("region-case",DATA.regions);setupCases("restore-case",DATA.restoration);setupCases("sparse-case",DATA.sparse);
[["probe-family","probe-position","probe-class"], ["sparse-case","sparse-prompt","sparse-method","sparse-layer","sparse-k"],["region-case","region-prompt"],["restore-case","restore-prompt"]].forEach((ids,i)=>ids.forEach(id=>$(id).addEventListener("change",[probes,sparse,region,restore][i])));
table("primary-table",["Predeclared contrast","Image pairs","Mean effect","95% bootstrap CI","Holm p","Interpretation"],(A.primary_contrasts||[]).map(row=>({cells:[row.contrast,row.n_images,fmt(row.mean),row.ci95?row.ci95.map(value=>fmt(value)).join(" to "):"Unavailable",fmt(row.holm_p_value,4),row.holm_reject_at_0_05===true?"Difference detected · exploratory":row.holm_reject_at_0_05===false?"No corrected difference detected":"Unavailable"]})));
const provenance=$("provenance");provenance.append(node("p","Pinned model revision: "+(A.model_revision??"Not recorded")),node("p","Configuration SHA256: "+(A.configuration_sha256??"Not recorded")));(A.disclosures||[]).forEach(text=>provenance.append(node("p",text)));Object.entries(A.sources||{}).forEach(([stage,source])=>provenance.append(node("p",`${stage}: ${source.status} · manifest SHA256 ${source.manifest_sha256}`)));
probes();sparse();region();restore();
</script></body></html>"""  # noqa: E501


def build_html(payload: Mapping[str, Any]) -> str:
    return HTML.replace("__DATA__", embed_json(payload))


def run(args: argparse.Namespace) -> Path:
    output = Path(args.output)
    if output.exists() or _inside_git_worktree(output / "index.html") or output.is_symlink():
        raise ValueError("demo output must be a new private directory outside Git")
    if bool(args.dataset_root) != bool(args.manifest):
        raise ValueError("photographs require both --dataset-root and --manifest")
    output.mkdir(parents=True)
    payload = build_payload(args)
    (output / "index.html").write_text(build_html(payload), encoding="utf-8")
    (output / "START-HERE.txt").write_text(
        "Open index.html in your browser. This private offline demo uses saved evidence.\n"
        "Licensed photographs stay in this folder; aggregate downloads contain no photos.\n"
        "Four experiment tabs include all frozen cases and explicit missing/ineligible rows.\n"
    )
    atomic_write_json(
        output / "demo-provenance.json",
        {
            "schema_version": 1,
            "private": True,
            "live_inference": False,
            "test_split_used": False,
            "photographs_included": payload["private_photos"],
            "aggregate_sha256": sha256_file(args.report / "aggregate.json"),
            "region_cases": len(payload["regions"]),
            "restoration_cases": len(payload["restoration"]),
            "sparse_inspection_cases": len(payload["sparse"]),
            "selection": (
                "all frozen validation cases; first12 frozen train prefix for sparse inspection"
            ),
            "export_policy": "aggregate metrics and figures only",
        },
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for field in ("regions", "restoration", "sparse", "dataset-root", "manifest"):
        parser.add_argument(f"--{field}", type=Path)
    args = parser.parse_args()
    print(run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
