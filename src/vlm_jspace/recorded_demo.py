"""Static replay of the earlier 3B pilots and CPU text-model reproduction."""
# ruff: noqa: E501 -- Embedded HTML/JS preserve readable literal lines.

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from .artifacts import sha256_file, stable_hash
from .followup_demo import embed_json
from .jlens_view import comparison_rows, load_jlens_run
from .reporting import sanitize_record
from .restoration_view import load_restoration_runs, render_restoration_case
from .steering_demo import load_recorded_runs, render_case


def _roots(root: Path) -> list[Path]:
    """Accept a run collection or its parent containing separate pilot collections."""
    return (
        [root, *sorted(path for path in root.iterdir() if path.is_dir())] if root.is_dir() else []
    )


def _text(value: str) -> str:
    return html.unescape(value).replace("**", "").replace("### ", "")


def _thumbnail(
    value: str | Image.Image | None,
    key: str,
    dataset_root: Path,
    assets_dir: Path,
    *,
    authored: bool = False,
) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        source = Path(value).resolve()
        if not authored and (
            not source.is_relative_to(dataset_root.resolve())
            or any(part.casefold() in {"test", "test2017"} for part in source.parts)
        ):
            raise ValueError("replay photograph must be authorized non-test data")
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    else:
        image = value.convert("RGB")
    image.thumbnail((1280, 800) if authored else (640, 480), Image.Resampling.LANCZOS)
    name = stable_hash(key)[:24] + ".jpg"
    image.save(assets_dir / name, format="JPEG", quality=85, optimize=True)
    return "assets/" + name


def _validation(identity: str) -> None:
    if not identity.startswith("validation:"):
        raise ValueError("recorded vehicle replay cases must use validation images")


def build_recorded_page(
    steering_root: Path,
    restoration_root: Path,
    jlens_root: Path,
    dataset_root: Path,
    assets_dir: Path,
) -> tuple[str, dict[str, Any]]:
    """Write display thumbnails; return HTML to place beside the supplied assets directory.

    A page at ``recorded/index.html`` expects ``assets_dir=recorded/assets``.
    Inputs are saved records only. No model, Gradio app or inference is started.
    """
    assets_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, list[dict[str, Any]]] = {
        "steering": [],
        "early-restoration": [],
        "text-reference": [],
    }
    counts: dict[str, Any] = {"source_manifest_sha256": {}}
    run: Any
    values: tuple[Any, ...]
    steering = {
        str(run.run_dir.resolve()): run
        for root in _roots(steering_root)
        for run in load_recorded_runs(root)
    }
    for run in sorted(
        steering.values(), key=lambda item: item.manifest.created_at_utc, reverse=True
    ):
        cases = []
        provenance: dict[str, Any] = {}
        for choice in run.case_keys:
            identity = choice.split(" · ", 1)[0]
            _validation(identity)
            values = render_case(run, choice, cardd_root=dataset_root)
            if choice.endswith(" · baseline only"):
                layer = None
            else:
                layer = int(choice.rsplit(" · layer ", 1)[1])
            rows = [
                row
                for row in run.records
                if row.get("image_identity") == identity
                and (row.get("condition") == "baseline" or row.get("layer") == layer)
            ]
            if any(row.get("dataset_split", "validation") != "validation" for row in rows):
                raise ValueError("recorded steering includes non-validation input")
            status = {
                (row.get("condition"), row.get("random_seed")): row.get("status", "not recorded")
                for row in rows
            }
            comparison = [row + [status.get((row[0], row[1]), "not recorded")] for row in values[3]]
            cases.append(
                {
                    "id": choice,
                    "images": [
                        {
                            "src": _thumbnail(values[0], identity, dataset_root, assets_dir),
                            "caption": "Recorded validation input",
                        }
                    ],
                    "description": _text(values[1] + "\n" + values[2]),
                    "rows": comparison,
                }
            )
            provenance = values[5]
        provenance["execution"] = {
            "device": run.manifest.execution.device,
            "dtype": run.manifest.execution.dtype,
        }
        payload["steering"].append(
            {
                "id": run.manifest.run_id,
                "status": run.manifest.status,
                "cases": cases,
                "summary": run.summary,
                "provenance": provenance,
                "headers": [
                    "Condition",
                    "Seed",
                    "Raw answer",
                    "Parsed",
                    "Valid",
                    "Target hit",
                    "Actual Δ L2",
                    "Target continuation LL",
                    "Latency (s)",
                    "Error",
                    "Status",
                ],
            }
        )
        counts["source_manifest_sha256"][run.manifest.run_id] = sha256_file(
            run.run_dir / "manifest.json"
        )
    counts["steering_runs"] = len(steering)
    counts["steering_records"] = sum(len(run.records) for run in steering.values())
    counts["steering_status_counts"] = dict(
        Counter(
            str(row.get("status", "not recorded"))
            for run in steering.values()
            for row in run.records
        )
    )
    restoration = {
        str(run.run_dir.resolve()): run
        for root in _roots(restoration_root)
        for run in load_restoration_runs(root)
    }
    for run in sorted(
        restoration.values(), key=lambda item: item.manifest.created_at_utc, reverse=True
    ):
        cases = []
        provenance = {
            "run_id": run.manifest.run_id,
            "status": run.manifest.status,
            "model": run.manifest.resources.model_id,
            "model_revision": run.manifest.resources.model_revision,
            "execution": {
                "device": run.manifest.execution.device,
                "dtype": run.manifest.execution.dtype,
            },
            "diagnostic": run.manifest.diagnostic,
        }
        for choice in run.case_choices:
            identity = choice.split(" · ", 1)[1]
            _validation(identity)
            values = render_restoration_case(run, choice, cardd_root=dataset_root)
            original = {
                (row.get("condition"), row.get("random_seed")): row
                for row in run.records
                if row.get("stage") == "evaluation" and row.get("image_identity") == identity
            }
            rows = [
                row + [original.get((row[0], row[1]), {}).get("output_valid")] for row in values[5]
            ]
            cases.append(
                {
                    "id": choice,
                    "images": [
                        {
                            "src": _thumbnail(values[0], identity, dataset_root, assets_dir),
                            "caption": "Privileged clean reference",
                        },
                        {
                            "src": _thumbnail(
                                values[1],
                                run.manifest.run_id + ":" + identity + ":degraded",
                                dataset_root,
                                assets_dir,
                            ),
                            "caption": "Recorded degradation, recreated for display",
                        },
                    ],
                    "description": _text(values[2] + "\n" + values[3]),
                    "rows": rows,
                    "tokens": values[4],
                    "aggregate": values[7],
                    "scoreboard": _text(values[6]),
                }
            )
            for figure, caption in (
                (values[8], "Recorded accuracy and corrected/broken transitions"),
                (values[9], "Recorded sparse coefficient summary"),
            ):
                if figure is not None:
                    cases[-1]["images"].append(
                        {
                            "src": _thumbnail(
                                figure,
                                run.manifest.run_id + ":" + caption,
                                dataset_root,
                                assets_dir,
                                authored=True,
                            ),
                            "caption": caption,
                        }
                    )
            provenance.update(values[10])
        payload["early-restoration"].append(
            {
                "id": run.manifest.run_id,
                "status": run.manifest.status,
                "cases": cases,
                "provenance": provenance,
                "summary": run.metrics,
                "headers": [
                    "Condition",
                    "Seed",
                    "Raw answer",
                    "Parsed",
                    "Correct",
                    "Status",
                    "Actual Δ L2",
                    "Ground-truth continuation LL",
                    "Error",
                    "Valid",
                ],
            }
        )
        counts["source_manifest_sha256"][run.manifest.run_id] = sha256_file(
            run.run_dir / "manifest.json"
        )
    counts["restoration_runs"] = len(restoration)
    counts["restoration_records"] = sum(len(run.records) for run in restoration.values())
    counts["restoration_status_counts"] = dict(
        Counter(
            str(row.get("status", "not recorded"))
            for run in restoration.values()
            for row in run.records
        )
    )
    for directory in _roots(jlens_root):
        if not (directory / "manifest.json").is_file():
            continue
        try:
            run = load_jlens_run(directory)
        except (OSError, ValueError, KeyError, TypeError):
            manifest = json.loads((directory / "manifest.json").read_text())
            payload["text-reference"].append(
                {
                    "id": manifest.get("run_id", directory.name),
                    "status": manifest.get("status"),
                    "cases": [],
                    "summary": {"diagnostic": manifest.get("diagnostic")},
                    "provenance": {"model": manifest.get("resources", {}).get("model_id")},
                    "headers": ["Evaluation prompt", "Readout", "Top 5 tokens (logit)"],
                }
            )
            continue
        figure = directory / "presentation.png"
        payload["text-reference"].append(
            {
                "id": run.manifest.run_id,
                "status": run.manifest.status,
                "cases": [
                    {
                        "id": "Recorded held-out prompts",
                        "rows": comparison_rows(run),
                        "images": [
                            {
                                "src": _thumbnail(
                                    str(figure),
                                    run.manifest.run_id,
                                    dataset_root,
                                    assets_dir,
                                    authored=True,
                                )
                                if figure.is_file()
                                else None,
                                "caption": "Recorded CPU engineering reproduction",
                            }
                        ],
                        "description": "Ordinary readout, Jacobian readout and final model tokens.",
                    }
                ],
                "summary": run.metrics,
                "provenance": {
                    "model": run.manifest.resources.model_id,
                    "model_revision": run.manifest.resources.model_revision,
                    "device": run.manifest.execution.device,
                    "dtype": run.manifest.execution.dtype,
                    "source_layers": run.manifest.execution.source_layers,
                    "target_layer": run.manifest.execution.target_layer,
                    "lens_id": run.manifest.resources.lens_id,
                    "lens_sha256": run.manifest.resources.lens_hash,
                    "git_commit": run.manifest.code.git_commit,
                    "git_dirty": run.manifest.code.git_dirty,
                },
                "headers": ["Evaluation prompt", "Readout", "Top 5 tokens (logit)"],
            }
        )
        counts["source_manifest_sha256"][run.manifest.run_id] = sha256_file(
            directory / "manifest.json"
        )
    counts["text_reference_runs"] = len(payload["text-reference"])
    counts["steering_cases"] = sum(len(run["cases"]) for run in payload["steering"])
    counts["restoration_cases"] = sum(len(run["cases"]) for run in payload["early-restoration"])
    counts["thumbnail_files"] = len(list(assets_dir.glob("*.jpg")))
    return _page(embed_json(sanitize_record(payload))), counts


def _page(data: str) -> str:
    panels = []
    for view, title, disclosure in (
        (
            "steering",
            "3B activation steering",
            "Recorded single-label exploratory pilot. Targeted edits use local proxy-token gradients. "
            "Invalid outputs, failures and not-run controls remain explicit.",
        ),
        (
            "early-restoration",
            "3B clean-reference restoration",
            "Recorded earlier single-label experiment. Clean references provide privileged information; "
            "these results do not establish autonomous repair. Showcase labels use the original replay rule.",
        ),
        (
            "text-reference",
            "CPU J-Lens text reproduction",
            "Actual CPU / float32 engineering reproduction on a text model. "
            "This section makes no vehicle-damage semantic claim.",
        ),
    ):
        panels.append(f'''<section class="panel" id="{view}" data-recorded-view="{view}">
<h2>{title}</h2><p>{disclosure}</p>
<div class="controls"><label>Recorded run <select id="{view}-run"></select></label>
<label>Recorded case <select id="{view}-case"></select></label></div>
<p id="{view}-status" role="status"></p><div class="photos {"two" if view == "early-restoration" else "one"}" id="{view}-photos"></div>
<pre id="{view}-description"></pre><div class="table-scroll" id="{view}-comparison"></div>
<div class="table-scroll" id="{view}-tokens"></div><div class="table-scroll" id="{view}-aggregate"></div>
<pre id="{view}-scoreboard"></pre><details><summary>Recorded summary and provenance</summary>
<pre id="{view}-provenance"></pre></details></section>''')
    return (
        """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Recorded research pilots</title><link rel="stylesheet" href="/assets/shared.css">
<script defer src="/assets/embedded.js"></script></head><body><main>
"""
        + "\n".join(panels)
        + """</main><script type="application/json" id="recorded-data">"""
        + data
        + """</script>
<script>
(()=>{
'use strict';
const payload=JSON.parse(document.getElementById('recorded-data').textContent);
const views=['steering','early-restoration','text-reference'];
function node(view,suffix){return document.getElementById(view+'-'+suffix)}
function options(select,items,label){select.replaceChildren();for(const item of items){
 const option=document.createElement('option');option.value=item.id;option.textContent=label(item);select.append(option)}}
function table(target,headers,rows){target.replaceChildren();if(!rows||!rows.length)return;
 const el=document.createElement('table'),thead=document.createElement('thead'),head=document.createElement('tr');
 for(const label of headers){const th=document.createElement('th');th.scope='col';th.textContent=label;head.append(th)}
 thead.append(head);el.append(thead);const body=document.createElement('tbody');
 for(const row of rows){const tr=document.createElement('tr');for(const value of row){const td=document.createElement('td');
 td.textContent=value===null||value===undefined?'—':typeof value==='object'?JSON.stringify(value):String(value);tr.append(td)}body.append(tr)}
 el.append(body);target.append(el)}
function render(view){const run=payload[view].find(item=>item.id===node(view,'run').value);
 const item=run&&run.cases.find(item=>item.id===node(view,'case').value);
 node(view,'status').textContent=run?'Saved run status: '+run.status+(item?'':' · No recorded cases available yet.'):'No recorded artifacts available.';
 node(view,'description').textContent=item?item.description:'';node(view,'photos').replaceChildren();
 for(const photo of item?item.images:[]){const figure=document.createElement('figure');
 if(photo.src){const image=document.createElement('img');image.src=photo.src;image.alt=photo.caption;image.loading='lazy';figure.append(image)}
 const caption=document.createElement('figcaption');caption.textContent=photo.caption+(photo.src?'':' · Image unavailable');figure.append(caption);node(view,'photos').append(figure)}
 table(node(view,'comparison'),run?run.headers:[],item?item.rows:[]);
 table(node(view,'tokens'),['Token ID','Decoded token','Nonnegative coefficient'],item?item.tokens:[]);
 table(node(view,'aggregate'),['Condition','Accuracy','Δ pp','Corrected','Broken','Net','Invalid','Failed','Missing'],item?item.aggregate:[]);
 node(view,'scoreboard').textContent=item&&item.scoreboard||'';
 node(view,'provenance').textContent=run?JSON.stringify({summary:run.summary,provenance:run.provenance},null,2):''}
function chooseRun(view){const run=payload[view].find(item=>item.id===node(view,'run').value);
 options(node(view,'case'),run?run.cases:[],item=>item.id);render(view)}
for(const view of views){options(node(view,'run'),payload[view],run=>run.id+' · '+run.status);
 node(view,'run').addEventListener('change',()=>chooseRun(view));
 node(view,'case').addEventListener('change',()=>render(view));chooseRun(view)}
window.setRecordedView=function(view){if(!views.includes(view))return;
 for(const id of views)document.getElementById(id).hidden=id!==view;
 if(location.hash!=='#'+view)history.replaceState(null,'','#'+view)};
window.addEventListener('hashchange',()=>window.setRecordedView(location.hash.slice(1)));
window.setRecordedView(views.includes(location.hash.slice(1))?location.hash.slice(1):'steering');
})();
</script></body></html>"""
    )
