// Measured scenes use saved evidence; separate teaching scenes use local math.
"use strict";

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const inspector = $("inspector");
const studio = $("studio");
const params = new URLSearchParams(location.search);
const talkMode = params.get("exhibit") === "lab" && params.get("tour") === "capstone";
const dualExhibit = ["1", "lab", "vehicle"].includes(params.get("exhibit"));
let destination = ['lab','vehicle'].includes(params.get('exhibit')) ? params.get('exhibit') : 'landing';
const showcaseMode = dualExhibit || params.get("showcase") === "1";
const exhibition = showcaseMode && (dualExhibit || params.get("classic") !== "1");
const scenes = [
  ["Inspect", "Inspect the vehicle", "target"],
  ["Trace", "Enter the model", "layers"],
  ["Dictionary", "Decode the representation", "book"],
  ["Mask", "Change the evidence", "mask"],
  ["Restore", "Restore the information", "restore"],
  ["Compare", "Evaluate the consequences", "diff"],
  ["Remainder", "Compare the component and remainder", "diff"],
  ["Correct", "Evaluate direct output correction", "check"],
  ["Handoff", "Continue with Alex’s neuron demonstration", "arrow"],
  ["Riddle", "What animal barks?", "play"],
  ["Jacobian", "Explore the Jacobian", "layers"],
  ["Build", "Build a direction for a word", "book"],
  ["Vectors", "Reconstruct an activation", "restore"],
  ["Challenges", "Explore the evidence atlas", "target"],
  ["Pipeline", "Inspect the Vehicle Intelligence pipeline", "layers"],
  ["Limits", "What J-Space can and cannot explain", "diff"],
  ["Span Lab", "Explore ambiguity and missing dimensions", "layers"],
  ["Mission", "Find the Missing Damage", "target"],
];
const exhibitSequences = {quick: [9,10,11,12,0,7,8], lab: [9,10,11,12,2,0,3,1,4,6,7,8], research: [13,3,1,2,4,6,7,8]};
const quickMs = {9:7000,10:10000,11:9000,12:10000,0:9000,7:12000,8:5000};
const labMs = {9:9000,10:15000,11:12000,12:14000,13:18000};
let exhibitMode = "quick";
let sequence = exhibition ? exhibitSequences.quick : showcaseMode ? [0, 3, 1, 2, 4, 6, 7, 8] : [0, 1, 2, 3, 4, 5];
if (dualExhibit) sequence = destinationTracks[destination] ?? [];
if (talkMode) sequence = capstoneCues.map((_, index) => index);
const guidedMs = [20000, 22000, 21000, 23000, 26000, 11000, 22000, 31000, 15000];
const idleMs = 15000;
const conditions = {
  clean: "Original", target_gray: "Target mask", control_gray: "Matched control",
  brightness: "Brightness", blur: "Blur",
};
const regions = {
  scratch: [27.5, 57, "51% 67% 34% 23%"],
  dent: [41, 55.5, "49% 54% 35% 36%"],
  "lamp broken": [71, 55.8, "52% 23% 39% 66%"],
};
const workflow = [
  ["Vocabulary row", "Take an output token’s readout weights and apply the learned final RMS gain."],
  ["Jacobian transport", "Transport the weighted readout from post-block 27 to post-block 0 using the mean Jacobian from four fitting contexts."],
  ["Normalization", "Scale the transported row to unit L2 norm."],
  ["J-Space direction", "Keep all 3,584 signed coordinates for the token. The rows form an overcomplete dictionary."],
];
const initial = {
  scene: showcaseMode ? -1 : 0, caseId: "", method: "svd_k25", scope: "case", condition: "clean", mask: 0,
  region: "", layerIndex: 5, lens: "jacobian", readoutScope: "reference",
  study: false, step: 0, playing: false, presenting: false, manualCase: false,
  prediction: "", revealed: false, strength: "natural", policy: "baseline", idle: false,
};
const state = {...initial};
let data;
let timer;
let cueTimer;
let stepTimer;
let searchTimer;
let tokenRequest;
let idleTimer;
let doorwayTimer;

const icon = (name) => `<svg class="icon" aria-hidden="true"><use href="#icon-${name}"/></svg>`;
const escape = (text) => String(text ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[char]));
const number = (value, digits = 0) => value == null ? "—" : value.toLocaleString("en-US", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
});
const percent = (value, digits = 2) => value == null ? "—" : `${number(value * 100, digits)}%`;
const label = (name) => name === "lamp broken" ? "Broken lamp" : (
  name.charAt(0).toUpperCase() + name.slice(1)
);
const currentCase = () => data.cases.find((entry) => entry.id === state.caseId);
const methodName = () => data.study.methods[state.method].label;
const eyebrow = (text) => `<p class="eyebrow">${escape(text)}</p>`;
const signedPoints = (value) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${number(Math.abs(value) * 100, 2)}`;

function button(action, value, text, {style = "", on, symbol} = {}) {
  const id = `control-${action}-${value}`;
  return `<button type="button" id="${escape(id)}" class="button ${style}"
    data-action="${action}" data-value="${escape(value)}" ${on == null ? "" : `aria-pressed="${on}"`}>
    ${symbol ? icon(symbol) : ""}${escape(text)}</button>`;
}

function chips(labels, extra = () => "") {
  if (!Array.isArray(labels)) return '<span class="fine">Saved labels unavailable</span>';
  if (!labels.length) return '<span class="fine">No damage labels reported</span>';
  return `<div class="chips">${labels.map((name) => {
    const status = extra(name);
    const symbol = status === "good" ? "check" : status === "warn" ? "plus" : "dot";
    return `<span class="chip ${status}">${status ? icon(symbol) : ""}${escape(label(name))}</span>`;
  }).join("")}</div>`;
}

function responseDetails(entries) {
  const responses = entries.filter(([, output]) => output?.text);
  return responses.length ? `<details class="response"><summary>View saved response text</summary>
    ${responses.map(([title, output]) => `<h4>${escape(title)}</h4><pre>${escape(output.text)}</pre>`).join("")}
    </details>` : "";
}

function vehicle({target, inspect = false, mask = 0, condition = "clean", allPins = false} = {}) {
  const [,, bounds] = regions[target] ?? regions["lamp broken"];
  const drawPins = allPins || target && state.scene === 0;
  const pins = drawPins ? Object.entries(regions).filter(([name]) =>
    allPins || name === target || currentCase()?.annotation.includes(name)
  ) : [];
  return `<figure class="vehicle-view" data-condition="${condition}" style="--region:${bounds};--mask:${mask / 100}">
    <span class="figure-tag">Illustrative vehicle</span>
    <div class="vehicle-inner">
      <img src="static/vehicle.webp" width="1672" height="941" alt="Illustration of a gray sedan with a damaged headlamp and body panel">
      <div class="vehicle-mask" aria-hidden="true"></div>
      ${inspect ? '<div class="region-focus" aria-hidden="true"></div>' : ""}
      ${pins.map(([name, [x, y]]) => `<button type="button"
        class="region-pin ${name === (currentCase()?.target || (showcaseMode ? "lamp broken" : "")) ? "focal" : ""}"
        style="--x:${x}%;--y:${y}%" id="pin-${escape(name.replaceAll(" ", "-"))}"
        data-action="region" data-value="${escape(name)}"
        aria-label="Inspect ${escape(label(name).toLowerCase())} region"
        aria-pressed="${name === state.region}">${icon("target")}</button>`).join("")}
    </div>
    <figcaption>${drawPins ? "Select a marker to inspect a damage region. Marker positions are schematic." :
      "Visual effects are schematic. Assessment values come from saved records."}</figcaption>
  </figure>`;
}

function inspectScene() {
  const entry = currentCase();
  stage.innerHTML = vehicle({target: state.region || entry?.target || (showcaseMode ? "lamp broken" : undefined),
    inspect: Boolean(state.region)});
  if (showcaseMode) {
    inspector.innerHTML = `${eyebrow("01 / Visual inspection")}<h2>What did you notice?</h2>
      <p>Look along the front corner. Choose the marker on the headlamp to inspect the clue.</p>
      <div class="line-block" role="status">${state.region
        ? `<h3>Clue located · ${escape(label(state.region))}</h3><p>A visible clue can still disappear from a generated damage report. Let’s isolate it.</p>`
        : "<h3>Inspection pending</h3><p>Tap the orange marker on the vehicle.</p>"}</div>
      <div class="action-row">${button("scene", 3, "Test what gets omitted", {style: "primary", symbol: "arrow"})}</div>
      <p class="fine">Schematic overlay on an illustration, not a dataset photograph or model prediction.</p>`;
    return;
  }
  if (!entry) {
    inspector.innerHTML = `${eyebrow("Research replay")}<h2>Vehicle inspection</h2>
      <p>${data.replay_error ? "The configured replay export could not be read." :
        "Import the saved replay to inspect individual pilot cases."}</p>
      <div class="action-row">${button("scene", 1, "Trace representation", {style: "primary", symbol: "arrow"})}</div>`;
    return;
  }
  const {clean, masked} = entry.outputs;
  const regionNote = state.region === entry.target
    ? `The recorded mask covered ${percent(entry.mask_fraction)} of the image. The intervention edited ${number(entry.token_positions)} mapped visual positions.`
    : state.region ? `${label(state.region)} appears in the case annotations.`
      : `${label(entry.target)} appears in the original assessment and is omitted after masking.`;
  inspector.innerHTML = `${eyebrow("A8 pilot · saved assessment")}<h2>Generated assessment</h2>
    <div class="line-block"><h3 class="label-line"><i class="recorded-dot"></i> Original image</h3>
      ${chips(clean.labels, (name) => name === entry.target ? "good" : "")}</div>
    <div class="line-block"><h3>With evidence masked</h3>${chips(masked.labels)}
      <p class="fine">Omitted · ${escape(label(entry.target))}</p></div>
    <div class="line-block"><h3>Case annotations</h3>${chips(entry.annotation)}</div>
    <div class="note" role="status">${escape(regionNote)}</div>
    <div class="action-row">
      ${button("region", entry.target, "Inspect region", {symbol: "target", on: state.region === entry.target})}
      ${button("scene", 1, "Trace representation", {style: "primary", symbol: "arrow"})}
    </div>
    ${responseDetails([["Original image", clean], ["Target masked", masked]])}`;
}

function referenceLayers() {
  return state.readoutScope === "reference" && data.reference;
}

function layerRows() {
  return referenceLayers() ? data.reference.readouts : data.readouts;
}

function measuredLayers() {
  return [...new Set(layerRows().map((row) => row.layer))].sort((a, b) => a - b);
}

function renderLayer() {
  const layer = measuredLayers()[state.layerIndex];
  $("layer-value").textContent = `Layer ${layer}`;
  $("layer-slider").value = state.layerIndex;
  $("layer-slider").setAttribute("aria-valuetext", `Measured layer ${layer}`);
  $("layer-ticks").querySelectorAll("button").forEach((item, index) => {
    item.setAttribute("aria-pressed", index === state.layerIndex);
  });
  stage.querySelectorAll(".decoder-stop").forEach((node, index) => {
    node.classList.toggle("selected", index === state.layerIndex);
  });
  const selection = layerRows().filter((row) => row.layer === layer && row.method === state.lens);
  const means = !referenceLayers();
  $("readout-values").innerHTML = `<table class="evidence-table">
    <thead><tr><th scope="col">Concept · example tokens</th>
    <th scope="col">${means ? "Median rank" : "Rank"}</th>
    <th scope="col">${means ? "Mean score" : "Score"}</th></tr></thead>
    <tbody>${selection.sort((a, b) => a.rank - b.rank).map((row) =>
      `<tr><td>${escape(label(row.concept))}<small>${escape(row.pieces.map((piece) => piece.trim()).join(" · "))}</small></td>
      <td class="numeric">${number(row.rank, Number.isInteger(row.rank) ? 0 : 1)}</td>
      <td class="numeric">${number(row.score, 2)}</td></tr>`).join("")}</tbody></table>`;
}

function traceScene() {
  const layers = measuredLayers();
  state.layerIndex = Math.min(state.layerIndex, layers.length - 1);
  stage.innerHTML = `<div class="scene-body technical-grid">
    ${eyebrow("Representation trace")}<h2>Where is the evidence readable?</h2>
    <p class="subheading">Scrub through saved decoder layers and compare vocabulary readouts.</p>
    <div class="flow">
      <div class="flow-node"><img src="static/vehicle.webp" alt=""><span>Image tokens</span></div>
      <svg class="diagram" viewBox="0 0 220 100" role="img" aria-label="Schematic path from image tokens through decoder layers">
        <path class="edge" d="M0 50H220M36 50Q63 10 99 15T182 50M36 50Q63 90 99 85T182 50"/>
        <path class="pulse" pathLength="150" d="M0 50H220"/>
        <path class="pulse pulse-secondary" pathLength="150" d="M0 50H36Q63 10 99 15T182 50H220"/>
        ${layers.map((layer, i) => `<g class="decoder-stop" transform="translate(${19 + 182 * i / Math.max(1, layers.length - 1)} 50)">
          ${exhibition ? `<path d="M-8-16L8-26V16L-8 26Z"/><text text-anchor="middle" y="38">${layer}</text>` :
            `<rect x="-7" y="-12" width="14" height="24" rx="3"/><text text-anchor="middle" y="27">${layer}</text>`}</g>`).join("")}
      </svg>
      <div class="flow-node">${icon("layers")}<span>Vocabulary</span></div>
    </div>
    <div class="scrubber"><label for="layer-slider">Measured layers <strong id="layer-value"></strong></label>
      <input id="layer-slider" type="range" min="0" max="${layers.length - 1}" step="1" value="${state.layerIndex}">
      <div class="ticks" id="layer-ticks">${layers.map((layer, index) => `<button type="button"
        class="tick" id="layer-${layer}" data-action="layer" data-value="${index}"
        aria-label="Measured layer ${layer}" aria-pressed="false">${layer}</button>`).join("")}</div>
    </div><p class="fine">Schematic signal path · ranks and scores at measured layers.</p></div>`;
  const reference = Boolean(referenceLayers());
  inspector.innerHTML = `${eyebrow("October 7B validation")}<h2>Vocabulary readouts</h2>
    ${data.reference ? `<div class="segmented" aria-label="Readout scope">
      ${button("readouts", "reference", "Reference image", {on: reference})}
      ${button("readouts", "cohort", "810-photo cohort", {on: !reference})}
    </div>` : ""}
    <p class="fine">${reference ? "Reference image · label-free prompt 1 · pre-generation position." :
      `Validation cohort · ${number(data.readout_photos)} photos. Rank and score summarize positive examples.`}</p>
    <div class="segmented" aria-label="Readout method">
      ${button("lens", "ordinary", "Ordinary", {on: state.lens === "ordinary"})}
      ${button("lens", "jacobian", "Jacobian", {on: state.lens === "jacobian"})}
    </div>
    <div id="readout-values" class="readouts" aria-live="polite"></div>
    <p class="fine">Scores measure readability of frozen vocabulary proxies, not causal use. Lower rank is closer to the top.</p>
    ${exhibition ? `<details class="technical-detail"><summary>Measurement details</summary><p class="fine">The moving tokens and translucent decoder planes are schematic. Scores are readouts, not generated answers. ${reference ? "This is a saved reference at the fixed pre-generation position." : "Means and median ranks summarize positive images in the cohort, not one photo’s trajectory."} <a href="report/jlens" target="_blank" rel="noopener">J-Lens contract</a></p></details>` : ""}
    ${dualExhibit ? `<div class="action-row">${button("scene", 13, "Open the investigation map", {style: "primary", symbol: "arrow"})}</div>` : showcaseMode ? `<div class="action-row">${button("scene", 2, "Explore J-Space", {style: "primary", symbol: "arrow"})}</div>` : ""}`;
  renderLayer();
}

function renderWorkflow() {
  $("workflow-description").textContent = workflow[state.step][1];
  $("workflow").querySelectorAll("button").forEach((item, i) => {
    item.setAttribute("aria-pressed", i === state.step);
  });
}

async function findTokens(tokenId) {
  const field = $("token-query");
  if (!field) return;
  tokenRequest?.abort();
  const request = new AbortController();
  tokenRequest = request;
  const params = new URLSearchParams(tokenId == null ? {q: field.value} : {token_id: tokenId});
  try {
    const response = await fetch(`api/dictionary?${params}`, {signal: request.signal});
    if (!response.ok) throw Error("Dictionary request failed");
    const payload = await response.json();
    if (request.signal.aborted || field !== $("token-query")) return;
    $("token-scope").textContent = payload.full
      ? "Audited A6 dictionary · all eligible token IDs"
      : "Archived L22 token selections and frozen vocabulary proxies";
    if (tokenId == null) {
      $("token-results").innerHTML = payload.entries.length
        ? payload.entries.map((item) => `<button type="button" class="button" id="control-token-${item.id}"
          data-action="token" data-value="${item.id}"><span>${escape(item.piece || "(empty)")}</span><span>#${item.id}</span></button>`).join("")
        : '<p class="fine">No matching token in this index.</p>';
      $("token-count").textContent = `Showing ${payload.entries.length} of ${number(payload.matched)} matching token pieces`;
      $("token-detail").innerHTML = "";
    } else {
      showToken(payload.entries[0]);
    }
  } catch (error) {
    if (error.name === "AbortError" || field !== $("token-query")) return;
    $("token-count").textContent = "The configured dictionary could not be loaded.";
  }
}

function showToken(token) {
  const coordinates = token.coordinates;
  $("token-detail").innerHTML = `<h3>${escape(token.piece?.trim() || "(whitespace)")} · token ${token.id}</h3>
    ${coordinates ? `<p class="fine">Largest signed coordinates by magnitude</p>
      <canvas id="coordinate-chart" width="740" height="230" aria-label="Signed direction coordinates. Exact values follow." role="img"></canvas>
      <details><summary>Coordinate values</summary><dl>${coordinates.map(([i, v]) =>
        `<div><dt>Coordinate ${i}</dt><dd>${number(v, 8)}</dd></div>`).join("")}</dl></details>
      ${exhibition ? button("compare-token", token.id, "Add to comparison") : ""}` :
      `<p class="fine">${token.occurrences == null ? "Frozen concept proxy" :
        `Selected in ${number(token.occurrences)} of 1,200 saved L22 J100 states`}.
        The signed-coordinate view requires the audited A6 dictionary.</p>`}`;
  if (!coordinates) return;
  if (exhibition) lab.selectedToken = {id: token.id, piece: token.piece};
  const canvas = $("coordinate-chart");
  const ctx = canvas.getContext("2d");
  const {width, height} = canvas;
  const slot = width / coordinates.length;
  const max = Math.max(...coordinates.map(([, v]) => Math.abs(v)));
  ctx.fillStyle = "#6e7688";
  ctx.fillRect(0, height / 2, width, 2);
  coordinates.forEach(([, value], i) => {
    ctx.fillStyle = value < 0 ? "#a3afd5" : "#ff995e";
    ctx.fillRect(i * slot + 4, height / 2, slot - 8, -value / max * (height / 2 - 12));
  });
}

function dictionaryScene() {
  stage.innerHTML = `<div class="scene-body technical-grid">
    ${eyebrow("Audited 7B dictionary")}<h2>${dualExhibit ? "Vocabulary observatory" : "J-Space Dictionary"}</h2>
    <div class="big-number dictionary-number">${number(data.dictionary.size)}</div>
    <p>Eligible vocabulary-linked directions · ${number(data.dictionary.width)} coordinates per direction</p>
    <div class="process" id="workflow">${workflow.map(([title], i) =>
      button("step", i, title, {on: state.step === i})).join("")}</div>
    <p id="workflow-description" role="status"></p>
    ${button("explain", "", "How it works", {symbol: "play"})}
    ${dualExhibit ? '<section id="dictionary-comparison" aria-live="polite"></section>' : ''}</div>`;
  inspector.innerHTML = `${eyebrow("Vocabulary search")}<h2>Explore token directions</h2>
    <label class="sr-only" for="token-query">Search by token piece or ID</label>
    <div class="search-row">${icon("search")}<input type="search" id="token-query" maxlength="80"
      autocomplete="off" placeholder="Search token piece or ID"></div>
    ${showcaseMode ? `<div class="token-suggestions segmented" aria-label="Example queries">
      ${["lamp", "scratch", "dent"].map((piece) => button("query", piece, piece)).join("")}</div>` : ""}
    <p id="token-scope" class="fine"></p>
    <p id="token-count" class="fine" role="status">Loading token index…</p>
    <div id="token-results" class="token-results"></div>
    <div id="token-detail" class="coordinates line-block" aria-live="polite"></div>
    ${exhibition ? `<div id="dictionary-pair" class="fine"></div>${dualExhibit ? '' : '<div id="dictionary-comparison" aria-live="polite"></div>'}` : ""}
    ${showcaseMode ? `<div class="action-row">${button("scene", dualExhibit ? 15 : 4, dualExhibit ? "What can J-Space tell us?" : "Try an intervention", {style: "primary", symbol: "arrow"})}</div>` : ""}`;
  renderWorkflow();
  findTokens();
  if (exhibition) renderDictionaryPair();
}

function renderDictionaryPair() {
  const pair = lab.pair ?? [];
  $("dictionary-pair").textContent = pair.length ? `Selected: ${pair.map(t => `${t.piece} (#${t.id})`).join(" + ")}${pair.length === 1 ? " · choose another token" : ""}` : "Signed coordinates and full-width comparison require an audited local A6 dictionary.";
  if (dualExhibit) {
    if (pair.length) $("dictionary-pair").insertAdjacentHTML('beforeend', `<div class="action-row">${button('clear-tray','','Clear comparison')}</div>`);
    if (pair.length >= 2) showDictionaryComparison();
    else $("dictionary-comparison").innerHTML = '<p class="fine">Add up to four measured A6 directions to compare signed coordinates and rank them by similarity to the first. The archive-only index cannot compute cosine.</p>';
    return;
  }
  if (pair.length === 2) showDictionaryComparison();
}

function maskEvidence() {
  return state.scope === "reference" ? data.reference : currentCase();
}

function renderMask() {
  const slider = $("mask-level");
  slider.value = state.mask;
  slider.setAttribute("aria-valuetext", state.mask === 0 ? "Original" :
    state.mask === 100 ? "Target mask" : "Between recorded endpoints");
  const view = stage.querySelector("figure");
  view.style.setProperty("--mask", state.mask / 100);
  view.dataset.condition = state.condition;
  inspector.querySelectorAll('[data-action="condition"]').forEach((item) => {
    item.setAttribute("aria-pressed", item.dataset.value === state.condition);
  });
  const entry = maskEvidence();
  let result;
  if (state.condition === "target_gray" && state.mask > 0 && state.mask < 100) {
    result = '<p class="fine">Schematic transition. Move to either endpoint for its saved output.</p>';
  } else if (entry) {
    const output = entry.outputs[state.scope === "case" && state.condition === "target_gray"
      ? "masked" : state.condition];
    result = `<h3>${escape(conditions[state.condition])} · saved output</h3>
      ${chips(output?.labels, (name) => name === entry.target ? "good" : "")}
      ${entry.target && output && !output.labels.includes(entry.target) ?
        `<p class="fine">Omitted · ${escape(label(entry.target))}</p>` : ""}
      ${responseDetails([[conditions[state.condition], output]])}`;
  } else {
    const aggregate = data.controls[state.condition];
    result = aggregate
      ? `<h3>Paired change in focal reporting</h3><p>${number(aggregate.mean * 100, 2)} percentage points from original</p>
        <p class="fine">${number(aggregate.n_images)} validation photos</p>`
      : '<h3>Original reference</h3><p>Choose a recorded condition to see the paired change from original.</p>';
  }
  $("mask-readout").innerHTML = result;
}

function maskScene() {
  const entry = maskEvidence();
  const isCase = state.scope === "case" && Boolean(entry);
  const names = isCase ? ["clean", "target_gray"] : Object.keys(conditions);
  stage.innerHTML = vehicle({target: entry?.target ?? "lamp broken", mask: state.mask, condition: state.condition});
  inspector.innerHTML = `<div class="mask-inspector">
    ${eyebrow(isCase ? "A8 pilot replay" : "October validation controls")}<h2>Visual evidence experiment</h2>
    ${currentCase() ? `<div class="segmented">
      ${button("scope", "case", "Pilot case", {on: isCase})}
      ${button("scope", "reference", "Validation controls", {on: !isCase})}</div>` : ""}
    <p class="fine">${isCase ? "Reveal the recorded target-mask condition for the showcase case." :
      data.reference ? "Reference image · closed prompt 1 · matched region, brightness and blur." :
        "Published paired changes in focal reporting across the validation cohort."}</p>
    <div class="condition-buttons">${names.map((key) =>
      button("condition", key, conditions[key], {on: key === state.condition})).join("")}</div>
    <div class="scrubber"><label for="mask-level">Reveal target mask</label>
      <input type="range" id="mask-level" min="0" max="100" step="1" value="${state.mask}">
    </div><div class="line-block" id="mask-readout" aria-live="polite"></div></div>
    ${showcaseMode ? `<p class="fine">Illustrated mask positions are schematic. The published chart values are measured; the slider does not simulate an inference.</p>
    ${dualExhibit && destination === 'vehicle'
      ? labNext(6, "Compare the two parts of the signal")
      : `${exhibition ? button("challenge-jump", "mask", "Predict the effect of masking") : ""}
        <div class="action-row">${button("scene", 1, "Look inside Qwen", {style: "primary", symbol: "arrow"})}</div>`}` : ""}`;
  renderMask();
}

function methodPicker() {
  return `<label class="method-select" for="method-picker">Restoration method
    <select id="method-picker">${Object.entries(data.study.methods).map(([key, row]) =>
      `<option value="${key}" ${key === state.method ? "selected" : ""}>${escape(row.label)}${key === "native" ? "" : " · K25"}</option>`
    ).join("")}</select></label>`;
}

function restorationScene() {
  if (showcaseMode) { showcaseLab(); return; }
  const entry = currentCase();
  const study = data.study;
  const summary = study.methods[state.method];
  const showStudy = state.study || !entry;
  const native = state.method === "native";
  const explanation = native ? "Full localized clean-state reference." :
    "Compact behavioral edits match the actual SVD edit norm.";
  if (showStudy) {
    stage.innerHTML = `<div class="scene-body technical-grid">
      ${eyebrow("A8 evaluation · measured results")}<h2>Intervention laboratory</h2>
      <p>${escape(methodName())} · exploratory comparison across ${study.photos} photos</p>
      <div class="metric-pair"><div><strong>${summary.restored}/${study.eligible_pairs}</strong>
        <span class="metric-name">Recovered focal reports</span>
        <div class="tiles" aria-hidden="true">${Array.from({length: study.eligible_pairs}, (_, i) =>
          `<i class="${i < summary.restored ? "filled" : ""}"></i>`).join("")}</div></div>
      <div><strong>${native ? "Full Δ" : percent(summary.energy)}</strong><span class="metric-name">${native ?
        "Localized clean-state reference" : "Mean retained activation-change energy"}</span>
        ${summary.energy == null && !native ? '<p class="fine">Unscaled projection energy unavailable.</p>' : ""}
      </div></div>
      <p class="fine">Eligibility requires a clean focal report and a masked omission. ${study.eligible_pairs} eligible prompt pairs come from
      ${study.eligible_photos} photos. Energy uses unscaled reconstructions across all ${study.photos} photos. Tiles show counts.</p>
      <p class="fine">Dedicated focal cohorts cover lamp, scratch and dent.</p></div>`;
  } else {
    const output = entry.outputs[state.method];
    stage.innerHTML = `<div class="scene-body technical-grid">
      ${eyebrow("A8 pilot · activation intervention")}<h2>Intervention laboratory</h2>
      <p class="subheading">Restore a localized activation change and replay the saved assessment.</p>
      <div class="math-split" aria-label="Full change equals applied component plus remainder">
        <div><strong>Δ</strong><small>Full localized change</small></div><span>=</span>
        <div><strong>C</strong><small>${native ? "Native state copy" : "Applied component"}</small></div><span>+</span>
        <div><strong>R</strong><small>Remainder</small></div>
      </div>
      ${native ? '<p>Native replaces the selected positions with their clean reference states.</p>' :
        `<div class="metric-pair"><div><strong>${percent(output.energy)}</strong>
          <span class="metric-name">Applied edit energy ratio · ‖C‖²/‖Δ‖²</span></div>
          <div><strong>${percent(output.error)}</strong><span class="metric-name">Relative remainder norm · ‖R‖/‖Δ‖</span></div></div>
        <p class="fine">Measurements use the actual norm-matched BF16 edit. The diagram shows vector addition.</p>`}</div>`;
  }
  inspector.innerHTML = `${eyebrow(showStudy ? "200-photo evaluation" : "Recorded prompt pair")}<h2>Compare restorations</h2>
    ${entry ? `<div class="segmented">
      ${button("study", "case", "Pilot case", {on: !showStudy})}
      ${button("study", "study", "Study results", {on: showStudy})}</div>` : ""}
    ${methodPicker()}<p class="fine">${explanation}</p>
    ${showStudy ? `<div class="line-block"><h3>Collateral label loss</h3>
      <p>${summary.lost}/${study.pairs} assessments lost a correct non-target label reported on clean input.</p>
      <p class="fine">Exploratory study · human scientific cross-review pending.</p></div>` :
      `<div class="line-block"><h3>Masked assessment</h3>${chips(entry.outputs.masked.labels)}</div>
      <div class="line-block"><h3>After intervention</h3>${chips(entry.outputs[state.method].labels,
        (name) => name === entry.target ? "good" : "")}</div>
      ${responseDetails([["Masked", entry.outputs.masked], [methodName(), entry.outputs[state.method]]])}`}
    <div class="action-row">${button("scene", 5, "Evaluate changes", {style: "primary", symbol: "arrow"})}</div>`;
}

function differenceScene() {
  const entry = currentCase();
  if (!entry) {
    stage.innerHTML = `<div class="scene-body">${eyebrow("Assessment difference")}
      <h2>Did the assessment improve?</h2><p>The saved replay export provides paired case outcomes.</p></div>`;
    inspector.innerHTML = '<h2>Case evidence</h2><p>Load the local verified replay to compare generated assessments.</p>';
    return;
  }
  const clean = entry.outputs.clean.labels;
  const before = entry.outputs.masked.labels;
  const after = entry.outputs[state.method].labels;
  const recovered = clean.includes(entry.target) && !before.includes(entry.target) && after.includes(entry.target);
  const added = after.filter((name) => !before.includes(name) && !entry.annotation.includes(name));
  const lost = clean.filter((name) => name !== entry.target && entry.annotation.includes(name) && !after.includes(name));
  stage.innerHTML = `<div class="scene-body technical-grid">
    ${eyebrow("Assessment difference")}<h2>Did the assessment improve?</h2>
    <p>Same pilot image and prompt · ${escape(methodName())}</p>
    <div class="diff-reports"><article class="report-card"><h3>Before · target masked</h3>
      ${chips(before, (name) => after.includes(name) ? "" : "missing")}</article>
      <article class="report-card"><h3>After · intervention</h3>${chips(after,
        (name) => name === entry.target && recovered ? "good" : added.includes(name) ? "warn" : "")}</article></div>
    <div class="line-block"><h3>Case annotations</h3>${chips(entry.annotation)}</div>
    ${responseDetails([["Before", entry.outputs.masked], ["After", entry.outputs[state.method]]])}</div>`;
  inspector.innerHTML = `${eyebrow("A8 pilot · paired outcome")}<h2>Intervention consequences</h2>${methodPicker()}
    <dl class="stats-list">
      <div><dt>Target recovered</dt><dd>${recovered ? 1 : 0}</dd></div>
      <div><dt>New unannotated labels vs. masked</dt><dd>${added.length}</dd></div>
      <div><dt>Correct non-target labels lost vs. clean</dt><dd>${lost.length}</dd></div>
    </dl>
    ${added.length ? `<p class="fine">New vs. masked · ${escape(added.map(label).join(", "))}.
      ${added.every((name) => clean.includes(name)) ? "The clean image also produced these labels." :
        added.some((name) => clean.includes(name)) ? "The clean image also produced some of these labels." : ""}</p>` : ""}
    <p class="fine">Unannotated reports indicate disagreement with the saved annotations.</p>`;
}

function entryScene() {
  if (dualExhibit) { destinationLanding(); return; }
  if (exhibition) { exhibitEntry(); return; }
  stage.innerHTML = vehicle();
  inspector.innerHTML = `${eyebrow("UIUC × CCC · Capstone showcase")}
    <h2>Find the damage<br>the model missed.</h2>
    <p>Take the role of an investigator. Inspect a vehicle, trace what Qwen can read, and test which corrections actually helped.</p>
    <div class="action-row">${button("scene", 0, "Start Investigation", {style: "primary", symbol: "arrow"})}</div>
    <p class="fine">Qwen2.5-VL-7B · Saved research only · No inference or network service</p>`;
}

function bar(name, value, caption, tone = "warm") {
  return `<div class="measurement ${tone}"><div><span>${escape(name)}</span><strong>${escape(caption)}</strong></div>
    <div class="measurement-track" aria-hidden="true"><i style="--value:${value * 100}%"></i></div></div>`;
}

function showcaseLab() {
  const {methods, photos, pairs, eligible_pairs: eligible} = data.study;
  const options = [["native", "Native restoration"], ["svd_k25", "SVD"], ["jspace_ols_k25", "J-Space"], ["random_k25", "Random control"]];
  const best = options.reduce((a, b) => methods[a[0]].restored >= methods[b[0]].restored ? a : b);
  const choice = options.find(([id]) => id === state.prediction);
  stage.innerHTML = `<div class="scene-body technical-grid showcase-readout">
    ${eyebrow("A8 · Saved activation intervention")}<h2>Can the lost report be restored?</h2>
    <p>On ${photos} evaluation photos, the model reported the target before masking and omitted it afterward on ${eligible} prompt pairs. Predict which edit recovers the most.</p>
    ${state.revealed ? `<div class="measurements">${options.map(([id, name]) => bar(name, methods[id].restored / eligible,
      `${methods[id].restored} / ${eligible}`, id === state.method ? "warm selected" : "cool")).join("")}</div>
      <p class="fine">Recovered focal reports per eligible prompt pair, not per photograph. J-Space here is OLS K=25; the original replay also offers OMP.</p>` :
      `<div class="math-split" aria-label="Masked input plus activation edit produces a saved output">
        <div><strong>01</strong><small>Masked input</small></div><span>+</span>
        <div><strong>Δ</strong><small>Localized edit</small></div><span>→</span>
        <div><strong>?</strong><small>Saved report hidden</small></div></div>`}</div>`;
  inspector.innerHTML = `${eyebrow(state.revealed ? "Saved aggregate outcome" : "Visitor prediction")}
    <h2>${state.revealed ? "Replay the outcomes" : "Place your prediction"}</h2>
    <div class="method-options segmented" aria-label="Restoration methods">${options.map(([id, name]) =>
      button("predict", id, name, {on: (state.revealed ? state.method : state.prediction) === id})).join("")}</div>
    ${state.revealed ? `<div class="line-block"><h3>${choice ? `You chose ${escape(choice[1])}` : "Prediction skipped"}</h3>
      <p>${escape(best[1])} led at ${methods[best[0]].restored}/${eligible}. Select any method to inspect its saved outcome.</p>
      <p class="fine">${methods[state.method].lost}/${pairs} assessments with this edit lost a correct non-target label reported on the clean input.</p></div>
      <div class="action-row">${button("scene", 6, "Compare what was left", {style: "primary", symbol: "arrow"})}</div>` :
      `<p>Native copies the full localized clean state. The three compact controls use the SVD edit norm.</p>
      <div class="action-row">${button("reveal", "", choice ? "Reveal saved outcome" : "Skip to saved outcome", {style: "primary", symbol: "arrow"})}</div>`}`;
}

function remainderScene() {
  const {a10, a11} = data.showcase;
  const natural = state.strength === "natural";
  const spatialRows = [["baseline", "Baseline"], ["sham", "Sham"], ["all_image_prototype", "All-image prototype"],
    ["target_region_prototype", "Target-region prototype"], ["wrong_region_prototype", "Wrong-region prototype"],
    ["target_region_random", "Target-region random"]];
  stage.innerHTML = `<div class="scene-body technical-grid showcase-readout">
    ${eyebrow("A10 · Saved aggregate · Donor-conditioned edit")}<h2>What was left out of J-Space?</h2>
    <p>Split the full activation change into a J-Space component and the remainder. Compare the two with their original norms, then with strength matched.</p>
    <div class="measurements">${a10[state.strength].map((arm, i) => `<section>${bar(i ? "Remainder" : "J-Space component", arm.recovered / a10.eligible,
      `${arm.recovered} / ${a10.eligible} recovered`, i ? "cool" : "warm")}
      <p class="fine">${arm.reported}/${a10.pairs} focal reports overall · mean applied BF16 L2 ${number(arm.applied_norm, 2)}</p></section>`).join("")}</div>
    <p class="fine">${a10.photos} reused training photos, two prompts each. Recoveries count only pairs with a clean report and a masked omission.</p></div>`;
  inspector.innerHTML = `${eyebrow("Edit strength")}<h2>${natural ? "Natural strength" : "Equal strength"}</h2>
    <div class="segmented" aria-label="A10 strength setting">${button("strength", "natural", "Natural strength", {on: natural})}
      ${button("strength", "matched", "Equal strength", {on: !natural})}</div>
    <p role="status">${natural ? "The remainder is the larger edit at natural strength. Does the recovery gap survive controlling for norm?" :
      `Both edits match the same per-pair norm target. Overall focal reporting: J-Space minus remainder ${signedPoints(a10.delta)} pp (${a10.interval.map(signedPoints).join(" to ")} pp, 95% photo-bootstrap interval). Direction uncertain.`}</p>
    <details class="technical-detail"><summary>A11-v2 · Spatial selectivity (inconclusive)</summary>
      <p class="fine">Separate donor-independent study. Equal-area target and wrong-region edits, ${a11.photos} annotated-positive photos, ${a11.pairs} prompt pairs per arm.</p>
      <table class="evidence-table"><thead><tr><th scope="col">Arm</th><th scope="col">Lamp reports</th></tr></thead><tbody>${
        spatialRows.map(([id, title]) => `<tr><td>${title}</td><td>${a11.reports[id]}/${a11.pairs}</td></tr>`).join("")}</tbody></table>
      <p class="fine">Target minus wrong-region: ${signedPoints(a11.delta)} pp (${a11.interval.map(signedPoints).join(" to ")} pp, 95% photo-bootstrap interval). All-image edits more tokens and is not the location-matched control. The interval crosses zero.</p></details>
    <div class="action-row">${button("scene", 7, "Evaluate direct correction", {style: "primary", symbol: "arrow"})}</div>`;
}

function correctionScene() {
  const {a12} = data.showcase;
  const direct = state.policy === "direct";
  const names = ["Supervised probe", "Ordinary vocabulary proxy", "Jacobian vocabulary proxy", "Sparse J-Space · nonnegative K25"];
  const metrics = [["lamp_precision", "Lamp precision"], ["lamp_recall", "Lamp recall"], ["micro_f1", "Multilabel micro-F1"]];
  stage.innerHTML = `<div class="scene-body technical-grid showcase-readout correction-canvas">
    ${eyebrow("A12 · Exploratory aggregate · No steering")}<h2>Detect the omission. Then correct the output.</h2>
    <p>On the same ${a12.valid_omissions} valid baseline omissions, which readout detects a lamp that the original response left out?</p>
    <table class="evidence-table showcase-table"><thead><tr><th scope="col">Readout</th><th scope="col">AUROC</th><th scope="col">Avg. precision</th><th scope="col">Gate qualified</th></tr></thead>
      <tbody>${a12.readouts.map((row, i) => `<tr><th scope="row">${names[i]}</th><td class="numeric">${number(row.auroc, 4)}</td>
      <td class="numeric">${number(row.average_precision, 4)}</td><td>${row.qualified ? "Yes" : "No"}</td></tr>`).join("")}</tbody></table>
    <p class="fine">AP prevalence reference: ${number(a12.prevalence_ap, 4)}. Gate qualification on calibration; readout metrics on scoring. Previously examined images, not an independent test.</p>
    <div class="correction-result"><strong>${direct ? a12.recoveries : 0}/${a12.annotated_omissions}</strong> annotated omissions recovered by this policy <span>·</span>
      <strong>${direct ? a12.annotation_negative_additions : 0}</strong> annotation-negative additions</div>
    ${!direct ? `<p class="fine">Frozen direct-add endpoint: ${a12.recoveries}/${a12.annotated_omissions} recoveries and ${a12.annotation_negative_additions} annotation-negative additions.</p>` : ""}</div>`;
  inspector.innerHTML = `${eyebrow("Frozen decision rule")}
    <h2>Before vs. after</h2>
    <div class="segmented" aria-label="A12 correction endpoint">${button("policy", "baseline", exhibition ? "Original Qwen assessment" : "Before · Baseline", {on: !direct})}
      ${button("policy", "direct", exhibition ? "Probe-guided correction" : "After · Direct add", {on: direct})}</div>
    <div class="measurements policy-measurements" aria-live="polite">${metrics.map(([key, title]) => {
      const [before, after] = a12.metrics[key];
      return `${bar(title, direct ? after : before, percent(direct ? after : before), direct ? "warm" : "cool")}
        <small class="fine">${percent(before)} → ${percent(after)}</small>`;
    }).join("")}</div>
    <p class="fine">Across ${a12.photos} scoring photos. Direct add appends a label to the saved output; it does not edit activations or rerun Qwen. Annotation-negative means not labeled, not proven absent.</p>
    ${exhibition ? `<details><summary>Frozen threshold and provenance</summary><p class="fine">Supervised gate: ${number(a12.threshold, 6)}. Set on calibration and applied unchanged to previously examined scoring images. The layer-22 readout dictionary is not A6’s post-block-0 dictionary. <a href="report/a12" target="_blank" rel="noopener">Published aggregate</a></p></details>` : ""}
    <div class="action-row">${button("scene", 8, "Continue to Alex’s demo", {style: "primary", symbol: "arrow"})}</div>`;
}

function handoffScene() {
  stage.innerHTML = `<div class="scene-body technical-grid handoff-canvas">
    ${eyebrow("Two models · Two scales of explanation")}<h2>From a direction to a neuron.</h2>
    <p>J-Space Studio used saved Qwen2.5-VL-7B results to study how damage information is represented and restored. Alex’s Qwen2.5-VL-3B demonstration asks a different question: what changes when we close a specific neuron?</p>
    <div class="handoff-models"><div><strong>7B</strong><span>J-Space · directions</span></div><span aria-hidden="true">→</span>
      <div><strong>3B</strong><span>Neuron Explorer · units</span></div></div></div>`;
  inspector.innerHTML = `${eyebrow("Alex’s neuron demonstration")}<h2>Continue in Neuron Tool</h2>
    <p>Open the saved finding for the offline handoff. Use Neuron Explorer for live inference only if the local 3B model and authorized inputs are set up.</p>
    ${exhibition ? `<details class="technical-detail"><summary>What happened when Alex closed neuron 9379?</summary>
      <p class="fine">On the saved 390-image validation, overall accuracy moved from 68.5% to 73.8%, and crack accuracy from 44.6% to 90.8%. Some other classes got worse. This is Alex’s distinct Qwen2.5-VL-3B experiment, not a 7B result.</p></details>` : ""}
    <div class="handoff-actions"><a class="button primary" href="${exhibition ? "report/alex" : "/tabs/results/#findings-list"}" ${exhibition ? 'target="_blank" rel="noopener"' : ""}>${icon("arrow")} Saved 3B finding</a>
    <a class="button" href="/tabs/neuron-explorer/">Neuron Explorer</a></div>
    <p class="fine">The default offline launch uses a mock backend for other tabs. Its synthetic results are not real inference.</p>`;
}

const views = [inspectScene, traceScene, dictionaryScene, maskScene, restorationScene, differenceScene,
  remainderScene, correctionScene, handoffScene, riddleScene, jacobianScene, directionScene, vectorsScene, evidenceScene, pipelineScene, limitsScene, dictionaryLimitsScene, missionScene];

function renderNavigation() {
  $("scene-nav").innerHTML = sequence.map(i => {
    const [short, title, symbol] = scenes[i];
    return `<button id="scene-${i}" type="button" data-action="scene" data-value="${i}" aria-label="${title}">${icon(symbol)}<span>${short}</span></button>`;
  }).join("");
  if (exhibition) $("exhibit-mode").value = exhibitMode;
}

function setExhibitMode(mode) {
  exhibitMode = mode;
  sequence = exhibitSequences[mode];
  studio.dataset.exhibitMode = mode;
  renderNavigation();
}

function setDestination(name, push = true) {
  if (!data || !dualExhibit || !['landing', 'lab', 'vehicle'].includes(name)) return;
  destination = name;
  sequence = destinationTracks[name] ?? [];
  studio.dataset.destination = name;
  document.title = `${destinationNames[name] ?? 'Inside Artificial Intelligence'} — CCC × UIUC`;
  $("studio-title").textContent = destinationNames[name] ?? 'Inside Artificial Intelligence — CCC × UIUC';
  const other = name === 'vehicle' ? 'lab' : 'vehicle';
  const link = $("destination-switch");
  link.hidden = name === 'landing';
  link.dataset.destination = other;
  link.href = exhibitPath(other);
  link.textContent = `Switch to ${destinationNames[other]}`;
  $("play").disabled = !sequence.length;
  for (const id of ['play','idle','previous','next','home']) $(id).hidden = !sequence.length;
  if (push && location.search !== exhibitPath(name)) history.pushState(null, '', exhibitPath(name));
  reset();
  stage.focus({preventScroll:true});
}

function render(animate = false, forward = false) {
  if (talkMode) {
    renderCapstoneCue(state.scene, forward);
    return;
  }
  const focus = document.activeElement?.id;
  clearTimeout(stepTimer);
  stage.dataset.scene = state.scene;
  studio.toggleAttribute("data-entry", state.scene === -1);
  stage.removeAttribute("data-animate");
  if (animate) requestAnimationFrame(() => stage.setAttribute("data-animate", ""));
  (views[state.scene] || entryScene)();
  const entry = currentCase();
  let source = "Qwen2.5-VL-7B · published evidence";
  if (entry) source = `A8 engineering pilot · Closed prompt ${entry.prompt === "closed_v2" ? 2 : 1}`;
  if (state.scene === 1 || (state.scene === 3 && state.scope === "reference")) source = "October · 7B validation";
  if (state.scene === 2) source = "A6 · pinned post-block 0 → 27";
  if (state.scene === 4 && (state.study || !entry)) source = "A8 · 200-photo evaluation";
  if (state.scene === 6) source = "A10 · Saved interventions";
  if (state.scene === 7) source = "A12 · Saved omission scoring";
  if (state.scene === 8) source = "7B replay → 3B neuron evidence";
  if (state.scene >= 9 && state.scene <= 12) source = "Teaching model · calculated locally";
  if (state.scene === 13) source = "A2–A12 · Separate published cohorts";
  if (state.scene === 14) source = "Qwen2.5-VL-7B · Research pipeline";
  if (state.scene === 15) source = "A6 / A8 / A12 · Interpretation";
  if (state.scene === 16) source = "Calculated teaching demonstration · no model trace";
  if (state.scene === 17) source = "A8 · Visitor investigation";
  $("source-label").textContent = source;
  $("case-picker").value = state.caseId;
  const position = sequence.indexOf(state.scene);
  $("scene-nav").querySelectorAll("button").forEach((item) => {
    if (Number(item.dataset.value) === state.scene) item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  });
  $("previous").disabled = position <= 0;
  $("next").disabled = !sequence.length || position === sequence.length - 1;
  $("scene-counter").textContent = position < 0 ? "Showcase ready" : `Scene ${position + 1} of ${sequence.length}`;
  if (animate) $("scene-announcement").textContent = scenes[state.scene]?.[1] ?? "Showcase entry";
  if (focus && $(focus) !== document.activeElement) {
    ($(focus) || (animate ? stage : null))?.focus({preventScroll: true});
  }
}

function playbackStatus() {
  const title = state.playing ? "Pause" : showcaseMode ? "Play tour" : "Play";
  $("play").innerHTML = `${icon(state.playing ? "pause" : "play")}<span>${title}</span>`;
  $("play-status").textContent = state.idle ? (state.playing ? "Idle tour · tap to take control" : "Idle loop armed · starts in 15s")
    : state.playing ? "Guided playback" : state.presenting ? "Paused · manual control" : "Manual navigation";
  $("idle").textContent = `Idle loop · ${state.idle ? "On" : "Off"}`;
  $("idle").setAttribute("aria-pressed", String(state.idle));
  studio.toggleAttribute("data-playing", state.playing);
  studio.toggleAttribute("data-paused", !state.playing && state.presenting);
}

function pause() {
  clearTimeout(timer);
  clearTimeout(cueTimer);
  clearTimeout(stepTimer);
  clearTimeout(idleTimer);
  state.idle = false;
  state.playing = false;
  playbackStatus();
}

function selectCase(id) {
  state.caseId = id;
  state.method = currentCase()?.method ?? "svd_k25";
  state.region = "";
  state.scope = currentCase() ? "case" : "reference";
  state.condition = "clean";
  state.mask = 0;
  state.study = false;
}

function go(scene, guided = false) {
  if (!sequence.includes(scene)) {
    if (!exhibition || dualExhibit) return;
    const mode = ["lab", "research"].find(key => exhibitSequences[key].includes(scene));
    if (!mode) return;
    setExhibitMode(mode);
  }
  if (!guided) pause();
  if (guided && data.cases.length && !state.manualCase) {
    if (scene === 4) selectCase("svd-gap");
    if (scene === 5) selectCase("collateral");
  }
  const forward = scene > state.scene;
  state.scene = scene;
  render(true, forward);
  if (exhibition) { stage.scrollTop = 0; inspector.scrollTop = 0; }
  if (guided && state.playing) guideScene();
}

function guideScene() {
  clearTimeout(cueTimer);
  if (dualExhibit && state.scene === 14) {
    lab.pipeStage = 0;
    render();
    const scan = () => { lab.pipeStage += 1; render(); if (lab.pipeStage < 7) cueTimer = setTimeout(scan, 1550); };
    cueTimer = setTimeout(scan, 1550);
  } else if (dualExhibit && state.scene === 16) {
    cueTimer = setTimeout(() => { lab.spanMode='plane'; render(); }, 4400);
  } else if (dualExhibit && state.scene === 13) {
    lab.challenge = 'a3';
    render();
    cueTimer = setTimeout(() => { lab.opened.a3 = true; render(); }, 3600);
  } else if (exhibition && state.scene === 9) {
    cueTimer = setTimeout(() => { lab.answer="dog"; render(); }, 2500);
  } else if (exhibition && state.scene === 10) {
    cueTimer = setTimeout(() => { lab.column=1; lab.h=[1,1.25]; render(); }, 3600);
  } else if (exhibition && state.scene === 11) {
    cueTimer = setTimeout(() => { lab.built=true; render(); }, 2300);
  } else if (exhibition && state.scene === 12) {
    cueTimer = setTimeout(() => { lab.fit=true; lab.k=2; render(); }, 4100);
  } else if (showcaseMode && state.scene === 0) {
    cueTimer = setTimeout(() => { state.region = "lamp broken"; render(); }, exhibition ? 2800 : 5200);
  } else if (state.scene === 1) {
    state.layerIndex = 0;
    renderLayer();
    const nextLayer = () => {
      state.layerIndex += 1;
      renderLayer();
      if (state.layerIndex < measuredLayers().length - 1) {
        cueTimer = setTimeout(nextLayer, 1250);
      }
    };
    if (measuredLayers().length > 1) cueTimer = setTimeout(nextLayer, 1250);
  } else if (state.scene === 2) {
    startWorkflow();
  } else if (state.scene === 3) {
    cueTimer = setTimeout(() => {
      state.condition = "target_gray";
      state.mask = 100;
      renderMask();
    }, 2600);
  } else if (showcaseMode && state.scene === 4 && !state.revealed) {
    cueTimer = setTimeout(() => { state.revealed = true; render(); }, 9000);
  } else if (showcaseMode && state.scene === 6) {
    cueTimer = setTimeout(() => { state.strength = "matched"; render(); }, 8700);
  } else if (showcaseMode && state.scene === 7) {
    cueTimer = setTimeout(() => { state.policy = "direct"; render(); }, dualExhibit || exhibition && exhibitMode === "quick" ? 5000 : 12000);
  } else if (state.scene === 4 && currentCase() && !state.study && !state.manualCase) {
    cueTimer = setTimeout(() => {
      state.method = "jspace_ols_k25";
      render(true);
      cueTimer = setTimeout(() => {
        state.method = "svd_k25";
        state.study = true;
        render(true);
      }, 3400);
    }, 3800);
  }
}

function move(direction, guided = false) {
  if (talkMode && !acceptCapstoneMove(direction)) return;
  go(sequence[sequence.indexOf(state.scene) + direction], guided);
}

function schedule() {
  clearTimeout(timer);
  timer = setTimeout(() => {
    if (!state.playing) return;
    if (state.scene === sequence.at(-1)) {
      if (state.idle) { reset(true); return; }
      pause();
      $("play-status").textContent = "Guided replay complete";
      return;
    }
    move(1, true);
    schedule();
  }, dualExhibit ? destinationDwell[destination][state.scene] : exhibition && exhibitMode === "quick" ? quickMs[state.scene] :
    showcaseMode ? (labMs[state.scene] ?? guidedMs[state.scene]) : state.scene === 4 ? 15500 : 11000);
}

function presenting(present) {
  state.presenting = present;
  studio.toggleAttribute("data-presenting", present);
  $("present").querySelector("span").textContent = talkMode
    ? (present ? "Exit full screen" : "Full screen")
    : (present ? "Exit presentation" : "Presentation mode");
  playbackStatus();
}

function startWorkflow() {
  state.step = 0;
  renderWorkflow();
  const advance = () => {
    state.step += 1;
    renderWorkflow();
    if (state.step < workflow.length - 1) stepTimer = setTimeout(advance, 2400);
  };
  stepTimer = setTimeout(advance, 2400);
}

function play() {
  if (!sequence.length) return;
  if (state.scene === sequence.at(-1) && showcaseMode) reset();
  if (!showcaseMode && state.scene === sequence.at(-1) && !state.manualCase && data.cases.length) {
    selectCase(data.cases[0].id);
  }
  state.playing = true;
  playbackStatus();
  if (state.scene === -1 || state.scene === sequence.at(-1)) go(sequence[0], true);
  else guideScene();
  schedule();
}

function reset(keepIdle = false) {
  pause();
  if (talkMode) {
    state.scene = 0;
    render();
    stage.focus({preventScroll: true});
    return;
  }
  clearTimeout(searchTimer);
  tokenRequest?.abort();
  clearTimeout(doorwayTimer);
  Object.assign(state, initial, {presenting: state.presenting, idle: keepIdle});
  if (exhibition) { lab = newLabState(); exhibitMotionPaused = false; }
  if (dualExhibit) { state.scene = sequence[0] ?? -1; renderNavigation(); }
  else if (exhibition) setExhibitMode("quick");
  selectCase(data.cases[0]?.id ?? "");
  render(true);
  playbackStatus();
  if (keepIdle) idleTimer = setTimeout(play, idleMs);
}

studio.addEventListener("click", (event) => {
  if (talkMode) {
    if (event.detail === 1 && event.target.closest(".workbench-grid") &&
        !event.target.closest("details, button, a, input, label, select, textarea, [role=slider]") &&
        !window.getSelection()?.toString()) {
      move(1);
      stage.focus({preventScroll: true});
    }
    return;
  }
  const door = event.target.closest('a[data-destination]');
  if (dualExhibit && door && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
    event.preventDefault();
    setDestination(door.dataset.destination);
    return;
  }
  const control = event.target.closest("button[data-action]");
  if (!control || !data) return;
  const {action, value} = control.dataset;
  if (dualExhibit && (spanAction(action,value) || xrayAction(action,value) || missionAction(action,value))) return;
  if (action === 'pipe') { lab.pipeStage = Number(value); render(); return; }
  if (action === 'pipe-load') { loadPipelineCases(); return; }
  if (exhibition && labAction(action, value)) return;
  if (action === "exhibit-mode") { setExhibitMode(value); go(sequence[0]); return; }
  if (action === "challenge" || action === "question-group") { lab.challenge=value; render(); return; }
  if (action === "challenge-jump") { lab.challenge=value; go(13); return; }
  if (action === "challenge-guess") { if (!lab.opened[lab.challenge]) lab.guesses[lab.challenge]=value; render(); return; }
  if (action === "challenge-open") { lab.opened[lab.challenge]=true; render(); return; }
  if (action === "compare-token" && lab.selectedToken?.id === Number(value)) {
    lab.pair = [...(lab.pair ?? []).filter(t => t.id !== Number(value)), lab.selectedToken].slice(dualExhibit ? -4 : -2);
    renderDictionaryPair();
    return;
  }
  if (action === 'clear-tray') { lab.pair = []; renderDictionaryPair(); return; }
  pause();
  clearTimeout(stepTimer);
  if (action === "scene") { go(Number(value)); return; }
  if (action === "layer") { state.layerIndex = Number(value); renderLayer(); return; }
  if (action === "token") { clearTimeout(searchTimer); findTokens(value); return; }
  if (action === "query") { $("token-query").value = value; findTokens(); return; }
  if (action === "step") { state.step = Number(value); renderWorkflow(); return; }
  if (action === "explain") { startWorkflow(); return; }
  if (action === "region") state.region = state.region === value ? "" : value;
  if (action === "readouts") state.readoutScope = value;
  if (action === "lens") state.lens = value;
  if (action === "scope") { state.scope = value; state.condition = "clean"; state.mask = 0; }
  if (action === "condition") {
    state.condition = value;
    state.mask = value === "target_gray" ? 100 : 0;
    renderMask();
    return;
  }
  if (action === "study") {
    state.study = value === "study";
    if (state.study) state.method = "svd_k25";
  }
  if (action === "predict") {
    if (!state.revealed) state.prediction = value;
    state.method = value;
  }
  if (action === "reveal") state.revealed = true;
  if (action === "strength") state.strength = value;
  if (action === "policy") state.policy = value;
  render();
});

function visitorControl(event) {
  if (dualExhibit && destination === 'landing') {
    exhibitMotionPaused = true;
    stage.querySelector('.exhibit-doorway')?.setAttribute('data-motion','paused');
    clearTimeout(doorwayTimer);
    doorwayTimer = setTimeout(() => {
      if (destination !== 'landing' || document.hidden) return;
      exhibitMotionPaused = false;
      stage.querySelector('.exhibit-doorway')?.setAttribute('data-motion','playing');
    }, idleMs);
  }
  if (exhibition && state.scene === -1) {
    exhibitMotionPaused = true;
    stage.querySelector(".attract")?.setAttribute("data-motion", "paused");
  }
  const activatesButton = event.type === "pointerdown" || event.key === "Enter" || event.key === " ";
  if (activatesButton && event.target.closest?.("#play, #idle")) return;
  if (state.playing || state.idle) pause();
}

document.addEventListener("pointerdown", visitorControl);
document.addEventListener("keydown", visitorControl);
studio.addEventListener("input", (event) => {
  const input = event.target;
  if (dualExhibit && (spanInput(input) || xrayInput(input))) { if (state.playing || state.idle) pause(); return; }
  if (exhibition && labInput(input)) { if (state.playing || state.idle) pause(); return; }
  if (input.id === "layer-slider") {
    pause();
    state.layerIndex = Number(input.value);
    renderLayer();
  }
  if (input.id === "mask-level") {
    pause();
    state.mask = Number(input.value);
    state.condition = state.mask === 0 ? "clean" : "target_gray";
    renderMask();
  }
  if (input.id === "token-query") {
    pause();
    clearTimeout(searchTimer);
    tokenRequest?.abort();
    searchTimer = setTimeout(() => findTokens(), 140);
  }
});
studio.addEventListener("change", (event) => {
  if (event.target.id === 'pipeline-case-picker') { lab.pipeCase = event.target.value; render(); return; }
  if (event.target.id === 'mission-case') { lab.mission.source=event.target.value; render(); return; }
  if (event.target.id === "exhibit-mode") { setExhibitMode(event.target.value); go(sequence[0]); return; }
  if (event.target.id === "case-picker") {
    pause();
    state.manualCase = true;
    selectCase(event.target.value);
    render();
  }
  if (event.target.id === "method-picker") { pause(); state.method = event.target.value; render(); }
});
studio.addEventListener("submit", event => {
  if (event.target.id !== "riddle-form") return;
  event.preventDefault();
  lab.answer = $("riddle-answer").value.trim().toLowerCase();
  updateRiddle();
});

$("previous").addEventListener("click", () => move(-1));
$("next").addEventListener("click", () => move(1));
$("reset").addEventListener("click", () => reset());
$("home").addEventListener("click", () => {
  if (dualExhibit) { setDestination('landing'); return; }
  pause();
  state.scene = -1;
  exhibitMotionPaused = false;
  render(true);
});
$("idle").addEventListener("click", () => reset(!state.idle));
window.addEventListener('popstate', () => {
  if (!dualExhibit || talkMode) return;
  const name = new URLSearchParams(location.search).get('exhibit');
  setDestination(['lab','vehicle'].includes(name) ? name : 'landing', false);
});
$("play").addEventListener("click", () => {
  state.idle = false;
  clearTimeout(idleTimer);
  if (state.playing) { pause(); return; }
  play();
});
$("present").addEventListener("click", async () => {
  pause();
  if (state.presenting) {
    if (document.fullscreenElement === studio) await document.exitFullscreen();
    presenting(false);
    return;
  }
  presenting(true);
  if (exhibition && state.scene === -1) {
    exhibitMotionPaused = false;
    stage.querySelector(".attract")?.setAttribute("data-motion", "playing");
  }
  try { await studio.requestFullscreen?.(); } catch { /* The fixed layout also works in an embed. */ }
  if (talkMode) stage.focus({preventScroll: true});
});
document.addEventListener("fullscreenchange", () => {
  if (document.fullscreenElement !== studio) { pause(); presenting(false); }
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
document.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest("input, select, textarea, [contenteditable]")) return;
  if (talkMode && handleCapstoneKey(event)) return;
  if (!state.presenting) return;
  if (event.key === "Escape" && document.fullscreenElement !== studio) {
    pause();
    presenting(false);
  }
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    move(event.key === "ArrowRight" ? 1 : -1);
  }
});

async function init() {
  try {
    const response = await fetch(showcaseMode ? "api/evidence?mode=showcase" : "api/evidence");
    if (!response.ok) throw Error("Evidence request failed");
    data = await response.json();
    if (talkMode) {
      initCapstone();
      return;
    }
    renderNavigation();
    $("case-picker").innerHTML = data.cases.length ? data.cases.map((entry) =>
      `<option value="${escape(entry.id)}">${escape(entry.title)}</option>`).join("")
      : '<option value="">Published evidence</option>';
    $("case-picker").disabled = !data.cases.length;
    $("present").disabled = false;
    $("play").disabled = false;
    if (showcaseMode) {
      studio.dataset.showcase = "";
      $("studio-kicker").innerHTML = "CCC <span></span> UIUC Capstone · J-Space Studio";
      $("switch-mode").textContent = "Original replay";
      $("switch-mode").href = "./";
      $("reset").hidden = false;
      $("idle").hidden = false;
    }
    if (exhibition) {
      studio.dataset.exhibition = "";
      studio.dataset.exhibitMode = "quick";
      $("studio-title").textContent = "Read the signals.";
      $("switch-mode").textContent = "Classic showcase";
      $("switch-mode").href = "?showcase=1&classic=1";
      $("home").hidden = false;
      $("exhibit-mode").hidden = false;
    }
    if (dualExhibit) {
      $("switch-mode").textContent = 'Showcase fallback';
      $("switch-mode").href = '?showcase=1';
      $("exhibit-mode").hidden = true;
      setDestination(destination, false);
    } else {
      selectCase(data.cases[0]?.id ?? "");
      render();
      playbackStatus();
    }
  } catch (error) {
    console.error(error);
    inspector.innerHTML = '<h2>Evidence unavailable</h2><p>Reload the tab after the replay service is available.</p>';
    $("case-picker").innerHTML = '<option>Evidence unavailable</option>';
  } finally {
    stage.removeAttribute("aria-busy");
  }
}

init();
