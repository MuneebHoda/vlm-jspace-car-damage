/* Two destinations, one Studio player. All motion here is schematic. */
const destinationTracks = {
  lab: [9, 10, 11, 12, 2, 15],
  vehicle: [14, 0, 3, 1, 13, 4, 6, 7, 8],
};
const destinationDwell = {
  lab: {9: 7500, 10: 11500, 11: 13000, 12: 12500, 2: 10500, 15: 7500},
  vehicle: {14: 13000, 0: 6000, 3: 6500, 1: 11000, 13: 8500, 4: 12500, 6: 11500, 7: 13500, 8: 6000},
};
const destinationNames = {lab:'J-Space Laboratory',vehicle:'Vehicle Intelligence'};
const exhibitPath = name => name === 'landing' ? '?exhibit=1' : `?exhibit=${name}`;

function destinationLanding() {
  stage.innerHTML = `<section class="exhibit-doorway" aria-label="Exhibition destinations" data-motion="${exhibitMotionPaused ? 'paused' : 'playing'}">
    <header><p class="eyebrow">CCC × UIUC / CAPSTONE EXHIBITION</p><h2>Inside Artificial<br>Intelligence<span>.</span></h2>
    <p>Two ways to open the model: work through the mathematics, or investigate what the vehicle assessment missed.</p></header>
    <div class="exhibit-doors">
      <a class="exhibit-door door-lab" href="${exhibitPath('lab')}" data-destination="lab"><svg viewBox="0 0 580 220" aria-hidden="true">
        <path class="door-grid" d="M35 170H545M35 125H545M35 80H545M35 35H545M90 15V195M180 15V195M270 15V195M360 15V195M450 15V195"/>
        <path class="door-vector" d="M105 170L380 44m-30 0h30v28M105 170L280 117m-26 0h26v25M280 117l100-73"/>
        <path class="door-signal" pathLength="100" d="M105 170L280 117 380 44"/><circle cx="105" cy="170" r="5"/>
        <text x="392" y="44">h</text><text x="257" y="148">Σ cᵢdᵢ</text><text x="316" y="103">r</text></svg>
        <span class="door-index">01 / MATHEMATICS</span><strong>J-Space Laboratory</strong><span>Build a word direction. Reconstruct an activation.</span><span class="door-cta">Enter Laboratory ${icon('arrow')}</span></a>
      <a class="exhibit-door door-vehicle" href="${exhibitPath('vehicle')}" data-destination="vehicle"><img src="static/vehicle.webp" alt="" width="1672" height="941"><span class="vehicle-scan" aria-hidden="true"></span>
        <span class="door-index">02 / APPLIED RESEARCH</span><strong>Vehicle Intelligence</strong><span>Trace a damage report. Test a correction.</span><span class="door-cta">Investigate Vehicle ${icon('arrow')}</span></a>
    </div><footer><span>OFFLINE SCIENCE EXHIBIT</span><span>QWEN2.5-VL-7B / CARDD</span></footer>
  </section>`;
  inspector.innerHTML = '';
}

const pipelineStages = [
  ['CarDD input','02','A photograph and a damage-assessment prompt','CarDD contains 4,000 annotated car-damage images overall. Each study uses its own cohort. The vehicle illustration is not a CarDD photograph.','CarDD case + fixed prompt','Selected photo and evaluation labels',0,'Inspect the vehicle','mask'],
  ['Visual tokens','01','Turn the image into visual positions','The processor maps the photo onto a visual grid. A2–A5 distinguish visual tokens, other tokens and mapped damage regions.','Image and processor grid','Mapped visual-token positions',13,'Investigate position and layer','a3'],
  ['Qwen decoder','03','Mix visual and text context','Qwen2.5-VL-7B passes its multimodal sequence through decoder blocks. The opening pipeline does not show live attention or activations.','Visual + prompt tokens','Residual-stream states',1,'Inspect recorded layers','a2'],
  ['Activation capture','04','Record the state at a fixed site','The saved studies select sites and positions before scoring. A8 edits mapped visual positions; A12 reads a separately defined layer-22 site.','Pinned model and token positions','Saved state or clean–masked difference',13,'Investigate capture locations','a5'],
  ['Internal readouts','05','Ask what is readable','Ordinary and Jacobian-transported vocabulary proxies measure readability. The supervised A12 probe is a separate readout; neither type proves causal use.','Recorded states','Frozen proxy scores or probe scores',1,'Open the measured layer trace','a12'],
  ['Reconstruction & edit','06','Build an edit, then test its effect','A8 compares native copy, SVD, J-Space and random controls. A10 separates the component from the remainder. A11-v2 uses a reusable direction; location selectivity was inconclusive.','Clean–masked change or reusable direction','Intervention and recorded output',4,'Open the intervention lab','a8'],
  ['Generated assessment','07','Read the actual saved response','This step displays generated labels only when available in the saved replay. A12’s direct-add policy appends a label to a saved assessment; it does not generate a new answer.','Original or edited activation path','Generated damage labels',7,'Compare saved assessment policies','a12'],
  ['Evaluation','08','Compare with annotations and controls','A12 evaluates precision, recall and multilabel micro-F1 on 405 scoring photographs. A missing annotation is not proof that damage was absent.','Saved outputs + evaluation annotations','Aggregate reporting and recovery metrics',7,'Open correction evidence','a12'],
];

function pipelineScene() {
  const i = lab.pipeStage ?? 0;
  const [name,,headline,explain,input,output,dest,cta,study] = pipelineStages[i];
  const selected = lab.pipeCases?.find(c => c.id === lab.pipeCase);
  const currentPrompt = selected?.prompt === 'closed_v2' ? 'Closed prompt 2' : 'Closed prompt 1';
  const example = selected && [0,1,3,5,6].includes(i) ?
    `<div class="pipeline-case" role="status"><b>${escape(selected.title)} · A8 pilot · ${currentPrompt}</b>${
    i===0 ? `<div>Annotated damage: ${chips(selected.annotation)}<p>The source photograph is not displayed.</p></div>` :
    i===1||i===3 ? `<p>${number(selected.token_positions)} mapped visual positions edited; mask area ${percent(selected.mask_fraction)}. No numerical state or tokenizer trace for this case is shown.</p>` :
    `<div>Original: ${chips(selected.outputs.clean.labels)}</div><div>Target masked: ${chips(selected.outputs.masked.labels)}</div>${i===5 ? `<div>Native restoration: ${chips(selected.outputs.native?.labels)}</div>` : ''}`}</div>` :
    `<div class="pipeline-case"><b>${selected ? 'Separate cohort / no linked case record' : 'Schematic, not a recorded trajectory'}</b><p>${selected ? 'This stage does not show measurements from the selected A8 prompt pair. Follow the published evidence separately.' : 'Explore saved aggregates or opt in to a saved A8 prompt pair below.'}</p></div>`;
  const metrics = [
    '4,000 dataset images, not one experimental cohort',
    'A3: 29/34 image-only recoveries versus 0/34 non-image-only',
    'Eight recorded readout layers; no interpolation',
    'A2: full-prefix copy restored 35/36 at block 0 and 0/36 at block 19',
    `A12: ${number(data.showcase.a12.valid_omissions)} eligible omissions compared across four readouts`,
    `A8: ${number(data.study.eligible_pairs)} eligible restoration pairs`,
    'Original and masked responses are separate generated outputs',
    `A12 direct add: ${data.showcase.a12.recoveries}/${data.showcase.a12.annotated_omissions} annotation-positive omissions recovered`,
  ];
  stage.innerHTML = `<section class="scene-body pipeline-canvas" data-motion="${exhibitMotionPaused ? 'paused' : 'playing'}">${labTitle('Vehicle Intelligence / research pipeline','From pixels to an assessment.','Select a stage to inspect what goes in, what comes out, and which saved experiment tests it.')}
    <div class="pipeline-rail" aria-label="Pipeline stages">${pipelineStages.map(([label],index)=>`<button type="button" id="pipe-${index}" data-action="pipe" data-value="${index}" aria-pressed="${index===i}"><span>${String(index+1).padStart(2,'0')}</span>${icon(['target','layers','layers','mask','book','restore','diff','check'][index])}<b>${label}</b></button>`).join('')}</div>
    <div class="pipeline-display"><img src="static/vehicle.webp" alt="Illustrated vehicle, not a dataset photograph" width="1672" height="941"><div><span>STAGE ${String(i+1).padStart(2,'0')} / 08</span><h3>${name}</h3><p>${metrics[i]}</p></div></div>${example}</section>`;
  inspector.innerHTML = `${eyebrow('Pipeline X-ray')}<h2>${headline}</h2><p>${explain}</p>
    <dl class="pipeline-io"><dt>INPUT</dt><dd>${input}</dd><dt>OUTPUT</dt><dd>${output}</dd></dl>
    <div class="action-row">${button('scene',dest,cta,{style:'primary',symbol:'arrow'})}${button('challenge-jump',study,'Related experiment')}</div>
    <details class="technical-detail"><summary>Technical detail and provenance</summary><p class="fine">Schematic diagram, pinned Qwen2.5-VL-7B research revision <span class="hashes">${escape(data.revision)}</span>. Probe, readout and intervention results are not measurements along a single trajectory.</p><a href="report/${study}" target="_blank" rel="noopener">Read the published source</a></details>
    <div id="pipeline-replay">${lab.pipeCases?.length ? `<label for="pipeline-case-picker">Saved A8 prompt pair</label><select id="pipeline-case-picker"><option value="">Aggregate only</option>${lab.pipeCases.map(c=>`<option value="${escape(c.id)}" ${c.id===lab.pipeCase?'selected':''}>${escape(c.title)}</option>`).join('')}</select>` : button('pipe-load','','Load available saved case')}
    <p class="fine" id="pipeline-status" role="status">${escape(lab.pipeMessage ?? 'Local replay only. No live model or dataset photo.')}</p></div>`;
}

async function loadPipelineCases() {
  const owner = lab;
  $('pipeline-status').textContent = 'Looking for a local verified replay…';
  try {
    const response = await fetch('api/evidence');
    if (!response.ok) throw Error('Replay unavailable');
    const saved = await response.json();
    if (lab !== owner || state.scene !== 14) return;
    lab.pipeCases = saved.cases;
    lab.pipeMessage = saved.cases.length ? 'Select a saved A8 prompt pair. It is not linked to the other studies.' : 'No local replay archive available; using verified aggregate evidence.';
  } catch {
    if (lab !== owner || state.scene !== 14) return;
    lab.pipeMessage = 'Local replay unavailable; using verified aggregate evidence.';
  }
  render();
}

function limitsScene() {
  const n = data.study.eligible_pairs, m = data.study.methods;
  stage.innerHTML = `<section class="scene-body lab-paper limits-canvas">${labTitle('J-Space Laboratory / interpretation','Readable is not causal.','A direction can help describe what is in a representation without being sufficient to restore the report.')}
    <div class="limits-track"><div><span>01 / REPRESENTATION</span><strong>Vocabulary-linked direction</strong><p>An output row can be transported into earlier residual coordinates and compared with an activation.</p></div><div><span>02 / BEHAVIOR</span><strong>Observed recovery</strong><p>On ${n} eligible A8 pairs, SVD K=25 recovered ${m.svd_k25.restored}; J-Space OLS K=25 recovered ${m.jspace_ols_k25.restored}. This is one tested setup, not a universal ranking.</p></div></div>
    <p class="lab-readout">A signed atom coordinate, a sparse coefficient, a cosine similarity and an output probability are different quantities.</p></section>`;
  inspector.innerHTML = `${eyebrow('What the evidence supports')}<h2>A useful lens, not a full explanation.</h2><p>Reason about words in a high-dimensional state. Test whether those directions are sufficient, rather than assuming the label on a direction tells you what it does.</p>
    <details class="technical-detail"><summary>Technical detail</summary><p class="fine">A6 observes post-block-0 transport. A12 compares different layer-22 readouts and reports exploratory direct correction, not successful steering.</p><a href="report/a6" target="_blank" rel="noopener">Read A6 provenance</a></details>
    <a class="button primary" href="${exhibitPath('vehicle')}" data-destination="vehicle">Explore Vehicle Intelligence ${icon('arrow')}</a>`;
}
