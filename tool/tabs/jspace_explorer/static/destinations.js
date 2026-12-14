/* Two destinations, one Studio player. All motion here is schematic. */
const destinationTracks = {
  lab: [9, 10, 11, 12, 16, 2, 15],
  vehicle: [14, 0, 3, 6, 7, 17, 8],
};
const destinationDwell = {
  lab: {9: 7500, 10: 11500, 11: 13000, 12: 12500, 16: 10500, 2: 10500, 15: 7500},
  vehicle: {14: 13000, 0: 6000, 3: 6500, 6: 11500, 7: 13500, 17: 7000, 8: 6000},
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
        <span class="door-index">02 / APPLIED RESEARCH</span><strong>Vehicle Intelligence</strong><span>Follow a missing headlamp from photo to report.</span><span class="door-cta">Investigate Vehicle ${icon('arrow')}</span></a>
    </div><footer><span>OFFLINE SCIENCE EXHIBIT</span><span>QWEN2.5-VL-7B / CARDD</span></footer>
  </section>`;
  inspector.innerHTML = '';
}

const pipelineStages = [
  ['CarDD input', 'Start with the photograph.', 'A vehicle photo and a question go into Qwen. Inspect the illustrated headlamp to follow the damage through the assessment.', 'Photo and question', 'Damage assessment task', 'scene', 0, 'Inspect the vehicle', 'report/mask'],
  ['Visual tokens', 'A photo becomes a grid.', 'Reveal the grid to see how a model can work with locations in an image. Several tiles can cover the same headlamp.', 'Image', 'Visual positions', 'pipe', 2, 'Follow the image through the layers', 'report/a3'],
  ['Qwen decoder', 'Follow the broken-lamp signal.', 'Choose a measured layer. The marker shows where we read the model. The caption shows how the vocabulary rank for broken lamps changed across the validation photos.', 'Visual and text positions', 'Internal activity', 'pipe', 3, 'Inspect an internal state', 'api/evidence?mode=showcase'],
  ['Activation capture', 'Pause inside one layer.', 'At one position we save a vector of values. Select a slot to see how a coordinate belongs to that vector.', 'One layer and position', 'A saved vector', 'pipe', 4, 'Read the saved activity', 'report/a5'],
  ['Internal readouts', 'Can a readout flag a missing lamp?', 'A vocabulary readout and a trained detector provide different ways to look for lamp evidence in the saved activity.', 'Internal activity', 'Lamp evidence score', 'scene', 7, 'See how the report changes', 'report/a12'],
  ['Reconstruction', 'What did the word directions capture?', 'Covering the damage changes the internal signal. We can separate the part captured by word directions from the remainder.', 'Clean and masked activity', 'Word-linked part and remainder', 'scene', 6, 'Compare the two parts', 'report/a10'],
  ['Intervention', 'Change the signal and read the report.', 'Choose a saved edit and compare the reported damage. A locally loaded case shows the original and edited labels for that example.', 'A masked input and a recorded edit', 'A saved damage assessment', 'scene', 17, 'Investigate a missing label', 'report/a8'],
  ['Evaluation', 'Which reports deserve another look?', 'Compare the original reports with a rule that adds a lamp label. An added label can help an assessor find a missed lamp or send them to inspect an uncertain case.', 'Saved reports and annotations', 'A comparison for the reviewer', 'scene', 7, 'Compare the reports', 'report/a12'],
];

function pipelineScene() {
  const i = lab.pipeStage ?? 0;
  const [name, headline, explain, input, output, action, dest, cta, source] = pipelineStages[i];
  const selected = lab.pipeCases?.find(c => c.id === lab.pipeCase);
  const currentPrompt = selected?.prompt === 'closed_v2' ? 'Closed prompt 2' : 'Closed prompt 1';
  const example = selected && [0,1,3,6].includes(i) ?
    `<div class="pipeline-case" role="status"><b>${escape(selected.title)} · A8 pilot · ${currentPrompt}</b>${
    i===0 ? `<div>Annotated damage: ${chips(selected.annotation)}<p>The source photograph is not displayed.</p></div>` :
    i===1||i===3 ? `<p>${number(selected.token_positions)} mapped visual positions edited; mask area ${percent(selected.mask_fraction)}. No numerical state or tokenizer trace for this case is shown.</p>` :
    `<p>One recorded A8 prompt pair. The selected method’s saved labels are shown above.</p>`}</div>` :
    `<div class="pipeline-case"><b>${selected ? 'Separate cohort / no linked case record' : 'Schematic, not a recorded trajectory'}</b><p>${selected ? 'This stage does not show measurements from the selected A8 prompt pair. Follow the published evidence separately.' : 'Explore saved aggregates or opt in to a saved A8 prompt pair below.'}</p></div>`;
  const metrics = [
    '4,000 dataset images, not one experimental cohort',
    'A3: 29/34 image-only recoveries versus 0/34 non-image-only',
    'Eight recorded readout layers; no interpolation',
    'A2: full-prefix copy restored 35/36 at block 0 and 0/36 at block 19',
    `A12: ${number(data.showcase.a12.valid_omissions)} eligible omissions compared across four readouts`,
    `A10: ${number(data.showcase.a10.eligible)} eligible restoration pairs`,
    `A8: ${number(data.study.eligible_pairs)} eligible restoration pairs`,
    `A12 direct add: ${data.showcase.a12.recoveries}/${data.showcase.a12.annotated_omissions} annotation-positive omissions recovered`,
  ];
  stage.innerHTML = `<section class="scene-body pipeline-canvas" data-motion="${exhibitMotionPaused ? 'paused' : 'playing'}">${labTitle('Vehicle Intelligence / research pipeline','From pixels to an assessment.','Select a stage to inspect what goes in, what comes out, and which saved experiment tests it.')}
    <div class="pipeline-rail" aria-label="Pipeline stages">${pipelineStages.map(([label],index)=>`<button type="button" id="pipe-${index}" data-action="pipe" data-value="${index}" aria-pressed="${index===i}"><span>${String(index+1).padStart(2,'0')}</span>${icon(['target','layers','layers','mask','book','restore','diff','check'][index])}<b>${label}</b></button>`).join('')}</div>
    <div class="xray-label"><span>${name}</span></div>
    <div class="pipeline-xray" data-xray-stage="${i}">${xrayPanel(i,selected)}</div>${example}</section>`;
  inspector.innerHTML = `${eyebrow('Pipeline X-ray')}<h2>${headline}</h2><p>${explain}</p>
    <dl class="pipeline-io"><dt>INPUT</dt><dd>${input}</dd><dt>OUTPUT</dt><dd>${output}</dd></dl>
    ${xrayControls(i)}
    <div class="action-row">${button(action,dest,cta,{style:'primary',symbol:'arrow'})}</div>
    <details class="technical-detail"><summary>Technical detail and provenance</summary><p>${metrics[i]}</p><p class="fine">Schematic diagram, pinned Qwen2.5-VL-7B research revision <span class="hashes">${escape(data.revision)}</span>. Probe, readout and intervention results are not measurements along a single trajectory.</p><a href="${source}" target="_blank" rel="noopener">Read the published source</a></details>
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
