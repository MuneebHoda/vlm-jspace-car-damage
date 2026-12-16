/* X-ray panels: geometry is illustrative unless an explicit saved measurement is shown. */
const xrayMethods = [['native','Native restoration'],['svd_k25','SVD K=25'],['jspace_ols_k25','J-Space OLS K=25'],['random_k25','Random K=25']];
const xrayReadouts = ['Supervised probe','Ordinary vocabulary','Jacobian vocabulary','Sparse J-Space'];
const activationLabels = ['h₀','h₁','h₂','h₃','h₄','…','h₃₅₈₃'];

function xrayLampLayers() {
  return data.readouts.filter(row => row.concept === 'lamp broken' && row.method === 'jacobian')
    .sort((a, b) => a.layer - b.layer);
}

function xrayLampObservation(row, previous, layers) {
  if (!previous) return 'The first measured layer gives us a starting point.';
  if (row.rank === Math.min(...layers.map(layer => layer.rank))) return 'Broken lamp is closest to the front of the vocabulary at this measured layer.';
  if (row.rank === previous.rank) return `Broken lamp has the same rank as at layer ${previous.layer}.`;
  const change = row.rank < previous.rank ? 'closer to' : 'farther from';
  return `Broken lamp ranks ${change} the front of the vocabulary than at layer ${previous.layer}.`;
}

function xrayPanel(i, entry) {
  if (i === 0) return `<div class="xray-art xray-vehicle">${vehicle({target:state.region || 'lamp broken',inspect:Boolean(state.region), allPins:true})}
    <p class="xray-caption">${state.region ? `Illustrated region: <strong>${escape(label(state.region))}</strong>` : 'Select a marker to inspect an illustrated damage region.'}</p></div>`;
  if (i === 1) return `<div class="xray-art token-art" style="--tokenized:${(lab.tokenProgress ?? 0)/100}">
    <svg viewBox="0 0 800 342" role="img" aria-label="Illustration transitioning to a schematic visual-token grid, not recorded geometry">
    <defs><clipPath id="xray-tile-area"><rect x="36" y="22" width="548" height="290" rx="5"/></clipPath><pattern id="xray-grid" width="34.25" height="29" patternUnits="userSpaceOnUse"><path d="M0 29V0H34.25" fill="none" stroke="#acdbfb" stroke-width="1.2"/></pattern></defs>
    <image href="static/vehicle.webp" x="36" y="22" width="548" height="290" preserveAspectRatio="xMidYMid slice" clip-path="url(#xray-tile-area)"/>
    <g class="token-reveal"><rect x="36" y="22" width="548" height="290" fill="#173f65" opacity=".4"/><rect x="36" y="22" width="548" height="290" fill="url(#xray-grid)"/>
    <path class="wire-base" d="M585 167C630 167 645 124 672 124M585 167H672M585 167C630 167 645 210 672 210"/>
    ${[124,167,210].map((y,k)=>`<rect class="token-cell" x="673" y="${y-11}" width="${56-k*10}" height="22" rx="3"/>`).join('')}</g></svg>
    <p class="xray-caption">Schematic grid and token sequence — not the processor’s recorded geometry.</p></div>`;
  if (i === 2) {
    const layers = xrayLampLayers();
    if (!layers.length) return '<p>The saved lamp readouts are unavailable.</p>';
    const selected = Math.max(0, layers.findIndex(row => row.layer === lab.xrayLayer));
    const current = layers[selected];
    return `<div class="xray-art decoder-art"><svg viewBox="0 0 800 344" role="img" aria-label="Translucent schematic decoder planes and highlighted inspection site">
      ${layers.map(({layer:b},k)=>`<g class="xray-plane ${b===current.layer?'plane-active':''}" transform="translate(${116+76*k} 0)"><path d="m0 117 64-67v168l-64 64z"/><text x="24" y="302" text-anchor="middle">${b}</text></g>`).join('')}
      ${[113,163,218].map((y,k)=>`<path class="wire-base" d="M30 ${y}H760"/><path class="exhibit-signal signal-${k}" pathLength="100" d="M30 ${y}H760"/>`).join('')}
      <text x="33" y="330">VISUAL + TEXT</text><text x="766" y="330" text-anchor="end">RESIDUAL STREAM →</text></svg>
      <div class="xray-layer-reading">
        <strong>Layer ${current.layer}</strong>
        <p>${xrayLampObservation(current, layers[selected - 1], layers)}</p>
        <details><summary>How we measured this</summary><p>The Jacobian readout ranked words in each layer. On validation photos annotated with a broken lamp, the median rank for that concept here was ${number(current.rank)}. A smaller rank places it nearer the front. The planes illustrate the decoder.</p></details>
      </div></div>`;
  }
  if (i === 3) {
    const coordinate = lab.captureCoordinate ?? 0;
    return `<div class="xray-art state-art"><div class="state-header"><span>RESIDUAL CAPTURE</span><strong>${number(data.dictionary.width)} coordinates</strong></div>
      <div class="state-strip" aria-label="Schematic residual-state coordinates">${activationLabels.map((sym,k)=>`<div class="${k===coordinate?'state-selected':''}">${sym}</div>`).join('')}</div>
      <div class="state-magnify">${activationLabels[coordinate]}<small>${coordinate===5?'Many coordinates omitted from schematic':'Coordinate slot, value not shown'}</small></div>
      <p class="xray-caption">A6 early-site representation width; these coordinate placeholders are not a recorded state or a preview of A12’s layer-22 features.</p></div>`;
  }
  if (i === 4) {
    const key = lab.xrayMetric ?? 'average_precision';
    const a12 = data.showcase.a12;
    return `<div class="xray-art measured-art">${eyebrow('A12 · Matched omission scoring')}
      <h3>${key==='average_precision'?'Average precision':'AUROC'}</h3>
      <div class="measurements">${a12.readouts.map((r,k)=>bar(xrayReadouts[k],r[key],number(r[key],4),k?'cool':'warm')).join('')}</div>
      <p class="xray-caption">Same ${a12.valid_omissions} eligible omissions for all four readouts. These compare detection, not whether the feature controls generation.</p></div>`;
  }
  if (i === 5) {
    const strength = lab.xrayStrength ?? 'natural';
    const a10 = data.showcase.a10;
    return `<div class="xray-art measured-art">${eyebrow('A10 · Component versus remainder')}
      <div class="xray-split" aria-label="Full donor change equals the J-Space component plus the remainder"><strong>Δ<small>Full donor change</small></strong><span>=</span><strong>J<small>Compact component</small></strong><span>+</span><strong>r<small>Unexplained remainder</small></strong></div>
      ${a10[strength].map((arm,k)=>bar(k?'Remainder':'J-Space component',arm.recovered/a10.eligible,`${arm.recovered}/${a10.eligible} recoveries`,k?'cool':'warm')).join('')}
      <p class="xray-caption">Diagram shows the decomposition, not its magnitude or angle. Bars are measured behavioral outcomes at ${strength==='matched'?'equal':'natural'} strength.</p></div>`;
  }
  if (i === 6) {
    const method = lab.xrayMethod ?? 'native';
    const outcome = entry?.outputs[method];
    const m = data.study.methods[method];
    return `<div class="xray-art measured-art">${eyebrow(entry?'A8 engineering pilot · same saved prompt':'A8 · Aggregate evaluation')}
      <div class="edit-strip"><span>MASKED INPUT</span>${icon('arrow')}<b>MAPPED VISUAL POSITIONS</b>${icon('arrow')}<span>SAVED OUTPUT</span></div>
      ${entry ? `<div class="edit-reports"><div><h3>Masked</h3>${chips(entry.outputs.masked?.labels)}</div><div><h3>${escape(m.label)}</h3>${outcome?.valid === false ? '<p>Saved response could not be parsed.</p>' : chips(outcome?.labels)}</div></div>` :
        `<h3>${escape(m.label)}</h3>${bar('Target recoveries',m.restored/data.study.eligible_pairs,`${m.restored}/${data.study.eligible_pairs}`, 'warm')}`}
      <p class="xray-caption">Highlighted position strip is schematic. Method selection opens a saved outcome; no inference is run.</p></div>`;
  }
  const a12 = data.showcase.a12, after = lab.xrayAfter === 'after';
  const metrics = [['Lamp precision','lamp_precision'],['Lamp recall','lamp_recall'],['Multilabel micro-F1','micro_f1']];
  return `<div class="xray-art measured-art">${eyebrow('A12 · Direct output correction, not steering')}
    <h3>${after?'Frozen direct-add policy':'Original Qwen assessment'}</h3>
    <div class="measurements">${metrics.map(([name,key])=>{const v=a12.metrics[key][Number(after)];return bar(name,v,percent(v),after?'warm':'cool');}).join('')}</div>
    <p class="xray-caption"><b>${after?a12.recoveries:0}/${a12.annotated_omissions}</b> annotated omissions recovered · <b>${after?a12.annotation_negative_additions:0}</b> annotation-negative additions. No non-lamp labels are changed by this policy.</p></div>`;
}

function xrayControls(i) {
  const choice = (name,options,active)=>`<div class="segmented" aria-label="${name}">${options.map(([key,title])=>button(name,key,title,{on:String(active)===String(key)})).join('')}</div>`;
  if (i === 1) return labRange('xray-token','Reveal schematic token grid',lab.tokenProgress ?? 0,0,100,5);
  if (i === 2) {
    const layers = xrayLampLayers();
    return choice('xray-layer',layers.map(({layer}) => [layer, `Layer ${layer}`]),lab.xrayLayer ?? layers[0]?.layer);
  }
  if (i === 3) return choice('xray-coordinate',activationLabels.map((sym,k)=>[k,sym]),lab.captureCoordinate ?? 0);
  if (i === 4) return choice('xray-metric',[['average_precision','Average precision'],['auroc','AUROC']],lab.xrayMetric ?? 'average_precision');
  if (i === 5) return choice('xray-strength',[['natural','Natural strength'],['matched','Equal strength']],lab.xrayStrength ?? 'natural');
  if (i === 6) return choice('xray-method',xrayMethods,lab.xrayMethod ?? 'native');
  if (i === 7) return choice('xray-policy',[['before','Baseline'],['after','Direct correction']],lab.xrayAfter ?? 'before');
  return '';
}

function xrayAction(action,value) {
  if (!action.startsWith('xray-')) return false;
  if (action==='xray-layer') lab.xrayLayer=Number(value);
  if (action==='xray-coordinate') lab.captureCoordinate=Number(value);
  if (action==='xray-metric') lab.xrayMetric=value;
  if (action==='xray-strength') lab.xrayStrength=value;
  if (action==='xray-method') lab.xrayMethod=value;
  if (action==='xray-policy') lab.xrayAfter=value;
  render();
  return true;
}

function xrayInput(input) {
  if (input.id !== 'xray-token') return false;
  lab.tokenProgress=Number(input.value);
  $('out-xray-token').value=`${lab.tokenProgress}%`;
  stage.querySelector('.token-art').style.setProperty('--tokenized',lab.tokenProgress/100);
  return true;
}
