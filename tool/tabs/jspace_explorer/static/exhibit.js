/* Exhibition views use the Studio's existing canvas, inspector and playback. */
const labContexts = [[-2, 0], [0, 1], [1, 2]];
const labWords = {dog: [1.4, 0.35], lamp: [.3, 1.2], scratch: [.65, -.8], crack: [-.65, 1.0]};
const labGain = [1.25, .75];
const labColors = ['#bb470d', '#235da4', '#327967'];
const labNames = ['lamp', 'scratch', 'crack'];
const labTarget = [1.7, -0.65];
const newLabState = () => ({h: [1, 0.5], curved: false, column: 0, row: 0, delta: .25, averages: false,
  word: 'dog', built: false, productColumn: 0, coeff: [.6, 0, 0, 0], target: [...labTarget], vectorGuess: '',
  fit: false, k: 1, turn: 0, selected: 0, answer: '', challenge: 'a2', guesses: {}, opened: {}});
let lab = newLabState();
let exhibitMotionPaused = false;

const val = (x, digits = 2) => number(Math.abs(x) < 1e-9 ? 0 : x, digits);
const tuple = (r, digits = 2) => `(${r.map(x => val(x, digits)).join(', ')})`;
const labTitle = (number, title, subtitle = '') => `${eyebrow(number)}<h2>${title}</h2>${subtitle ? `<p class="subheading">${subtitle}</p>` : ''}`;
const labRange = (id, text, v, min, max, step) => `<div class="lab-range"><label for="${id}">${text}</label><output id="out-${id}" for="${id}">${val(v)}</output><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${v}" data-lab-range></div>`;
const labNext = (id, text) => `<div class="action-row">${button('scene', id, text, {style: 'primary', symbol: 'arrow'})}</div>`;

const labBrainArtwork = `<path d="M335 132c-39-12-45 45-14 51-5 27 44 37 58 17 18 16 57 7 55-21 36-6 22-57-8-50 0-25-45-33-55-12-10-26-44-14-36 15Z"/><path d="M371 117v79m-36-64 23 17-26 19 23 17m71-56-26 16 22 22-26 19"/>`;

function exhibitEntry() {
  stage.innerHTML = `<div class="attract" data-motion="${exhibitMotionPaused ? 'paused' : 'playing'}">
    <div class="attract-brand">CCC <span>×</span> UIUC <span> / </span> CAPSTONE EXHIBITION</div>
    <div class="attract-art" aria-hidden="true">
      <svg viewBox="0 0 760 320" preserveAspectRatio="xMidYMid meet">
        <defs><pattern id="exhibit-dot" width="25" height="25" patternUnits="userSpaceOnUse"><circle cx="1.5" cy="1.5" r="1" fill="#90adcf" opacity=".27"/></pattern>
        <radialGradient id="exhibit-light"><stop stop-color="#476c9d" stop-opacity=".32"/><stop offset="1" stop-color="#476c9d" stop-opacity="0"/></radialGradient></defs>
        <rect width="760" height="320" fill="url(#exhibit-dot)"/><ellipse cx="385" cy="151" rx="360" ry="130" fill="url(#exhibit-light)"/>
        ${[0,1,2,3,4,5,6].map(i => `<path class="attract-pane" d="M${241+i*38} 102l73 -48v160l-73 48z" style="--i:${i}"/>`).join('')}
        <g class="attract-brain">${labBrainArtwork}</g>
        <g class="attract-wires">${['M83 151C201 151 250 121 376 121S561 107 686 79','M83 151C223 151 258 156 376 156S555 156 686 156','M83 151C206 151 258 185 376 185S561 198 686 234'].map((d,i) => `<path class="wire-base" d="${d}"/><path class="exhibit-signal signal-${i}" pathLength="100" d="${d}"/>`).join('')}</g>
        <g class="attract-words"><text x="655" y="68">dog</text><text x="662" y="145">fox</text><text x="658" y="225">cat</text></g>
        <g class="attract-reference"><path d="M299 228h190M378 64v170M378 202l84-97"/><circle cx="462" cy="105" r="5"/><text x="472" y="105">reference direction</text></g>
        <g class="attract-qwen"><text x="380" y="156" text-anchor="middle">Qwen2.5-VL-7B</text><text x="380" y="180" text-anchor="middle">VISUAL TOKENS → RESIDUAL → READOUT</text></g>
        <g class="attract-car"><image href="static/vehicle.webp" x="16" y="95" width="225" height="130"/><circle cx="175" cy="168" r="14"/><text x="580" y="153">LAMP OMITTED?</text></g>
      </svg>
      <div class="attract-caption"><span>01 / What animal barks?</span><span>02 / Connect a word to a direction</span><span>03 / Find the damage the report missed</span></div>
    </div>
    <p class="attract-scale"><span><b>7B</b> Qwen2.5-VL</span><span><b>4,000</b> CarDD images</span><span><b>${number(data.dictionary.size)}</b> eligible A6 directions</span></p>
  </div>`;
  inspector.innerHTML = `${eyebrow('Interactive scientific exhibit')}<h2>Can you read<br>the mind of an AI?</h2>
    <p>Start with a riddle. Turn words into directions. Then investigate a missing damage report.</p>
    ${labNext(9, 'Start Investigation')}
    <div class="segmented exhibit-shortcuts">${button('exhibit-mode','quick','Quick · 1 min')}${button('exhibit-mode','lab','Laboratory')}${button('exhibit-mode','research','Research evidence')}</div>
    <p class="fine">Animated schematic, not a model trace. Research scenes use saved measurements.</p>`;
}

function riddleScene(cue) {
  if (cue === 'riddle' || cue === 'dog' || cue === 'bridge') {
    renderTeachingRiddle(cue);
    return;
  }
  const answers = ['dog', 'fox', 'cat'];
  stage.innerHTML = `<div class="scene-body lab-night">${labTitle('01 / Teaching model · no inference','What animal barks?','The paths show a tiny teaching model, not Qwen. Try a word, then compare output scores with the two internal coordinates.')}
    <div class="riddle-display" id="riddle-display"></div></div>`;
  inspector.innerHTML = `${eyebrow('Decode an output')}<h2>Make a guess.</h2><form id="riddle-form"><label for="riddle-answer">Type dog, fox or cat</label><div class="search-row"><input id="riddle-answer" maxlength="24" autocomplete="off" value="${escape(lab.answer)}"><button type="submit" class="button">Check</button></div></form>
    <div class="segmented">${answers.map(word => button('riddle', word, word, {on: lab.answer === word})).join('')}</div>
    <p id="riddle-feedback" role="status"></p><h3>How can we connect an internal numerical pattern to a word?</h3>
    ${labNext(10, 'Enter the Jacobian lab')}`;
  updateRiddle();
}

function updateRiddle() {
  const h = [1, .5];
  const z = JSpaceMath.transform(h, false);
  const rows = [['dog', [1.4, .35]], ['fox', [.85, 1.2]], ['cat', [.25, -.75]]];
  $('riddle-display').innerHTML = `<div class="riddle-state"><span>INTERNAL ACTIVITY</span><b>h = ${tuple(h)}</b><b>z = ${tuple(z)}</b></div><svg class="riddle-wires" viewBox="0 0 170 120" aria-hidden="true">${rows.map((_,i) => `<path class="wire-base" d="M1 60C65 60 77 ${20+40*i} 169 ${20+40*i}"/><path class="exhibit-signal signal-${i}" pathLength="100" d="M1 60C65 60 77 ${20+40*i} 169 ${20+40*i}"/>`).join('')}</svg><div class="riddle-scores">${rows.map(([word, w],i) => `<div class="word-${i} ${lab.answer === word ? 'chosen' : ''}"><b>${word}</b><output>${val(JSpaceMath.dot(w,z))}</output></div>`).join('')}<span>OUTPUT SCORES · w · z</span></div>`;
  $('riddle-feedback').textContent = !lab.answer ? 'Select a candidate to compare it with the highest score.' : !rows.some(([w]) => w === lab.answer) ? 'The teaching vocabulary only contains dog, fox and cat.' : lab.answer === 'dog' ? 'Dog has the highest score in this toy. The score is computed from activity; it is not itself a hidden coordinate.' : 'This candidate has a score, but dog has the highest. Candidate scores are not hidden coordinates.';
  inspector.querySelectorAll('[data-action="riddle"]').forEach(b => b.setAttribute('aria-pressed', b.dataset.value === lab.answer));
}

function matrixTable(matrix, interactive = false) {
  return `<table class="lab-matrix" aria-label="Jacobian, output rows and input columns"><thead><tr><th scope="col">J</th><th scope="col">h₁</th><th scope="col">h₂</th></tr></thead><tbody>${matrix.map((row,i) => `<tr><th scope="row">z${i ? '₂' : '₁'}</th>${row.map((v,j) => `<td class="${interactive && (lab.column === j || lab.row === i) ? 'related' : ''}">${interactive ? `<button type="button" id="matrix-${i}-${j}" data-action="lab-cell" data-value="${i}${j}" aria-pressed="${lab.row === i && lab.column === j}" aria-label="Output ${i+1}, input ${j+1}: ${val(v)}">${val(v)}</button>` : val(v)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

function jacobianScene(cue) {
  if (cue === 'nudge' || cue === 'average') {
    renderTeachingJacobian(cue);
    return;
  }
  stage.innerHTML = `<div class="scene-body lab-paper">${labTitle('02 / Live mathematics · 2D teaching model','A small change travels.','A Jacobian is a table of local sensitivities: what changes downstream when you nudge one number upstream?')}
    <div id="jac-visual"></div><div id="jac-context"></div></div>`;
  inspector.innerHTML = `${eyebrow('Perturb one coordinate')}<h2>Move a number.</h2>
    <div class="segmented" aria-label="Toy transform">${button('lab-curve','linear','Linear',{on:!lab.curved})}${button('lab-curve','nonlinear','Nonlinear',{on:lab.curved})}</div>
    ${labRange('lab-h1','Earlier layer h₁',lab.h[0],-2,2,.05)}${labRange('lab-h2','Earlier layer h₂',lab.h[1],-2,2,.05)}
    ${labRange('lab-delta','Nudge Δh',lab.delta,.05,1,.05)}
    <p class="fine">Click a matrix cell to trace its input column and output row.</p>
    ${button('lab-average','',lab.averages ? 'Hide averaging' : 'Show context average',{on:lab.averages})}
    ${labNext(11,'Build a word direction')}`;
  updateJacobian();
}

function updateJacobian() {
  const focus = document.activeElement?.id;
  const m = JSpaceMath.jacobian(lab.h, lab.curved);
  const p = JSpaceMath.perturb(lab.h, lab.curved, lab.column, lab.delta);
  const w = labWords.dog;
  const ordinary = JSpaceMath.dot(w, lab.h), transported = JSpaceMath.dot(w, JSpaceMath.apply(m, lab.h));
  const equations = lab.curved ? 'z₁ = 2h₁ + h₂ + h₁²/4  ·  z₂ = −h₁ + h₂ − h₁h₂/4' : 'z₁ = 2h₁ + h₂  ·  z₂ = −h₁ + h₂';
  const coords = [[45,26],[45,76],[255,26],[255,76]];
  $('jac-visual').innerHTML = `<p class="lab-equation">${equations}</p><div class="jac-diagram"><div class="coordinate-io"><span>EARLIER · h</span>${lab.h.map((x,i) => `<b class="${i === lab.column ? 'active' : ''}">h${i?'₂':'₁'} = ${val(x)}</b>`).join('')}</div>
    <svg viewBox="0 0 300 102" aria-label="Selected input sensitivity to the two outputs" role="img">${[0,1].flatMap(i => [0,1].map(j => {
      const [x,y] = coords[j], [u,v] = coords[i+2], d = `M${x} ${y}C123 ${y} 179 ${v} ${u} ${v}`;
      return `<path class="wire-base ${i === lab.row && j === lab.column ? 'picked' : ''}" d="${d}"/>${j === lab.column ? `<path class="exhibit-signal signal-${i}" pathLength="100" d="${d}"/>` : ''}`;
    })).join('')}</svg><div class="coordinate-io"><span>LATER · z</span>${p.before.map((x,i) => `<b class="${i === lab.row ? 'active' : ''}">z${i?'₂':'₁'} = ${val(x)}</b>`).join('')}</div></div>
    <div class="jac-results">${matrixTable(m,true)}<div><h3>From change to sensitivity</h3><p>h${lab.column+1} + ${val(lab.delta)} → z ${tuple(p.before)} to ${tuple(p.after)}</p><p>Δz / Δh${lab.column+1} = <b>${tuple(p.ratios,3)}</b></p><p class="fine">${lab.curved ? 'Finite nudges estimate the derivative. The matrix shows the exact local slope.' : 'The transform is linear: the measured ratios equal the selected Jacobian column.'}</p></div></div>
    <p class="lab-readout"><b>Toy “dog” score</b> · ordinary w·h <strong>${val(ordinary)}</strong> · ${lab.curved ? 'local ' : ''}transport w·(Jh) <strong>${val(transported)}</strong></p>
    <p class="fine">These omit final norm and softmax for clarity. For nonlinear maps, Jh is a local linear map applied to h, not the actual nonlinear output. Real Qwen uses automatic differentiation (VJPs) on pre-norm residuals, with the final norm and vocabulary head applied after transport.</p>`;
  $('jac-context').innerHTML = lab.averages ? `<h3>Average the same cell across contexts</h3><div class="context-matrices">${labContexts.map((h,i) => `<div style="--context:${i}"><span>h = ${tuple(h,0)}</span>${matrixTable(JSpaceMath.jacobian(h,lab.curved))}</div>`).join('')}<div class="mean-matrix" style="--context:3"><b>Equal-weight mean J̄</b>${matrixTable(JSpaceMath.meanJacobian(labContexts,lab.curved))}</div></div><p class="fine">The fitted model first reduces valid position contributions inside each prompt, then averages successful prompt matrices equally.</p>` : '';
  if (focus?.startsWith('matrix-')) $(focus)?.focus({preventScroll:true});
}

function directionScene(cue) {
  if (cue === 'direction') {
    renderTeachingVector(false);
    return;
  }
  const row = labWords[lab.word], mean = JSpaceMath.meanJacobian(labContexts,lab.curved), d = JSpaceMath.direction(row,labGain,mean);
  const col = lab.productColumn;
  const breakdown = !dualExhibit || !lab.built ? '' : `<section class="transport-work" aria-label="Coordinate products">
    <h3>One transported coordinate is one dot product</h3>
    <div class="segmented">${[0,1].map(i => button('lab-product',i,`Earlier coordinate h${i ? '₂' : '₁'}`,{on:i===col})).join('')}</div>
    <table class="lab-matrix"><thead><tr><th scope="col">Later coordinate</th><th scope="col">Gain-adjusted weight</th><th scope="col">Mean sensitivity</th><th scope="col">Product</th></tr></thead><tbody>
      ${[0,1].map(i=>`<tr><th scope="row">z${i ? '₂' : '₁'}</th><td>${val(d.weighted[i],3)}</td><td>${val(mean[i][col],3)}</td><td class="selected-column">${val(d.products[col][i],3)}</td></tr>`).join('')}</tbody></table>
    <p id="product-result">Sum ${d.products[col].map(x=>val(x,3)).join(' + ')} = <b>${val(d.transported[col],3)}</b> → divided by <b>${val(d.length,4)}</b> = <b>${val(d.unit[col],4)}</b>.</p></section>`;
  stage.innerHTML = `<div class="scene-body lab-paper">${labTitle('03 / Vocabulary transport · 2D teaching model','Build a direction for a word.','The vocabulary already exists. Move its readout row backward through a sensitivity map to get an earlier-layer reference direction.')}
    <ol class="direction-build ${lab.built ? 'built' : ''}">${[
      ['01', 'Take the existing output row', `w = ${tuple(row)}`],
      ['02', 'Apply learned RMS gain', `w ⊙ g = ${tuple(d.weighted,3)} · g = ${tuple(labGain)}`],
      ['03', 'Multiply by the context mean', `(w ⊙ g) J̄ = ${tuple(d.transported,3)}`],
      ['04', 'Normalize to unit L2 length', `d = ${tuple(d.unit,4)} · divide by ${val(d.length,4)}`],
    ].map(([i,title,value],j) => `<li style="--j:${j}"><span>${i}</span><div><b>${title}</b><output>${lab.built ? value : (j === 0 ? value : '—')}</output></div></li>`).join('')}</ol>
    ${breakdown}
    <p class="fine">The learned gain rescales weights; it is not the full input-dependent RMSNorm. Negative atom coordinates are not fitted coefficients.</p></div>`;
  inspector.innerHTML = `${eyebrow('Select a toy vocabulary row')}<h2>Make it measurable.</h2><div class="segmented">${Object.keys(labWords).map(w => button('lab-word',w,w,{on:lab.word===w})).join('')}</div>
    ${button('lab-build','','Build Direction',{style:'primary',symbol:'arrow'})}
    <div class="line-block"><h3>Measured scale · A6</h3><p>151,651 eligible token entries × 3,584 coordinates. Four clean fitting contexts, Qwen2.5-VL-7B post-block 0 → 27, before final normalization.</p>
    <p class="fine">A12 used a separate layer-22 dictionary. This example is a two-dimensional teaching calculation, not a plot of an audited atom.</p></div>
    ${lab.built && dualExhibit ? `<div class="action-row">${button('lab-carry','','Use this direction in reconstruction',{style:'primary'})}</div>` : labNext(12,'Reconstruct an activation')}
    ${labNext(2,'Search the measured dictionary')}`;
}

function vectorsScene(cue) {
  if (cue === 'fit') {
    renderTeachingVector(true);
    return;
  }
  const names = dualExhibit ? [...labNames,'dog'] : labNames;
  stage.innerHTML = `<div class="scene-body lab-paper vector-lab">${labTitle('04 / Sparse reconstruction · 2D teaching model','What did the dictionary miss?','Build an activation from a few word-linked directions. The red arrow is what remains unexplained.')}
    <div id="vector-plot"></div><div id="vector-stats"></div></div>`;
  inspector.innerHTML = `${eyebrow('Select and weight directions')}<h2>Construct a fit.</h2><div class="segmented">${names.map((w,i)=>button('lab-atom',i,w,{on:lab.selected===i})).join('')}</div>
    ${dualExhibit ? `${labRange('lab-t0','Target activity h₁',lab.target[0],-2,2,.05)}${labRange('lab-t1','Target activity h₂',lab.target[1],-2,2,.05)}
      ${button('lab-target','','Use activity from Jacobian')}
      <details class="vector-challenge"><summary>Challenge: can one direction match the target?</summary><div class="segmented">${['Yes','No'].map(g=>button('lab-vector-guess',g,g,{on:lab.vectorGuess===g})).join('')}</div><p id="vector-challenge-result" class="fine" role="status"></p></details>` : ''}
    ${names.map((w,i) => labRange(`lab-c${i}`,`${w} coefficient`,lab.coeff[i],-3,3,.05)).join('')}
    ${labRange('lab-turn','Rotate the coordinate plane',lab.turn,-180,180,5)}
    ${labRange('lab-k','Max active directions K (auto)',lab.k,0,2,1)}
    <div class="segmented">${button('lab-fit','manual','Manual',{on:!lab.fit})}${button('lab-fit','auto','Auto sparse fit',{on:lab.fit})}</div>
    <p class="fine">Auto-fit minimizes L2 residual over every support of size ≤ K with signed least squares. More directions can improve this toy fit without improving model behavior.</p>
    ${dualExhibit ? labNext(16,'Try the dictionary experiments') : ''}${labNext(2,'Explore measured token directions')}`;
  updateVectors();
}

function labVectorArrow(toScreen, from, to, color, weight, dash = '') {
  const [x, y] = toScreen(from);
  const [endX, endY] = toScreen(to);
  if (Math.hypot(endX - x, endY - y) < .5) {
    return `<circle cx="${endX}" cy="${endY}" r="3" fill="${color}"/>`;
  }
  const angle = Math.atan2(endY - y, endX - x);
  const head = offset => `${endX - 9 * Math.cos(angle + offset)} ${endY - 9 * Math.sin(angle + offset)}`;
  return `<g fill="none" stroke="${color}" stroke-width="${weight}">
    <path d="M${x} ${y} L${endX} ${endY}" ${dash ? `stroke-dasharray="${dash}"` : ''}/>
    <path d="M${head(-.46)} L${endX} ${endY} L${head(.46)}"/>
  </g>`;
}

function updateVectors() {
  const names = dualExhibit ? [...labNames,'dog'] : labNames;
  const target = dualExhibit ? lab.target : labTarget;
  const mean = JSpaceMath.meanJacobian(labContexts,lab.curved);
  const atoms = names.map(w => JSpaceMath.direction(labWords[w],labGain,mean).unit);
  const auto = JSpaceMath.sparseFit(target,atoms,lab.k);
  const manual = lab.coeff.slice(0,names.length);
  const manualError = JSpaceMath.reconstruct(target, atoms, manual).relative;
  const autoError = JSpaceMath.reconstruct(target, atoms, auto).relative;
  const coeff = lab.fit ? auto : manual;
  const fit = JSpaceMath.reconstruct(target,atoms,coeff);
  const angle = lab.turn*Math.PI/180, c=Math.cos(angle), s=Math.sin(angle);
  let partial = [0,0];
  const cumulative = atoms.map((a,i) => (partial = partial.map((v,j)=>v+coeff[i]*a[j])));
  const extent = Math.max(1.95, JSpaceMath.norm(target)*1.08, ...cumulative.map(v=>JSpaceMath.norm(v)*1.08));
  const pt = ([x,y]) => [310+(x*c-y*s)*142/extent,160-(x*s+y*c)*142/extent];
  const origin = [0,0];
  const arrow = (...args) => labVectorArrow(pt, ...args);
  let sum = origin;
  const color = i => labColors[i] ?? '#6b5691';
  const adds = atoms.map((a,i) => { const next=sum.map((v,j)=>v+coeff[i]*a[j]); const line=arrow(sum,next,color(i),2,'4 3'); sum=next; return line; });
  $('vector-plot').innerHTML = `<svg viewBox="0 0 620 320" role="img" aria-label="Rotatable schematic. Shows target, sum of weighted directions, and the residual from sum to target.">
    <defs><pattern id="vector-grid" width="23" height="23" patternUnits="userSpaceOnUse"><path d="M23 0H0V23" fill="none" stroke="#d6dce0"/></pattern></defs><rect width="620" height="320" fill="url(#vector-grid)"/>
    ${arrow([-extent,0],[extent,0],'#8899a7',1)}${arrow([0,-extent],[0,extent],'#8899a7',1)}
    ${atoms.map((a,i) => arrow(origin,a,color(i),lab.selected===i ? 4 : 2)).join('')}${adds.join('')}
    ${arrow(origin,target,'#152e49',4)}${arrow(origin,fit.approx,'#096257',3)}${arrow(fit.approx,target,'#ab3545',4,'6 4')}
    </svg><div class="vector-key"><span>● Target ${tuple(target)}</span><span>● Reconstruction ${tuple(fit.approx)}</span><span>● Remainder ${tuple(fit.residual)}</span></div>`;
  const a = atoms[lab.selected], dot = JSpaceMath.dot(target,a), length = JSpaceMath.norm(target);
  const rate = v => v === null ? 'undefined (zero target)' : percent(v,1);
  $('vector-stats').innerHTML = `<p><b>${names[lab.selected]} · target dot product</b> ${val(dot,3)} · <b>cosine</b> ${length ? val(dot/(JSpaceMath.norm(a)*length),3) : 'undefined (zero target)'}
    <br><b>${lab.fit ? 'Auto' : 'Manual'} coefficients</b> ${tuple(coeff,3)} · <b>relative error</b> ${rate(fit.relative)} · <b>explained energy</b> ${rate(fit.explained)}</p>
    <p class="fine">Manual error ${rate(manualError)} · auto at K≤${lab.k}: ${rate(autoError)}. Relative error = ‖target − sum‖₂ / ‖target‖₂. Explained energy = 1 − relative error² (can be negative). This is not the 3,584-dimensional representation.</p>`;
  if (dualExhibit && lab.vectorGuess) {
    const one = JSpaceMath.reconstruct(target, atoms, JSpaceMath.sparseFit(target, atoms, 1));
    $('vector-challenge-result').textContent = `You chose ${lab.vectorGuess}. ${length ? `Best one-direction residual norm: ${val(JSpaceMath.norm(one.residual),4)}. ${JSpaceMath.norm(one.residual) < 1e-9 ? 'It matches within numerical tolerance.' : 'One direction is not enough for this target.'}` : 'The zero target needs no direction.'}`;
  }
  inspector.querySelectorAll('[data-action="lab-fit"]').forEach(b => b.setAttribute('aria-pressed',(b.dataset.value==='auto')===lab.fit));
}

function labAction(action, value) {
  if (action === 'riddle') { lab.answer = value; $('riddle-answer').value = value; updateRiddle(); return true; }
  if (!action.startsWith('lab-')) return false;
  if (action === 'lab-cell') { [lab.row,lab.column]=[...value].map(Number); updateJacobian(); return true; }
  if (action === 'lab-curve') lab.curved = value === 'nonlinear';
  if (action === 'lab-average') lab.averages = !lab.averages;
  if (action === 'lab-word') { lab.word = value; lab.built = false; }
  if (action === 'lab-build') lab.built = true;
  if (action === 'lab-product') lab.productColumn = Number(value);
  if (action === 'lab-target') { lab.target = [...lab.h]; lab.vectorGuess = ''; }
  if (action === 'lab-carry') {
    lab.selected = [...labNames,'dog'].indexOf(lab.word);
    lab.coeff = lab.coeff.map((_,i) => i === lab.selected ? 1 : 0);
    lab.fit = false;
    go(12);
    return true;
  }
  if (action === 'lab-vector-guess') {
    lab.vectorGuess = value;
    inspector.querySelectorAll('[data-action="lab-vector-guess"]').forEach(b => b.setAttribute('aria-pressed',b.dataset.value===value));
    updateVectors();
    return true;
  }
  if (action === 'lab-fit') lab.fit = value === 'auto';
  if (action === 'lab-atom') lab.selected = Number(value);
  render();
  return true;
}

function labInput(input) {
  if (!input.matches('[data-lab-range]')) return false;
  const v = Number(input.value);
  $(`out-${input.id}`).value = val(v);
  if (input.id === 'lab-h1' || input.id === 'lab-h2') { lab.h[input.id.endsWith('1') ? 0 : 1] = v; updateJacobian(); }
  if (input.id === 'lab-delta') { lab.delta=v; updateJacobian(); }
  if (input.id === 'lab-t0' || input.id === 'lab-t1') { lab.target[Number(input.id.at(-1))]=v; updateVectors(); }
  if (input.id.startsWith('lab-c')) { const i=Number(input.id.at(-1)); lab.coeff[i]=v; lab.selected=i; lab.fit=false; updateVectors(); inspector.querySelectorAll('[data-action="lab-atom"]').forEach(b => b.setAttribute('aria-pressed',Number(b.dataset.value)===i)); }
  if (input.id === 'lab-turn') { lab.turn=v; updateVectors(); }
  if (input.id === 'lab-k') { lab.k=v; updateVectors(); }
  return true;
}

// The capstone player's manual cues reuse the four Laboratory scenes. Their
// teaching inputs are fixed so revisiting a cue reproduces its diagram.
function renderTalkTeaching(cue) {
  inspector.replaceChildren();
  if (cue === 'riddle') {
    teachingWord = 'dog';
    teachingWordChosen = false;
  }
  if (cue === 'riddle' || cue === 'dog' || cue === 'bridge') riddleScene(cue);
  if (cue === 'nudge' || cue === 'average') jacobianScene(cue);
  if (cue === 'direction') directionScene(cue);
  if (cue === 'fit') vectorsScene(cue);
}

function renderTeachingRiddle(cue) {
  let frame = stage.querySelector('.riddle-film');
  if (!frame) {
    stage.innerHTML = `<section class="riddle-film" aria-label="The barking riddle">
      <div class="riddle-atmosphere" aria-hidden="true"></div>
      <img class="riddle-portrait" src="static/teaching/riddle-brain.webp" alt="Blue brain illustration from the capstone presentation">
      <svg class="riddle-ribbons" viewBox="0 0 1000 560" preserveAspectRatio="none" aria-hidden="true">
        <path class="riddle-echo" pathLength="1" d="M724 276C597 253 594 300 497 316S377 347 299 349"/>
        <path class="riddle-echo" pathLength="1" d="M724 276C598 269 609 326 514 347S395 357 299 376"/>
        <path class="riddle-filament" pathLength="1" d="M724 276C608 233 576 235 503 244S348 265 290 245"/>
      </svg>
      <div class="riddle-prompt"><h2>What animal<br><em>barks?</em></h2><p>Hold your answer for a moment.</p></div>
      <div class="riddle-reveal" inert>
        <p class="riddle-caption">Illustrated word signals</p>
        <h2>dog<span>.</span></h2><p class="riddle-strength">Stronger signal</p>
        <div class="riddle-alternatives">
          <span>fox</span><span>wolf</span><small>Weaker signals</small>
        </div>
      </div>
      <div class="riddle-bridge" inert>
        <header><h2>Why did <em>dog</em> stand out?</h2>
          <p>Change an earlier signal. Watch what happens to the word’s score.</p></header>
        <div class="bridge-connection" role="img" aria-label="A schematic connects one adjustable early signal to a later score for the word dog.">
          <div class="bridge-input"><span>Earlier signal</span><i aria-hidden="true"></i></div>
          <svg class="bridge-filament" viewBox="0 0 400 80" preserveAspectRatio="none" aria-hidden="true">
            <path d="M0 48C115 48 174 73 251 44S338 21 399 21"/>
            <path class="bridge-pulse" pathLength="1" d="M0 48C115 48 174 73 251 44S338 21 399 21"/>
          </svg>
          <div class="bridge-readout"><span>Word score</span><b>dog</b></div>
        </div>
      </div>
    </section>`;
    frame = stage.firstElementChild;
  }
  frame.dataset.frame = cue;
  frame.querySelector('.riddle-prompt').inert = cue !== 'riddle';
  frame.querySelector('.riddle-reveal').inert = cue !== 'dog';
  frame.querySelector('.riddle-bridge').inert = cue !== 'bridge';
}

function renderTeachingJacobian(cue) {
  if (cue === 'nudge') {
    const fromRiddle = stage.querySelector('.riddle-film[data-frame="bridge"]');
    stage.innerHTML = `<section class="teaching-page teaching-nudge${fromRiddle ? ' nudge-match' : ''}">
      <header><p class="teaching-context">Inside a teaching model</p><h2>Give one signal a nudge.</h2></header>
      <div class="nudge-instrument">
        <div class="nudge-value"><span>Earlier signal</span>
          <div class="nudge-control"><label for="talk-nudge">Try a nudge</label>
            <input id="talk-nudge" type="range" min="0" max=".65" step=".01" value=".4">
            <div class="nudge-limits" aria-hidden="true"><span>None</span><span>Larger</span></div>
          </div></div>
        <svg class="nudge-wire" viewBox="0 0 240 80" preserveAspectRatio="none" aria-hidden="true">
          <path d="M1 23C98 23 128 56 239 56"/><path class="nudge-travel" pathLength="1" d="M1 23C98 23 128 56 239 56"/></svg>
        <div class="nudge-value"><span>Later response</span><strong id="nudge-after"></strong><small>below its starting value</small></div>
      </div>
      <p class="teaching-takeaway">The <b>Jacobian</b> records how strongly the later signals respond.</p>
    </section>`;
    const slider = stage.querySelector('#talk-nudge');
    // A label click in Safari activates the range without moving keyboard focus.
    slider.addEventListener('click', () => slider.focus({preventScroll: true}));
    const after = stage.querySelector('#nudge-after');
    function update() {
      const step = Number(slider.value);
      const measured = JSpaceMath.perturb(labContexts[1], true, 0, step);
      const drop = (measured.before[1] - measured.after[1]) / measured.before[1];
      after.textContent = percent(drop, 0);
      slider.style.setProperty('--nudge-position', percent(step / Number(slider.max), 2));
      slider.setAttribute('aria-valuetext', step === 0 ? 'No nudge. Response at its starting value.' :
        `Later response ${after.textContent} below its starting value.`);
    }
    slider.addEventListener('input', update);
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      update();
      return;
    }
    let animation;
    const start = performance.now();
    function nudge(now) {
      if (!slider.isConnected) return;
      const progress = Math.min(1, (now - start) / 900);
      slider.value = String(.4 * (1 - (1 - progress) ** 3));
      update();
      if (progress < 1) animation = requestAnimationFrame(nudge);
    }
    slider.addEventListener('input', () => cancelAnimationFrame(animation), {once: true});
    slider.addEventListener('pointerdown', () => cancelAnimationFrame(animation), {once: true});
    nudge(start);
    return;
  }
  const matrices = labContexts.map(point => JSpaceMath.jacobian(point, true));
  const mean = JSpaceMath.meanJacobian(labContexts, true);
  const maps = [...matrices, mean];
  const sentences = ['The <b>dog</b> barked.', 'A guide <b>dog</b> helped.', 'The <b>dog</b> chased a ball.'];
  const scale = Math.max(...maps.flat(2).map(Math.abs));
  function heatMap(matrix) {
    const squares = matrix.flatMap((row, r) => row.map((value, c) => {
      const x = 3 + 50*c, y = 3 + 50*r;
      return `<rect x="${x}" y="${y}" width="44" height="44" rx="3" fill="${value < 0 ? '#b95737' : '#176d81'}" fill-opacity="${.19 + .76 * Math.abs(value) / scale}"/>
        ${r === 1 && c === 0 ? `<rect x="${x}" y="${y}" width="44" height="44" rx="3" fill="none" stroke="#162f45" stroke-width="3"/>` : ''}`;
    })).join('');
    return `<svg viewBox="0 0 100 100" role="img" aria-label="Outlined connection has sensitivity ${val(matrix[1][0])}">${squares}</svg>`;
  }
  const diagrams = matrices.map((matrix,i) => `<figure style="--order:${i}"><figcaption>${sentences[i]}</figcaption>${heatMap(matrix)}</figure>`).join('');
  stage.innerHTML = `<section class="teaching-page teaching-average">
    <header><p class="teaching-context">Illustrated contexts · teaching model</p><h2>One word, many contexts.</h2></header>
    <div class="context-strip">${diagrams}<span class="context-merge" aria-hidden="true">→</span>
      <figure class="context-result" style="--order:3"><figcaption>Average map</figcaption>${heatMap(mean)}</figure>
    </div>
    <p class="teaching-takeaway">Average the same connection across examples. The outline follows the one we nudged.</p>
    <details class="teaching-calculation"><summary>See calculation</summary>
      <p>The sentences illustrate contexts. The colored maps are computed in the two-dimensional teaching model. Each row is a later value, each column an earlier one.</p>
      <div class="teaching-exact-maps">${maps.map((matrix,i) => `<figure><figcaption>${i<3 ? 'Example '+(i+1):'Average'}</figcaption>${matrixTable(matrix)}</figure>`).join('')}</div>
    </details></section>`;
}

let teachingWord = 'dog';
let teachingWordChosen = false;
function renderTeachingVector(fitting) {
  const mean = JSpaceMath.meanJacobian(labContexts, true);
  const target = [.8, 1.9];
  const choices = ['dog','lamp'];
  const title = fitting ? 'What can this word explain?' : 'Give a word a direction.';
  const subtitle = fitting ? 'The green arrow shows what the word explains. The dashed gap is the remainder.' :
    'Trace the word back through the average map. The arrow shows where to look inside the model.';
  stage.innerHTML = `<section class="teaching-page teaching-direction">
    <header><p class="teaching-context">${fitting ? 'Reading with J-Space' : 'The word dictionary'}</p><h2>${title}</h2></header>
    <div class="direction-lab"><div class="word-palette"><div class="word-choices" aria-label="Choose a word">
      ${choices.map(word => `<button type="button" data-teaching-word="${word}">${word}</button>`).join('')}</div>
      <p>${subtitle}</p><div class="fit-key" ${fitting ? '' : 'hidden'}><span>Captured signal</span><span>Word-linked fit</span><span>Remainder</span></div></div>
      <svg class="direction-plane" viewBox="0 0 500 280" role="img" aria-label="Word direction shown on an illustrative two-dimensional plane">
        <defs><pattern id="word-plane-grid" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M24 0H0V24" fill="none" stroke="#cedbdb" stroke-width=".8"/></pattern></defs>
        <rect x="0" y="0" width="500" height="280" fill="url(#word-plane-grid)"/>
        <path d="M13 251H489M173 267V9" fill="none" stroke="#91a6ad"/>
        <g class="word-arrows"></g><circle cx="173" cy="251" r="4" fill="#17374d"/>
      </svg></div></section>`;
  const graph = stage.querySelector('.word-arrows');
  const buttons = stage.querySelectorAll('[data-teaching-word]');
  function setWord(word) {
    teachingWord = word;
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.teachingWord === word)));
    const unit = JSpaceMath.direction(labWords[word], labGain, mean).unit;
    const weight = Math.max(0, JSpaceMath.dot(target, unit));
    const fit = JSpaceMath.reconstruct(target, [unit], [weight]);
    const point = ([x,y]) => [173 + x*113, 251 - y*113];
    const arrow = (from,to,color,width,dash) => labVectorArrow(point,from,to,color,width,dash);
    const endpoint = fitting ? fit.approx : unit;
    const [x,y] = point(endpoint);
    graph.innerHTML = `${fitting ? arrow([0,0],target,'#17374d',3) : ''}
      ${arrow([0,0],endpoint,'#087f78',4)}
      ${fitting ? arrow(endpoint,target,'#b24e30',3,'7 6') : ''}
      <text class="vector-word-label" x="${x+12}" y="${y+17}">${word}</text>`;
    graph.parentElement.setAttribute('aria-label', fitting ? `The ${word} fit, captured signal, and remaining gap.` : `The output for ${word} gives an earlier-layer direction.`);
  }
  buttons.forEach(b => b.addEventListener('click', () => {
    teachingWordChosen = true;
    setWord(b.dataset.teachingWord);
  }));
  setWord(teachingWordChosen ? teachingWord : (fitting ? 'lamp' : 'dog'));
}
