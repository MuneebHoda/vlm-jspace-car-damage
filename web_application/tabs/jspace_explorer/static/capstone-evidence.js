// The report uses the frozen 7B vocabulary. Layer panes replay one original run or the validation medians.
'use strict';

let capstoneHeadlightPieces;

function renderTalkEvidence(key, forward = false) {
  inspector.replaceChildren();
  capstoneLayerReadout(key === 'layer-later', forward);
}

// The annotated report can be read without opening this optional token demonstration.
function mountCapstoneVocabulary(lexicon) {
  const lampPieces = data.readouts.find(row => row.concept === 'lamp broken')?.pieces;
  lexicon.innerHTML = `<div class="cut-phrases" role="group" aria-label="Choose a recorded description">
      <button type="button" data-phrase="lamp" aria-pressed="true">Broken lamp</button>
      <button type="button" data-phrase="headlight" aria-pressed="false">Broken headlight</button>
    </div>
    <div class="cut-token-result" aria-live="polite">
      <span class="cut-token-label">Qwen reads the phrase in pieces called tokens</span>
      <div class="cut-tokens"></div>
    </div>`;
  const piecesArea = lexicon.querySelector('.cut-tokens');
  function showPieces(pieces) {
    piecesArea.replaceChildren();
    if (!pieces?.length) {
      piecesArea.textContent = 'Token record unavailable';
      return;
    }
    pieces.forEach((piece, i) => {
      const token = document.createElement('span');
      token.className = 'cut-token';
      token.style.setProperty('--token-order', i);
      token.textContent = piece.trim();
      piecesArea.append(token);
    });
  }
  showPieces(lampPieces);
  lexicon.addEventListener('click', async event => {
    const chosen = event.target.closest('button[data-phrase]');
    if (!chosen || chosen.getAttribute('aria-pressed') === 'true') return;
    for (const option of lexicon.querySelectorAll('button')) {
      option.setAttribute('aria-pressed', String(option === chosen));
    }
    if (chosen.dataset.phrase === 'lamp') return showPieces(lampPieces);
    piecesArea.textContent = 'Reading the token index…';
    try {
      // The second frozen lamp alias in concept-spec.json is "broken headlight".
      // Its component IDs are resolved against the same local token index as the observatory.
      if (!capstoneHeadlightPieces) {
        capstoneHeadlightPieces = Promise.all([10865, 1968, 4145].map(async id => {
          const response = await fetch(`api/dictionary?token_id=${id}`);
          if (!response.ok) throw Error('Token lookup failed');
          const {entries} = await response.json();
          return entries.find(row => row.id === id)?.piece;
        })).then(pieces => {
          if (pieces.some(piece => typeof piece !== 'string')) throw Error('Token missing');
          return pieces;
        }).catch(error => {
          capstoneHeadlightPieces = undefined;
          throw error;
        });
      }
      const pieces = await capstoneHeadlightPieces;
      if (chosen.getAttribute('aria-pressed') === 'true') showPieces(pieces);
    } catch {
      if (chosen.getAttribute('aria-pressed') === 'true') showPieces(null);
    }
  });
}

function capstoneLayerReadout(widerStudy, forward) {
  const cohort = data.readouts.filter(row => row.concept === 'lamp broken' &&
    row.method === 'jacobian' && Number.isFinite(row.rank)).sort((a, b) => a.layer - b.layer);
  if (!cohort.length) {
    stage.innerHTML = '<section class="cut-evidence-scene cut-layers"><h2>Saved layer readings are unavailable.</h2></section>';
    return;
  }
  const record = talkPhoto?.caseRecord;
  const photo = record?.layerRanks;
  const hasPhoto = Array.isArray(photo) && photo.length === cohort.length &&
    photo.every((row, i) => row?.layer === cohort[i].layer && Number.isInteger(row.rank) && row.rank >= 1);
  const individual = !widerStudy && hasPhoto;
  const samples = individual ? photo : cohort;
  const reveal = individual || widerStudy;
  const best = samples.reduce((a, b) => a.rank < b.rank ? a : b);
  const midIndex = samples.indexOf(best);
  const lastRank = Math.max(2, ...cohort.map(row => row.rank), ...(hasPhoto ? photo.map(row => row.rank) : []));

  // Keep the instrument on the stage while changing from a photograph to a cohort.
  // Marks land at measured ranks. There is no animated curve or inferred value between layers.
  let scene = stage.querySelector('.cut-layers[data-instrument]');
  if (!scene) {
    const panes = samples.map((row, i) => {
      const x = 95 + 834 * i / Math.max(1, samples.length - 1);
      return `<g class="cut-slice" data-index="${i}" transform="translate(${x} 0)">
        <path class="cut-slice-side" d="M-34 45L27 17l7 3-61 28z M27 17l7 3v209l-7-3z"/>
        <path class="cut-slice-body" d="M-34 45L27 17v209l-61 28z"/>
        <path class="cut-engraving" d="M-26 85l46-21m-46 60 46-21m-46 60 46-21m-46 60 46-21"/>
        <g class="cut-sample">
          <path class="cut-signal-halo" d="M-33 14L26 -13"/>
          <path class="cut-signal-edge" d="M-33 14L26 -13"/>
          <circle class="cut-signal-mark" cx="0" cy="-1" r="5"/>
        </g>
      </g>`;
    }).join('');
    stage.innerHTML = `<section class="cut-evidence-scene cut-layers" data-instrument>
      <header class="cut-readout-header">
        <div><p class="cut-evidence-kicker"></p><h2></h2><p class="cut-layer-intro"></p></div>
        <img class="cut-case-image" alt="" hidden>
      </header>
      <figure class="cut-instrument">
        <div class="cut-layer-scale"><span>Nearer the top</span><i></i><span>Farther down</span></div>
        <div class="cut-glass">
          <svg viewBox="0 0 1024 275" preserveAspectRatio="none" aria-hidden="true">
            <defs><linearGradient id="cut-plane-surface" x1="0" y1="0" x2="1" y2=".8" gradientUnits="objectBoundingBox">
              <stop offset="0" stop-color="#88c9e1" stop-opacity=".38"/><stop offset=".5" stop-color="#608fac" stop-opacity=".14"/><stop offset="1" stop-color="#95c3d7" stop-opacity=".24"/>
            </linearGradient></defs>
            <path class="cut-machine-rail" d="M27 262L974 262l31-14"/> ${panes}
          </svg>
          <div class="cut-sample-controls" role="group" aria-label="Inspect a recorded layer">${samples.map((row, i) =>
            `<button type="button" data-index="${i}" aria-label="Inspect layer ${row.layer}" aria-pressed="false"></button>`).join('')}</div>
        </div>
        <figcaption class="cut-depth-labels"><span>Early layers</span><span>Middle</span><span>Late layers</span></figcaption>
      </figure>
      <div class="cut-layer-footer"><p class="cut-layer-caption" aria-live="polite"></p>
        <details class="cut-rank-detail"><summary>Reading details</summary>
          <p class="cut-readout-source"></p><p class="cut-readout-exact"></p>
        </details>
      </div></section>`;
    scene = stage.firstElementChild;
  }

  const recording = individual ? 'photo' : 'cohort';
  scene.dataset.recording = recording;
  scene.classList.toggle('cut-scan-revealed', reveal);
  scene.classList.toggle('cut-scan-run', Boolean(forward && reveal));
  scene.querySelector('.cut-rank-detail').open = false;
  const kicker = scene.querySelector('.cut-evidence-kicker');
  const heading = scene.querySelector('h2');
  const intro = scene.querySelector('.cut-layer-intro');
  const source = scene.querySelector('.cut-readout-source');
  const image = scene.querySelector('.cut-case-image');
  image.hidden = !individual;
  if (individual) {
    image.src = talkPhoto.image;
    kicker.textContent = 'Inside Qwen · This photograph';
    heading.textContent = 'How close did the lamp words come?';
    intro.textContent = 'Each pane is one layer in the run that produced this report. A higher mark means lamp words ranked closer to the top of the vocabulary.';
    source.textContent = 'CarDD training photo 000063. These are eight Jacobian readings immediately before Qwen answered the original prompt listing the six damage labels.';
  } else {
    kicker.textContent = 'Inside Qwen · Separate validation study';
    heading.textContent = widerStudy ? 'The middle stands out across photos.' : 'Where do the lamp words rise?';
    intro.textContent = 'Each pane shows the typical lamp-word rank across photos annotated with a broken lamp. This study used a prompt that left the damage labels unnamed.';
    source.textContent = `Each mark is the median Jacobian vocabulary rank on 139 lamp-positive photos in a validation cohort of ${number(data.readout_photos)}. The readings were taken just before generation under the label-free prompt.`;
  }
  source.textContent += ' The vertical scale runs from first place to the lowest rank shown in these views.';

  const buttons = scene.querySelectorAll('.cut-sample-controls button');
  const slices = scene.querySelectorAll('.cut-slice');
  samples.forEach((row, index) => {
    const y = 78 + 128 * (row.rank - 1) / (lastRank - 1);
    slices[index].querySelector('.cut-sample').setAttribute('transform', `translate(0 ${y})`);
    slices[index].style.setProperty('--scan-delay', `${index * 90 + (index > midIndex ? 170 : 0)}ms`);
  });

  function inspect(index) {
    const row = samples[index];
    for (let i = 0; i < samples.length; i++) {
      slices[i].classList.toggle('cut-selected', i === index);
      buttons[i].setAttribute('aria-pressed', String(i === index));
    }
    const caption = scene.querySelector('.cut-layer-caption');
    if (row === best) caption.textContent = individual
      ? 'At their highest mark, the lamp words were still far down the list.'
      : 'Across the labeled photos, the lamp words ranked highest here.';
    else if (index === 0) caption.textContent = 'This is the first reading. Select another pane to look deeper.';
    else if (index === samples.length - 1) caption.textContent = 'By the last reading, the lamp words have slipped back down the list.';
    else caption.textContent = row.rank < samples[index - 1].rank
      ? 'The lamp words rank higher than at the previous reading.'
      : 'The lamp words rank lower than at the previous reading.';
    scene.querySelector('.cut-readout-exact').textContent =
      `Selected layer ${row.layer} · ${individual ? 'Rank' : 'Median rank'} ${number(row.rank)}. A smaller rank sits closer to the top of the vocabulary.`;
  }
  inspect(reveal ? midIndex : 0);
  scene.querySelector('.cut-sample-controls').onclick = event => {
    const control = event.target.closest('button[data-index]');
    if (!control) return;
    scene.classList.remove('cut-scan-run');
    inspect(Number(control.dataset.index));
  };
}
