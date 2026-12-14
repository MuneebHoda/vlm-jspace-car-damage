// Keep the instrument and the held-out photograph in place while the presenter reveals the answer.
'use strict';

const probeTeachingCase = {
  image: 'static/vehicle.webp',
  ratio: 1672 / 941,
  lampBounds: [66, 52, 11, 9],
  outputLabels: ['dent'],
  referenceLabels: ['dent', 'lamp broken'],
  editedLabels: ['dent', 'lamp broken'],
};
let displayedProbeCase = null;

function probeWorkbench() {
  return `<section class="probe-page" aria-labelledby="probe-title">
    <header><p class="probe-kicker"></p><h2 id="probe-title"></h2></header>
    <div class="probe-board">
      <figure class="probe-figure"><div class="probe-mount"></div><figcaption></figcaption></figure>
      <section class="probe-instrument" data-probe-reader aria-label="The lamp reader">
        <div class="probe-wiring" aria-hidden="true">
          <svg viewBox="0 0 340 92" preserveAspectRatio="xMidYMid meet" focusable="false">
            <g class="probe-snapshot" stroke-linejoin="round">
              <path d="M10 38 55 18l37 19-45 21z"/><path d="M10 47 55 27l37 19-45 21z"/>
              <path d="M10 56 55 36l37 19-45 21z"/>
              <path class="probe-wave" d="m29 56 9-4 7 4 9-13 6 9 10-4"/>
            </g>
            <path class="probe-activity-path" d="M99 55h48c12 0 12-13 25-13h58"/>
            <path class="probe-label-path" d="M185 76V64c0-12 7-14 18-14h27"/>
            <g class="probe-reader-drawing" transform="translate(235 10)">
              <rect x="0" y="0" width="85" height="65" rx="12"/>
              <path d="M17 33c11-20 39-20 51 0-12 18-40 18-51 0Z"/>
              <circle cx="42.5" cy="32.5" r="10"/><circle class="probe-reader-core" cx="42.5" cy="32.5" r="4"/>
            </g>
          </svg>
        </div>
        <div class="probe-parts"><span>Qwen’s activity</span><strong>Lamp reader</strong></div>
        <p class="probe-instrument-copy"></p>
        <div class="probe-readout"></div>
      </section>
    </div>
    <div class="probe-foot"></div>
  </section>`;
}

function probeExamples(mount) {
  mount.innerHTML = `<img class="probe-example-photo" src="static/teaching/probe/lamp-pair.webp"
    alt="Two teaching illustrations side by side. The left headlamp has a broken lens. The right lens looks intact.">`;
}

function probeCasePhoto(mount, record, saved) {
  mount.innerHTML = '<div class="probe-photo-frame"><img data-probe-case-photo></div>';
  const frame = mount.firstElementChild;
  frame.style.setProperty('--probe-photo-ratio', record.ratio);
  const image = frame.firstElementChild;
  image.alt = saved ? 'Uncovered car from the CarDD validation photos.' : 'Studio vehicle illustration for the teaching example.';
  image.src = record.image;
}

function probeLabels(labels) {
  return labels.map(label => `<b>${escape(label === 'lamp broken' ? 'broken lamp' : label)}</b>`).join('<span aria-hidden="true"> + </span>');
}

function renderTalkProbe(key) {
  let page = stage.querySelector('.probe-page');
  if (!page) {
    stage.innerHTML = probeWorkbench();
    page = stage.firstElementChild;
  }
  const previousCue = page.dataset.cue;
  const learning = key === 'probe-learn';
  const revealing = key === 'probe-reveal';
  const enteringCase = !learning && (!previousCue || previousCue === 'probe-learn');
  if (enteringCase) displayedProbeCase = (typeof talkProbeCase !== 'undefined' && talkProbeCase) || null;
  const record = displayedProbeCase || probeTeachingCase;
  const saved = Boolean(displayedProbeCase);
  const mount = page.querySelector('.probe-mount');
  const caption = page.querySelector('figcaption');
  const copy = page.querySelector('.probe-instrument-copy');
  const readout = page.querySelector('.probe-readout');
  const foot = page.querySelector('.probe-foot');
  page.dataset.cue = key;
  page.dataset.source = learning || !saved ? 'teaching' : 'saved';
  page.querySelector('.probe-kicker').textContent = learning ? 'Learning from labeled photos'
    : saved ? 'A different car · CarDD validation' : 'Teaching example · Studio illustration';
  const title = page.querySelector('h2');

  if (learning) {
    title.textContent = 'Teach the lamp reader.';
    probeExamples(mount);
    caption.innerHTML = `<div class="probe-label-pair"><span>Broken lamp marked</span><span>No broken lamp marked</span></div>
      <small>Illustrations of two human-labeled examples</small>`;
    copy.textContent = 'We take a snapshot inside Qwen just before it writes. The reader pairs each snapshot with the human label.';
    readout.innerHTML = '<small>During training</small><strong>Only the reader learns.</strong>';
    foot.textContent = 'This is a supervised probe. The human labels teach the reader which patterns go with a broken lamp.';
    return;
  }

  if (enteringCase) probeCasePhoto(mount, record, saved);
  mount.querySelector('[data-probe-box]')?.remove();
  const frame = mount.firstElementChild;
  title.textContent = revealing ? 'Open the answer key.' : 'Try it with the answer hidden.';
  copy.textContent = 'The trained reader sees only Qwen’s snapshot. A score above its cutoff flags a possible missed lamp.';
  const signal = saved ? (record.score >= record.cutoff ? 'Above cutoff' : 'Below cutoff') : 'Illustrated flag';
  readout.innerHTML = `<small>${saved ? 'Lamp reader’s signal' : 'Example reader signal'}</small>
    <strong data-probe-signal>${signal}</strong>`;
  const draft = `<div class="probe-draft"><span>${saved ? 'Qwen’s draft' : 'Example Qwen draft'}</span>
    <strong data-probe-draft>${probeLabels(record.outputLabels)}</strong></div>`;
  if (!revealing) {
    caption.innerHTML = draft;
    foot.textContent = 'Qwen has written its draft. Would you take another look at the lamp?';
    return;
  }

  const box = document.createElement('span');
  box.dataset.probeBox = '';
  box.setAttribute('role', 'img');
  box.setAttribute('aria-label', saved ? 'CarDD’s annotation marks the lamp here.' : 'Illustrated location of the lamp.');
  ['left', 'top', 'width', 'height'].forEach((property, i) => { box.style[property] = record.lampBounds[i] + '%'; });
  frame.append(box);
  caption.innerHTML = draft + `<div class="probe-key"><span>${saved ? 'CarDD’s answer key' : 'Teaching answer key'}</span>
    <strong data-probe-reference>${probeLabels(record.referenceLabels)}</strong></div>`;
  foot.innerHTML = `<div class="probe-edited"><span>${saved ? 'After the experiment’s edit' : 'After the example edit'}</span>
    <strong data-probe-edit>${probeLabels(record.editedLabels)}</strong></div>`;
  if (saved) {
    foot.insertAdjacentHTML('beforeend', `<details class="probe-record"><summary>Case details</summary>
      <p>${escape(record.imageId)} · ${escape(record.promptId)} · ${escape(record.condition)}<br>Score ${escape(record.score.toFixed(3))} · Cutoff ${escape(record.cutoff.toFixed(3))} (model-score units)</p></details>`);
  }
}
