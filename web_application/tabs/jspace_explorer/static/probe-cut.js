// The presentation holds on a prediction until Next opens the human annotation.
'use strict';

const probeTeachingCase = {
  image: 'static/vehicle.webp',
  ratio: 1672 / 941,
  lampBounds: [66, 52, 11, 9],
  outputLabels: ['dent'],
  referenceLabels: ['dent', 'lamp broken'],
  editedLabels: ['dent', 'lamp broken'],
};

function probeLesson(page) {
  page.querySelector('.probe-visual').innerHTML = `
    <div class="probe-pair" role="group" aria-label="Two illustrated training examples">
      <figure><div role="img" aria-label="A shattered headlamp lens."></div>
        <figcaption>Broken lamp marked</figcaption></figure>
      <figure><div role="img" aria-label="An intact headlamp lens."></div>
        <figcaption>No broken lamp marked</figcaption></figure>
    </div>`;
  page.querySelector('.probe-copy').innerHTML = `
    <p class="probe-kicker">Training · Illustrated examples</p>
    <h2 id="probe-title">A reader with an answer key.</h2>
    <p class="probe-lesson"><strong>Qwen stays fixed.</strong>
      We save a snapshot of its activity just before it writes a report.</p>
    <p class="probe-lesson"><strong>Only the reader learns.</strong>
      It guesses the label from the snapshot. We use the human answer to correct its mistakes.</p>
    <p class="probe-definition">We call this reader a <b>supervised probe</b>.</p>`;
}

function mountProbePhoto(page, record, saved) {
  const visual = page.querySelector('.probe-visual');
  visual.innerHTML = `<figure class="probe-inspection">
    <div class="probe-photo-frame"><img data-probe-case-photo></div>
    <figcaption></figcaption></figure>`;
  const image = visual.querySelector('img');
  image.alt = saved ? 'A different car from the CarDD validation photos.' : 'Studio illustration of a damaged vehicle.';
  image.src = record.image;
  page.style.setProperty('--photo-ratio', record.ratio);

  page.querySelector('.probe-copy').innerHTML = `
    <p class="probe-kicker">${saved ? 'CarDD validation · New photo' : 'Teaching example · Studio illustration'}</p>
    <h2 id="probe-title"></h2>
    <div class="probe-row"><p>${saved ? 'Qwen’s draft' : 'Example draft'}</p>
      <strong data-probe-draft>${probeLabels(record.outputLabels)}</strong></div>
    <div class="probe-row"><p>${saved ? 'Probe reading' : 'Example probe reading'}</p>
      <strong data-probe-signal>Possible broken lamp</strong></div>
    <div class="probe-result"></div>`;
}

function probeLabels(labels) {
  return labels.map(label => escape(damageLabel(label))).join(' + ');
}

function revealProbeAnnotation(page, record, saved) {
  const box = document.createElement('span');
  box.dataset.probeBox = '';
  box.setAttribute('role', 'img');
  box.setAttribute('aria-label', saved ? 'CarDD marked this broken lamp.' : 'Illustrated lamp location.');
  ['left', 'top', 'width', 'height'].forEach((property, i) => {
    box.style[property] = record.lampBounds[i] + '%';
  });
  page.querySelector('.probe-photo-frame').append(box);
  page.querySelector('figcaption').innerHTML = `<span>${saved ? 'CarDD’s answer key' : 'Illustrated answer key'}</span>
    <strong data-probe-reference>${probeLabels(record.referenceLabels)}</strong>`;
  const result = page.querySelector('.probe-result');
  result.innerHTML = `<div class="probe-row"><p>${saved ? 'Updated draft' : 'Example edit'}</p>
    <strong data-probe-edit>${probeLabels(record.editedLabels)}</strong></div>`;
  if (saved) {
    result.insertAdjacentHTML('beforeend', `<details class="probe-record"><summary>Case details</summary>
      <p>CarDD ${escape(record.imageId)} · ${escape(record.promptId)} · ${escape(record.condition)}<br>
      Score ${record.score.toFixed(3)} · Fixed cutoff ${record.cutoff.toFixed(3)} (model-score units)</p></details>`);
  }
}

function renderTalkProbe(key) {
  let page = stage.querySelector('.probe-page');
  if (!page) {
    stage.innerHTML = `<section class="probe-page" aria-labelledby="probe-title">
      <div class="probe-visual"></div><div class="probe-copy" data-probe-reader></div></section>`;
    page = stage.firstElementChild;
  }
  const saved = Boolean(talkProbeCase);
  const record = talkProbeCase || probeTeachingCase;
  page.dataset.cue = key;
  page.dataset.source = key === 'probe-learn' || !saved ? 'teaching' : 'saved';
  if (key === 'probe-learn') {
    probeLesson(page);
    return;
  }

  // Keep the same image and draft in the same position on Next and Previous.
  if (!page.querySelector('[data-probe-case-photo]')) mountProbePhoto(page, record, saved);
  page.querySelector('[data-probe-box]')?.remove();
  if (key === 'reader') {
    page.querySelector('h2').textContent = 'Would you look again?';
    page.querySelector('figcaption').innerHTML = '<span>Human labels hidden</span><strong>What do you see?</strong>';
    page.querySelector('.probe-result').innerHTML = `<p class="probe-hint">${saved
      ? 'The probe saw only Qwen’s snapshot. Its lamp score passed the cutoff we set on other photos.'
      : 'Imagine the lamp score passed the cutoff. What would you check in the picture?'}</p>`;
  } else {
    page.querySelector('h2').textContent = 'The draft missed the lamp.';
    revealProbeAnnotation(page, record, saved);
  }
}
