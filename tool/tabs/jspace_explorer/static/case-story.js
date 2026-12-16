// One inspection desk holds the photo still while the reference and model answer arrive.
'use strict';

const illustrativeLampCase = {
  referenceLabels: ['scratch', 'lamp broken'],
  outputLabels: ['scratch'],
  annotationBoxes: [{label: 'lamp broken', bounds: [66, 52, 11, 9]}],
};
let caseRevealTimer;

function damageLabel(label) {
  if (label === 'lamp broken') return 'broken lamp';
  if (label === 'tire flat') return 'flat tire';
  if (label === 'glass shatter') return 'shattered glass';
  return label;
}

function caseLabelList(labels, className) {
  return `<ul class="case-labels ${className}">${labels.map(label =>
    `<li data-label="${escape(label)}">${escape(damageLabel(label))}</li>`).join('')}</ul>`;
}

function createCaseDesk(record, verified) {
  stage.innerHTML = `<section class="case-story" aria-label="Vehicle inspection">
    <figure class="case-photo">
      <div class="case-mount"><img alt=""><div class="case-boxes" aria-hidden="true"></div></div>
      <figcaption></figcaption>
    </figure>
    <div class="case-copy"></div>
  </section>`;
  const frame = stage.firstElementChild;
  const photo = frame.querySelector('.case-photo img');
  photo.src = verified ? talkPhoto.image : 'static/vehicle.webp';
  photo.alt = verified ? 'Front corner and headlamp of a damaged white car.' : 'Studio illustration of the front corner of a damaged sedan.';
  frame.style.setProperty('--case-ratio', verified ? talkPhoto.ratio : 1672 / 941);
  const boxes = frame.querySelector('.case-boxes');
  for (const [index, annotation] of record.annotationBoxes.entries()) {
    const box = document.createElement('div');
    box.className = 'case-box';
    box.dataset.label = annotation.label;
    const [x, y, width, height] = annotation.bounds;
    Object.assign(box.style, {left: x + '%', top: y + '%', width: width + '%', height: height + '%'});
    box.style.setProperty('--box-order', index);
    const caption = document.createElement('span');
    caption.textContent = damageLabel(annotation.label);
    box.append(caption);
    boxes.append(box);
  }
  return frame;
}

// The six choices in closed_v1, in prompt order. None is a prediction.
const taskLabels = [
  ['dent', 'M4 13H15C22 13 20 23 30 23S39 13 47 13H56M4 32H56M30 4V14m-5-5 5 5 5-5'],
  ['scratch', 'M8 32 35 6 18 27M22 35 49 9 32 30M39 31 54 16'],
  ['crack', 'M5 9H17L22 18 35 15 40 26 55 32M22 18 18 26 11 29M35 15 39 8 47 5'],
  ['glass shatter', 'M3 31 9 9Q30 3 51 9L57 31Q30 26 3 31ZM23 6 27 17 17 14 10 21M27 17 37 13 42 7M27 17 36 20 42 29M27 17 21 22 22 28M36 20 47 16'],
  ['lamp broken', 'M5 9Q28 8 41 16L37 29 15 27Q7 25 5 9ZM25 10 20 18 28 19 23 27M46 16 54 13M45 22H55M44 28 52 31'],
  ['tire flat', 'M9 32Q5 29 11 25C9-1 51-1 49 25Q55 29 51 32ZM19 22a11 11 0 1 1 22 0Q30 31 19 22ZM5 36H55'],
];

function categoryChoices(carryWord = false) {
  const choices = taskLabels.map(([label, path]) => {
    const name = damageLabel(label);
    const text = name[0].toUpperCase() + name.slice(1);
    return `<li data-label="${label}"><svg aria-hidden="true" viewBox="0 0 60 40"><path d="${path}"/></svg>
      <span>${carryWord ? text.replace('lamp', '<span data-case-anchor>lamp</span>') : text}</span></li>`;
  });
  return `<ul aria-label="Possible damage categories">${choices.join('')}</ul>`;
}

function inspectionTask() {
  return `<header><p class="case-kicker">The experiment</p>
      <h2>What happens when AI inspects a car?</h2></header>
    <div class="task-model">
      <svg class="task-layers" viewBox="0 0 360 220" aria-hidden="true">
        <defs><linearGradient id="task-glass" x2=".8" y2="1">
          <stop stop-color="#85fcfa" stop-opacity=".55"/><stop offset=".5" stop-color="#0097d6" stop-opacity=".27"/>
          <stop offset="1" stop-color="#0978af" stop-opacity=".05"/>
        </linearGradient></defs>
        ${[0,1,2,3,4].map(i => `<g transform="translate(${83 + 30*i} 0)">
          <path class="task-plane" d="M0 62 74 15V158L0 205Z" style="--layer:${i}"/>
        </g>`).join('')}
        <path class="task-ray" d="M2 110H353m-10-8 10 8-10 8"/>
        <path class="task-pulse" pathLength="1" d="M2 110H353"/>
      </svg>
      <h3>Qwen2.5-VL-7B</h3><p>One photo at a time</p>
    </div>
    <div class="task-options">
      ${categoryChoices(true)}
      <h3>Six possible labels</h3><p>More than one can apply.</p>
    </div>`;
}

function renderCaseStory(key, forward) {
  clearTimeout(caseRevealTimer);
  const verified = Boolean(talkPhoto?.caseRecord);
  const record = verified ? talkPhoto.caseRecord : illustrativeLampCase;
  const frame = stage.querySelector('.case-story') ?? createCaseDesk(record, verified);
  const copy = frame.querySelector('.case-copy');
  const mount = frame.querySelector('.case-mount');
  const zoom = forward && key === 'vehicle' && frame.dataset.caseView === 'dataset' &&
    !matchMedia('(prefers-reduced-motion: reduce)').matches;
  const start = zoom && mount.getBoundingClientRect();
  mount.getAnimations().forEach(animation => animation.cancel());
  copy.getAnimations().forEach(animation => animation.cancel());
  frame.querySelector('figcaption').innerHTML = key === 'dataset'
    ? `<strong>CarDD</strong>4,000 vehicle photos${verified ? '' : '<span>Illustrated example</span>'}`
    : verified ? 'CarDD  /  Training photograph 000063' : 'Studio illustration  /  Example inspection';
  const referenceTitle = verified ? 'CarDD reference labels' : 'Illustrated reference labels';
  const outputTitle = verified ? 'Qwen2.5-VL-7B · recorded answer' : 'Illustrative model answer';
  const reference = `<div class="case-reference"><p class="case-label-title">${referenceTitle}</p>
    ${caseLabelList(record.referenceLabels, 'case-reference-labels')}</div>`;
  const output = `<div class="case-document"><p class="case-label-title">${outputTitle}</p>
    ${caseLabelList(record.outputLabels, 'case-output-labels')}</div>`;

  frame.dataset.caseView = key;
  frame.dataset.lampFound = 'false';
  frame.dataset.referenceOpen = 'false';

  if (key === 'dataset') {
    copy.innerHTML = inspectionTask();
  } else if (key === 'vehicle') {
    copy.innerHTML = `<p class="case-kicker">Your turn</p>
      <h2>What damage would you report?</h2>
      <p class="case-description">Choose every label that fits.</p>
      <div class="task-options">${categoryChoices()}</div>`;
    if (start?.width) {
      const end = mount.getBoundingClientRect();
      mount.animate([
        {transform: `translate(${start.left - end.left}px,${start.top - end.top}px) scale(${start.width/end.width})`},
        {transform: 'none'},
      ], {duration: 720, easing: 'cubic-bezier(.22,.7,.2,1)'});
      copy.animate([{opacity: 0}, {opacity: 1}], {duration: 400, delay: 250, fill: 'backwards'});
    }
  } else if (key === 'reference') {
    copy.innerHTML = `<p class="case-kicker">${verified ? 'The dataset' : 'An illustrated example'}</p>
      <h2>${verified ? 'What the annotators marked.' : 'The reference labels.'}</h2><p class="case-description">${verified
        ? 'CarDD annotators marked the damaged areas. A photo can carry several labels.'
        : 'These example labels describe the illustrated damage.'}</p>${reference}`;
  } else if (key === 'output') {
    copy.innerHTML = `<p class="case-kicker">${verified ? 'Original photograph · saved model run' : 'Illustrated comparison'}</p>
      <h2>What did ${verified ? 'Qwen' : 'the draft'} leave out?</h2>${reference}${output}
      <p class="case-finding" aria-live="polite"></p>
      <details class="case-vocabulary"><summary>Explore the lamp words</summary><div class="case-vocab-content cut-lexicon"></div></details>`;
    const vocabulary = copy.querySelector('.case-vocabulary');
    vocabulary.addEventListener('toggle', () => {
      const content = vocabulary.querySelector('.case-vocab-content');
      if (vocabulary.open && !content.childElementCount) mountCapstoneVocabulary(content);
    });
    const reveal = () => {
      if (!frame.isConnected || frame.dataset.caseView !== 'output') return;
      frame.dataset.lampFound = 'true';
      copy.querySelector('.case-finding').textContent = 'The lamp is visible in the photo and missing from the answer.';
    };
    if (forward) caseRevealTimer = setTimeout(reveal, 3200);
    else reveal();
  } else if (key === 'close') {
    copy.innerHTML = `<p class="case-kicker">Proposed CCC review step</p>
      <h2>Would you sign this report?</h2>${output}
      <aside class="case-review-flag"><p class="case-label-title">Example review flag</p>
      <strong>Check the headlamp.</strong>
      <p>The assessor checks the photo and decides whether to add a broken lamp to the report.</p>
      <button type="button" aria-pressed="false"></button></aside>`;
    const button = copy.querySelector('.case-review-flag button');
    const initial = verified ? 'Show reference annotation' : 'Show illustrated lamp location';
    button.textContent = initial;
    button.addEventListener('click', () => {
      const show = frame.dataset.referenceOpen !== 'true';
      frame.dataset.referenceOpen = String(show);
      button.setAttribute('aria-pressed', String(show));
      button.textContent = show ? 'Hide reference' : initial;
    });
  }
}
