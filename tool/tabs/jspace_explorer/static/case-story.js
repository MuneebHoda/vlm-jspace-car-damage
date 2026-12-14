// One inspection desk holds the photo still while the reference and model answer arrive.
'use strict';

const illustrativeLampCase = {
  referenceLabels: ['scratch', 'lamp broken'],
  outputLabels: ['scratch'],
  annotationBoxes: [{label: 'lamp broken', bounds: [66, 52, 11, 9]}],
};
let caseRevealTimer;

function damageLabel(label) {
  return label === 'lamp broken' ? 'broken lamp' : label;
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
  frame.querySelector('figcaption').textContent = verified
    ? 'CarDD  /  Training photograph 000063' : 'Studio illustration  /  Example inspection';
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

function renderCaseStory(key, forward) {
  clearTimeout(caseRevealTimer);
  const verified = Boolean(talkPhoto?.caseRecord);
  const record = verified ? talkPhoto.caseRecord : illustrativeLampCase;
  const frame = stage.querySelector('.case-story') ?? createCaseDesk(record, verified);
  const copy = frame.querySelector('.case-copy');
  const referenceTitle = verified ? 'CarDD reference labels' : 'Illustrated reference labels';
  const outputTitle = verified ? 'Qwen2.5-VL-7B · recorded answer' : 'Illustrative model answer';
  const reference = `<div class="case-reference"><p class="case-label-title">${referenceTitle}</p>
    ${caseLabelList(record.referenceLabels, 'case-reference-labels')}</div>`;
  const output = `<div class="case-document"><p class="case-label-title">${outputTitle}</p>
    ${caseLabelList(record.outputLabels, 'case-output-labels')}</div>`;

  frame.dataset.caseView = key;
  frame.dataset.lampFound = 'false';
  frame.dataset.referenceOpen = 'false';

  if (key === 'vehicle') {
    copy.innerHTML = `<p class="case-kicker">From the word <b data-case-anchor>lamp</b> to a photograph</p>
      <h2>What damage would you report?</h2>
      <p class="case-description">People marked damage in a collection of car photos called CarDD. Qwen, our AI model, gets the photo and six labels to choose from.</p>
      <div class="case-task"><p class="case-label-title">The task</p><p>List every type of damage you can see.</p></div>`;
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
