// Ordered click cues for the existing Studio player. Only this preset uses cue-sized steps.
const capstoneCues = [
  ['team', 'cover', 'Team and mentors · Untimed'],
  ['title', 'cover', 'Capstone title'],
  ['credit', 'cover', 'The Anthropic paper'],
  ['goals', 'cover', 'Discover, analyze and control'],
  ['riddle', 'teaching', 'What animal barks?'],
  ['dog', 'teaching', 'The word you had in mind'],
  ['bridge', 'teaching', 'How could we recognize that signal?'],
  ['nudge', 'teaching', 'Nudge one value'],
  ['average', 'teaching', 'Average across examples'],
  ['direction', 'teaching', 'Build a direction for dog'],
  ['fit', 'teaching', 'Fit the word directions'],
  ['dataset', 'case', 'CarDD, Qwen and six possible labels'],
  ['vehicle', 'case', 'Inspect a CarDD photograph'],
  ['reference', 'case', 'What CarDD annotated'],
  ['output', 'case', 'What Qwen reported'],
  ['layer-entry', 'evidence', 'Look inside the model'],
  ['layer-later', 'evidence', 'Widen the view to validation photos'],
  ['image-tokens', 'experiment', 'Where did the picture matter?'],
  ['remainder', 'experiment', 'Original size of each change'],
  ['matched', 'experiment', 'Two changes of equal size'],
  ['probe-learn', 'probe', 'Learn from photos with an answer key'],
  ['reader', 'probe', 'What would you check on this car?'],
  ['probe-reveal', 'probe', 'Open the answer key'],
  ['recover', 'research', 'Check the result'],
  ['close', 'case', 'At the CCC review desk'],
];

let talkPhoto = null;
let localTalkPhoto = null;
let talkProbeCase = null;
let localProbeCase = null;
let photoShown = false;
let lastTalkMove = {direction: 0, time: -Infinity};

function validCaseBox(box) {
  return Array.isArray(box) && box.length === 4 &&
    box.every(value => Number.isFinite(value) && value >= 0 && value <= 100) &&
    box[2] > 0 && box[3] > 0 && box[0] + box[2] <= 100.001 && box[1] + box[3] <= 100.001;
}

function validCaseLabels(values) {
  return Array.isArray(values) && values.length > 0 && values.every(label => typeof label === 'string' && label.trim());
}

function validTrainingCase(record) {
  const layers = [0, 4, 7, 11, 15, 19, 22, 26];
  if (!record || record.imageId !== 'train:63' || record.revision !== data.revision ||
      record.condition !== 'original' || record.promptId !== 'closed_v1' ||
      typeof record.promptText !== 'string' || !record.promptText.trim() ||
      !validCaseLabels(record.referenceLabels) || !validCaseLabels(record.outputLabels) ||
      !Array.isArray(record.annotationBoxes) || !record.annotationBoxes.length ||
      !record.annotationBoxes.every(box => record.referenceLabels.includes(box?.label) && validCaseBox(box.bounds)) ||
      !Array.isArray(record.layerRanks) || record.layerRanks.length !== layers.length ||
      !record.layerRanks.every((row, i) => row?.layer === layers[i] && Number.isInteger(row.rank) && row.rank > 0)) return false;
  return true;
}

function validScoringCase(record) {
  // The spoken example refers to this specific draft and answer key.
  const hasDentAndLamp = labels => Array.isArray(labels) && labels.length === 2 &&
    labels.includes('dent') && labels.includes('lamp broken');
  return record?.imageId === 'validation:3196' && record.revision === data.revision &&
    record.provenance?.role === 'scoring' && record.condition === 'original' && record.promptId === 'closed_v1' &&
    validCaseBox(record.lampBounds) && Array.isArray(record.outputLabels) &&
    record.outputLabels.length === 1 && record.outputLabels[0] === 'dent' &&
    hasDentAndLamp(record.referenceLabels) && hasDentAndLamp(record.editedLabels) &&
    record.gateFired === true && Number.isFinite(record.score) && Number.isFinite(record.cutoff) &&
    record.cutoff === data.showcase.a12.threshold && record.score >= record.cutoff;
}

async function verifiedPhotoRatio(imageUrl, expectedHash) {
  if (typeof imageUrl !== 'string' || !imageUrl.startsWith('data:image/jpeg;base64,') ||
      typeof expectedHash !== 'string' || !/^[a-f0-9]{64}$/.test(expectedHash)) return null;
  try {
    const bytes = Uint8Array.from(atob(imageUrl.slice(imageUrl.indexOf(',') + 1)), char => char.charCodeAt(0));
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    if (Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('') !== expectedHash) return null;
    const image = new Image();
    image.src = imageUrl;
    await image.decode();
    return image.naturalWidth / image.naturalHeight;
  } catch { return null; }
}

async function loadCapstonePhoto() {
  try {
    const response = await fetch('api/presentation-photo');
    if (!response.ok) return;
    const {image, source, bounds, caseRecord, probeCase} = await response.json();
    const [trainingRatio, scoringRatio] = await Promise.all([
      typeof source === 'string' && source.trim() && validCaseBox(bounds) && validTrainingCase(caseRecord)
        ? verifiedPhotoRatio(image, caseRecord.imageSha256) : null,
      validScoringCase(probeCase) ? verifiedPhotoRatio(probeCase.image, probeCase.imageSha256) : null,
    ]);
    if (trainingRatio) localTalkPhoto = {image, source, bounds, caseRecord, ratio: trainingRatio};
    if (scoringRatio) localProbeCase = {...probeCase, ratio: scoringRatio};
  } catch { /* The existing Studio vehicle is available without the local photograph. */ }
}

function initCapstone() {
  studio.dataset.capstone = '';
  studio.dataset.exhibition = '';
  studio.dataset.showcase = '';
  document.title = 'J-Space · Eight-minute capstone presentation';
  $('present').disabled = false;
  $('reset').hidden = false;
  $('reset').textContent = 'Restart';
  $('previous').before($('present'));
  presenting(false);
  reset();
  loadCapstonePhoto();
}

function captureWordTransition() {
  const page = stage.querySelector('.teaching-direction');
  if (!page || matchMedia('(prefers-reduced-motion: reduce)').matches) return null;
  const plotted = page.querySelector('.vector-word-label');
  const word = plotted?.textContent === 'lamp' ? plotted : page.querySelector('[data-teaching-word=lamp]');
  return word ? {page, word, rect: word.getBoundingClientRect()} : null;
}

function dissolveIntoTask(previous) {
  const target = stage.querySelector('[data-case-anchor]');
  if (!target || !previous) return;
  const from = previous.rect, to = target.getBoundingClientRect(), canvas = stage.getBoundingClientRect();
  if (!from.width || !to.width) return;
  const overlay = document.createElement('div');
  overlay.className = 'capstone-match';
  overlay.setAttribute('aria-hidden', 'true');
  overlay.inert = true;
  const travellingWord = document.createElement('span');
  travellingWord.textContent = 'lamp';
  const style = getComputedStyle(target);
  Object.assign(travellingWord.style, {
    left: (to.left - canvas.left) + 'px', top: (to.top - canvas.top) + 'px',
    font: style.font, lineHeight: style.lineHeight, color: style.color,
  });
  previous.word.style.visibility = 'hidden';
  overlay.append(previous.page, travellingWord);
  stage.append(overlay);
  previous.page.animate([{opacity: 1}, {opacity: 0}], {duration: 470, fill: 'forwards'});
  const travel = travellingWord.animate([
    {transform: `translate(${from.left - to.left}px, ${from.top - to.top}px) scale(${from.width / to.width})`, color: '#087f78'},
    {transform: 'none', color: style.color},
  ], {duration: 1060, easing: 'cubic-bezier(.44,.08,.22,1)', fill: 'forwards'});
  travel.finished.then(() => overlay.remove(), () => overlay.remove());
}

function renderCapstoneCue(index, forward) {
  const [key, section, title] = capstoneCues[index];
  stage.querySelector('.capstone-match')?.remove();
  const outgoing = key === 'dataset' && forward ? captureWordTransition() : null;
  studio.dataset.talkSection = section;
  stage.dataset.cue = key;
  inspector.hidden = true;
  if (index === 0) photoShown = false;

  if (section === 'cover') renderTalkCover(key, forward);
  if (section === 'teaching') renderTalkTeaching(key);
  if (section === 'evidence') renderTalkEvidence(key, forward);
  if (section === 'experiment') renderTalkExperiment(key);
  if (section === 'probe') renderTalkProbe(key);
  if (section === 'case') {
    if (!photoShown) {
      talkPhoto = localTalkPhoto;
      talkProbeCase = localProbeCase;
    }
    photoShown = true;
    renderCaseStory(key, forward);
    if (outgoing) dissolveIntoTask(outgoing);
  }
  if (key === 'recover') renderLampOutcome();
  stage.scrollTop = 0;
  inspector.scrollTop = 0;
  $('previous').disabled = index === 0;
  $('next').disabled = index === capstoneCues.length - 1;
  $('scene-counter').textContent = title;
  $('scene-announcement').textContent = title;
}

function acceptCapstoneMove(direction) {
  if (!data || !capstoneCues[state.scene + direction]) return false;
  const now = performance.now();
  if (direction === lastTalkMove.direction && now - lastTalkMove.time < 220) return false;
  lastTalkMove = {direction, time: now};
  return true;
}

function handleCapstoneKey(event) {
  const directions = {ArrowRight: 1, PageDown: 1, ' ': 1, ArrowLeft: -1, PageUp: -1};
  const direction = directions[event.key];
  if (!direction) return false;
  // Space on a focused button must retain its native activation (e.g. Restart or Previous).
  if (event.key === ' ' && event.target.closest('button, a, summary')) return true;
  event.preventDefault();
  if (!event.repeat) move(direction);
  return true;
}
