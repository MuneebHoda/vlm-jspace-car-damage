// The presentation reveals saved measurements; it never invokes the model service.
const STEPS = ['read', 'hide', 'restore'];
const presentation = DATA.presentation || {metrics: {}, cases: {}};
const revealed = {read: {result: false, blank: false}, hide: {control: false, target: false}, restore: {result: false, full: false}};
let currentStep = 'read', lastExplore = 'overview', started = false, finished = false;
let privateCases, caseLoad;
const portable = location.protocol === 'file:';
const STEP_TEXT = {
  read: {question: 'Can we read what the answer left out?', meaning: 'A trained reader could separate omitted lamp cases from cases without a lamp annotation.', limitation: 'Readable information does not prove the model uses it to write its answer.', explore: 'readability'},
  hide: {question: 'Does hiding the damaged area change the answer?', meaning: 'The annotated damage region supplies useful evidence for the report.', limitation: 'The control avoids recorded damage annotations; it is not guaranteed to be healthy or irrelevant.', explore: 'region'},
  restore: {question: 'Can an internal patch bring the report back?', meaning: 'The tested internal patch did not restore lamp reporting at this location.', limitation: 'One layer and one token position were tested. This does not rule out other patch locations.', explore: 'restoration'}
};
const NOTES = {
  read: 'Before the click: a probe is a separately trained reader of saved internal numbers. Show recorded result reveals a ranking score, not Qwen answer accuracy. Compare gray blank keeps the real-image score visible. A uniform gray replacement is not a healthy-car photograph. Readability does not prove causal use.',
  hide: 'Point to the actual recorded photograph and reveal its saved masks and reported labels. This is one case, separate from the cohort percentages at right. The percentages average question wordings and mask fills within the same matched photographs. They are not integer photograph counts. The control avoids recorded damage annotations.',
  restore: 'This experiment uses a different cohort and privileged clean-image information. A layer is a processing stage; a patch replaces or adds to one internal state. Explain the eligible image–question pair denominator immediately. The full-state comparison has different eligibility. Finish with the conclusion; do not restart automatically.'
};
function metricFor(id) { return presentation.metrics[id] || {name: id, display: 'Not measured', status: 'not_measured', details: {}, source: {}}; }
function measured(id) { return metricFor(id).status === 'measured'; }
function car(mask = '') {
  const cover = mask === 'target' ? '<rect x="110" y="27" width="21" height="18" rx="2" fill="#92979c"/>' : mask === 'control' ? '<rect x="53" y="18" width="21" height="18" rx="2" fill="#92979c"/>' : '';
  return '<svg class="car-drawing" viewBox="0 0 150 70" aria-hidden="true"><path d="M15 37L28 32L42 16H91L111 31H130Q137 31 137 40V52H15Z" fill="#d6e0eb" stroke="#173c66" stroke-width="2"/><path d="M45 21H86L101 32H36Z" fill="white" stroke="#173c66"/><circle cx="39" cy="52" r="10" fill="#173c66"/><circle cx="113" cy="52" r="10" fill="#173c66"/><path d="M114 34l7 5-7 5 8 1" fill="none" stroke="#b65a20" stroke-width="3"/>' + cover + '</svg>';
}
function schematicCard(title, text, mask = '') {
  const card = element('div', undefined, 'schematic-card');
  const row = element('div', undefined, 'schematic-row');
  const image = element('div'); image.innerHTML = mask === 'blank' ? '<div class="blank-view" aria-hidden="true"></div>' : car(mask);
  const caption = element('div'); caption.append(element('strong', title), element('p', text));
  row.append(image, caption); card.append(row); return card;
}
function savedLabels(record) {
  if (!record || record.status !== 'completed') return 'Not measured';
  if (!record.parse_success) return 'Invalid structured answer';
  return record.predicted_labels?.map(label => ({'lamp broken': 'broken lamp', 'tire flat': 'flat tire', 'glass shatter': 'shattered glass'}[label] || label)).join(', ') || 'No listed damage reported';
}
function recordedPhoto(title, reference, record, visible = true, blank = false) {
  const figure = element('figure', undefined, 'recorded-condition');
  figure.append(element('strong', title));
  if (!visible) figure.append(element('div', 'Reveal the saved condition', 'photo-pending'));
  else if (blank && record?.status === 'completed') figure.append(element('div', 'Uniform gray replacement', 'recorded-blank'));
  else {
    const path = safePhoto(reference);
    if (path) {
      const button = element('button', undefined, 'case-photo-button'), img = element('img');
      button.setAttribute('aria-label', 'Enlarge ' + title.toLowerCase() + ' photograph');
      img.src = path; img.alt = title + ' — actual recorded photograph';
      img.onerror = () => {button.replaceWith(element('p', 'Not measured — photograph unavailable.'));};
      button.onclick = () => {$('photo-large').src = path; $('photo-large').alt = img.alt; $('photo-caption').textContent = title + ' — actual recorded photograph'; $('photo-dialog').showModal();};
      button.append(img); figure.append(button);
    } else figure.append(element('div', 'Not measured — photograph unavailable', 'photo-pending'));
  }
  figure.append(element('figcaption', visible ? 'Reported damage labels: ' + savedLabels(record) : 'Recorded labels appear with the condition.'));
  return figure;
}
function recordedIllustration(step, recorded) {
  const box = element('div', undefined, 'recorded-example');
  const target = {'lamp broken': 'broken lamp', 'tire flat': 'flat tire', 'glass shatter': 'shattered glass'}[recorded.focal_class] || recorded.focal_class;
  box.append(element('p', 'One recorded photograph · selected damage: ' + target, 'case-scope'));
  const photos = element('div', undefined, 'recorded-comparison');
  if (step === 'read') {
    photos.classList.add(revealed.read.blank ? 'two-photos' : 'one-photo');
    photos.append(recordedPhoto('Original image', recorded.images.clean, recorded.records.clean));
    if (revealed.read.blank) photos.append(recordedPhoto('Gray blank', null, recorded.records.blank, true, true));
    box.append(photos, element('p', 'Lamp damage was annotated, but the recorded answer omitted it. A separate reader examines saved internal numbers.', 'case-explanation'));
    $('evidence-kind').textContent = 'Actual omission example. Per-photo reader score: Not measured. The ranking scores at right describe the separate cohort.';
  } else if (step === 'hide') {
    photos.classList.add('three-photos');
    photos.append(recordedPhoto('Original image', recorded.images.clean, recorded.records.clean), recordedPhoto('Matched other area', recorded.images.control_gray, recorded.records.control_gray, revealed.hide.control), recordedPhoto('Damage covered', recorded.images.target_gray, recorded.records.target_gray, revealed.hide.target));
    box.append(photos);
    $('evidence-kind').textContent = 'Actual photograph, saved masks and reported labels. This single case is separate from the cohort percentages at right.';
  } else {
    photos.classList.add('two-photos');
    photos.append(recordedPhoto('Original reference', recorded.images.clean, recorded.records.clean), recordedPhoto('Damage stays covered', recorded.images.target_gray, recorded.records.corrupted));
    box.append(photos);
    const patch = element('div', undefined, 'state-block changed-state');
    patch.append(element('b', 'Patch one internal state'), element('small', 'Layer = a processing stage. Patch = replace or add to one state.'));
    if (revealed.restore.result) patch.append(element('p', 'After component patch — reported labels: ' + savedLabels(recorded.records.jspace)));
    if (revealed.restore.full) patch.append(element('p', 'After full-state replacement — reported labels: ' + savedLabels(recorded.records.full_clean_state)));
    box.append(patch);
    $('evidence-kind').textContent = 'This experiment uses its own cohort, question wording and lamp mask. Original-image information is a privileged reference. Cohort counts remain separate at right.';
  }
  $('change-illustration').replaceChildren(box);
}
function illustration(step) {
  const recorded = privateCases?.cases?.[step];
  if (!portable && recorded?.status === 'recorded' && recorded.identity?.startsWith('validation:')) {recordedIllustration(step, recorded); return;}
  $('evidence-kind').textContent = !portable && !privateCases ? 'Loading saved local photographs and recorded outputs…' : 'Schematic — actual case unavailable in this view; not measured activations or a photograph.';
  const box = element('div', undefined, 'schematic');
  if (step === 'read') {
    box.append(schematicCard('Recorded image', 'Lamp damage is annotated, but the answer leaves it out.'));
    box.append(element('div', '↓', 'schematic-arrow'));
    const state = element('div', undefined, 'state-block');
    state.append(element('b', 'Saved internal numbers → separately trained reader'), element('small', 'Probe = a separate reader; it does not generate Qwen’s answer.'));
    box.append(state);
    if (revealed.read.blank) box.append(schematicCard('Gray blank comparison', 'Uniform gray replacement of the image.', 'blank'));
  } else if (step === 'hide') {
    box.classList.add('mask-three');
    box.append(schematicCard('Original image', 'The original remains visible throughout.'));
    const control = schematicCard('Cover matched other area', 'Avoids recorded damage annotations.', revealed.hide.control ? 'control' : '');
    const target = schematicCard('Cover annotated damage', 'Same kind of cover, applied to the target.', revealed.hide.target ? 'target' : '');
    control.classList.toggle('active', revealed.hide.control); target.classList.toggle('active', revealed.hide.target);
    box.append(control, target);
  } else {
    box.append(schematicCard('Clean reference', 'Original-image information is privileged reference information.'));
    box.append(schematicCard('Keep the damage covered', 'The patch is applied inside the model, not to the pixels.', 'target'));
    const state = element('div', undefined, 'state-block changed-state');
    state.append(element('b', 'Patch one internal state'), element('small', 'Layer = a processing stage. Patch = replace or add to one state.'));
    box.append(state);
  }
  $('change-illustration').replaceChildren(box);
}
function action(label, flag, state, rerender, disabled = false) {
  const button = element('button', label);
  button.setAttribute('aria-pressed', String(state[flag])); button.disabled = disabled;
  button.dataset.revealFlag = flag;
  button.onclick = () => { started = true; state[flag] = true; rerender(); $('result-controls').querySelector(`[data-reveal-flag="${flag}"]`)?.focus({preventScroll: true}); };
  return button;
}
function scoreCard(label, value, detail, accent = false, pending = false) {
  const card = element('div', undefined, 'score-card');
  card.classList.toggle('accent', accent); card.classList.toggle('pending', pending);
  card.append(element('strong', label), element('b', value), element('small', detail)); return card;
}
function metrics(step) {
  const result = $('result-metrics'), controls = $('result-controls'); result.replaceChildren(); controls.replaceChildren();
  const rerender = () => renderStep(false);
  if (step === 'read') {
    const state = revealed.read;
    controls.append(action('Show recorded result', 'result', state, rerender), action('Compare gray blank', 'blank', state, () => {state.result = true; rerender();}));
    const row = element('div', undefined, 'score-row');
    row.append(scoreCard('Reader on recorded images', state.result ? metricFor('read_real').display : 'Reveal result', 'Ranking score', true, !state.result));
    row.append(scoreCard('Chance reference', '0.50', 'Reference for this ranking measure'));
    if (state.blank) row.append(scoreCard('Reader with gray blank', metricFor('read_blank').display, 'Same omitted-positive / negative subset'));
    result.append(row, element('p', 'This measures whether lamp-positive states tend to rank above lamp-negative states. It is not Qwen’s answer accuracy.', 'result-explanation'));
    $('cohort-caption').textContent = 'Cohort summary from saved states. No individual photograph receives this ranking score.';
  } else if (step === 'hide') {
    const state = revealed.hide;
    controls.append(action('Cover matched other area', 'control', state, rerender), action('Cover annotated damage', 'target', state, () => {state.control = true; rerender();}));
    result.append(element('p', 'How often was the selected damage label reported?', 'result-headline'));
    const row = element('div', undefined, 'score-row');
    row.append(scoreCard('Original image', metricFor('hide_clean').display, 'Same matched cohort'));
    row.append(scoreCard('Matched other area', state.control ? metricFor('hide_control').display : 'Reveal control', 'Avoids recorded damage annotations', false, !state.control));
    row.append(scoreCard('Annotated damage covered', state.target ? metricFor('hide_target').display : 'Reveal cover', 'Same matched cohort', true, !state.target));
    result.append(row);
    const n = metricFor('hide_clean').details.n_images;
    $('cohort-caption').textContent = n ? `${n} matched photographs; averaged across question wordings and mask fills. These percentages are not counts of photographs.` : 'Matched-cohort reporting is not measured in the available artifacts.';
  } else {
    const state = revealed.restore;
    controls.append(action('Show recorded result', 'result', state, rerender), action('Compare full-state replacement at this location', 'full', state, () => {state.result = true; rerender();}));
    if (state.result) result.append(element('p', measured('restore_jspace') ? 'No lamp reports restored.' : 'Not measured', 'result-headline'));
    const row = element('div', undefined, 'score-row single-score');
    row.append(scoreCard('Selected component patch', state.result ? metricFor('restore_jspace').display : 'Reveal result', 'Eligible image–question pairs', true, !state.result));
    if (state.full) row.append(scoreCard('Full-state replacement', metricFor('restore_full').display, 'Eligibility differs; these are not identical samples.'));
    result.append(row, element('p', 'These are cases where the original image produced a lamp report, masking removed it, and the patch passed the measurement checks.', 'result-explanation'));
    $('cohort-caption').textContent = 'A different cohort from the masking study. Clean-image information was a privileged reference, not autonomous image repair.';
  }
}
function details(step) {
  const ids = step === 'read' ? ['read_real', 'read_blank'] : step === 'hide' ? ['hide_clean', 'hide_control', 'hide_target', 'hide_difference'] : ['restore_jspace', 'restore_full'];
  const grid = element('div', undefined, 'measurement-grid');
  for (const id of ids) {
    const metric = metricFor(id), card = element('section', undefined, 'measurement-card');
    card.append(element('h3', metric.name)); const list = element('dl');
    const values = {'Exact value': metric.details.exact_display ?? metric.exact_value ?? 'Not measured', 'Unit': metric.unit, 'What is counted': metric.counting_unit, 'Aggregation': metric.aggregation, 'Comparison': metric.comparison, 'Scope': metric.scope, 'Limitation': metric.limitation};
    if (metric.denominator !== null && metric.denominator !== undefined) values['Numerator / denominator'] = `${metric.numerator} / ${metric.denominator}`;
    if (metric.details.n_images) values['Photographs'] = metric.details.n_images;
    if (metric.details.n_omitted_positive) values['Omitted positives / negatives'] = `${metric.details.n_omitted_positive} / ${metric.details.n_class_negative}`;
    if (metric.details.recorded_target_minus_control?.ci95) values['Recorded descriptive interval'] = metric.details.recorded_target_minus_control.ci95.map(x => (x * 100).toFixed(4)).join(' to ') + ' percentage points (target minus control)';
    if (metric.details.recorded_recovery_rate?.ci95) values['Recorded recovery interval'] = metric.details.recorded_recovery_rate.ci95.join(' to ');
    if (metric.details.unavailable_reason) values['Unavailable because'] = metric.details.unavailable_reason;
    for (const [label, value] of Object.entries(values)) { list.append(element('dt', label), element('dd', String(value ?? 'Not measured'))); }
    card.append(list); const source = element('details'), summary = element('summary', 'Source identity'); source.append(summary, element('pre', JSON.stringify(metric.source, null, 2))); card.append(source); grid.append(card);
  }
  $('measurement-body').replaceChildren(grid);
  $('exact-prompts').replaceChildren();
  for (const [id, text] of Object.entries(DATA.prompts || {})) { $('exact-prompts').append(element('h3', id === 'closed_v1' ? 'Question wording 1 — exact full prompt' : 'Question wording 2 — exact full prompt'), element('p', text, 'exact-prompt')); }
  if (!Object.keys(DATA.prompts || {}).length) $('exact-prompts').append(element('p', 'Exact prompts are not present in this artifact. Not measured.'));
  $('details-explore-link').href = '#explore/' + STEP_TEXT[step].explore;
  $('case-explore-link').href = '#explore/' + STEP_TEXT[step].explore;
  $('presenter-notes').textContent = NOTES[step];
}
function renderStep(changed = true) {
  const index = STEPS.indexOf(currentStep), text = STEP_TEXT[currentStep];
  $('tour-intro').hidden = started || currentStep !== 'read';
  $('step-position').textContent = `Step ${index + 1} of 3`; $('question-title').textContent = text.question;
  document.title = text.question + ' · Damage & evidence';
  illustration(currentStep); metrics(currentStep); details(currentStep);
  let meaning = text.meaning;
  if (currentStep === 'hide' && revealed.hide.target && measured('hide_difference')) meaning = `About ${metricFor('hide_difference').display} lower than the matched control. The damaged region supplies useful evidence.`;
  const ready = currentStep === 'hide' ? revealed.hide.target : revealed[currentStep].result;
  const available = measured({read: 'read_real', hide: 'hide_difference', restore: 'restore_jspace'}[currentStep]);
  $('meaning-text').textContent = !available ? 'Not measured in the available saved artifacts. The method and measurement details remain accessible.' : ready ? meaning : 'Reveal the saved result to compare the recorded conditions.';
  $('limitation-text').textContent = text.limitation;
  $('step-prev').disabled = index === 0;
  $('step-next').textContent = index === 2 ? 'Finish' : 'Next'; $('step-next').disabled = finished && index === 2;
  $('step-progress').replaceChildren(...STEPS.map((_, i) => { const bar = element('span'); bar.classList.toggle('current', i === index); return bar; }));
  $('tour-conclusion').hidden = !(finished && index === 2);
  $('tour-conclusion').querySelector('h2').textContent = ['read_real', 'hide_difference', 'restore_jspace'].every(measured) ? 'Information remained readable. The pixels mattered. This patch did not restore the report.' : 'Some measurements were unavailable. Explore the saved evidence that is present.';
  if (changed) { $('measurement-details').open = false; $('recorded-case-details').open = false; $('presenter-notes').hidden = true; $('notes-toggle').setAttribute('aria-expanded', 'false'); }
}
function route() {
  let hash = location.hash.slice(1), mode, key;
  if (hash.startsWith('demo/')) { mode = 'present'; key = hash.slice(5); if (!STEPS.includes(key)) key = 'read'; }
  else if (hash.startsWith('explore/')) { mode = 'explore'; key = hash.slice(8); if (!Object.hasOwn(VIEWS, key)) key = 'overview'; }
  else if (Object.hasOwn(VIEWS, hash)) { mode = 'explore'; key = hash; history.replaceState(null, '', '#explore/' + key); }
  else { mode = 'present'; key = 'read'; history.replaceState(null, '', '#demo/read'); }
  document.body.classList.toggle('presentation-mode', mode === 'present');
  $('mode-present').setAttribute('aria-pressed', String(mode === 'present')); $('mode-explore').setAttribute('aria-pressed', String(mode === 'explore'));
  $('guided-presentation').hidden = mode !== 'present'; $('explore-heading').hidden = mode === 'present';
  $('study-policy').hidden = mode === 'present';
  if (mode === 'present') {
    const changed = currentStep !== key; currentStep = key;
    for (const id of ['overview', 'presentation', 'frame-section', 'explorer-actions', 'portable-explore']) if ($(id)) $(id).hidden = true;
    renderStep(changed);
  } else {
    lastExplore = key;
    if (portable) {
      const [title, scope, description] = VIEWS[key];
      $('page-title').textContent = title; $('page-scope').textContent = scope; $('page-description').textContent = description;
      $('overview').hidden = key !== 'overview'; $('mobile-view').value = key;
    } else activateExplore(key);
    $('explorer-actions').hidden = key !== 'explorer';
    document.querySelectorAll('.sidebar a').forEach(a => a.setAttribute('aria-current', a.hash === '#explore/' + key ? 'page' : 'false'));
    if (portable) { $('frame-section').hidden = true; $('explorer-actions').hidden = true; $('presentation').hidden = true; renderPortableExplore(key); }
    else if (key === 'presentation') figures();
  }
  window.scrollTo({top: 0, behavior: 'instant'});
}
function renderPortableExplore(key) {
  let box = $('portable-explore');
  if (!box) {box = element('section', undefined, 'offline-notice'); box.id = 'portable-explore'; $('main').append(box);}
  box.hidden = key === 'overview'; box.replaceChildren();
  if (key === 'overview') return;
  box.append(element('h2', VIEWS[key][0] + ' — saved aggregate view'));
  box.append(element('p', 'The three-step presentation and measurement details work in this portable file. Private photographs, case records and full research viewers require the local authenticated launcher.'));
  const link = element('a', 'Return to the guided result'); link.href = '#demo/' + ({readability: 'read', region: 'hide', restoration: 'restore'}[key] || currentStep); box.append(link);
  if (key === 'sparse') box.append(element('p', 'J100 is the Jacobian lens fitted using 100 text sequences. Sparse token pieces label vocabulary directions; they are not generated words or validated causal concepts.'));
  if (['steering', 'early-restoration', 'text-reference'].includes(key)) box.append(element('p', 'This earlier study has separate model, task and cohort provenance. It is not pooled with the 7B presentation.'));
}
function safePhoto(reference) {
  return typeof reference === 'string' && /^assets\/[a-zA-Z0-9_/-]+\.jpg$/.test(reference) && !reference.includes('..') ? 'assets/followup/' + reference : null;
}
async function loadPrivateCases() {
  if (!caseLoad) caseLoad = (async () => {
    try {
      const response = await fetch('assets/presentation-cases.json', {credentials: 'same-origin'});
      if (!response.ok) throw new Error('case export unavailable');
      privateCases = await response.json();
    } catch (_) {privateCases = {cases: {}};}
    return privateCases;
  })();
  return caseLoad;
}
async function showRecordedCase() {
  const step = currentStep, box = $('recorded-case-body'); box.replaceChildren();
  if (portable) {box.append(element('p', 'Private photographs are unavailable in this portable aggregate view. The labeled schematic and cohort results remain available. Use the local Start Demo launcher for recorded cases.')); return;}
  box.append(element('p', 'Loading the saved case records…'));
  try {
    await loadPrivateCases();
    if (currentStep !== step || !$('recorded-case-details').open) return;
    const recorded = privateCases.cases?.[step];
    if (!recorded || recorded.status !== 'recorded' || !recorded.identity?.startsWith('validation:')) throw new Error('no compatible case');
    box.replaceChildren();
    box.append(element('p', `One recorded photograph — ${recorded.identity}; ${recorded.prompt_id}; selected damage: ${recorded.focal_class}. This is separate from every cohort number above.`, 'case-identity'));
    if (step === 'restore') box.append(element('p', 'This experiment uses its own cohort and lamp-region mask; it is not the same masking intervention as the preceding study.', 'case-identity'));
    const outcomes = element('div', undefined, 'case-outcomes');
    for (const [condition, record] of Object.entries(recorded.records)) {
      const output = element('section'); output.append(element('h3', condition.replaceAll('_', ' ')), element('p', 'Reported damage labels: ' + savedLabels(record)));
      if (typeof record.generated_text === 'string') output.append(element('pre', record.generated_text));
      outcomes.append(output);
    }
    box.append(outcomes, element('p', recorded.selection_rule, 'case-identity'));
    const source = element('details'); source.append(element('summary', 'Case source and exact question'), element('pre', JSON.stringify(recorded.source, null, 2)), element('p', DATA.prompts?.[recorded.prompt_id] || 'Exact question unavailable', 'exact-prompt')); box.append(source);
    const controls = element('a', 'All cases, failures and exclusions in Explore'); controls.href = '#explore/' + STEP_TEXT[step].explore; box.append(controls);
  } catch (_) {box.replaceChildren(element('p', 'Not measured — compatible private case records are unavailable. The aggregate result remains available.'));}
}
function moveStep(delta) { const nextIndex = Math.min(2, Math.max(0, STEPS.indexOf(currentStep) + delta)); started = true; location.hash = 'demo/' + STEPS[nextIndex]; }
$('mode-present').onclick = () => { location.hash = 'demo/' + currentStep; };
$('mode-explore').onclick = () => { location.hash = 'explore/' + lastExplore; };
$('start-demo').onclick = () => {started = true; renderStep(false); window.scrollTo({top: 0, behavior: 'instant'});};
$('step-prev').onclick = () => moveStep(-1);
$('step-next').onclick = () => { if (currentStep === 'restore') {finished = true; started = true; renderStep(false); $('tour-conclusion').scrollIntoView({block: 'nearest'});} else moveStep(1); };
$('start-again').onclick = () => { for (const state of Object.values(revealed)) for (const key of Object.keys(state)) state[key] = false; started = false; finished = false; currentStep = 'read'; $('measurement-details').open = false; $('recorded-case-details').open = false; $('presenter-notes').hidden = true; $('notes-toggle').setAttribute('aria-expanded', 'false'); if (location.hash === '#demo/read') route(); else location.hash = 'demo/read'; };
$('notes-toggle').onclick = () => {$('presenter-notes').hidden = !$('presenter-notes').hidden; $('notes-toggle').setAttribute('aria-expanded', String(!$('presenter-notes').hidden));};
$('recorded-case-details').addEventListener('toggle', () => {if ($('recorded-case-details').open) showRecordedCase();});
$('photo-close').onclick = () => $('photo-dialog').close();
$('fullscreen-button').onclick = async () => {try {if (document.fullscreenElement) await document.exitFullscreen(); else await document.documentElement.requestFullscreen();} catch (_) {$('fullscreen-button').textContent = 'Use browser full screen';}};
document.addEventListener('fullscreenchange', () => {$('fullscreen-button').textContent = document.fullscreenElement ? 'Exit full screen' : 'Full screen';});
document.querySelectorAll('.sidebar a, #overview a, #presentation a[href^="#"]').forEach(a => {if (a.hash && Object.hasOwn(VIEWS, a.hash.slice(1))) a.hash = 'explore/' + a.hash.slice(1);});
window.addEventListener('hashchange', route);
window.addEventListener('keydown', event => {if (!document.body.classList.contains('presentation-mode') || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || (event.target instanceof Element && event.target.closest('button,a,input,textarea,select,summary,[contenteditable="true"]'))) return; if (event.key === 'ArrowRight' && currentStep !== 'restore') {event.preventDefault(); moveStep(1);} if (event.key === 'ArrowLeft' && currentStep !== 'read') {event.preventDefault(); moveStep(-1);}});
route();
$('portable-data-notice').hidden = !portable;
if (!portable) loadPrivateCases().then(() => {
  if (document.body.classList.contains('presentation-mode')) {
    const flag = document.activeElement?.dataset?.revealFlag;
    renderStep(false);
    if (flag) $('result-controls').querySelector(`[data-reveal-flag="${flag}"]`)?.focus({preventScroll: true});
  }
});
