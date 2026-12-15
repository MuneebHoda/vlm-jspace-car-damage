/* The saved interventions compare generated labels across eligible photo–prompt pairs. */
'use strict';

function experimentBars(labels, counts, total) {
  return labels.map((label, index) => {
    const fraction = counts[index] / total;
    return `<div class="experiment-bar"><div><span>${label}</span><strong>${percent(fraction, 0)}</strong></div>
      <i aria-hidden="true"><b style="--extent:${percent(fraction, 2)}"></b></i></div>`;
  }).join('');
}

function renderTalkExperiment(key) {
  if (key === 'image-tokens') renderImageTokenExperiment();
  else if (key === 'remainder' || key === 'matched') renderRemainderExperiment(key);
}

// Both experiments illustrate masking on the same Studio sedan. Position
// the patch in image coordinates so it stays on the lamp in the close-ups.
function placeLampCover(overlay) {
  const bounds = illustrativeLampCase.annotationBoxes[0].bounds;
  ['left', 'top', 'width', 'height'].forEach((property, i) => { overlay.style[property] = bounds[i] + '%'; });
}

function renderImageTokenExperiment() {
  const study = data.showcase.a3;
  const region = data.showcase.a5;
  if (!study) {
    stage.innerHTML = '<section class="experiment-spread image-token-cut"><h2>The saved image-token comparison is unavailable.</h2><p>Reload the presentation to fetch the current study record.</p></section>';
    return;
  }
  stage.innerHTML = `<section class="experiment-spread image-token-cut">
    <header><p class="experiment-kicker">Separate masking study</p>
      <h2>What brings the lamp back?</h2>
      <p class="experiment-intro">On other cars, Qwen named the broken lamp. We covered it and studied the reports where the label disappeared.</p></header>
    <div class="experiment-columns">
      <figure class="token-photo"><div class="token-photo-mount"><img src="static/vehicle.webp" alt="Illustration of a car with its headlamp covered."><i class="token-cover" aria-hidden="true"></i></div>
        <figcaption>Illustration <div class="experiment-switch" role="group" aria-label="Compare the two illustrated inputs">
          <button type="button" data-input="clean" aria-pressed="false">Uncovered</button>
          <button type="button" data-input="covered" aria-pressed="true">Covered</button>
        </div></figcaption></figure>
      <div class="experiment-result"><h3>Missing lamp labels recovered</h3>
        ${experimentBars(['Restore image tokens only', 'Restore other tokens only'], [study.recovered.image, study.recovered.non_image], study.eligible)}
        <p class="experiment-interpretation">Each square illustrates an image token. We copied signals from the uncovered run while Qwen saw the covered photo.</p></div>
    </div>
    <details class="experiment-detail"><summary>Study details</summary>
      <p>We copied all the early image-token states, or all remaining input positions including prompt and formatting tokens. Image tokens recovered ${study.recovered.image} of ${study.eligible} eligible photo–prompt pairs. Other positions recovered ${study.recovered.non_image}. The ${study.photos} training photos qualified when the original report included the lamp and masking removed it. The groups differed in size and edit strength. The mask and token grid illustrate the procedure. <a href="report/a3" target="_blank" rel="noopener">Study record</a></p>
      ${region ? `<p><b>Where in the photo?</b> In a separate experiment on ${region.photos} fresh training photos, tokens overlapping the lamp covered about ${percent(region.fraction, 0)} of image-token positions on average. Copying their uncovered states recovered the lamp in ${percent(region.lamp / region.eligible, 0)} of eligible reports (${region.lamp}/${region.eligible}). Copying all the other image tokens recovered it in ${percent(region.outside / region.eligible, 1)} (${region.outside}/${region.eligible}). <a href="report/a5" target="_blank" rel="noopener">Regional study record</a></p>` : ''}
    </details></section>`;
  const figure = stage.querySelector('.token-photo');
  const mount = figure.querySelector('.token-photo-mount');
  const img = mount.querySelector('img');
  const overlay = mount.querySelector('.token-cover');
  placeLampCover(overlay);
  const options = [...figure.querySelectorAll('.experiment-switch button')];
  for (const option of options) option.addEventListener('click', () => {
    const covered = option.dataset.input === 'covered';
    mount.classList.add('token-manual');
    overlay.hidden = !covered;
    img.alt = covered ? 'Illustration of a car with its headlamp covered.' : 'Illustration of a car with its headlamp visible.';
    for (const button of options) button.setAttribute('aria-pressed', String(button === option));
  });
}

function illustratedRecovery() {
  const steps = [
    ['Original photo', '“Broken lamp”'],
    ['Lamp covered', 'Label missing'],
    ['Signal restored', '“Broken lamp”'],
  ];
  return `<ol class="recovery-example" aria-label="Illustrated recovery of a missing label">
    ${steps.map(([caption, report], index) => `<li>
      <div class="recovery-crop" aria-hidden="true">
        <div class="recovery-car"><img src="static/vehicle.webp" alt="">
          ${index ? '<i class="token-cover"></i>' : ''}</div>
      </div>
      <div class="recovery-caption">${caption}<strong>${report}</strong></div>
    </li>`).join('')}
  </ol>`;
}

// One mark per omission, grouped by outcome within each run. The positions
// are a tally, not identifiers for tracking individual photos between runs.
function strengthRow(name, eligible) {
  const dots = Array.from({length: eligible}, () => '<i></i>').join('');
  return `<tr>
    <th scope="row">
      <div class="strength-part">${name}<span class="strength-level"></span></div>
      <div class="strength-meter" role="img">
        <svg viewBox="0 0 36 32" aria-hidden="true">
          <path fill="currentColor" d="M2 11H8L16 4V28L8 21H2Z"/>
          <g fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="2.5">
            <path d="M20 12Q24 16 20 20"/><path d="M24 8Q32 16 24 24"/><path d="M28 4Q40 16 28 28"/>
          </g>
        </svg>
        <div class="strength-track"><span class="strength-fill"></span></div>
      </div>
    </th>
    <td><div class="strength-dots" aria-hidden="true">${dots}</div></td>
    <td class="strength-result"></td>
  </tr>`;
}

function renderRemainderExperiment(key) {
  const study = data.showcase.a10;
  const matched = key === 'matched';
  const strength = matched ? 'matched' : 'natural';
  const arms = study[strength];
  const parts = ['Word-linked part', 'Remainder'];

  // Move the same faders on both clicks. Their common scale uses all pairs,
  // while the dots and percentages use only cases with a missing label.
  let page = stage.querySelector('.remainder-cut');
  if (!page) {
    stage.innerHTML = `<section class="experiment-spread remainder-cut" aria-labelledby="strength-title">
      <header><p class="experiment-kicker"></p>
        <h2 id="strength-title"></h2>
        <p class="experiment-intro"><b>Example</b> <span></span></p>
      </header>
      ${illustratedRecovery()}
      <table class="strength-study" aria-label="Restoring missing lamp or scratch labels">
        <colgroup><col class="strength-input"><col><col class="strength-output"></colgroup>
        <thead><tr>
          <th scope="col">Signal strength<small>Average change inside Qwen</small></th>
          <th scope="col" colspan="2">Missing labels recovered<small>A filled dot means a lamp or scratch label came back.</small></th>
        </tr></thead>
        <tbody>${parts.map(name => strengthRow(name, study.eligible)).join('')}</tbody>
      </table>
      <footer><p class="strength-takeaway"></p>
      <details class="experiment-detail"><summary>Study details</summary>
        <div class="strength-notes">
          <p>The car illustrates a successful recovery. We compared Qwen’s activity with and without the damage covered. The word directions captured one part of the difference. We called the rest the remainder.</p>
          <p class="strength-method"></p>
          <p class="strength-counts"></p>
        </div>
      </details></footer>
    </section>`;
    page = stage.firstElementChild;
    page.querySelectorAll('.token-cover').forEach(placeLampCover);
  }
  page.dataset.strength = strength;
  page.querySelector('details').open = false;
  page.querySelector('.experiment-kicker').textContent = matched ? 'Equal strength' : 'Original strength';
  page.querySelector('h2').textContent = matched
    ? 'What if we match the two levels?'
    : 'Which part brought the label back?';
  page.querySelector('.experiment-intro span').textContent = matched
    ? 'The lamp stays covered. We test both parts separately at the same strength.'
    : 'The lamp stays covered. We restore one part of the signal at a time.';

  const largest = Math.max(...study.natural.map(arm => arm.applied_norm));
  const level = arm => percent(arm.applied_norm / largest, 3);
  page.querySelectorAll('tbody tr').forEach((row, index) => {
    const arm = arms[index];
    row.style.setProperty('--original-level', level(study.natural[index]));
    row.style.setProperty('--current-level', level(arm));
    row.querySelector('.strength-level').textContent = matched ? 'Same level' : index === 0 ? 'Lower level' : 'Higher level';
    row.querySelector('.strength-meter').setAttribute('aria-label', matched
      ? (index === 0 ? 'Raised' : 'Lowered') + ' to the same average strength'
      : index === 0 ? 'Smaller change' : 'Larger change');
    row.querySelectorAll('.strength-dots i').forEach((dot, i) => {
      dot.classList.toggle('recovered', i < arm.recovered);
    });
    row.querySelector('.strength-result').innerHTML = `<strong>${percent(arm.recovered / study.eligible, 0)}</strong>`;
  });
  page.querySelector('.strength-takeaway').textContent = matched
    ? 'The gap narrowed. The full study showed no clear winner.'
    : 'Did the bigger change give the remainder an advantage?';

  page.querySelector('.strength-method').textContent = matched
    ? `For each photo and prompt, we scaled both parts to the same reference length, the size of the SVD25 edit for that pair. Across all ${study.pairs} pairs, the difference in reporting was inconclusive.`
    : `Each slider shows the average size of the change inside Qwen across the full study. We measured size as the length of the edit vector. The remainder was about ${number(study.natural[1].applied_norm / study.natural[0].applied_norm, 1)} times as large on average.`;
  page.querySelector('.strength-counts').innerHTML = `Masking removed a lamp or scratch label in ${study.eligible} of ${study.pairs} photo–prompt pairs from ${study.photos} training photos. Of those ${study.eligible} omissions, the word-linked part recovered ${arms[0].recovered} and the remainder recovered ${arms[1].recovered}. <a href="report/a10" target="_blank" rel="noopener">Study record</a>`;
}
