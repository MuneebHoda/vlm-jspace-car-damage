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
  const bounds = illustrativeLampCase.annotationBoxes[0].bounds;
  const overlay = mount.querySelector('.token-cover');
  ['left', 'top', 'width', 'height'].forEach((property, i) => { overlay.style[property] = bounds[i] + '%'; });
  const options = [...figure.querySelectorAll('.experiment-switch button')];
  for (const option of options) option.addEventListener('click', () => {
    const covered = option.dataset.input === 'covered';
    mount.classList.add('token-manual');
    overlay.hidden = !covered;
    img.alt = covered ? 'Illustration of a car with its headlamp covered.' : 'Illustration of a car with its headlamp visible.';
    for (const button of options) button.setAttribute('aria-pressed', String(button === option));
  });
}

function renderRemainderExperiment(key) {
  const study = data.showcase.a10;
  const matched = key === 'matched';
  const strength = matched ? 'matched' : 'natural';
  const arms = study[strength];
  const parts = ['Word-linked part', 'Remainder'];

  // Keep the same scale and physical arrows across both clicks. Arrow length
  // measures the mean size of the edit, while the percentages use omissions only.
  let page = stage.querySelector('.remainder-cut');
  if (!page) {
    stage.innerHTML = `<section class="experiment-spread remainder-cut" aria-labelledby="strength-title">
      <header><p class="experiment-kicker"></p>
        <h2 id="strength-title"></h2>
        <p class="experiment-intro"></p>
      </header>
      <table class="strength-study" aria-label="Restoring missing lamp or scratch labels">
        <thead><tr><th scope="col">Part restored</th><th scope="col">Average size of change</th>
          <th scope="col">Missing labels recovered</th></tr></thead>
        <tbody>${parts.map(name => `<tr>
          <th scope="row">${name}</th>
          <td class="strength-plot"><div class="strength-track" role="img"><span class="strength-arrow"></span></div></td>
          <td class="strength-result"></td>
        </tr>`).join('')}</tbody>
      </table>
      <p class="strength-takeaway"></p>
      <details class="experiment-detail"><summary>Study details</summary>
        <div class="strength-notes">
          <p>We compared Qwen’s activity with and without the damage covered. The word directions captured one part of the difference. We called the rest the remainder.</p>
          <p class="strength-method"></p>
          <p class="strength-counts"></p>
        </div>
      </details>
    </section>`;
    page = stage.firstElementChild;
  }
  page.dataset.strength = strength;
  page.querySelector('details').open = false;
  page.querySelector('.experiment-kicker').textContent = matched ? 'Equal strength' : 'Original strength';
  page.querySelector('h2').textContent = matched
    ? 'What if both changes are the same size?'
    : 'Which part brought the label back?';
  page.querySelector('.experiment-intro').textContent = matched
    ? 'For each photo and question, we gave both changes the same size and kept their directions.'
    : 'We covered a lamp or scratch. We restored each part of the signal separately at its original size.';

  const largest = Math.max(...study.natural.map(arm => arm.applied_norm));
  page.querySelectorAll('tbody tr').forEach((row, index) => {
    const arm = arms[index];
    const track = row.querySelector('.strength-track');
    track.setAttribute('aria-label', matched ? 'Same average size' : index === 0 ? 'Smaller change' : 'Larger change');
    row.style.setProperty('--strength-length', percent(arm.applied_norm / largest, 3));
    row.querySelector('.strength-result').innerHTML = `<strong>${percent(arm.recovered / study.eligible, 0)}</strong>`;
  });
  page.querySelector('.strength-takeaway').textContent = matched
    ? 'The gap narrowed. The full study showed no clear winner.'
    : 'The remainder made a bigger change inside Qwen. Did that give it an advantage?';

  page.querySelector('.strength-method').textContent = matched
    ? `For each photo and prompt, we scaled both parts to the same reference length, the size of the SVD25 edit for that pair. Across all ${study.pairs} pairs, the difference in reporting was inconclusive.`
    : `Each arrow shows the average size of the change inside Qwen across the full study. We measured size as the length of the edit vector. The remainder was about ${number(study.natural[1].applied_norm / study.natural[0].applied_norm, 1)} times as large on average.`;
  page.querySelector('.strength-counts').innerHTML = `Masking removed a lamp or scratch label in ${study.eligible} of ${study.pairs} photo–prompt pairs from ${study.photos} training photos. Of those ${study.eligible} omissions, the word-linked part recovered ${arms[0].recovered} and the remainder recovered ${arms[1].recovered}. <a href="report/a10" target="_blank" rel="noopener">Study record</a>`;
}
