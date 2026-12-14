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
  else if (key === 'remainder') renderRemainderExperiment();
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
      <h2>Which tokens bring the lamp back?</h2>
      <p class="experiment-intro">Qwen represents the picture as a grid of image tokens. We covered the lamp, then copied signals from the uncovered run.</p></header>
    <div class="experiment-columns">
      <figure class="token-photo"><div class="token-photo-mount"><img alt="Car with the headlamp covered for illustration."><i class="token-cover" aria-hidden="true"></i></div>
        <figcaption><div class="experiment-switch" role="group" aria-label="Compare the two illustrated inputs">
          <button type="button" data-input="clean" aria-pressed="false">Uncovered reference</button>
          <button type="button" data-input="covered" aria-pressed="true">Covered input</button>
        </div></figcaption></figure>
      <div class="experiment-result"><h3>Missing lamp reports recovered</h3>
        ${experimentBars(['Copy all image tokens', 'Copy all other input tokens'], [study.recovered.image, study.recovered.non_image], study.eligible)}
        <p class="experiment-interpretation">Each rerun saw the covered photo. The image-token copy spanned the whole picture.</p></div>
    </div>
    <details class="experiment-detail"><summary>Study details</summary>
      <p>We copied all the early image-token states, or all remaining input positions including prompt and formatting tokens. Image tokens recovered ${study.recovered.image} of ${study.eligible} eligible photo–prompt pairs. Other positions recovered ${study.recovered.non_image}. The ${study.photos} training photos qualified when the original report included the lamp and masking removed it. The groups differed in size and edit strength. The mask and token grid illustrate the procedure. <a href="report/a3" target="_blank" rel="noopener">Study record</a></p>
      ${region ? `<p><b>Where in the photo?</b> In a separate experiment on ${region.photos} fresh training photos, tokens overlapping the lamp covered about ${percent(region.fraction, 0)} of image-token positions on average. Copying their uncovered states recovered the lamp in ${percent(region.lamp / region.eligible, 0)} of eligible reports (${region.lamp}/${region.eligible}). Copying all the other image tokens recovered it in ${percent(region.outside / region.eligible, 1)} (${region.outside}/${region.eligible}). <a href="report/a5" target="_blank" rel="noopener">Regional study record</a></p>` : ''}
    </details></section>`;
  const figure = stage.querySelector('.token-photo');
  const mount = figure.querySelector('.token-photo-mount');
  const img = mount.querySelector('img');
  img.src = talkPhoto?.image ?? 'static/vehicle.webp';
  mount.style.setProperty('--photo-ratio', String(talkPhoto?.ratio ?? 1672 / 941));
  const bounds = talkPhoto?.bounds ?? [66, 52, 11, 9];
  const overlay = mount.querySelector('.token-cover');
  ['left', 'top', 'width', 'height'].forEach((property, i) => { overlay.style[property] = bounds[i] + '%'; });
  const options = [...figure.querySelectorAll('.experiment-switch button')];
  for (const option of options) option.addEventListener('click', () => {
    const covered = option.dataset.input === 'covered';
    mount.classList.toggle('token-reference', !covered);
    overlay.hidden = !covered;
    img.alt = covered ? 'Car with the headlamp covered for illustration.' : 'Uncovered reference view of the damaged lamp.';
    for (const button of options) button.setAttribute('aria-pressed', String(button === option));
  });
}

function renderRemainderExperiment() {
  const study = data.showcase.a10;
  stage.innerHTML = `<section class="experiment-spread remainder-cut">
    <header><p class="experiment-kicker">Beyond the word directions</p>
      <h2>What could the remainder recover?</h2>
      <p class="experiment-intro">We split the change caused by covering damage and put each part back separately.</p></header>
    <div class="experiment-columns">
      <figure class="experiment-vectors"><svg viewBox="0 0 465 230" role="img" aria-label="The change splits into a word-linked arrow and the dashed remainder that reaches its tip.">
        <defs><pattern id="experiment-grid" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M24 0H0V24" fill="none" stroke="#cbd4ce" stroke-width="0.8"/></pattern></defs>
        <rect width="465" height="230" fill="url(#experiment-grid)" opacity=".7"/>
        <g fill="none" stroke-linecap="round" stroke-linejoin="round"><path class="exp-full" d="M55 191L384 40m-12 1 12-1-7 11"/>
          <path class="exp-fit" d="M55 191H228m-10-6 10 6-10 6"/>
          <path class="exp-gap" d="M228 191L384 40"/><path class="exp-gap-tip" d="M371 45l13-5-5 13"/></g>
        <circle cx="55" cy="191" r="4" fill="#19374d"/>
        <text x="54" y="218" fill="#176d69">Word-linked part</text>
        <text x="315" y="135" fill="#994d28">Remainder</text>
      </svg><figcaption>The change inside an image token, illustrated.</figcaption></figure>
      <div class="experiment-result"><h3>Missing lamp or scratch labels recovered</h3>
        <div class="experiment-switch" role="group" aria-label="Compare the size of the two edits">
          <button type="button" data-strength="natural" aria-pressed="true">Original strength</button>
          <button type="button" data-strength="matched" aria-pressed="false">Equal strength</button>
        </div>
        <div class="remainder-outcomes" aria-live="polite"></div></div>
    </div>
    <details class="experiment-detail"><summary>Study details</summary>
      <p>At their original sizes, the word-linked fit recovered ${study.natural[0].recovered} of ${study.eligible} eligible pairs and the remainder recovered ${study.natural[1].recovered}. At equal edit strength they recovered ${study.matched[0].recovered} and ${study.matched[1].recovered}. These were photo–prompt pairs where covering a lamp or scratch removed it from the report. The full study used ${study.photos} training photos and ${study.pairs} pairs. At equal strength, the full-cohort difference in reporting was uncertain. Both edits used the uncovered photo as a reference. <a href="report/a10" target="_blank" rel="noopener">Study record</a></p>
    </details></section>`;
  const options = [...stage.querySelectorAll('.experiment-switch button')];
  const outcomes = stage.querySelector('.remainder-outcomes');
  function showStrength(name) {
    const counts = study[name].map(arm => arm.recovered);
    outcomes.innerHTML = experimentBars(['Word-linked part', 'Remainder'], counts, study.eligible) +
      `<p class="experiment-interpretation">${name === 'natural'
        ? 'The remainder was the larger edit. At equal strength, the recovery gap narrowed.'
        : 'Both parts recovered missing labels. Across all reports, the comparison remained uncertain.'}</p>`;
    for (const button of options) button.setAttribute('aria-pressed', String(button.dataset.strength === name));
  }
  for (const option of options) option.addEventListener('click', () => showStrength(option.dataset.strength));
  showStrength('natural');
}
