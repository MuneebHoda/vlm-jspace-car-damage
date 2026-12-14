// Recovery on the separate, previously examined validation cohort.
'use strict';

function renderLampOutcome() {
  const a12 = data.showcase.a12;
  const {recoveries, annotated_omissions: missed, annotation_negative_additions: extra} = a12;
  const additions = recoveries + extra;
  // Every mark is one annotated omission in the published aggregate. Ordering is illustrative.
  const marks = Array.from({length: missed}, (_, i) =>
    `<i class="${i < recoveries ? 'found' : ''}" style="--column:${i % 8}" aria-hidden="true"></i>`).join('');
  stage.innerHTML = `<section class="lamp-outcome">
    <header><p class="story-eyebrow">Previously examined validation photos</p>
    <h2>How many missed lamps came back?</h2></header>
    <div class="outcome-proof"><div>
      <strong class="outcome-number">${percent(recoveries / missed, 0)}</strong>
      <p>of the annotated broken lamps missing from the original reports.</p>
    </div><figure class="omission-figure"><div class="omission-grid" aria-hidden="true">${marks}</div>
      <figcaption><i></i> Recovered <i></i> Still missed</figcaption></figure>
    </div>
    <footer><p><b>${percent(extra / additions, 0)}</b> of the newly added labels had no matching lamp annotation. Those photos need a reviewer.</p>
      <details><summary>Study details</summary><p>${recoveries} of ${missed} annotated omissions were recovered. Of ${additions} added labels, ${extra} (${percent(extra / additions, 0)}) had no matching annotation. The scoring cohort contained ${a12.photos} photos. The rule edited the output and the scoring images had been examined previously. <a href="report/a12" target="_blank" rel="noopener">Study record</a></p></details>
    </footer>
  </section>`;
}
