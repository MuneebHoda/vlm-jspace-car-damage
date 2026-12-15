// Recovery on the separate, previously examined validation cohort.
'use strict';

function renderLampOutcome() {
  const a12 = data.showcase.a12;
  const {recoveries, annotated_omissions: missed, annotation_negative_additions: extra} = a12;
  const additions = recoveries + extra;
  // The same recovered cases lead both groups. Their order is illustrative.
  function marks(count, kind) {
    return Array.from({length: count}, (_, i) =>
      `<i class="${kind}" style="--column:${i % 8}"></i>`).join('');
  }
  const recovered = marks(recoveries, 'found');
  stage.innerHTML = `<section class="lamp-outcome">
    <header><p class="story-eyebrow">Previously examined validation photos</p>
    <h2>How well did the rule work?</h2></header>
    <div class="outcome-proof">
      <figure>
        <figcaption>Of the broken lamps Qwen missed</figcaption>
        <p><strong>${percent(recoveries / missed, 0)}</strong> came back in the edited reports.</p>
        <div class="omission-grid" aria-hidden="true">${recovered}${marks(missed - recoveries, 'missing')}</div>
      </figure>
      <figure>
        <figcaption>Of the lamp labels the rule added</figcaption>
        <p><strong>${percent(extra / additions, 0)}</strong> had no matching annotation.</p>
        <div class="omission-grid" aria-hidden="true">${recovered}${marks(extra, 'unmatched')}</div>
      </figure>
    </div>
    <footer>
      <div class="outcome-legend"><span><i class="found"></i>Recovered</span>
        <span><i class="missing"></i>Still missed</span><span><i class="unmatched"></i>Added without a matching annotation</span></div>
      <details><summary>Study details</summary><p>${recoveries} of ${missed} annotated omissions were recovered. Of ${additions} added labels, ${extra} (${percent(extra / additions, 0)}) had no matching annotation. The scoring cohort contained ${a12.photos} photos. The rule edited the output and the scoring images had been examined previously. <a href="report/a12" target="_blank" rel="noopener">Study record</a></p></details>
    </footer>
  </section>`;
}
