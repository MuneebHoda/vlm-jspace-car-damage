/* Independent published cohorts: no result is treated as a synthetic trajectory. */
const exhibitChallenges = {
  mask: ['Hide the damage','Will masking the suspected damage lower focal reporting more than masking a matched region?',['Target mask drops more','Matched mask drops more','Same change'],'','Paired focal reporting on the same photos, averaged over both prompts and fills. The illustrated vehicle is not a cohort photograph.'],
  a2: ['Early vs. late','Where will a full-prefix copy restore more reports?',['Block 0','Block 19','About equal'],'Block 0: 35/36; block 19: 0/36.','Fresh replication: 36 eligible prompt pairs from 24 photos. Both start from masked inputs. Early recovery was broad, not lamp-specific.'],
  a3: ['Image vs. text','Which token group carries the stronger restoration signal?',['Image tokens','Non-image tokens','About equal'],'Image-only: 29/34; non-image-only: 0/34; full prefix: 33/34.','24 photos; masked control 0/34. This tests restoring clean states, not whether text is unnecessary.'],
  a4: ['Extra tokens','Will image-only or full-prefix copying restore more reports?',['Image-only','Full prefix','Same count'],'Image-only: 32/34; full prefix: 33/34; non-image-only: 0/34.','24 fresh photos. Copying image-plus-assistant matched full prefix on count, but not on every pair.'],
  a5: ['Mask and localize','Which clean region should carry the stronger signal?',['Lamp region','Other image regions','About equal'],'Lamp region: 34/40; non-lamp region: 3/40; masked: 0/40.','24 fresh photos. Whole-image copy: 38/40. Measured translated control: 0/22; 18 geometries were unavailable.'],
  a6: ['A6 dictionary','Can a small basis match the full native copy?',['Yes','Not here'],'Native: 9/10; SVD K=25: 7/10; J-Space K=25: 0/10; sham: 0/10.','Eight previously used photos with ten eligible prompt pairs. This full-width dictionary study was not a new blind cohort.'],
  a7: ['Reusable direction','Will a reusable prototype avoid adding labels on annotation-negative photos?',['Yes','Not here'],'Prototype: 7/16 positives and 5/16 annotation-negative; sham: 5/16 and 2/16.','Donor-independent edit. Annotation-negative additions disagree with annotations; they are not verified false positives.'],
  a8: ['Compact reconstruction','Which matched K=25 edit will recover more focal reports?',['SVD','J-Space','Random'],'','Separate 200-photo evaluation; 53 eligible prompt pairs. These are behavioral recoveries, not reconstruction error.'],
  a9: ['Position coverage','Will changing position pooling close the energy gap to SVD?',['Yes','Not here'],'Best fresh variant: 7.73% mean retained energy; frozen SVD: 49.53%.','Reconstruction metrics, not accuracy. The separate behavior panel includes nine eligible prompts. The prespecified coverage goal was not met.'],
  a10: ['Unexplained remainder','Does the component’s remainder still matter?',['Remainder still matters','Only J-Space matters'],'','Saved donor-conditioned edits on 53 eligible pairs. The matched overall reporting contrast remains uncertain.'],
  a11: ['Right vs. wrong region','Does putting the same direction in the correct region clearly improve selectivity?',['Clear improvement','Inconclusive'],'','Exploratory donor-independent comparison on eight annotated-positive photos. The 95% photo-bootstrap interval crosses zero; this cannot establish selectivity.'],
  a12: ['Correction trade-off','When the supervised gate adds lamp labels, what happens to lamp precision?',['Increases','Decreases','Unchanged'],'','Same 405 scoring photos. The frozen gate changes saved labels only. No activation steering is shown.'],
};

function challengeOutcome(id, fallback) {
  const {a10,a11,a12,mask_matched: mask} = data.showcase;
  if (id === 'mask') {
    return `Target minus matched mask: ${signedPoints(mask.delta)} pp on ${mask.n_images} photos (95% descriptive interval ${mask.interval.map(signedPoints).join(' to ')} pp).`;
  }
  if (id === 'a8') {
    const {methods,eligible_pairs:n} = data.study;
    return `SVD: ${methods.svd_k25.restored}/${n}; J-Space OLS: ${methods.jspace_ols_k25.restored}/${n}; random: ${methods.random_k25.restored}/${n}.`;
  }
  if (id === 'a10') return `${state.strength === 'natural' ? 'Natural' : 'Equal'} strength: component ${a10[state.strength][0].recovered}/${a10.eligible}, remainder ${a10[state.strength][1].recovered}/${a10.eligible}.`;
  if (id === 'a11') return `Target ${a11.target_reports}/${a11.pairs}; wrong region ${a11.wrong_reports}/${a11.pairs}. Target − wrong: ${signedPoints(a11.delta)} pp.`;
  if (id === 'a12') return `Lamp precision ${a12.metrics.lamp_precision.map(x=>percent(x)).join(' → ')}; recall ${a12.metrics.lamp_recall.map(x=>percent(x)).join(' → ')}.`;
  return fallback;
}

const questionGroups = [
  ['Detecting omitted information', ['mask']],
  ['Finding important layers and visual tokens', ['a2','a3','a4']],
  ['Localizing the useful activation change', ['a5']],
  ['Comparing SVD with compact J-Space', ['a6','a8','a9']],
  ['Investigating the component and remainder', ['a10']],
  ['Testing spatial selectivity', ['a7','a11']],
  ['Evidence-guided direct correction', ['a12']],
];
const studySetups = {
  mask: ['Original input','Mask focal damage','Matched-region control','Compare reports'],
  a2: ['Masked baseline','Copy the clean prefix at block 0 or 19','Compare recoveries'],
  a3: ['Masked baseline','Copy image, non-image, or all prefix tokens at block 0','Compare recoveries'],
  a4: ['Masked baseline','Expand the block-0 copy beyond image tokens','Compare with full prefix'],
  a5: ['Clean donor','Map damage region','Copy target or other region','Count recoveries'],
  a6: ['Clean − masked state','Vary compact budget K','Compare with native and sham'],
  a8: ['Clean − masked state','Compare compact K=25 edits','Norm-matched controls','Evaluate recovery'],
  a9: ['Vary positions used for J-Space fitting','Reconstruct the activation change','Compare retained energy with frozen SVD'],
  a10: ['Activation change','J-Space component + remainder','Original or equal norms','Compare reports'],
  a7: ['Fixed training prototype','Broadcast over prepared image tokens','Compare sham and norm-matched random edits'],
  a11: ['Reusable direction','Target or wrong region','Equal area','Paired interval'],
  a12: ['Saved omission','Frozen probe threshold','Append label (no steering)','Recompute metrics'],
};

function evidenceScene() {
  const id = lab.challenge;
  const [title,question,options,result,note] = exhibitChallenges[id];
  const group = questionGroups.find(([,keys]) => keys.includes(id));
  stage.innerHTML = `<div class="scene-body lab-night evidence-exhibit">${labTitle('Evidence atlas · saved Qwen2.5-VL-7B studies',dualExhibit ? 'The investigation map.' : 'Test your intuition.','Choose a question, make a prediction, and compare the saved result with its control.')}
    ${dualExhibit ? `<div class="investigation-groups" aria-label="Scientific questions">${questionGroups.map(([name,keys])=>button('question-group',keys[0],name,{on:keys.includes(id)})).join('')}</div>` : ''}
    <div class="study-rail" aria-label="Study selector">${(dualExhibit ? group[1] : Object.keys(exhibitChallenges)).map(key=>button('challenge',key,`${key === 'mask' ? 'October' : key.toUpperCase()} · ${exhibitChallenges[key][0]}`,{on:id===key})).join('')}</div>
    ${dualExhibit ? `<div class="investigation-setup" aria-label="Experimental setup">${studySetups[id].join(icon('arrow'))}</div>` : ''}
    <div class="challenge-result" aria-live="polite">${lab.opened[id] ? `<span>${id.toUpperCase()} / SAVED RESULT</span><strong>${challengeOutcome(id,result)}</strong><p>${note}</p>` : `<span>${id.toUpperCase()} / CHALLENGE</span><strong>${question}</strong><p>Make a prediction before revealing the recorded result.</p>`}</div></div>`;
  inspector.innerHTML = `${eyebrow(id.toUpperCase()+' / '+title)}<h2>${question}</h2><div class="segmented">${options.map(option=>button('challenge-guess',option,option,{on:lab.guesses[id]===option})).join('')}</div>
    ${lab.opened[id] ? `<p class="fine">Your prediction: ${escape(lab.guesses[id] || 'skipped')}</p>` : button('challenge-open','',lab.guesses[id] ? 'Reveal saved result' : 'Skip to saved result',{style:'primary'})}
    ${id==='a10' && lab.opened[id] ? `<div class="segmented">${button('strength','natural','Natural strength',{on:state.strength==='natural'})}${button('strength','matched','Equal strength',{on:state.strength==='matched'})}</div>`:''}
    ${dualExhibit ? `<details class="technical-detail"><summary>Technical details and source</summary><p class="fine">Each study keeps its own photos, prompts, eligibility rules and control comparison.</p><a class="button" href="report/${id}" target="_blank" rel="noopener">Published source</a> <a class="button" href="report/jlens" target="_blank" rel="noopener">J-Lens contract</a></details>` : `<p class="evidence-source"><a class="button" href="report/${id}" target="_blank" rel="noopener">Published source</a> <a class="button" href="report/jlens" target="_blank" rel="noopener">J-Lens contract</a></p>`}
    ${id==='a8' ? labNext(4,'Open intervention comparison') : id==='a10'||id==='a11' ? labNext(6,'Open component and region comparison') : id==='a12' ? labNext(7,'Compare correction metrics') : ''}`;
}

async function showDictionaryComparison() {
  const output = $('dictionary-comparison');
  if (!output || (lab.pair?.length ?? 0) < 2) return;
  const requested = lab.pair;
  output.textContent = 'Calculating full-width cosine…';
  try {
    const [head, ...rest] = requested;
    const comparisons = await Promise.all(rest.map(async token => {
      const params = new URLSearchParams({left:head.id,right:token.id});
      const response = await fetch(`api/dictionary/compare?${params}`);
      if (!response.ok) throw Error('Unavailable');
      return {token, result: await response.json()};
    }));
    if (output !== $('dictionary-comparison') || requested !== lab.pair) return;
    if (comparisons.some(({result})=>!result.full)) { output.textContent = 'The archived token index contains no vectors.'; return; }
    const p = comparisons[0].result.provenance;
    if (dualExhibit) comparisons.sort((a,b) => (b.result.cosine ?? -2) - (a.result.cosine ?? -2));
    output.innerHTML = `${dualExhibit ? `<h3>Nearest in your tray to ${escape(head.piece)} (#${head.id})</h3><p class="fine">Ranking only the tokens you selected. Cosine is not an output probability.</p>` : ''}<p class="fine">${escape(p.source)} · post-block ${p.source_block} → ${p.target_block} · ${number(p.width)} dimensions</p>
      <details><summary>Exact revision and dictionary hash</summary><p class="hashes fine">Revision: ${escape(p.revision)}<br>SHA-256: ${escape(p.sha256)}</p></details>
      ${comparisons.map(({token,result},k) => {
        const bound = Math.max(1e-12,...result.coordinates.flatMap(([,a,b])=>[Math.abs(a),Math.abs(b)]));
        const strip = (v, cls) => `<span class="coordinate-strip ${cls}" aria-hidden="true"><i style="--size:${Math.abs(v)/bound*50}%;--left:${v<0 ? 50-Math.abs(v)/bound*50 : 50}%"></i></span>`;
        return `<details ${k===0?'open':''}><summary>${escape(token.piece)} (#${token.id}) · full-width cosine ${result.cosine==null ? 'undefined' : val(result.cosine,5)}</summary><table class="evidence-table"><thead><tr><th>Index</th><th>${escape(head.piece)}</th><th>${escape(token.piece)}</th></tr></thead><tbody>${result.coordinates.map(([i,a,b,topA,topB])=>`<tr><td>${i}${topA&&topB?' · shared':''}</td><td>${strip(a,'first')}${val(a,5)}</td><td>${strip(b,'second')}${val(b,5)}</td></tr>`).join('')}</tbody></table></details>`;
      }).join('')}`;
  } catch {
    if (output === $('dictionary-comparison') && requested === lab.pair) output.textContent = 'Could not compare the audited directions.';
  }
}
