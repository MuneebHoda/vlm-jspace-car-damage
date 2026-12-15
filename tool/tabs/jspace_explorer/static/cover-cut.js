function teamCredits() {
  return `<section class="capstone-team" aria-labelledby="team-heading">
    <h2 id="team-heading">What did<br>the AI <em>miss?</em></h2>
    <dl>
      <div><dt>Project team</dt><dd>Syed Muneeb Hoda</dd><dd>Chenxin Yan</dd><dd>Shang-Ming Wu</dd></div>
      <div><dt>CCC mentors</dt><dd>Prateek Burman</dd><dd>Kasra Darvish</dd></div>
      <div><dt>Special thanks</dt><dd>Brian Bailey</dd><dd>Matt Hebron</dd><dd>Gelareh Kalantari</dd></div>
    </dl>
  </section>`;
}

function researchGoals() {
  return `<section class="capstone-goals" aria-labelledby="goals-heading">
    <h2 id="goals-heading">How does a photo become a report?</h2>
    <ol>
      <li>
        <div class="goal-art" aria-hidden="true"><div class="goal-lens"></div></div>
        <div><h3>Discover</h3><p>Can we find a signal for a broken lamp inside the model?</p></div>
      </li>
      <li>
        <div class="goal-art" aria-hidden="true">
          <div class="goal-layers"><i></i><i></i><i></i><i></i><i></i></div>
        </div>
        <div><h3>Analyze</h3><p>Does it appear in other layers and photos?</p></div>
      </li>
      <li>
        <div class="goal-art" aria-hidden="true">
          <div class="goal-report"><i></i><i></i><strong>lamp</strong><i></i></div>
        </div>
        <div><h3>Control</h3><p>If we change the signal, does the report change?</p></div>
      </li>
    </ol>
  </section>`;
}

// Keep the logo, car and network mounted as the opening shifts from people to research.
function renderTalkCover(key, animate = false) {
  inspector.replaceChildren();
  let cover = stage.querySelector('.capstone-cover');
  if (!cover) {
    let wordIndex = 0;
    const titleLines = ['Evaluating and Manipulating', 'Vision-Language Models with'].map(line =>
      '<span>' + line.split(' ').map(word => {
        const index = wordIndex++;
        return `<span class="cover-word" style="--drop-delay:${index * 53}ms;--tilt:${index % 2 ? 6 : -4}deg">${word}</span>`;
      }).join(' ') + '</span>').join(' ');
    stage.innerHTML = `<section class="capstone-cover">
      <div class="capstone-cover-car" aria-hidden="true"></div>
      <div class="cover-headlamp" aria-hidden="true"></div>
      <div class="capstone-cover-brand">
        <img src="static/cover/ccc.png" alt="CCC">
        <span>UIUC MCS Chicago / Fall 2026</span>
      </div>
      ${teamCredits()}
      ${researchGoals()}
      <h2 id="capstone-heading">
        <span class="capstone-title-lines">${titleLines}</span>
        <span class="capstone-title-word">J-Space</span>
      </h2>
      <p class="cover-presenter">Syed Muneeb Hoda</p>
      <div class="capstone-paper">
        <img src="static/cover/paper.png" alt="">
        <div>
          <p class="capstone-paper-source">Source · Anthropic</p>
          <p class="capstone-paper-title">Verbalizable Representations Form a Global Workspace in Language Models</p>
          <p class="capstone-paper-byline">Gurnee et al. · July 6, 2026</p>
        </div>
      </div>
    </section>`;
    cover = stage.firstElementChild;
  }
  cover.classList.toggle('play-drop', key === 'credit' && animate);
  cover.classList.toggle('play-intro', key === 'title' && animate);
  cover.classList.toggle('play-goals', key === 'goals' && animate);
  cover.dataset.frame = key;
  cover.querySelector('.capstone-team').hidden = key !== 'team';
  cover.querySelector('.capstone-goals').hidden = key !== 'goals';
  cover.querySelector('#capstone-heading').hidden = key === 'team' || key === 'goals';
  cover.querySelector('.cover-presenter').hidden = key !== 'title';
  cover.querySelector('.capstone-title-lines').setAttribute('aria-hidden', String(key !== 'title'));
  cover.querySelector('.capstone-paper').setAttribute('aria-hidden', String(key !== 'credit'));
  cover.querySelector('.capstone-cover-brand span').textContent = key === 'goals'
    ? 'Our research goals' : 'UIUC MCS Chicago / Fall 2026';
}
