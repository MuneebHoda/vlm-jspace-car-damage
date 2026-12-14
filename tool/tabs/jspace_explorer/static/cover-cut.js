// The title and source frames share the artwork and wording of the capstone cover.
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
    stage.innerHTML = `<section class="capstone-cover" data-frame="title" aria-labelledby="capstone-heading">
      <div class="capstone-cover-car" aria-hidden="true"></div>
      <div class="capstone-cover-brand">
        <img src="static/cover/ccc.png" alt="CCC">
        <span>UIUC MCS Chicago / Fall 2026</span>
      </div>
      <h2 id="capstone-heading">
        <span class="capstone-title-lines">${titleLines}</span>
        <span class="capstone-title-word">J-Space</span>
      </h2>
      <p class="cover-presenter">Syed Muneebul Hoda</p>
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
  const credit = key === 'credit';
  cover.classList.toggle('play-drop', credit && animate);
  cover.dataset.frame = key;
  cover.querySelector('.capstone-title-lines').setAttribute('aria-hidden', String(credit));
  cover.querySelector('.capstone-paper').setAttribute('aria-hidden', String(!credit));
}
