// Run against a cold offline file:// page or authenticated localhost page at #demo/read:
// playwright-cli -s=qa run-code --filename scripts/check_demo_presentation.js
async (page) => {
  const checks = [];
  const check = (value, label) => { if (!value) throw new Error(label); checks.push(label); };
  const portable = new URL(page.url()).protocol === 'file:';
  const requests = [], recordRequest = request => requests.push(request.url());
  page.on('request', recordRequest);
  const content = () => page.locator('#result-metrics').innerText();
  const photos = async (count) => page.waitForFunction(expected => {
    const images = [...document.querySelectorAll('#change-illustration .case-photo-button img')];
    return images.length === expected && images.every(image => image.complete && image.naturalWidth > 0);
  }, count);
  const captions = () => page.locator('#change-illustration figcaption').allTextContents();
  const step = async (value) => {
    await page.waitForFunction(expected => location.hash === '#demo/' + expected && document.querySelector('#question-title').textContent === ({read: 'Can we read what the answer left out?', hide: 'Does hiding the damaged area change the answer?', restore: 'Can an internal patch bring the report back?'})[expected], value);
  };
  check(await page.locator('#presenter-notes').isHidden(), 'Cold notes hidden');
  check(await page.getByRole('button', {name: 'Previous', exact: true}).isDisabled(), 'Read previous clamped');
  if (portable) {
    const notice = await page.locator('#portable-data-notice').innerText();
    check(await page.locator('#portable-data-notice').isVisible() && notice.includes('Aggregate-only') && notice.includes('Start Demo.command'), 'Portable banner explains aggregate-only view and actual-data launcher');
  } else {
    await photos(1);
    check((await captions())[0] === 'Reported damage labels: scratch' && await page.locator('#portable-data-notice').isHidden(), 'Read defaults to actual loaded photograph and saved scratch answer');
    check((await page.locator('#evidence-kind').innerText()).includes('Per-photo reader score: Not measured'), 'Actual read case never receives cohort ranking score');
    const enlarge = page.getByRole('button', {name: 'Enlarge original image photograph', exact: true});
    await enlarge.click();
    await page.waitForFunction(() => document.querySelector('#photo-large').complete && document.querySelector('#photo-large').naturalWidth > 0);
    check(await page.locator('#photo-dialog').isVisible(), 'Enlarge opens loaded real photograph');
    await page.keyboard.press('Escape');
    check(await page.locator('#photo-dialog').isHidden() && await enlarge.evaluate(button => document.activeElement === button), 'Escape closes photograph and restores trigger focus');
  }
  await page.getByRole('button', {name: 'Start demo', exact: true}).click();
  await page.getByRole('button', {name: 'Show recorded result', exact: true}).click();
  check((await content()).includes('0.97'), 'Original reader result');
  await page.keyboard.press('ArrowRight');
  check(page.url().endsWith('#demo/read'), 'Focused reveal button ignores shortcut');
  await page.getByRole('button', {name: 'Compare gray blank', exact: true}).click();
  check((await content()).includes('0.97') && (await content()).includes('0.48') && (await content()).includes('0.50'), 'Real blank and chance retained');
  if (!portable) {
    await photos(1);
    check((await captions()).join('|') === 'Reported damage labels: scratch|Reported damage labels: No listed damage reported' && await page.locator('.recorded-blank').isVisible(), 'Blank comparison retains actual original and genuine saved empty answer');
  }
  await page.getByRole('button', {name: 'Next', exact: true}).click();
  await step('hide');
  await page.getByRole('button', {name: 'Cover matched other area', exact: true}).click();
  await page.getByRole('button', {name: 'Cover annotated damage', exact: true}).click();
  check((await content()).includes('66%') && (await content()).includes('63%') && (await content()).includes('41%'), 'Three mask rates retained');
  if (!portable) {
    await photos(3);
    check((await captions()).join('|') === 'Reported damage labels: dent, scratch|Reported damage labels: dent, scratch|Reported damage labels: dent', 'Hide shows three loaded photographs and exact saved labels');
  }
  await page.locator('#measurement-details > summary').click();
  const details = await page.locator('#measurement-body').innerText();
  check(['66.04','63.43','41.23','22.20'].every(value => details.includes(value)), 'Exact rates and exact contrast in details');
  await page.locator('#measurement-details > summary').click();
  check((await content()).includes('41%'), 'Closing details retains condition');
  await page.getByRole('button', {name: 'Next', exact: true}).click();
  await step('restore');
  await page.getByRole('button', {name: 'Show recorded result', exact: true}).click();
  await page.getByRole('button', {name: 'Compare full-state replacement at this location', exact: true}).click();
  check((await content()).includes('0 of 48') && (await content()).includes('0 of 51') && (await content()).includes('not identical samples'), 'Restoration counts and different eligibility');
  if (!portable) {
    await photos(2);
    check((await captions()).join('|') === 'Reported damage labels: dent, scratch, broken lamp|Reported damage labels: dent, scratch', 'Restoration retains loaded original and covered photographs with saved labels');
    const illustration = await page.locator('#change-illustration').innerText();
    check(illustration.includes('After component patch — reported labels: dent, scratch') && illustration.includes('After full-state replacement — reported labels: dent, scratch'), 'Both restoration patch outputs are genuine saved labels');
  }
  await page.getByRole('button', {name: 'Finish', exact: true}).click();
  check(await page.locator('#tour-conclusion').isVisible() && page.url().endsWith('#demo/restore'), 'Finish concludes without wrapping');
  await page.goBack();
  await step('hide');
  check((await content()).includes('41%'), 'Browser Back retains mask condition');
  await page.goForward();
  await step('restore');
  check((await content()).includes('0 of 48'), 'Browser Forward retains restoration condition');
  await page.getByRole('button', {name: 'Presenter notes', exact: true}).click();
  check(await page.locator('#presenter-notes').isVisible(), 'Notes toggle works');
  await page.getByRole('button', {name: 'Start again', exact: true}).click();
  await step('read');
  check(await page.locator('#presenter-notes').isHidden(), 'Reset hides notes');
  check(!(await content()).includes('0.97') && (await content()).includes('Reveal result'), 'Reset clears recorded results');
  check(await page.getByRole('button', {name: 'Start demo', exact: true}).isVisible(), 'Reset restores opening');
  await page.locator('#main').focus();
  await page.keyboard.press('ArrowRight');
  await step('hide');
  await page.locator('#main').focus();
  await page.keyboard.press('ArrowLeft');
  await step('read');
  check(true, 'Keyboard navigation works outside controls');
  let resources = await page.evaluate(() => performance.getEntriesByType('resource').map(entry => entry.name));
  const localReplayOnly = urls => urls.every(value => {
    const url = new URL(value);
    return ['127.0.0.1', 'localhost', '[::1]'].includes(url.hostname) && !/\/(assessment|gradio_api|api)(\/|$)/.test(url.pathname);
  });
  check(portable ? resources.length === 0 : localReplayOnly([page.url(), ...resources, ...requests]), portable ? 'Cold offline tour made zero resource requests' : 'Actual tour uses localhost saved resources without assessment APIs');
  await page.locator('#recorded-case-details > summary').click();
  if (portable) {
    await page.waitForFunction(() => document.querySelector('#recorded-case-body').textContent.includes('Private photographs are unavailable'));
    check((await page.locator('#recorded-case-body').innerText()).includes('Private photographs are unavailable'), 'Portable view explains missing private photographs');
  } else {
    await page.waitForFunction(() => document.querySelector('#recorded-case-body').textContent.includes('validation:3373'));
    const body = page.locator('#recorded-case-body');
    await body.getByText('Case source and exact question', {exact: true}).click();
    const detail = await body.innerText();
    check(detail.includes('validation:3373') && detail.includes('closed_v1') && detail.includes('baseline-20261001T212817Z-b3557c0e') && detail.includes('"labels": ["scratch"]'), 'Real read source details retain case identity, original source run and verbatim generated answer');
  }
  await page.locator('#recorded-case-details > summary').click();
  await page.getByRole('button', {name: 'Explore', exact: true}).click();
  await page.waitForFunction(() => !document.body.classList.contains('presentation-mode'));
  check(await page.locator('#overview').isVisible(), 'Explore overview opens');
  await page.evaluate(() => location.hash = 'explore/region');
  if (portable) {
    await page.waitForFunction(() => document.querySelector('#portable-explore')?.textContent.includes('local authenticated launcher'));
    check(await page.locator('#portable-explore').isVisible(), 'Portable Explore explains private viewers');
  } else {
    await page.waitForFunction(() => [...document.querySelectorAll('#frame-section iframe')].some(frame => !frame.hidden && frame.contentDocument?.querySelector('#region')?.hidden === false));
    check(await page.locator('#frame-section').isVisible(), 'Actual Explore opens preserved recorded region viewer');
  }
  await page.getByRole('button', {name: 'Present', exact: true}).click();
  await step('read');
  check(await page.locator('#presenter-notes').isHidden(), 'Mode return keeps notes hidden');
  await page.getByRole('button', {name: 'Full screen', exact: true}).click();
  check(await page.evaluate(() => Boolean(document.fullscreenElement)), 'Full screen enters');
  await page.getByRole('button', {name: 'Exit full screen', exact: true}).click();
  check(await page.evaluate(() => !document.fullscreenElement), 'Full screen exits');
  await page.evaluate(() => {for (const key of Object.keys(presentation.metrics)) delete presentation.metrics[key]; route();});
  await page.getByRole('button', {name: 'Show recorded result', exact: true}).click();
  check((await content()).includes('Not measured'), 'Missing metrics stay unavailable');
  await page.evaluate(() => location.hash = 'demo/restore');
  await step('restore');
  await page.getByRole('button', {name: 'Finish', exact: true}).click();
  check((await page.locator('#tour-conclusion').innerText()).includes('Some measurements were unavailable'), 'Missing metrics do not manufacture a conclusion');
  resources = [...new Set([...resources, ...requests, ...await page.evaluate(() => performance.getEntriesByType('resource').map(entry => entry.name))])];
  if (!portable) check(localReplayOnly(resources), 'Complete actual presentation and Explore remain local without assessment APIs');
  page.off('request', recordRequest);
  const viewport = page.viewportSize();
  await page.evaluate(result => window.__reviewQA = result, {checks, viewport, mode: portable ? 'portable' : 'actual', resource_requests: resources});
}
