#!/usr/bin/env node
/**
 * End-to-end smoke test of the P9 demonstration UI in a real browser.
 *
 * Builds nothing and asserts no experimental value: it drives the pages the way an examiner would and checks
 * that each stage actually rendered data from the API. A production build that renders an empty page, or a
 * request that 404s, fails here — which is the class of defect a successful `vite build` cannot catch.
 *
 * Needs: a built dashboard served together with the API, e.g.
 *     PYTHONPATH=src python scripts/run_api.py --serve-dashboards
 * then
 *     node dashboard/scripts/smoke-demo.mjs [baseUrl]
 */
import puppeteer from 'puppeteer-core'

const BASE = process.argv[2] || 'http://127.0.0.1:8000'
const CHROME = process.env.CHROME_PATH || '/usr/bin/google-chrome'
const checks = []
const record = (name, ok, detail = '') => {
  checks.push({ name, ok, detail })
  console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`)
}

const text = page => page.evaluate(() => document.body.innerText)
// Table headers are uppercased by CSS, so innerText returns them uppercased: match case-insensitively.
const has = (haystack, needle) => haystack.toLowerCase().includes(needle.toLowerCase())
const sleep = ms => new Promise(r => setTimeout(r, ms))

async function waitForText(page, needle, timeout = 60000) {
  const t0 = Date.now()
  while (Date.now() - t0 < timeout) {
    if (has(await text(page), needle)) return true
    await sleep(500)
  }
  return false
}

const browser = await puppeteer.launch({
  executablePath: CHROME, headless: true,
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'],
})
const page = await browser.newPage()
await page.setViewport({ width: 1400, height: 1000 })

const consoleErrors = []
const failedRequests = []
page.on('console', m => { if (m.type() === 'error') consoleErrors.push(m.text()) })
page.on('requestfailed', r => failedRequests.push(`${r.failure()?.errorText} ${r.url()}`))
page.on('response', r => {
  if (r.status() >= 400) failedRequests.push(`HTTP ${r.status()} ${r.url()}`)
})

try {
  // ---------------------------------------------------------------- 1. the shell and the navigation
  await page.goto(`${BASE}/main.html`, { waitUntil: 'networkidle2', timeout: 60000 })
  const navItems = await page.$$eval('.side nav a', as => as.map(a => a.textContent.trim()))
  const expected = ['1. Overview', '2. Client input', '3. Federated training', '4. Trust & graph',
    '5. Aggregation', '6. Blockchain', '7. Final result']
  record('seven demonstration sections in the primary navigation',
    expected.every(e => navItems.includes(e)), navItems.slice(0, 8).join(' | '))
  record('research evaluation link points at the final evaluation',
    (await page.$$eval('a', as => as.map(a => a.getAttribute('href')))).includes('/final.html')
    && !(await page.$$eval('a', as => as.map(a => a.getAttribute('href')))).includes('/eval.html'))

  // ---------------------------------------------------------------- 2. the overview pipeline
  const steps = await page.$$eval('.pipeline .pstep .ptitle', ns => ns.map(n => n.textContent.trim()))
  record('overview shows the processing pipeline', steps.length >= 10, `${steps.length} stages`)
  const ov = await text(page)
  record('overview explains the system in plain language',
    has(ov, 'evaluates their trust') && has(ov, 'reduces their influence'))

  // ---------------------------------------------------------------- 3. client input
  await page.goto(`${BASE}/main.html#/input`, { waitUntil: 'networkidle2' })
  await waitForText(page, 'Number of participating clients')
  const inputText = await text(page)
  record('client count control offered', has(inputText, 'Number of participating clients'))

  record('no attacker-selection control anywhere on the page',
    (await page.$$eval('.rolerow button', bs => bs.length)) === 0
    && !has(inputText, 'FDIA attacker') && !has(inputText, 'Demo role'))
  record('no threshold reference table on the input page',
    !has(inputText, 'Nominal reference voltage')
    && !['195.5', '207.0', '253.0', '264.5'].some(x => inputText.includes(x))
    && !/85%|115%/.test(inputText))
  record('no assessment or threshold explanation around the input',
    !has(inputText, 'nominal reference') && !has(inputText, 'measurement warning')
    && !/Trusted|Suspicious|Malicious/.test(inputText))
  record('no internal method identifier on the input page',
    !/\bM8\b/.test(inputText) && !/\bG8\b/.test(inputText))
  record('no configuration provenance shown',
    !has(inputText, 'nominal_ranges.yaml') && !has(inputText, 'data seed')
    && !has(inputText, 'not a result produced by'))

  let fields = await page.$$('input[type="number"][aria-label]')
  record('dynamic client fields generated', fields.length >= 5, `${fields.length} voltage fields`)

  // all 15 model features available behind the toggle
  const toggle = await page.$$eval('button', bs => bs.findIndex(b => /Show all .* model features/.test(b.textContent)))
  if (toggle >= 0) {
    await (await page.$$('button'))[toggle].click()
    await sleep(300)
    const perClient = (await page.$$('input[type="number"][aria-label]')).length
    record('all model features enterable', perClient > 5, `${perClient} fields across clients`)
    await (await page.$$('button'))[toggle].click()
    await sleep(300)
  } else record('all model features enterable', false, 'toggle not found')

  // type the measurements: four nominal, one far out of range
  fields = await page.$$('input[type="number"][aria-label]')
  const values = ['230', '235', '280', '228', '232']
  for (let i = 0; i < Math.min(values.length, fields.length); i++) {
    await fields[i].click({ clickCount: 3 })
    await fields[i].type(values[i])
  }
  await sleep(300)
  // entering a value must not classify it at the input stage
  const afterTyping = await text(page)
  const liveTags = await page.$$eval('.frow .tag', ts => ts.map(t => t.textContent.trim()))
  record('entering a voltage shows no classification label at the input stage',
    liveTags.length === 0 && !/\b(Trusted|Suspicious|Malicious)\b/.test(afterTyping),
    liveTags.join(' / '))

  // ---------------------------------------------------------------- 4. run it
  const runIdx = await page.$$eval('button', bs =>
    bs.findIndex(b => /Run trust analysis/.test(b.textContent)))
  if (runIdx < 0) throw new Error('the run button was not found on Client Input')
  await (await page.$$('button'))[runIdx].click()
  record('run started and navigated to training', await waitForText(page, 'Federated training', 20000))
  record('rounds reported progressively', await waitForText(page, 'Round ', 20000))
  const finished = await waitForText(page, 'rounds completed', 180000)
  record('federated training completed', finished)
  if (!finished) throw new Error('the demonstration run did not finish')
  record('round workflow stages shown',
    has(await text(page), 'Trust analysis') && has(await text(page), 'Trust-aware aggregation'))

  // ---------------------------------------------------------------- 5. detection
  await page.goto(`${BASE}/main.html#/detection`, { waitUntil: 'networkidle2' })
  record('trust panel loaded its data',
    await waitForText(page, 'mean deviation of the client', 60000))
  const det = await text(page)
  record('no legacy-adapter columns on the detection page',
    !has(det, 'Trust memory') && !has(det, 'Stability') && !has(det, 'Reliability'))
  record('the four stages are kept apart on the detection page',
    has(det, 'Trust T') && has(det, 'Graph relationship') && has(det, 'P(malicious)')
    && has(det, 'Contribution'))
  record('graph eligibility is not presented as a trust or honesty verdict',
    has(det, 'not derived from trust') && has(det, 'not a verdict on whether a client is honest'))
  record('isolated clients are named as isolated, not as eligible',
    has(det, 'isolated') && !has(det, 'Eligible graph relationship')
    && !has(det, 'Eligible ·') && !has(det, 'Isolated —'))
  record('reading and model behaviour described as assessed independently',
    has(det, 'not a detector decision'))
  await waitForText(page, 'edge: two clients', 60000)
  const nodes = await page.$$eval('svg circle', cs => cs.length)
  const edges = await page.$$eval('svg line', ls => ls.length)
  record('client graph drawn from the run', nodes >= 5, `${nodes} nodes, ${edges} edges`)
  record('GNN explanation present beside the graph',
    has(det, 'passes information along those links'))
  record('no GNN probability on the primary pages',
    !has(det, 'GNN malicious probability') && !has(det, 'GNN probability') && !has(det, 'GNN p'))
  record('graph edge rule stated with the rolling eligibility threshold',
    has(det, 'average cosine similarity of their updates') && /0\.3\b/.test(det)
    && !/0\.8\b/.test(det))
  record('an edge is stated to mean similar updates, not a shared security class',
    has(det, 'not') && has(det, 'share a security class'))
  record('edge threshold kept distinct from the model probability threshold',
    has(det, 'edge-creation threshold')
    && has(det, 'separate quantity from the detection model'))
  record('no claim that the model classified the voltage',
    !/GNN\s+(?:detected|classified|found)\s+\d/i.test(det))

  // decision path for the out-of-range client
  // the client whose entered voltage was outside the nominal range, found by its first cell
  const rowClicked = await page.evaluate(() => {
    const rows = [...document.querySelectorAll('tbody tr')]
    const r = rows.find(tr => tr.cells[0] && tr.cells[0].textContent.trim() === 'C3')
    if (r) { r.click(); return true }
    return false
  })
  if (rowClicked) {
    await sleep(800)
    const dp = await page.$$eval('.dpath', els => els.map(e => e.textContent).join(' '))
    record('per-client path shows the four stages in order',
      has(dp, 'Trust T') && has(dp, 'Graph relationship') && has(dp, 'P(malicious)')
      && has(dp, 'Contribution'), dp.slice(0, 90))
    record('per-client path states that a low trust score is not an exclusion',
      has(await text(page), 'no hard exclusion'))
  } else record('per-client path shows the four stages in order', false, 'row C3 not found')

  // ---------------------------------------------------------------- 6. aggregation
  await page.goto(`${BASE}/main.html#/aggregation`, { waitUntil: 'networkidle2' })
  record('aggregation panel loaded its data', await waitForText(page, 'Raw weight', 60000)
    || await waitForText(page, 'Share of the global model update', 60000))
  const ag = await text(page)
  record('aggregation pipeline table rendered',
    has(ag, 'Trust T') && has(ag, 'P(malicious)') && has(ag, 'Contribution'))
  // the explanatory paragraph that said so was removed on request (UI, 2026-11-29); what must hold is
  // that the page implies no data-size weighting anywhere -- no record counts, no n_k term
  record('no data-size weighting is implied on the aggregation page',
    !has(ag, 'Records') && !has(ag, 'n_k') && !has(ag, 'record count'))
  record('key contribution stated',
    has(ag, 'smaller share of the global model update') && has(ag, 'It is not removed'))
  const segs = await page.$$eval('.share .seg', ss => ss.length)
  record('weight share visualised', segs >= 1, `${segs} segments`)

  // ---------------------------------------------------------------- 7. blockchain
  await page.goto(`${BASE}/main.html#/blockchain`, { waitUntil: 'networkidle2' })
  record('ledger panel loaded its data', await waitForText(page, 'Merkle root', 60000))
  const bc = await text(page)
  record('ledger blocks rendered', /Block #/.test(bc))
  record('ledger integrity verdict shown', has(bc, 'Ledger integrity: VALID'))
  record('no empty per-block status column',
    !(await page.$$eval('th', hs => hs.map(h => h.textContent.trim().toLowerCase())))
      .includes('status'))
  record('block fields shown',
    ['logical timestamp', 'previous hash', 'Merkle root', 'aggregate hash', 'block hash']
      .every(f => has(bc, f)))
  record('described as a simulated ledger, no production claim',
    has(bc, 'simulated hash-linked blockchain ledger') && has(bc, 'not a production'))
  const tamperControls = await page.$$eval('button', bs =>
    bs.filter(b => /tamper/i.test(b.textContent)).length)
  record('no tamper demonstration control on the blockchain page',
    tamperControls === 0 && !has(bc, 'Tamper demonstration')
    && !has(bc, 'Run the tamper demonstration'))
  record('ledger integrity information still present',
    has(bc, 'Merkle root') && has(bc, 'previous hash') && has(bc, 'aggregate hash')
    && has(bc, 'Ledger integrity'))

  // ---------------------------------------------------------------- 8. final result
  await page.goto(`${BASE}/main.html#/result`, { waitUntil: 'networkidle2' })
  record('final result panel loaded its data',
    await waitForText(page, 'federated training, trust scoring', 60000))
  const fr = await text(page)
  record('final result summary rendered',
    has(fr, 'Participating clients') && has(fr, 'Training rounds'))
  record('per-client decisions listed', has(fr, 'Final client decisions'))
  const finalCols = await page.$$eval('thead th', ths => ths.map(t => t.textContent.trim().toLowerCase()))
  record('result table carries the reading assessment and no detector-decision column',
    !finalCols.some(c => c.includes('detector decision'))
    && finalCols.some(c => c.includes('reading assessment'))
    && finalCols.some(c => c.includes('p(malicious)')),
    finalCols.slice(0, 6).join(' | '))
  record('no legacy-adapter classification on the result page',
    !has(fr, 'Trust memory') && !has(fr, 'Stability') && !has(fr, 'Reliability'))
  record('the two conclusions are explained as different statements',
    has(fr, 'not about the client') && has(fr, 'can legitimately disagree'))
  record('no ground-truth comparison section', !has(fr, 'ground truth') && !has(fr, 'detector vs'))
  const assessments = await page.$$eval('tbody tr', rows =>
    rows.map(r => r.cells[r.cells.length - 1]?.textContent.trim()).filter(Boolean))
  record('every client has a voltage assessment after the run',
    assessments.length >= 5 && assessments.every(x => /TRUSTED|SUSPICIOUS|MALICIOUS/i.test(x)),
    assessments.join(' / '))
  // Wait for the decision rows themselves rather than for a heading, so the check cannot race the fetch.
  let enteredCells = []
  for (let i = 0; i < 60 && !enteredCells.some(c => /\d/.test(c)); i++) {
    enteredCells = await page.$$eval('tbody tr', rows =>
      rows.map(r => (r.cells[1] ? r.cells[1].textContent.trim() : '')).filter(Boolean))
    if (!enteredCells.some(c => /\d/.test(c))) await sleep(500)
  }
  record('entered measurement shown beside each decision',
    enteredCells.some(c => /\d/.test(c)), enteredCells.join(' / '))

  // ---------------------------------------------------------------- 8b. a reload keeps the run
  await page.reload({ waitUntil: 'networkidle2' })
  record('a page reload recovers the demonstration run',
    await waitForText(page, 'Federated learning completed', 60000))

  // ---------------------------------------------------------------- 8c. the primary UI is clean (P11)
  // checked as rendered text on every primary page
  const FORBIDDEN = ['Demo ground truth', 'demo ground truth', 'Demo role', 'FDIA attacker',
    'attacker role', 'Detector vs demo ground truth', 'mode demonstration',
    'not a stored research result', '/api/demo/', '/api/',
    'FDIA detection under controlled/simulated attack scenarios on the supplied smart-grid dataset',
    'config hash', 'run token', 'stored research result', 'nominal_ranges.yaml',
    'M8', 'G8', 'M1–M8', 'median + kappa',
    // distinctive phrases only: the bare word "reliability" appears in the Overview's plain-English
    // description of the trust stage, which is prose, not a research column. The per-page checks above
    // assert the absence of the Reliability column itself.
    'Trust memory', 'Tamper demonstration',
    'GNN malicious probability', 'GNN probability']
  const dirty = {}
  for (const route of ['', 'input', 'training', 'detection', 'aggregation', 'blockchain', 'result']) {
    await page.goto(`${BASE}/main.html#/${route}`, { waitUntil: 'networkidle2' })
    await sleep(2500)
    const body = await text(page)
    const hits = FORBIDDEN.filter(f => has(body, f))
    if (hits.length) dirty[route || 'overview'] = hits
    if (route === '') {
      // the status box was a .ctxbar row of chips; assert the element is gone, not just its wording
      const bars = await page.$$eval('.ctxbar', els => els.length)
      record('overview starts with content, no status box',
        bars === 0 && !has(body, 'no demonstration run yet') && !has(body, 'mode demonstration'))
    }
  }
  record('no demo-ground-truth, status-box, endpoint or disclaimer text on any primary page',
    Object.keys(dirty).length === 0, JSON.stringify(dirty).slice(0, 220))
  record('no repeated footer disclaimer',
    !has(await text(page), 'not a production or decentralized blockchain')
    || (await page.evaluate(() => location.hash)) === '#/blockchain')

  // ---------------------------------------------------------------- 9. research evaluation still works
  await page.goto(`${BASE}/eval.html`, { waitUntil: 'networkidle2', timeout: 60000 })
  await sleep(2000)
  const ev = await text(page)
  record('research evaluation dashboard still loads',
    ev.length > 200 && !/loading runs/i.test(ev), ev.slice(0, 60).replace(/\n/g, ' '))
  record('evaluation page shows the standard performance metrics',
    ['Accuracy', 'Precision', 'Recall', 'F1 score', 'Confusion matrix'].every(m => has(ev, m)))
  record('combined proposed model named, no per-method comparison',
    has(ev, 'Combined Proposed Model')
    && !/\bM[1-7]\b/.test(ev) && !has(ev, 'Method comparison') && !has(ev, 'All methods'))
  record('no research-comparison or export sections remain',
    !has(ev, 'Research findings') && !has(ev, 'Ablation') && !has(ev, 'Sensitivity')
    && !has(ev, 'Scenario analysis') && !has(ev, 'Shifted test') && !has(ev, 'Export')
    && !has(ev, 'IID vs non-IID'))
  record('no navigation entries for removed sections',
    (await page.$$eval('.side nav a', as => as.length)) === 0)
  record('record level only, client-level evaluation absent',
    has(ev, 'FDIA record-level performance') && !has(ev, 'Client level')
    && !has(ev, 'Attacker client') && !has(ev, 'Honest client'))
  const matrices = await page.$$eval('table.cm', ts => ts.length)
  record('exactly one confusion matrix, the record level', matrices === 1, `matrices=${matrices}`)
  const cm = await page.$$eval('table.cm td', tds => tds.map(t => ({
    label: (t.querySelector('.lbl')?.textContent || '').trim(),
    value: (t.querySelector('.cmv')?.textContent || '').trim() })))
  record('confusion matrix rendered with four real counts, each quadrant named',
    cm.length === 4 && cm.every(c => /^[\d,]+$/.test(c.value))
    && cm.map(c => c.label).join(',') === 'TN,FP,FN,TP',
    cm.map(c => `${c.label} ${c.value}`).join(' | '))
  record('confusion matrix axes labelled',
    has(ev, 'Predicted') && has(ev, 'Actual'))
  // "coordination detection" names one of the combined model's components, which is a description of the
  // model rather than a displayed diagnostic; a coordination *score* or *metric* is what must be absent.
  record('no internal diagnostics as evaluation result cards',
    !has(ev, 'Trust memory') && !has(ev, 'Stability') && !has(ev, 'Reliability')
    && !has(ev, 'GNN probability') && !has(ev, 'Detector threshold') && !has(ev, 'voltage')
    && !has(ev, 'Coordination score') && !has(ev, 'Coordination metric')
    && !/coordination\s*[:=]/i.test(ev))
  record('the page ends after model performance',
    !/after|next|see also|compare/i.test(ev.split('Confusion matrix').pop().slice(0, 400)))

  // ------------------------------------------------- 9b. the final research evaluation surface
  // Added for the final dashboard. Placed before the request/console assertions below so that any
  // failed request made by these pages is caught by them too.
  record('historical evaluation is labelled as superseded and links to the final surface',
    has(ev, 'Historical Evaluation') && has(ev, 'Superseded')
    && (await page.$$eval('a', as => as.map(a => a.getAttribute('href')))).includes('/final.html'))

  const FINAL_PAGES = [
    ['overview', ['unique records', 'Headline result'], 'overview'],
    ['methods', ['Method comparison', 'Centralized reference', 'Confusion matrix',
                 'Actual attack', 'Predicted'], 'methods'],
    ['ablation', ['Ablation', 'Voltage Trust', 'Detection Bundle', 'Rolling cosine'], 'ablation'],
    ['robustness', ['Attacker fraction', 'Number of clients', 'Partition', 'Scenario',
      'Attacker-majority composition'], 'robustness'],
    ['client-level', ['Client-level', 'client-round', 'ROC AUC'], 'client level'],
    ['mechanism', ['Mechanism', 'static per-client prior', 'Dynamic client graph'], 'mechanism'],
    ['final-evidence', ['Final test evidence', 'Confusion', 'Scenario-level results'], 'final evidence'],
    ['integrity', ['integrity', 'ledger: null', 'live demonstration'], 'integrity'],
  ]
  for (const [route, needles, label] of FINAL_PAGES) {
    await page.goto(`${BASE}/final.html#/${route}`, { waitUntil: 'networkidle2', timeout: 60000 })
    await sleep(1500)
    const t = await text(page)
    const missing = needles.filter(n => !has(t, n))
    record(`final dashboard — ${label} page renders real content`,
      t.length > 200 && missing.length === 0 && !/loading/i.test(t.slice(0, 80)),
      missing.length ? `missing: ${missing.join(', ')}` : t.slice(0, 50).replace(/\n/g, ' '))
  }

  await page.goto(`${BASE}/final.html#/overview`, { waitUntil: 'networkidle2', timeout: 60000 })
  await sleep(1500)
  const fin = await text(page)
  record('final dashboard states the frozen experiment shape',
    has(fin, '312') && has(fin, '276') && has(fin, '36'))
  record('final dashboard headline is bounded, not a universal claim',
    has(fin, 'strongest federated approach in the evaluated primary configurations')
    && !/outperforms the centralized/i.test(fin))
  record('final dashboard navigation exposes the method comparison alone',
    (await page.$$eval('.side nav a', as => as.map(a => a.textContent.trim()))).length === 1)
  record('final dashboard carries a provenance footer',
    has(fin, 'Evidence source'))

  await page.goto(`${BASE}/final.html#/integrity`, { waitUntil: 'networkidle2', timeout: 60000 })
  await sleep(1500)
  const integ = await text(page)
  record('final dashboard does not imply a ledger for the frozen matrix',
    has(integ, 'ledger: null') && has(integ, 'holds no blockchain records')
    && has(integ, 'Not available in the frozen final experiment'))

  await page.goto(`${BASE}/final.html#/robustness`, { waitUntil: 'networkidle2', timeout: 60000 })
  await sleep(1500)
  const rob = await text(page)
  record('attacker-majority evidence is on the robustness page, after the primary figures',
    has(rob, 'Attacker-majority composition') && has(rob, 'stress analysis')
    && rob.indexOf('Attacker fraction') < rob.indexOf('Attacker-majority composition'))
  record('attacker-majority evidence is marked excluded from the primary figures',
    has(rob, 'Excluded from') && has(rob, 'every figure above'))

  await page.goto(`${BASE}/final.html#/ablation`, { waitUntil: 'networkidle2', timeout: 60000 })
  await sleep(1500)
  const abl = await text(page)
  record('ablation page presents the bundle as four components, not as a GNN-only effect',
    has(abl, 'Rolling cosine') && has(abl, 'dynamic graph') && has(abl, '3-feature GNN')
    && has(abl, 'aggregation factor') && has(abl, 'not for the GNN'))

  await page.goto(`${BASE}/`, { waitUntil: 'networkidle2', timeout: 60000 })
  await sleep(800)
  const launcher = await text(page)
  const cards = await page.$$eval('a.launch-card', as => as.map(a => a.getAttribute('href')))
  record('launcher offers the research evaluation, named consistently',
    has(launcher, 'Research evaluation') && !has(launcher, 'Final research evaluation')
    && cards.includes('/final.html'))
  record('launcher offers no way into the superseded evaluation',
    !cards.includes('/eval.html') && !has(launcher, 'Historical evaluation'))

  // ---------------------------------------------------------------- 10. no request or console failures
  const apiApi = failedRequests.filter(r => r.includes('/api/api/'))
  record('no /api/api/... regression', apiApi.length === 0, apiApi.join('; '))
  const realFailures = failedRequests.filter(r => !/favicon/.test(r))
  record('no failed requests during the whole walkthrough', realFailures.length === 0,
    realFailures.slice(0, 4).join('; '))
  // A resource-load console error is the browser echoing a failed request, already asserted above; the only
  // one in this walkthrough is the absent favicon, which the API does not serve.
  const realErrors = consoleErrors.filter(e =>
    !/favicon|DevTools/.test(e) && !/Failed to load resource/.test(e))
  record('no console errors', realErrors.length === 0, realErrors.slice(0, 3).join(' | '))
} catch (err) {
  record('walkthrough completed without throwing', false, String(err.message))
} finally {
  await browser.close()
}

const failed = checks.filter(c => !c.ok)
console.log(`\n${checks.length - failed.length}/${checks.length} checks passed`)
if (failed.length) {
  console.error('FAILED:\n' + failed.map(f => `  ${f.name}${f.detail ? ' — ' + f.detail : ''}`).join('\n'))
  process.exit(1)
}
console.log('P9 demonstration UI smoke test passed.')
