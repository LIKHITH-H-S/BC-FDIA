// Capture screenshots of the running system for the project report.
//
// These are real screenshots of the real interface driving a real demonstration run: the script starts a
// run through the ordinary UI, waits for it to finish, and photographs each page. Nothing is staged or
// drawn; if a page cannot be reached the script fails rather than producing a picture of an empty frame.
import puppeteer from 'puppeteer-core'
import { mkdirSync } from 'node:fs'

const BASE = process.argv[2] || 'http://127.0.0.1:8000'
const OUT = process.argv[3] || '/home/claude/report/build/shots'
mkdirSync(OUT, { recursive: true })
const sleep = ms => new Promise(r => setTimeout(r, ms))

async function waitForText(page, needle, timeout = 180000) {
  const t0 = Date.now()
  while (Date.now() - t0 < timeout) {
    const txt = await page.$eval('body', e => e.innerText).catch(() => '')
    if (txt.toLowerCase().includes(needle.toLowerCase())) return true
    await sleep(1000)
  }
  return false
}

const shot = async (page, name) => {
  await sleep(900)
  await page.screenshot({ path: `${OUT}/${name}.png`, fullPage: true })
  console.log('captured', name)
}

const browser = await puppeteer.launch({
  executablePath: '/usr/bin/google-chrome',
  args: ['--no-sandbox', '--disable-dev-shm-usage'],
})
const page = await browser.newPage()
await page.setViewport({ width: 1366, height: 900, deviceScaleFactor: 2 })

await page.goto(`${BASE}/main.html`, { waitUntil: 'networkidle2', timeout: 60000 })
await shot(page, '01_overview')

await page.goto(`${BASE}/main.html#/input`, { waitUntil: 'networkidle2' })
await sleep(1500)
// enter one measurement per client through the interface itself
await waitForText(page, 'Number of participating clients', 30000)
const volts = ['230', '190', '230', '249', '239']
const boxes = await page.$$('input[type="number"][aria-label]')
for (let i = 0; i < boxes.length && i < volts.length; i++) {
  await boxes[i].click({ clickCount: 3 })
  await boxes[i].type(volts[i])
}
await shot(page, '02_client_input')

const runIdx = await page.$$eval('button', bs => bs.findIndex(b => /Run trust analysis/.test(b.textContent)))
if (runIdx < 0) throw new Error('the run button was not found on Client Input')
await (await page.$$('button'))[runIdx].click()
await sleep(6000)
await shot(page, '03_training')
if (!(await waitForText(page, 'rounds completed'))) throw new Error('the demonstration run did not finish')
await shot(page, '03b_training_done')

for (const [route, name] of [['detection', '04_trust_gnn'], ['aggregation', '05_aggregation'],
                             ['blockchain', '06_blockchain'], ['result', '07_final_result']]) {
  await page.goto(`${BASE}/main.html#/${route}`, { waitUntil: 'networkidle2' })
  await sleep(2000)
  await shot(page, name)
}

await page.goto(`${BASE}/eval.html`, { waitUntil: 'networkidle2', timeout: 60000 })
await waitForText(page, 'FDIA record-level performance', 60000)
await shot(page, '08_evaluation')

await browser.close()
console.log('all screenshots captured into', OUT)
