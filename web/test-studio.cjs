// web/test.py supplies a real Python-fitted grid and the freshly built page.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright-core');

async function run() {
  const input = fs.readFileSync(0, 'utf8');
  const fixture = JSON.parse(input);
  const browser = await chromium.launch({
    channel: process.env.STUDIO_BROWSER || 'chrome',
    args: ['--mute-audio'],
  });
  try {
    const page = await browser.newPage({offline: true, viewport: {width: 375, height: 820}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (/^https?:/.test(request.url())) errors.push(request.url());
    });
    await page.goto(pathToFileURL(process.argv[2]).href);
    const star = page.getByRole('link', {name: 'Star on GitHub', exact: true});
    assert.equal(await star.getAttribute('href'), 'https://github.com/fantuz/rekordbox-beatgrid-reconstruction');
    const follow = page.locator('nav a[href="https://github.com/fantuz"]');
    assert.equal(await follow.innerText(), 'Follow me ↗');
    assert.equal((await star.boundingBox()).y, (await follow.boundingBox()).y);
    await page.click('#tempoDemo');
    await page.waitForFunction(() => document.querySelector('#mode').value === 'adaptive');
    assert.equal(await page.textContent('#count'), '58');
    assert.ok(await page.evaluate(() => document.body.scrollWidth <= innerWidth));

    async function save() {
      const download = page.waitForEvent('download');
      await page.click('#save');
      return JSON.parse(fs.readFileSync(await (await download).path(), 'utf8'));
    }
    const demo = await save();
    assert.equal(demo.analysis.recommendation, 'dynamic');
    assert.equal(demo.grid.beats[8].bpm, 12000);
    assert.equal(demo.grid.beats.at(-8).bpm, 10000);

    await page.setInputFiles('#json', {
      name: 'python-grid.json', mimeType: 'application/json', buffer: Buffer.from(input),
    });
    await page.waitForFunction(() => document.querySelector('#mode').value === 'beats');
    const detected = await save();
    assert.deepEqual(detected.beats, fixture.beats.map(([t, bar]) => [Math.round(t * 1e6) / 1e6, bar]));
    await page.selectOption('#mode', 'grid');
    const fitted = await save();
    assert.equal(fitted.grid.count, fixture.grid.count);
    assert.deepEqual(fitted.grid.beats, fixture.grid.beats);
    assert.deepEqual(errors, []);
    console.log('Offline Studio passed the tempo demo and Python grid round trip.');
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
