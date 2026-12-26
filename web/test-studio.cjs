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
    const release = page.getByRole('link', {name: 'Stable release ↗', exact: true});
    assert.equal(await release.getAttribute('href'), 'https://github.com/fantuz/rekordbox-beatgrid-reconstruction/releases/latest');
    assert.equal((await release.boundingBox()).y, (await star.boundingBox()).y);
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
    await page.waitForFunction(()=>document.querySelector('#scoreA').textContent==='100%');
    assert.equal(await page.textContent('#scoreB'),'0%');
    assert.equal(await page.textContent('#pulseOffset'),'+250 ms');
    assert.equal(await page.textContent('#rateVerdict'),'Attacks at current rate');
    assert.match(await page.textContent('#rateSupport'),/Current 120\.0 BPM \(100%\)/);
    assert.match(await page.textContent('#rateSupport'),/8\/8 active pairs/);
    // Exercise coverage explanations independently of the acoustic detector.
    const states=await page.evaluate(()=>{
      const sample={bpm:120,valid:8,active:8,half:0,current:0,double:0,preferred:0};
      const read=(changes,markers=17)=>{
        showRate({...sample,...changes},markers);
        return [document.querySelector('#rateVerdict').textContent,
                document.querySelector('#rateSupport').textContent,
                document.body.scrollWidth<=innerWidth];
      };
      const result=[
        read({bpm:0},2),read({bpm:0}),read({valid:3,active:3,current:3}),
        read({active:1}),read({}),read({current:7}),read({current:7,half:1}),
        read({half:8,preferred:1}),read({double:8,preferred:3})
      ];
      pulseIndex=null;
      showSupport(now());
      return result;
    });
    assert.deepEqual(states.map(row=>row[0]),[
      'Need at least 3 markers','Needs steady spacing','Need 4 complete pairs',
      'Need attacks in at least 4 pairs','No repeating attack pattern',
      'Only some pairs support a rate','Pairs support different rates',
      'Attacks at half rate','Attacks at double rate'
    ]);
    assert.equal(states[0][1],'');
    assert.equal(states[1][1],'');
    assert.match(states[3][1],/1\/8 active pairs/);
    assert.doesNotMatch(states[3][1],/%/);
    assert.match(states[5][1],/Current 120\.0 BPM \(88%\)/);
    assert.ok(states.every(row=>row[2]));
    assert.deepEqual(await save(),demo);
    // Exercise transport and export independently of the gap detector.
    await page.evaluate(()=>{
      tempoResult.review={spans:[{start:4,end:9,active:true,count:8}],extra:[4.5,5,5.5,6,6.5,7,7.5,8]};
      rebuild();
    });
    await page.click('#gapJump');
    assert.equal(await page.evaluate(()=>now()),4);
    await page.click('#gapToggle');
    assert.ok(await page.evaluate(()=>previewGaps && gapClicks.length===active.length+8));
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    assert.deepEqual(await save(),demo);
    await page.click('#pulseB');
    assert.equal(await page.getAttribute('#gapToggle','aria-pressed'),'false');
    await page.click('#gapToggle');
    assert.equal(await page.getAttribute('#pulseB','aria-pressed'),'false');
    await page.click('[data-beats="2"]');
    assert.ok(await page.isDisabled('#gapToggle'));
    assert.equal(await page.getAttribute('#gapToggle','aria-pressed'),'false');
    await page.click('#gapJump');
    await page.click('#gapToggle');
    await page.click('#forward');
    assert.equal(await page.getAttribute('#gapToggle','aria-pressed'),'false');
    await page.click('#reset');
    await page.evaluate(()=>{shift=-5.25;rebuild()});
    assert.equal(await page.evaluate(()=>gapSpans[0].count),6);
    await page.click('#reset');
    await page.evaluate(()=>seek(0));
    await page.click('#pulseB');
    assert.equal(await page.getAttribute('#pulseB','aria-pressed'),'true');
    assert.deepEqual(await save(),demo);
    await page.evaluate(()=>seek(23));
    assert.equal(await page.textContent('#pulseOffset'),'+300 ms');
    assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    await page.click('[data-beats="2"]');
    await page.click('#play');
    await page.waitForFunction(()=>ticks.length>0);
    await page.click('#pulseA');
    await page.click('#play');
    assert.deepEqual(await save(),demo);
    // Force A onto the offbeats while leaving the underlying audio alone.
    await page.selectOption('#mode','local');
    await page.evaluate(()=>{anchor=.5;seek(4);rebuild()});
    assert.equal(await page.textContent('#scoreB'),'100%');
    assert.equal(await page.textContent('#scoreA'),'0%');
    await page.click('#pulseB');
    await page.click('#reset');
    assert.equal(await page.getAttribute('#pulseA','aria-pressed'),'true');
    assert.equal(await page.textContent('#scoreA'),'100%');

    await page.setInputFiles('#json', {
      name: 'python-grid.json', mimeType: 'application/json', buffer: Buffer.from(input),
    });
    await page.waitForFunction(() => document.querySelector('#mode').value === 'beats');
    assert.ok(await page.isHidden('#gapReview'));
    assert.ok(await page.isHidden('#pulseRate'));
    assert.equal(await page.textContent('#rateVerdict'),'');
    assert.equal(await page.textContent('#rateSupport'),'');
    assert.equal(await page.textContent('#barSupport'),'');
    const detected = await save();
    assert.equal(await page.textContent('#scoreA'),'—');
    assert.equal(await page.textContent('#scoreB'),'—');
    await page.click('#pulseB');
    assert.deepEqual(await save(),detected);
    assert.deepEqual(detected.beats, fixture.beats.map(([t, bar]) => [Math.round(t * 1e6) / 1e6, bar]));
    await page.selectOption('#mode', 'grid');
    const fitted = await save();
    assert.equal(await page.getAttribute('#pulseA','aria-pressed'),'true');
    assert.equal(fitted.grid.count, fixture.grid.count);
    assert.deepEqual(fitted.grid.beats, fixture.grid.beats);
    assert.deepEqual(errors, []);
    console.log('Offline Studio passed the tempo demo and Python grid round trip.');
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
