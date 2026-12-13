// Pipe in programmatically generated PCM and native reference results.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {tempoEngine, scanTempo} = require('./adaptive.js');

async function checkEdits(test, channel, engine) {
  const {name, rate, targets} = test;
  let original;
  for (const cut of [0, ...test.cuts]) {
    const label = name+' at '+rate+' Hz, cut '+cut+' samples';
    const result = await scanTempo(channel.subarray(cut), rate, engine, ()=>{});
    const first = targets.findIndex(([sample]) => sample >= cut);
    // A cut through the first 160 ms kick can leave a partial attack at
    // time zero. Account for it separately from complete onsets.
    const tail = first ? targets[first-1][0] + Math.round(.16 * rate) - cut : 0;
    const fragment = tail > 0 && result.rows[0][0] < tail / rate;
    if (fragment) console.log(label+' starts with one partial kick.');
    const rows = fragment ? result.rows.slice(1) : result.rows;
    assert.equal(rows.length, targets.length - first, label+' attack count');
    assert.equal(result.recommendation, test.mode, label+' recommended mode');
    for (const [index, bpm] of test.tempos) {
      assert.ok(Math.abs(result.tempos.at(index)/100 - bpm) < .5, label+' local tempo');
    }
    let matchingBars = 0;
    let continuous = first === 0;
    rows.forEach(([t, bar], i) => {
      const j = i + first;
      const [sample, expectedBar] = targets[j];
      const restored = t + cut / rate;
      assert.ok(Math.abs(restored - sample / rate) <= .005, label+' target '+j);
      if (cut) {
        assert.ok(Math.abs(restored - original[j][0]) <= .005, label+' overlap '+j);
      }
      assert.ok(Number.isInteger(bar) && bar >= 1 && bar <= 4, label+' bar '+j);
      if (bar === expectedBar) matchingBars++;
      // Studio counts from the first attack and restarts after long gaps.
      // Require phase on unambiguous prefixes and report other labels separately.
      if (j && sample - targets[j-1][0] > rate) continuous = false;
      if (continuous) assert.equal(bar, expectedBar, label+' bar '+j);
      if (i && sample - targets[j-1][0] <= rate) {
        assert.equal(bar, rows[i-1][1] % 4 + 1, label+' bar progression '+j);
      }
    });
    if (!cut) original = rows;
    if (name === 'rest' && (!cut || cut === test.cuts.at(-1))) {
      console.log(label+': '+rows.length+' timed hits, '+matchingBars+' matching bar labels.');
    }
  }
}

async function run() {
  const input = JSON.parse(fs.readFileSync(0,'utf8'));
  const bytes = fs.readFileSync(input.wasm);
  const engine = tempoEngine(new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports);
  for (const test of input.scans) {
    const raw = fs.readFileSync(test.file);
    const channel = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
    const pulse = engine.pulse(channel.subarray(0, test.rate * 8), test.rate);
    for (const key of ['period', 'first', 'strength']) {
      assert.ok(Math.abs(pulse[key] - test.pulse[key]) < .00001, key+' '+pulse[key]+' vs '+test.pulse[key]);
    }
    await checkEdits(test, channel, engine);
  }
  for (const data of input.intervals) {
    assert.deepEqual(engine.tempos(data.times), data.labels);
  }
  assert.equal(engine.mode([.5,.5,.7,.5,.5]), 'normal');
  assert.equal(engine.mode([.5,.5,.7,.7,.5]), 'dynamic');
  assert.equal(engine.mode([]), 'normal');
  assert.equal(engine.pulse(new Float32Array(8*8000), 8000), null);
  await assert.rejects(scanTempo(new Float32Array(8*8000),8000,engine,()=>{}), /No sustained pulse/);
  console.log('WASM and Python agree on pulse estimates, mode and tempo labels. Synthetic beat timing within 5 ms.');
}
run().catch(error=>{console.error(error);process.exitCode=1});
