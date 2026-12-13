// Pipe in programmatically generated PCM and native reference results.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {tempoEngine, scanTempo} = require('./adaptive.js');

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
    const result = await scanTempo(channel, test.rate, engine, ()=>{});
    assert.equal(result.recommendation, test.mode);
    assert.equal(result.rows.length, test.beats.length);
    result.rows.forEach(([t, bar], i) => {
      assert.ok(Math.abs(t - test.beats[i]) <= .005);
      assert.equal(bar, i % 4 + 1);
    });
    for (const [index, bpm] of test.tempos) {
      assert.ok(Math.abs(result.tempos.at(index)/100 - bpm) < .5);
    }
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
