// Pipe in programmatically generated PCM and native reference results.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {tempoEngine, scanTempo, gapReview} = require('./adaptive.js');

// A missing local clock is never a reason to keep ticking through silence.
function checkGapReview() {
  const rate = 8000, pcm = new Float32Array(24*rate), rows = [[0,1],[23.5,2]];
  const review = () => gapReview(pcm,rate,rows);
  assert.deepEqual(review(),{spans:[{start:0,end:23.5,active:false,count:0}],extra:[]});
  let seed = 1234;
  const random = () => (seed = (1664525*seed+1013904223)>>>0) / 2**32;
  for (let i = 0; i < pcm.length; ++i) pcm[i] = random() - .5;
  assert.equal(review().spans[0].active,true);
  assert.deepEqual(review().extra,[]);
  // Sustained low-frequency noise can still contain many local peaks.
  let pink = 0;
  for (let i = 0; i < pcm.length; ++i) pcm[i] = pink = .95*pink + .2*(random()-.5);
  assert.deepEqual(review().extra,[]);
  for (let i = 0; i < pcm.length; ++i) pcm[i] = .2*Math.sin(2*Math.PI*220*i/rate);
  assert.deepEqual(review().extra,[]);
  function drum(t) {
    const offset = Math.round(t*rate);
    for (let j = 0; j < .1*rate; ++j) pcm[offset+j] = .4*Math.sin(2*Math.PI*70*j/rate);
  }
  pcm.fill(0);
  for (let t = 1; t < 22; t += .3+.5*random()) drum(t);
  assert.deepEqual(review().extra,[]);
  pcm.fill(0);
  for (let i = 0; i < 7; ++i) drum(1+i*.5);
  assert.deepEqual(review().extra,[]);
  drum(4.5);
  assert.equal(review().extra.length,8);
  pcm.fill(0);
  const expected = Array.from({length:12}, (_,i)=>12+i*.45);
  expected.forEach(drum);
  const result = review();
  assert.equal(result.extra.length,expected.length);
  result.extra.forEach((t,i)=>assert.ok(Math.abs(t-expected[i])<.015));
  assert.deepEqual(gapReview(pcm,rate,expected.map(t=>[t,1])).extra,[]);
  pcm.fill(0);
  for (let i = 0; i < 36; ++i) drum(1+i*.5);
  assert.equal(review().extra.length,36);
  pcm.fill(0,6*rate,13*rate);
  const split = review().extra;
  assert.equal(split.length,22);
  assert.ok(split.every(t=>t<6 || t>=12.99));
}
checkGapReview();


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

// A loud note halfway between quieter kicks can win a purely level-based
// track. Move the kicks before and after the first note to test both edges.
async function checkOffbeatBass(engine) {
  for (const rate of [8000, 24000, 44100, 48000]) {
    for (const phase of [0, 1]) {
      const period = 60 / (phase ? 120 : 133);
      const pcm = new Float32Array(rate * 19), kicks = [], bass = [];
      function add(t, level, sweep) {
        const start = Math.round(t*rate);
        for (let j = 0; j < .15 * rate; ++j) {
          const s = j/rate;
          const cycles = sweep ? 60*s + 1.4*(1-Math.exp(-s/.015)) : 80*s;
          pcm[start+j] += level * Math.sin(2*Math.PI*cycles) * Math.exp(-s/(sweep ? .05 : .1));
        }
      }
      for (let i = 0; i < 34; i++) {
        // Include a quarter-beat edit at 120 BPM. Notes straddling the
        // edit remain halfway between the two surrounding kicks.
        const shift = phase && i >= 20 ? period/4 : 0;
        kicks.push(.85 + i*period + phase*period/2 + shift);
      }
      for (let i = 0; i < kicks.length; i++) {
        const neighbour = phase ? (kicks[i-1] ?? kicks[i]-period) : (kicks[i+1] ?? kicks[i]+period);
        bass.push((kicks[i]+neighbour)/2);
      }
      const scan = async () => (await scanTempo(pcm, rate, engine, ()=>{})).rows;
      const check = (rows, targets) => {
        assert.equal(rows.length, targets.length);
        rows.forEach(([time, label], i) => {
          assert.ok(Math.abs(time - targets[i]) <= .005);
          assert.equal(label, i%4 + 1);
        });
      };
      for (const t of bass) add(t, .78, false);
      const initial = await scan();
      check(initial, bass);
      // A single hole leaves a convincing majority of midpoint votes.
      // Do not fill the missing kick or switch half of the grid.
      kicks.forEach((t,i) => { if (i !== 13) add(t, .18, true); });
      assert.deepEqual(await scan(), initial);
      add(kicks[13], .18, true);
      check(await scan(), kicks);

      // An isolated attack at the other edge has no bass energy.
      const edge = Math.round((phase ? kicks[0]-period : kicks.at(-1)+period)*rate);
      for (let j = 0; j < .05*rate; ++j) pcm[edge+j] = .14*Math.sin(4000*Math.PI*j/rate);
      check(await scan(), kicks);

      // No pitch contrast. Retain the original bass train.
      pcm.fill(0);
      for (const t of bass) add(t, .78, false);
      for (const t of kicks) add(t, .18, false);
      assert.deepEqual(await scan(), initial);

      // A short burst of evidence must leave the rest of the grid intact.
      pcm.fill(0);
      for (const t of bass) add(t, .78, false);
      kicks.forEach((t,i) => add(t, .18, i < 20));
      assert.deepEqual(await scan(), initial);
    }
  }
}

// Issue #33 with uneven levels and a changing tempo: kicks vary from .12 to
// .24 and the midpoint bass from .62 to .9 through a step from 124 to 130 BPM
// and a ramp from 122 to 132 BPM. Count every kick and reject extra markers.
async function checkOffbeatBassVariation(engine) {
  const kickLevel = i => [.14, .22, .17, .24, .12, .2][i % 6];
  const bassLevel = i => [.62, .9, .74, .82, .68][i % 5];
  for (const rate of [8000, 24000, 44100, 48000]) {
    for (const kind of ['step', 'ramp']) {
      const kicks = [];
      for (let i = 0, t = .85; i < 40; i++) {
        kicks.push(t);
        t += 60 / (kind === 'step' ? (i < 18 ? 124 : 130) : 122 + 10*i/39);
      }
      const bass = kicks.slice(0, -1).map((t, i) => (t + kicks[i+1]) / 2);
      const pcm = new Float32Array(Math.ceil((kicks.at(-1) + 2) * rate));
      function add(t, level, sweep) {
        const start = Math.round(t*rate);
        for (let j = 0; j < .15 * rate; ++j) {
          const s = j/rate;
          const cycles = sweep ? 60*s + 1.4*(1-Math.exp(-s/.015)) : 80*s;
          pcm[start+j] += level * Math.sin(2*Math.PI*cycles) * Math.exp(-s/(sweep ? .05 : .1));
        }
      }
      const scan = async () => (await scanTempo(pcm, rate, engine, ()=>{})).rows;
      const label = rate+' Hz '+kind;
      bass.forEach((t, i) => add(t, bassLevel(i), false));
      const initial = await scan();
      kicks.forEach((t, i) => add(t, kickLevel(i), true));
      const rows = await scan();
      assert.equal(rows.length, kicks.length, label+' markers');
      rows.forEach(([time, bar], i) => {
        assert.ok(Math.abs(time - kicks[i]) <= .005, label+' kick '+i+' at '+time);
        assert.equal(bar, i%4 + 1, label+' bar');
      });
      // Without a falling pitch the louder bass train stays.
      pcm.fill(0);
      bass.forEach((t, i) => add(t, bassLevel(i), false));
      kicks.forEach((t, i) => add(t, kickLevel(i), false));
      assert.deepEqual(await scan(), initial, label+' without pitch contrast');
    }
  }
}

async function run() {
  const input = JSON.parse(fs.readFileSync(0,'utf8'));
  const bytes = fs.readFileSync(input.wasm);
  const engine = tempoEngine(new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports);
  for(const rate of [8000,24000,44100,48000,192000]){
    const times = Array.from({length:17},(_,i)=>.25+i/2);
    const pcm = new Float32Array(9*rate);
    const fill = offset=>{
      for(const t of times)for(let j=0;j<rate/20;++j)
        pcm[Math.round((t+offset)*rate)+j]=.6*Math.sin(400*j/rate);
    };
    assert.equal(engine.compare(pcm,rate,times).ready,false);
    fill(.25);
    const b=engine.compare(pcm,rate,times);
    assert.deepEqual([b.verdict,b.percentA,b.percentB,b.active,b.valid],['Strong support for B',0,100,16,16]);
    assert.equal(engine.compare(pcm,rate,times.slice(0,8)).ready,false);
    fill(0);
    const tie=engine.compare(pcm,rate,times);
    assert.deepEqual([tie.verdict,tie.a,tie.b,tie.preferred],['No clear preference',0,0,0]);
    pcm.fill(0);fill(0);
    const a=engine.compare(pcm,rate,times);
    assert.deepEqual([a.preferred,a.percentA,a.percentB,a.votes.length],[1,100,0,16]);
    assert.equal(engine.compare(pcm,rate,[0,.5,1.5,2]).valid,1);
    assert.equal(engine.compare(pcm.subarray(0,rate),rate,times).valid,1);
    assert.equal(a.meter.preferred,2);
    assert.equal(a.meter.current,8);
    assert.equal(tie.meter.preferred,3);
    assert.equal(engine.compare(pcm,rate,times.map(t=>t/2+.125)).meter.preferred,1);
    const labels=times.map((_,i)=>1+i%4);
    assert.equal(engine.compare(pcm,rate,times,labels).bar.beat,0);
    for(let i=0;i<16;i+=4){
      const at=Math.round(times[i]*rate);
      for(let j=at;j<at+rate/20;++j)pcm[j]*=2;
    }
    for(let k=0;k<4;++k){
      const rotated=labels.map(n=>(n-1+k)%4+1);
      const bar=engine.compare(pcm,rate,times,rotated).bar;
      assert.deepEqual([bar.beat,bar.support,bar.cycles],[k+1,4,4]);
    }
    labels[8]=2;
    assert.equal(engine.compare(pcm,rate,times,labels).bar.beat,0);
    assert.equal(engine.compare(pcm,rate,times).bar.beat,0);
    assert.equal(b.votes[0],2); // later calls cannot mutate the earlier snapshot
    assert.throws(()=>engine.compare(pcm,rate,[1,1]));
    assert.throws(()=>engine.compare(pcm,rate,times.concat([10])));
  }
  await checkOffbeatBass(engine);
  await checkOffbeatBassVariation(engine);
  for (const test of input.scans) {
    const raw = fs.readFileSync(test.file);
    const channel = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
    const evidence=engine.compare(channel,test.rate,test.targets.slice(0,17).map(([sample])=>sample/test.rate));
    assert.equal(evidence.percentA,100);
    assert.equal(evidence.preferred,1);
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
