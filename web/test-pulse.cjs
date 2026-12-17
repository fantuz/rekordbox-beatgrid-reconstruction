// Run with node web/test-pulse.cjs <tempo.wasm> [seed].
// Each loop tests one decision over 16 pairs. A and B each get half the kicks.
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {tempoEngine} = require('./adaptive.js');
const wasm = new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const engine = tempoEngine(new WebAssembly.Instance(wasm).exports);
let seed = Number(process.argv[3] ?? 0x2271f0a7);
function random(lo, hi) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return lo + (hi - lo) * (seed / 4294967296);
}

function simulate(group, rate, kickPhase) {
  const period = 60 / random(74, 180);
  const times = Array.from({length: 17}, (_, j) => 0.25 + j * period);
  const audio = new Float32Array(Math.ceil((times.at(-1) + 0.2) * rate));

  // Reverse both loudness and duration so neither alone can identify the kick.
  const reverse = group === 'reverse';
  const kickLevel = reverse ? random(.55, .88) : random(.09, .46);
  const bassLevel = reverse ? random(.10, .45) : random(.62, .93);
  const kickDecay = reverse ? random(.09, .19) : random(.032, .065);
  const bassDecay = reverse ? random(.034, .065) : random(.08, .21);
  const kickHz = random(42, 78), bassHz = random(38, 113);
  const sweep = random(.8, 1.9), speed = random(.010, .027), harmonic = random(0, .18);
  const hat = random(.01, .20), snare = random(.01, .18), shift = random(-.003, .013);
  const size = Math.ceil(.118 * rate);
  const kick = new Float32Array(size), bass = new Float32Array(size), fast = new Float32Array(size);
  for (let j = 0; j < size; j++) {
    const t = j / rate, phase = 2 * Math.PI * bassHz * t;
    const cycles = kickHz * t + sweep * (1 - Math.exp(-t / speed));
    kick[j] = kickLevel * Math.exp(-t / kickDecay) * Math.sin(2 * Math.PI * cycles);
    bass[j] = bassLevel * Math.exp(-t / bassDecay) * (Math.sin(phase) + harmonic * Math.sin(2 * phase));
    fast[j] = Math.exp(-t / .008);
  }
  for (let i = 0; i < 16; i++) {
    const base = times[i] + shift;
    const at = Math.round((base + kickPhase * period / 2 + random(-.001, .001)) * rate);
    const off = Math.round((base + (1 - kickPhase) * period / 2 + random(-.002, .002)) * rate);
    const x = random(.91, 1.05), y = random(.91, 1.05);
    for (let j = 0; j < size; j++) {
      const drum = i % 4 === 0 ? snare * fast[j] * random(-1, 1) : 0;
      audio[at + j] = x * kick[j] + drum + random(-.004, .004);
      const note = group === 'hats' ? 0 : y * bass[j];
      const sample = note + hat * fast[j] * random(-1, 1) + random(-.004, .004);
      audio[off + j] = Math.min(1, Math.max(-1, sample));
    }
  }
  const result = engine.compare(audio, rate, times);
  assert.equal(result.valid, 16);
  return result.preferred;
}

for (const [group, n] of [['hats', 128], ['competing', 256], ['reverse', 128]]) {
  const scores = [0, 1].map(() => ({correct: 0, wrong: 0, abstain: 0}));
  for (let i = 0; i < n; i++) {
    const phase = i % 8 < 4 ? 0 : 1;
    const winner = simulate(group, [8000, 24000, 44100, 48000][i % 4], phase);
    const outcome = winner === 0 ? 'abstain' : winner === phase + 1 ? 'correct' : 'wrong';
    scores[phase][outcome]++;
  }
  console.log(group, scores);
  for (const {correct, wrong} of scores) {
    // Reject systematic preference for either side and all-abstain workarounds.
    assert.ok(wrong <= 1, group + ' favored the wrong phase too often');
    assert.ok(correct >= (group === 'hats' ? 1 : .75) * n / 2, group + ' lost too many kicks');
  }
}
