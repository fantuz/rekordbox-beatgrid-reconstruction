// Browser adapter for the freestanding tempo.rs exports. Every window is
// consumed before reusing the module's shared input and output buffers.
function tempoEngine(wasm) {
  const put = values => new Float64Array(wasm.memory.buffer, wasm.input(), values.length).set(values);
  const take = length => new Float64Array(wasm.memory.buffer, wasm.output(), length);
  return {
    compare(channel, rate, times) {
      if (!Number.isInteger(rate) || rate < 8000 || rate > 192000 || times.length < 2 ||
          times.length > 17 || times.some((v,i)=>!Number.isFinite(v) || v < 0 || (i && v <= times[i-1])))
        throw Error('Unsupported pulse window');
      put(times);
      const radius = 32 * Math.round(rate/500), size = 2 * radius;
      const packed = new Float32Array(wasm.memory.buffer, wasm.input()+17*8, 2*(times.length-1)*size);
      for (let i=0; i<times.length-1; ++i) {
        for (const j of [0,1]) {
          const t = times[i] + j * (times[i+1]-times[i]) * .5;
          const start = Math.round(rate*t)-radius, offset = (2*i+j)*size;
          if (start < 0 || start+size > channel.length) packed.fill(NaN, offset, offset+size);
          else packed.set(channel.subarray(start, start+size), offset);
        }
      }
      const length = wasm.compare_pulses(rate, times.length);
      if (!length) throw Error('Pulse comparison unavailable');
      const [a,b,valid,active,percentA,percentB,preferred,ready,...votes] = take(24);
      const verdict = new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, wasm.output()+24*8, length));
      return {a,b,valid,active,percentA,percentB,preferred,ready:!!ready,verdict,votes};
    },
    pulse(channel, rate) {
      if (rate < 8000 || rate > 192000 || channel.length > 8 * rate) throw Error('Unsupported analysis window');
      new Float32Array(wasm.memory.buffer, wasm.input(), channel.length).set(channel);
      const count = wasm.pulse(rate, channel.length);
      if (!count) return null;
      const data = take(count + 4);
      return {period: data[0], first: data[1], strength: data[2], tick: data[3], env: data.subarray(4)};
    },
    mode(periods) {
      if (periods.length > 8192) throw Error('Too many windows');
      put(periods);
      return wasm.varied(periods.length) ? 'dynamic' : 'normal';
    },
    tempos(times) {
      if (times.length > 8192) throw Error('Too many markers');
      put(times);
      if (!wasm.tempos(times.length)) throw Error('No reliable local tempo. Try a manual grid.');
      return Array.from(take(times.length));
    }
  };
}

// The Python program uses neural observations. Here we build an independent
// sequence of attacks, retaining the centre of overlapping windows only.
function collectAttacks(hits, p, start, left, right) {
  if (!p) return;
  const peak = Math.max(...p.env);
  for (let i = 0; i < p.env.length; i++) {
    const time = start + i * p.tick;
    const strength = p.env[i] / peak;
    if (time < left || time >= right || strength < .09) continue;
    const last = hits.at(-1);
    if (last && time - last.time < .08) {
      if (strength <= last.strength) continue;
      hits.pop();
    }
    hits.push({time, strength, period: p.period});
  }
}

// Prefer a strong sequence one local beat apart, permitting a tempo step.
// No invented beats in rests. Long gaps start a new sequence of four.
function trackAttacks(hits) {
  const rows = [];
  let best;
  function finish() {
    if (!best?.prev) return;
    const chain = [];
    for (let h = best; h; h = h.prev) chain.push(h.time);
    chain.reverse().forEach((time, i) => rows.push([time, i % 4 + 1]));
  }
  for (let i = 0; i < hits.length; i++) {
    const hit = hits[i];
    if (i && hit.time - hits[i - 1].time > 1.1) {finish(); best = null}
    hit.score = hit.strength;
    for (let j = i - 1; j >= 0; j--) {
      const prev = hits[j], dt = hit.time - prev.time;
      if (dt > 1.1) break;
      if (dt < .25) continue;
      const error = Math.min(Math.abs(dt / hit.period - 1), Math.abs(dt / prev.period - 1));
      const score = prev.score + hit.strength + .4 - 3 * error;
      if (score > hit.score) {hit.score = score; hit.prev = prev}
    }
    if (!best || hit.score > best.score) best = hit;
  }
  finish();
  if (rows.length < 4) throw Error('No sustained pulse. Keep the manual grid or import detector JSON.');
  return rows;
}

async function scanTempo(channel, rate, engine, report) {
  const hits = [], periods = [];
  let elapsed = performance.now();
  for (let start = 0; start + 8 * rate <= channel.length; start += 4 * rate) {
    const window = channel.subarray(start, start + 8 * rate);
    const p = engine.pulse(window, rate);
    if (p && p.strength >= .20) periods.push(p.period);
    collectAttacks(hits, p, start/rate, start ? start/rate + 2 : 0, start/rate + 6);
    if (performance.now() - elapsed > 20) {
      report(start/channel.length);
      await new Promise(resolve => setTimeout(resolve, 0));
      elapsed = performance.now();
    }
  }
  // The final, possibly unaligned window contributes only the uncovered tail.
  const seconds = channel.length / rate;
  const offset = Math.max(0, channel.length - rate * 8);
  const covered = seconds < 8 ? 0 : Math.floor((seconds - 8) / 4) * 4 + 6;
  const tail = engine.pulse(channel.subarray(offset), rate);
  collectAttacks(hits, tail, offset / rate, covered, seconds);
  const rows = trackAttacks(hits);
  const tempos = engine.tempos(rows.map(row => row[0]));
  return {rows, tempos, recommendation: engine.mode(periods), strong: periods.length};
}

if (typeof module !== 'undefined') module.exports = {tempoEngine, scanTempo};
