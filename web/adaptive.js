// Browser adapter for the freestanding tempo.rs exports. Every window is
// consumed before reusing the module's shared input and output buffers.
function tempoEngine(wasm) {
  const put = values => new Float64Array(wasm.memory.buffer, wasm.input(), values.length).set(values);
  const take = length => new Float64Array(wasm.memory.buffer, wasm.output(), length);
  return {
    compare(channel, rate, times, labels = []) {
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
      const cyclic = labels.length === times.length && labels.every((v,i)=>
        Number.isInteger(v) && v >= 1 && v <= 4 && (!i || v === labels[i-1]%4+1));
      const length = wasm.compare_pulses(rate, times.length, cyclic ? labels[0] : 0);
      if (!length) throw Error('Pulse comparison unavailable');
      const [a,b,valid,active,percentA,percentB,preferred,ready,...votes] = take(24);
      const [bpm,half,current,double,pairs,sounding,choice] = take(31).subarray(24);
      const meter = {bpm,half,current,double,valid:pairs,active:sounding,preferred:choice};
      const [beat,support,cycles,...counts] = take(38).subarray(31);
      const bar = {beat,support,cycles,counts};
      const verdict = new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, wasm.output()+38*8, length));
      return {a,b,valid,active,percentA,percentB,preferred,ready:!!ready,verdict,votes,meter,bar};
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

// The tempo scan can withhold a whole window when its periodicity is weak.
// Review gaps separately, without changing the detected beats or tempo map.
function gapReview(channel, rate, rows) {
  const duration = channel.length / rate, spans = [], extra = [];
  const floor = 10 ** (-55 / 10);
  for (let i = 0; i <= rows.length; ++i) {
    const start = i ? rows[i-1][0] : 0, end = i < rows.length ? rows[i][0] : duration;
    if (end - start <= 1.5) continue;
    // Exclude the flanking beats. Measure mean square in 10 ms frames.
    const lo = start + (i ? .25 : 0), hi = end - (i < rows.length ? .25 : 0);
    const power = new Float64Array(Math.floor((hi - lo) * 100));
    let left = Math.round(lo * rate), activeFrames = 0;
    for (let k = 0; k < power.length; ++k) {
      const right = Math.round((lo + (k+1)/100) * rate);
      let sum = 0;
      for (let j = left; j < right; ++j) sum += channel[j] * channel[j];
      power[k] = sum / (right - left);
      if (power[k] > floor) ++activeFrames;
      left = right;
    }
    const active = activeFrames >= 50;
    const times = active ? recurringAttacks(power, floor, channel, rate, lo) : [];
    spans.push({start, end, active, count:times.length});
    for (const k of times) extra.push(lo + k/100);
  }
  return {spans, extra};
}

function recurringAttacks(power, floor, channel, rate, lo) {
  // Compare the next 20 ms against the preceding 40 ms. Suppress nearby
  // peaks before fitting clocks so a single drum cannot vote twice.
  const rises = new Float64Array(power.length), hits = [];
  for (let k = 4; k+1 < power.length; ++k) {
    const before = (power[k-4]+power[k-3]+power[k-2]+power[k-1])/4;
    const after = (power[k]+power[k+1])/2;
    if (after > Math.max(floor, 1.8*before)) rises[k] = Math.sqrt(after)-Math.sqrt(before);
  }
  for (let k = 4; k < rises.length; ++k) {
    if (!rises[k]) continue;
    let peak = true;
    for (let j = Math.max(0,k-10); j <= Math.min(k+10,rises.length-1); ++j) {
      if (rises[j] > rises[k] || (j < k && rises[j] === rises[k])) { peak=false; break; }
    }
    if (peak) hits.push(k);
  }
  // Require at least eight consecutive observed attacks on the same local clock.
  // Bound the work per start even in very long gaps. Never extrapolate.
  const out = [];
  for (let i = 0; i < hits.length; ++i) {
    const first = hits[i];
    if (out.length && first - out.at(-1) < 25) continue;
    let best = [];
    for (let j = i+1; j < hits.length; ++j) {
      let period = hits[j] - first;
      if (period > 100) break;
      if (period < 25) continue;
      const run = [first, hits[j]];
      let k = j+1;
      while (k < hits.length && run.length < 32) {
        const target = first + period * run.length, tolerance = Math.min(3, .08*period);
        while (k < hits.length && hits[k] < target - tolerance) ++k;
        if (k === hits.length || hits[k] > target + tolerance || hits[k] - run.at(-1) < 25) break;
        period = (hits[k] - first) / run.length;
        run.push(hits[k++]);
      }
      if (run.length > best.length) best = run;
    }
    if (best.length < 8) continue;
    // Many unrelated peaks can approximate a short clock by chance.
    // Require a tight fit to a single period across the whole sequence.
    const period = (best.at(-1) - first) / (best.length - 1);
    const error = best.reduce((sum,t,k)=>sum + (t - first - k*period)**2, 0);
    if (!(best.length >= 10 && error <= best.length) &&
        !(error <= 2*best.length && repeatedSound(best, channel, rate, lo))) continue;
    out.push(...best);
    // A bounded search must not drop the last few hits of a long train.
    // Follow an accepted clock only while attacks keep landing on it.
    if (best.length === 32) {
      for (let k = i+1; k < hits.length; ++k) {
        const last = out.at(-1), dt = hits[k]-last;
        const step = (last-out.at(-9))/8;
        if (dt < step-2) continue;
        if (dt < 25 || dt > step+2) break;
        out.push(hits[k]);
      }
    }
  }
  return out;
}

// Shorter runs need independent evidence of a repeating sound. Correlate
// low-frequency waveforms over 80 ms at 500 Hz, allowing 10 ms of jitter.
function repeatedSound(run, channel, rate, lo) {
  const sounds = run.map(k=>{
    const v = new Float64Array(50);
    const start = lo + k*.01 - .01;
    for (let i = 0; i < v.length; ++i) {
      const a = Math.round((start+i*.002)*rate), b = Math.round((start+(i+1)*.002)*rate);
      if (b > channel.length) break;
      for (let j = a; j < b; ++j) v[i] += channel[j];
      v[i] /= b-a;
    }
    const mean = v.reduce((a,b)=>a+b, 0) / v.length;
    return v.map(x=>x-mean);
  });
  // Compare every other hit to allow alternating kicks and snares.
  let matches = 0;
  for (let i = 2; i < sounds.length; ++i) {
    const x = sounds[i], y = sounds[i-2];
    for (let offset = -5; offset <= 5; ++offset) {
      let xx = 0, yy = 0, xy = 0;
      for (let j = 5; j < 45; ++j) {
        xx += x[j]*x[j];
        yy += y[j+offset]*y[j+offset];
        xy += x[j]*y[j+offset];
      }
      if (xy > .7*Math.sqrt(xx*yy)) { ++matches; break; }
    }
  }
  return matches*4 >= (sounds.length-2)*3;
}

// Mean square of 2 ms averages over the first 32 ms of an attack.
// Reject bright transients, including unrelated hi-hats at the edges.
function bassPower(channel, rate, time) {
  if (time < 0 || (time + .032)*rate > channel.length) return 0;
  const start = Math.round(time*rate);
  let left = start, low = 0, total = 0;
  for (let k = 1; k <= 16; ++k) {
    const right = Math.round((time + k/500)*rate);
    let sum = 0;
    for (let i = left; i < right; ++i) {
      sum += channel[i];
      total += channel[i] ** 2;
    }
    low += (sum/(right-left)) ** 2;
    left = right;
  }
  low /= 16;
  return low > .2 * total/(left-start) ? low : 0;
}

// Search within 10% of a beat, capped at 40 ms. Compare adjacent 8 ms
// windows of 2 ms averages and keep the sharpest rise above the floor.
function bassOnset(channel, rate, target, step) {
  const radius = Math.min(20, Math.floor(step * 50));
  const power = new Float64Array(2*radius + 9);
  const start = target - (radius+4)/500;
  if (start < 0 || (start + (power.length-1)/500)*rate > channel.length) return null;
  let left = Math.round(start*rate);
  for (let k = 1; k < power.length; ++k) {
    const right = Math.round((start+k/500)*rate);
    let sum = 0;
    for (let i = left; i < right; ++i) sum += channel[i];
    power[k] = power[k-1] + (sum/(right-left)) ** 2;
    left = right;
  }
  let best = null, rise = 0;
  for (let k = 4; k+4 < power.length; ++k) {
    const before = power[k] - power[k-4], after = power[k+4] - power[k];
    if (after > Math.max(4e-6, 3*before) && after - before > rise) {
      rise = after - before;
      best = start + k/500;
    }
  }
  if (best === null) return null;
  const level = bassPower(channel, rate, best);
  return level ? {time: best, level} : null;
}

// A louder offbeat bass line can win the initial attack chain. Require the
// pitch-aware reviewer to favor *quieter* midpoint attacks in every block.
// A strong vote for a louder subdivision alone cannot switch the grid.
function checkOffbeat(rows, channel, rate, engine) {
  const times = rows.map(row => row[0]);
  const count = times.length - 1;
  if (count < 8) return rows;
  const mid = [], size = Math.min(count, 16);
  for (let i = 0; i < count; i += size) {
    // Overlap the last block to give short tails a complete review.
    const start = Math.min(i, count - size);
    const evidence = engine.compare(channel, rate, times.slice(start, start + size + 1));
    if (!evidence.ready || evidence.b * 4 < 3 * size) return rows;
    let support = 0;
    for (let j = 0; j < size; ++j) {
      const k = start + j, step = times[k+1] - times[k];
      if (step < .25 || step > 1.1) return rows;
      mid[k] ??= bassOnset(channel, rate, times[k] + step/2, step);
      if (!mid[k]) return rows;
      if (evidence.votes[j] === 2 && mid[k].level < bassPower(channel, rate, times[k])) ++support;
    }
    if (support * 4 < 3 * size) return rows;
  }

  // The first and last kicks may flank the bass train. Never extrapolate.
  const first = times[1] - times[0], last = times.at(-1) - times.at(-2);
  const before = bassOnset(channel, rate, times[0] - first/2, first);
  const after = bassOnset(channel, rate, times.at(-1) + last/2, last);
  if (before) mid.unshift(before);
  if (after) mid.push(after);
  for (let i = 1; i < mid.length; ++i) {
    const step = mid[i].time - mid[i-1].time;
    if (step < .25 || step > 1.1) return rows;
  }
  return mid.map((hit,i) => [hit.time, i % 4 + 1]);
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
  const rows = checkOffbeat(trackAttacks(hits), channel, rate, engine);
  const tempos = engine.tempos(rows.map(row => row[0]));
  const review = gapReview(channel, rate, rows);
  return {rows, tempos, recommendation: engine.mode(periods), strong: periods.length, review};
}

if (typeof module !== 'undefined') module.exports = {tempoEngine, scanTempo, gapReview};
