/* VoiceTypo Live – the Blender (Cycles) renders themselves, driven by the voice.
   Each doll's motor pose was rendered in Blender through its own rig (render_poses.py);
   the page picks / blends the frame that matches the motor position. Korean monophthongs are recognised from formants. */
const $ = s => document.querySelector(s);
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
/* ------------------------------------------------------------------ audio features (same as the 2D page) */
const FEAT = [
  ['level', '크기', '#f3c623'], ['pitch', '음높이', '#8bd17c'], ['bright', '밝기(높은 소리)', '#ff5c8a'],
  ['onset', '리듬(소리 시작)', '#ff8a3d'], ['noise', '거칠기(ㅅ·ㅊ·ㅎ)', '#5fc4c0'],
  ['b0', '대역1 저음', '#b3a6ff'], ['b1', '대역2', '#b3a6ff'], ['b2', '대역3', '#b3a6ff'], ['b3', '대역4', '#b3a6ff'], ['b4', '대역5 고음', '#b3a6ff'],
];
const F = Object.fromEntries(FEAT.map(f => [f[0], 0])); F.hz = 0; F.voiced = 0;
const BANDS = [[80, 250], [250, 600], [600, 1500], [1500, 4000], [4000, 10000]];
let ctx, analyser, srcNode, stream, demo, fileEl, tbuf, fbuf, prevSpec, levelHist = [];
const agc = { level: .2, bands: [.1, .1, .1, .1, .1], flux: .1 };
let onsetCooldown = 0, onsetCount = 0;
function ensureCtx() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    analyser = ctx.createAnalyser(); analyser.fftSize = 2048; analyser.smoothingTimeConstant = 0;
    tbuf = new Float32Array(analyser.fftSize); fbuf = new Float32Array(analyser.frequencyBinCount); prevSpec = new Float32Array(analyser.frequencyBinCount);
  }
  if (ctx.state === 'suspended') ctx.resume();
}
function stopSource() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (demo) { demo.stop(); demo = null; }
  if (fileEl) { fileEl.pause(); fileEl = null; }
  if (srcNode) { try { srcNode.disconnect(); } catch (e) {} srcNode = null; }
  $('#btnMic').classList.remove('on'); $('#btnMic span').textContent = '마이크 켜기'; $('#btnStop').disabled = true;
}
async function startMic() {
  ensureCtx(); stopSource();
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } }); }
  catch (e) { setStatus('마이크를 쓸 수 없어요: ' + (e.name === 'NotAllowedError' ? '권한이 거부됐어요' : e.message)); return; }
  srcNode = ctx.createMediaStreamSource(stream); srcNode.connect(analyser);
  $('#btnMic').classList.add('on'); $('#btnMic span').textContent = '마이크 듣는 중'; $('#btnStop').disabled = false; setStatus('마이크 입력 중');
}
function startFile(f) {
  ensureCtx(); stopSource();
  fileEl = new Audio(URL.createObjectURL(f)); fileEl.loop = true; fileEl.play();
  srcNode = ctx.createMediaElementSource(fileEl); srcNode.connect(analyser); srcNode.connect(ctx.destination);
  $('#btnStop').disabled = false; setStatus('파일: ' + f.name);
}
function setStatus(s) { $('#status').textContent = s; }
function pitchYin(buf, sr) {
  const N = 1024, maxT = Math.floor(sr / 70), minT = Math.floor(sr / 650);
  const d = new Float32Array(maxT + 1);
  for (let tau = minT - 1; tau <= maxT; tau++) { let s = 0; for (let i = 0; i < N; i++) { const x = buf[i] - buf[i + tau]; s += x * x; } d[tau] = s; }
  let run = 0, best = -1, bv = 1;
  for (let tau = minT; tau <= maxT; tau++) {
    run += d[tau]; const c = d[tau] * (tau - minT + 1) / (run || 1);
    if (c < .18) { while (tau + 1 <= maxT && d[tau + 1] < d[tau]) tau++; best = tau; bv = c; break; }
    if (c < bv) { bv = c; best = tau; }
  }
  if (best < 0 || bv > .35) return [0, 0];
  const a = d[best - 1] || d[best], b = d[best], c = d[best + 1] || d[best]; const sh = (a - c) / (2 * (a - 2 * b + c) || 1);
  return [sr / (best + sh), 1 - bv];
}
const env = (cur, target, up, down) => cur + (target - cur) * (target > cur ? up : down);
function analyse(dt) {
  if (!analyser || !srcNode) { for (const k in F) F[k] = env(F[k], 0, .1, .05); return; }
  const sens = +$('#sens').value, gate = +$('#gate').value;
  analyser.getFloatTimeDomainData(tbuf); analyser.getFloatFrequencyData(fbuf);
  const sr = ctx.sampleRate, bin = sr / analyser.fftSize;
  let rms = 0, zc = 0; for (let i = 0; i < tbuf.length; i++) { rms += tbuf[i] * tbuf[i]; if (i && (tbuf[i] > 0) !== (tbuf[i - 1] > 0)) zc++; }
  rms = Math.sqrt(rms / tbuf.length);
  const db = 20 * Math.log10(rms + 1e-9); let lv = clamp((db + 62) / 50) * sens; lv = clamp((lv - gate) / (1 - gate));
  let num = 0, den = 0, flux = 0, lg = 0, ar = 0, cnt = 0; const be = [0, 0, 0, 0, 0];
  for (let i = 2; i < fbuf.length; i++) {
    const f = i * bin; if (f > 11000) break;
    const m = Math.pow(10, fbuf[i] / 20); num += f * m; den += m;
    const df = m - prevSpec[i]; if (df > 0) flux += df; prevSpec[i] = m;
    lg += Math.log(m + 1e-9); ar += m; cnt++;
    for (let b = 0; b < 5; b++) if (f >= BANDS[b][0] && f < BANDS[b][1]) be[b] += m * m;
  }
  const centroid = den > 0 ? num / den : 0, flat = Math.exp(lg / cnt) / (ar / cnt + 1e-12);
  const on = lv > .02;
  F.level = env(F.level, lv, .6, .12);
  for (let b = 0; b < 5; b++) {
    const e = Math.sqrt(be[b]); agc.bands[b] = Math.max(e, agc.bands[b] * .9985, 1e-4);
    F['b' + b] = env(F['b' + b], on ? clamp(Math.pow(e / agc.bands[b], .8) * sens * .9) : 0, .55, .12);
  }
  F.bright = env(F.bright, on ? clamp((Math.log2(Math.max(centroid, 300)) - Math.log2(600)) / (Math.log2(6000) - Math.log2(600))) : 0, .3, .08);
  F.noise = env(F.noise, on ? clamp((flat - .08) / .35 + (zc / tbuf.length - .08) * 3) : 0, .4, .1);
  const [hz, conf] = on ? pitchYin(tbuf, sr) : [0, 0];
  if (hz > 0 && conf > .6) { F.hz = hz; F.voiced = env(F.voiced, 1, .5, .5); F.pitch = env(F.pitch, clamp(Math.log2(hz / 80) / Math.log2(600 / 80)), .35, .35); }
  else { F.voiced = env(F.voiced, 0, .3, .08); F.pitch = env(F.pitch, F.pitch * .985, 1, .02); }
  agc.flux = Math.max(flux, agc.flux * .997, 1e-4);
  const fn = flux / agc.flux; onsetCooldown -= dt;
  if (on && fn > .45 && onsetCooldown <= 0 && lv > .08) { F.onset = 1; onsetCooldown = .12; onsetCount++; onOnset(); }
  else F.onset = env(F.onset, 0, 1, .16);
  levelHist.push(F.level); if (levelHist.length > 240) levelHist.shift();
}

/* demo: sung Korean monophthongs 아 어 오 우 으 이 에 애 – a glottal pulse through three vocal-tract resonances in series,
   one ready-made chain per vowel (IIR resonators), switched on in turn */
function startDemo() {
  ensureCtx(); stopSource();
  const sr = ctx.sampleRate, out = ctx.createGain(); out.gain.value = .9; out.connect(analyser); out.connect(ctx.destination);
  const osc = ctx.createOscillator(); osc.type = 'sawtooth'; osc.start();
  const res = (fc, bw) => { const r = Math.exp(-Math.PI * bw / sr), th = 2 * Math.PI * fc / sr, b0 = (1 - r) * Math.sqrt(1 - 2 * r * Math.cos(2 * th) + r * r);
    return ctx.createIIRFilter([b0], [1, -2 * r * Math.cos(th), r * r]); };
  const gates = VOWELS.map(v => {
    // a woman's voice with the recogniser's own reference formants F1–F3 + two upper resonances, as in real speech
    const r = VT.REFS.female[VT.KEYS.indexOf(v[0] === 'ae' ? 'e' : v[0])], g = ctx.createGain(); g.gain.value = 0;
    const R = [[r[0], 80], [r[2], 100], [r[4], 150], [3900, 250], [4700, 300]];
    let n = osc; for (const [f, bw] of R) { const q = res(f, bw); n.connect(q); n = q; }
    // the cascade is very quiet away from each peak: bring the F1 peak back to 1
    const w = 2 * Math.PI * r[0] / sr; let h = 1;
    for (const [f, bw] of R) { const rr = Math.exp(-Math.PI * bw / sr), th = 2 * Math.PI * f / sr, b0 = (1 - rr) * Math.sqrt(1 - 2 * rr * Math.cos(2 * th) + rr * rr);
      const re = 1 - 2 * rr * Math.cos(th) * Math.cos(w) + rr * rr * Math.cos(2 * w), im = 2 * rr * Math.cos(th) * Math.sin(w) - rr * rr * Math.sin(2 * w); h *= b0 / Math.hypot(re, im); }
    const norm = ctx.createGain(); norm.gain.value = .25 / h; n.connect(norm); norm.connect(g); g.connect(out); return g;
  });
  let t = ctx.currentTime + .1, alive = true, k = 0;
  function schedule() {
    if (!alive) return;
    while (t < ctx.currentTime + 1.5) {
      const g = gates[k % 8].gain, n = 1 + (k % 3 === 2), p = [196, 220, 208, 233][k % 4];
      for (let s = 0; s < n; s++) {
        const d = n === 1 ? .9 : .42;
        osc.frequency.setValueAtTime(p * (1 + .06 * s), t); osc.frequency.linearRampToValueAtTime(p * (1.03 + .06 * s), t + d);
        g.setValueAtTime(0, t); g.linearRampToValueAtTime(1, t + .05); g.setValueAtTime(1, t + d - .07); g.linearRampToValueAtTime(0, t + d);
        t += d + .08;
      }
      t += .45; k++;
    }
    setTimeout(schedule, 300);
  }
  schedule();
  demo = { stop() { alive = false; osc.stop(); out.disconnect(); } }; srcNode = out;
  $('#btnStop').disabled = false; setStatus('데모: 아 어 오 우 으 이 에 애');
}

/* ------------------------------------------------------------------ Korean monophthongs: the team's formant recogniser
   Port of VoiceTypo jaewon/experiments/02_formant (formant_engine.py, vowel_classifier.py, speaker_tracker.py,
   calibrator.py, ui_window.py): 0.3 s chunk → Praat-style Burg LPC formants (resample to 11 kHz, pre-emphasis from 50 Hz,
   Gaussian window, 3 sample points, bandwidth + range filter, 1/BW weighted median) → median of the last 3 →
   Bark-scale Mahalanobis distance to Korean vowel references (Yoon 2015, female / male by F0, F3 weight .3, 으/어 F1 rule)
   → probability EMA with hysteresis. 7 vowels: ㅔ and ㅐ are one vowel for today's speakers. Optional 7-vowel calibration. */
// [key, letter, ...] – order kept for the meters / mappings; 'ae' follows 'e'
const VOWELS = [['a', 'ㅏ'], ['eo', 'ㅓ'], ['o', 'ㅗ'], ['u', 'ㅜ'], ['eu', 'ㅡ'], ['i', 'ㅣ'], ['e', 'ㅔ'], ['ae', 'ㅐ']];
const VOW_COL = ['#f3c623', '#f3c623', '#ff4f8b', '#ff4f8b', '#e8cfa6', '#3fc1b8', '#9ccf3c', '#9ccf3c'];
for (const v of VOWELS) F['v_' + v[0]] = 0;
const VT = {
  KEYS: ['a', 'e', 'i', 'o', 'u', 'eu', 'eo'], HANGUL: ['아', '에', '이', '오', '우', '으', '어'],
  // (F1 μ, σ, F2 μ, σ, F3 μ, σ) Hz — vowel_classifier._REFS
  REFS: {
    female: [[978, 100, 1397, 175, 2600, 260], [548, 100, 2125, 185, 2980, 270], [352, 78, 2787, 250, 3180, 265], [487, 88, 840, 148, 2680, 230],
      [367, 78, 660, 121, 2270, 225], [435, 90, 1404, 217, 2720, 245], [671, 109, 1212, 178, 2640, 235]],
    male: [[831, 88, 1145, 143, 2158, 215], [466, 88, 1743, 152, 2474, 224], [299, 68, 2285, 205, 2639, 220], [414, 78, 689, 121, 2224, 191],
      [312, 68, 541, 100, 1884, 186], [370, 79, 1151, 178, 2258, 203], [570, 95, 994, 146, 2191, 195]] },
  PARAMS: { male: { nf: 5, win: .030, f1: [100, 900], f2: [380, 2800], f3: [1500, 4000] },
    female: { nf: 4, win: .050, f1: [280, 1100], f2: [380, 3200], f3: [1800, 4800] } },
  MAX_BW: [0, 600, 900, 1300], CEIL: 5500, CHUNK: .30, POS: [.25, .5, .75], W_F3: .30,
  VALID: { a: [500, 1300, 800, 1900], e: [250, 800, 1400, 2700], i: [150, 550, 1800, 3400], o: [250, 700, 400, 1200], u: [150, 550, 330, 950], eu: [200, 650, 800, 1900], eo: [350, 900, 700, 1600] },
};
const V = { f1: 0, f2: 0, f3: 0, cur: -1, disp: -1, ema: new Float64Array(7), buf: [], ewm: 0, nf0: 0, type: 'female', user: null, last: 0, big: null, chunk: null, cal: null };
const bark = f => 13 * Math.atan(.00076 * f) + 3.5 * Math.atan((f / 7500) ** 2);
// band-limited resample (windowed sinc) of the last CHUNK seconds to 2 × ceiling
function vtResample(x, sr, fs) {
  const r = sr / fs, n = Math.floor(x.length / r), y = new Float64Array(n), fc = (fs / 2) / sr * .95, W = Math.ceil(4 * r);
  for (let i = 0; i < n; i++) {
    const c = i * r, k0 = Math.max(0, Math.ceil(c - W)), k1 = Math.min(x.length - 1, Math.floor(c + W)); let s = 0;
    for (let k = k0; k <= k1; k++) { const t = k - c, w = .5 + .5 * Math.cos(Math.PI * t / W), a = 2 * Math.PI * fc * t; s += x[k] * w * (t ? Math.sin(a) / (Math.PI * t) : 2 * fc); }
    y[i] = s;
  }
  return y;
}
// Burg's method (as in Praat's "To Formant (burg)")
function vtBurg(x, m) {
  const n = x.length, a = new Float64Array(m + 1), b1 = Float64Array.from(x), b2 = Float64Array.from(x), aa = new Float64Array(m + 1);
  a[0] = 1; let p = 0; for (let j = 0; j < n; j++) p += x[j] * x[j]; if (p <= 0) return null;
  const ef = Float64Array.from(x), eb = Float64Array.from(x);
  for (let i = 1; i <= m; i++) {
    let num = 0, den = 0; for (let j = i; j < n; j++) { num += ef[j] * eb[j - 1]; den += ef[j] * ef[j] + eb[j - 1] * eb[j - 1]; }
    if (den <= 0) return null; const k = -2 * num / den;
    aa.set(a); for (let j = 1; j < i; j++) a[j] = aa[j] + k * aa[i - j]; a[i] = k;
    for (let j = n - 1; j >= i; j--) { const f = ef[j], bb = eb[j - 1]; ef[j] = f + k * bb; eb[j] = bb + k * f; }
  }
  return a;
}
// polynomial roots (Durand–Kerner) of z^m + a1 z^(m-1) + … + am
function vtRoots(a) {
  const m = a.length - 1, re = new Float64Array(m), im = new Float64Array(m);
  for (let i = 0; i < m; i++) { const t = 2 * Math.PI * i / m + .4; re[i] = .9 * Math.cos(t); im[i] = .9 * Math.sin(t); }
  for (let it = 0; it < 200; it++) {
    let moved = 0;
    for (let i = 0; i < m; i++) {
      let pr = 1, pi = 0; for (let j = 1; j <= m; j++) { const r2 = pr * re[i] - pi * im[i] + a[j], i2 = pr * im[i] + pi * re[i]; pr = r2; pi = i2; }
      let dr = 1, di = 0; for (let j = 0; j < m; j++) if (j !== i) { const xr = re[i] - re[j], xi = im[i] - im[j], r2 = dr * xr - di * xi; di = dr * xi + di * xr; dr = r2; }
      const d2 = dr * dr + di * di || 1e-30, qr = (pr * dr + pi * di) / d2, qi = (pi * dr - pr * di) / d2;
      re[i] -= qr; im[i] -= qi; moved = Math.max(moved, Math.abs(qr) + Math.abs(qi));
    }
    if (moved < 1e-10) break;
  }
  return [re, im];
}
function vtFrameFormants(y, fs, center, P) {
  const N = Math.round(2 * P.win * fs), st = Math.round(center * fs - N / 2);
  if (st < 0 || st + N > y.length) return null;
  const x = new Float64Array(N), edge = Math.exp(-12);
  for (let i = 0; i < N; i++) { const u = (i + .5) / N - .5; x[i] = y[st + i] * (Math.exp(-48 * u * u) - edge) / (1 - edge); }
  const a = vtBurg(x, 2 * P.nf); if (!a) return null;
  const [re, im] = vtRoots(a), out = [];
  for (let i = 0; i < re.length; i++) {
    if (im[i] <= 0) continue;
    const r = Math.hypot(re[i], im[i]), f = Math.atan2(im[i], re[i]) * fs / (2 * Math.PI), bw = -Math.log(Math.min(r, .999999)) * fs / Math.PI;
    if (f > 50 && f < fs / 2 - 50) out.push([f, bw]);
  }
  return out.sort((p, q) => p[0] - q[0]);
}
function vtWMedian(v, w) { const o = v.map((x, i) => [x, w[i]]).sort((p, q) => p[0] - q[0]), tot = w.reduce((s, x) => s + x, 0); let c = 0; for (const [x, ww] of o) { c += ww; if (c >= tot / 2) return x; } return o[o.length - 1][0]; }
function vtFormants(chunk, sr, gender) {
  const P = VT.PARAMS[gender], fs = 2 * VT.CEIL;
  let mean = 0; for (const s of chunk) mean += s; mean /= chunk.length;
  const y = vtResample(chunk.map(s => s - mean), sr, fs), al = Math.exp(-2 * Math.PI * 50 / fs);
  for (let i = y.length - 1; i > 0; i--) y[i] -= al * y[i - 1];
  const fv = [[], [], [], []], bv = [[], [], [], []], R = [0, P.f1, P.f2, P.f3];
  for (const pos of VT.POS) {
    const fr = vtFrameFormants(y, fs, VT.CHUNK * pos, P); if (!fr) continue;
    for (let n = 1; n <= 3; n++) { const q = fr[n - 1]; if (q && q[1] > 0 && q[1] < VT.MAX_BW[n] && q[0] >= R[n][0] && q[0] <= R[n][1]) { fv[n].push(q[0]); bv[n].push(q[1]); } }
  }
  if (!fv[1].length || !fv[2].length) return null;
  const pick = n => fv[n].length ? vtWMedian(fv[n], bv[n].map(b => 1 / (b + 1e-6))) : null;
  return { f1: pick(1), f2: pick(2), f3: pick(3), bw1: bv[1].reduce((s, x) => s + x, 0) / bv[1].length };
}
function vtClassify(f1, f2, f3, gender) {
  if (!f1 || !f2 || f1 < 100 || f2 < 200) return [-1, 0];
  const refs = V.user || VT.REFS[gender], b1 = bark(f1), b2 = bark(f2), u3 = f3 && f3 > 1500 && f3 < 4500, b3 = u3 ? bark(f3) : 0;
  let best = -1, bd = 1e9, sd = 1e9;
  refs.forEach(([m1, s1, m2, s2, m3, s3], i) => {
    const bm1 = bark(m1), bm2 = bark(m2), bs1 = Math.max(bark(m1 + s1) - bm1, .05), bs2 = Math.max(bark(m2 + s2) - bm2, .05);
    let d = ((b1 - bm1) / bs1) ** 2 + ((b2 - bm2) / bs2) ** 2;
    if (u3) { const bm3 = bark(m3), bs3 = Math.max(bark(m3 + s3) - bm3, .05); d = (1 - VT.W_F3) * d + VT.W_F3 * ((b3 - bm3) / bs3) ** 2; }
    d = Math.sqrt(d); if (d < bd) { sd = bd; bd = d; best = i; } else if (d < sd) sd = d;
  });
  if (bd > 4) return [-1, 0];
  const EU = 5, EO = 6;
  if ((best === EU || best === EO) && sd - bd < .8) {
    const mid = V.user ? (refs[EU][0] + refs[EO][0]) / 2 : gender === 'female' ? 553 : 470;
    if (f1 > mid + 40) best = EO; else if (f1 < mid - 40) best = EU;
  }
  return [best, .7 * Math.max(0, 1 - bd / 4) + .3 * Math.min(1, (sd - bd) / 1.5)];
}
// the analyser used for the meters holds 43 ms; the recogniser needs a 0.3 s chunk: a second, long analyser on the same signal
function vtChunk() {
  if (!V.big) { V.big = ctx.createAnalyser(); V.big.fftSize = 16384; analyser.connect(V.big); V.chunk = new Float32Array(V.big.fftSize); }
  V.big.getFloatTimeDomainData(V.chunk);
  return Array.from(V.chunk.subarray(V.chunk.length - Math.round(VT.CHUNK * ctx.sampleRate)));
}
function vowelStep() {
  const now = performance.now(), live = analyser && srcNode, voiced = live && F.level > .04 && F.voiced > .35;
  if (live && now - V.last > 70) {
    V.last = now;
    let raw = -1, conf = 0;
    if (voiced) {
      if (F.hz > 50 && F.hz < 600) { V.ewm = V.ewm ? .94 * V.ewm + .06 * F.hz : F.hz; V.nf0++; V.type = V.ewm < 165 ? 'male' : V.ewm > 280 ? 'child' : 'female'; }
      const g = V.type === 'male' ? 'male' : 'female', fm = vtFormants(vtChunk(), ctx.sampleRate, g);
      if (fm) {
        V.buf.push([fm.f1, fm.f2, fm.f3]); if (V.buf.length > 3) V.buf.shift();
        const med = k => { const a = V.buf.map(b => b[k]).filter(x => x).sort((p, q) => p - q); return a.length ? a[a.length >> 1] : null; };
        V.f1 = med(0); V.f2 = med(1); V.f3 = med(2);
        [raw, conf] = vtClassify(V.f1, V.f2, V.f3, g);
        if (V.cal) vtCalFeed(fm);
      }
    } else V.buf.length = 0;
    // probability EMA + hysteresis (ui_window.py)
    if (voiced && raw >= 0 && conf > .15) { for (let i = 0; i < 7; i++) V.ema[i] = .6 * V.ema[i] + .4 * (i === raw ? conf : (1 - conf) / 6); }
    else { const k = voiced ? .78 : .55; for (let i = 0; i < 7; i++) V.ema[i] *= k; }
    let bi = 0; for (let i = 1; i < 7; i++) if (V.ema[i] > V.ema[bi]) bi = i;
    const be = V.ema[bi];
    if (V.disp < 0) { if (be >= .18) V.disp = bi; }
    else if (bi === V.disp) { if (be < .10) V.disp = -1; }
    else if (be >= .35 && be > V.ema[V.disp] * 1.25) V.disp = bi;
    else if (be < .10) V.disp = -1;
  }
  if (!live) { V.disp = -1; V.ema.fill(0); }
  const key = V.disp >= 0 ? VT.KEYS[V.disp] : null;
  V.cur = key ? VOWELS.findIndex(v => v[0] === key) : -1;
  VOWELS.forEach(v => F['v_' + v[0]] = env(F['v_' + v[0]], key && (v[0] === key || key === 'e' && v[0] === 'ae') ? 1 : 0, .5, .12));
}
/* 7-vowel calibration (calibrator.py): say each vowel ~2 s → the speaker's own references */
function vtCalStart() {
  V.cal = { i: 0, buf: VT.KEYS.map(() => []), t: performance.now(), msg: '' }; V.user = null; vtCalShow();
}
function vtCalFeed(fm) {
  const c = V.cal; if (!fm.f3 || !(fm.f1 > 100 && fm.f1 < 1500 && fm.f2 > 200 && fm.f2 < 4000 && fm.f3 > 1000 && fm.f3 < 5000)) return;
  c.buf[c.i].push([fm.f1, fm.f2, fm.f3]);
  if (c.buf[c.i].length >= 8) {
    const med = (a, k) => { const s = a.map(x => x[k]).sort((p, q) => p - q); return s[s.length >> 1]; };
    const [l1, h1, l2, h2] = VT.VALID[VT.KEYS[c.i]], m1 = med(c.buf[c.i], 0), m2 = med(c.buf[c.i], 1);
    if (!(m1 >= l1 && m1 <= h1 && m2 >= l2 && m2 <= h2)) { c.buf[c.i] = []; c.msg = `다시 한 번 (F1≈${m1 | 0}, F2≈${m2 | 0})`; }
    else { c.i++; c.msg = ''; if (c.i >= 7) return vtCalDone(); }
  }
  vtCalShow();
}
function vtCalDone() {
  const SDF = [60, 100, 150];
  V.user = V.cal.buf.map(arr => {
    const r = []; for (let k = 0; k < 3; k++) {
      const s = arr.map(x => x[k]).sort((p, q) => p - q), md = s[s.length >> 1], mu = s.reduce((a, b) => a + b, 0) / s.length;
      const sd = Math.sqrt(s.reduce((a, b) => a + (b - mu) ** 2, 0) / Math.max(1, s.length - 1)); r.push(md, Math.max(sd, SDF[k]));
    } return r; });
  V.cal = null; vtCalShow(true);
}
function vtCalShow(done) {
  const el = $('#vtCal'); if (!el) return;
  if (done) { el.innerHTML = '내 목소리에 맞췄어요 <button id="vtCalReset">처음 값으로</button>'; $('#vtCalReset').onclick = () => { V.user = null; vtCalShow(); }; return; }
  if (!V.cal) { el.innerHTML = `<button id="vtCalGo">내 목소리에 맞추기</button> <small>${V.user ? '맞춘 값 사용 중' : '모음 7개를 차례로 2초씩 길게 내면 내 목소리 기준으로 알아들어요 (마이크 켠 뒤)'}</small>`; $('#vtCalGo').onclick = vtCalStart; return; }
  const c = V.cal; el.innerHTML = `<b>"${VT.HANGUL[c.i]}~"</b> 길게 (${c.i + 1}/7 · ${Math.min(8, c.buf[c.i].length)}/8) <small>${c.msg}</small> <button id="vtCalStop">그만</button>`;
  $('#vtCalStop').onclick = () => { V.cal = null; vtCalShow(); };
}

/* ------------------------------------------------------------------ mapping */
let dolls = [];
const MOTIONS = [['bend', '허리 접기'], ['bounce', '통통 뛰기'], ['tilt', '고개 숙이기'], ['neck', '목 늘이기'], ['vibe', '진동']];
const MNAME = Object.fromEntries(MOTIONS);
const OWN = { yellow: 'bend', green: 'bounce', pink: 'tilt', beige: 'vibe', teal: 'neck' };
const MOTOR = { bend: { max: .38, speed: 4.5 }, tilt: { max: .32, speed: 7 }, neck: { max: .24 }, bounce: { h: .3 }, vibe: { amp: .035 } };
let turn = 0, keyDoll = -1, soloDoll = 0;
const euHist = []; function euAt(t) { const now = performance.now() / 1000; for (let j = euHist.length - 1; j >= 0; j--) if (euHist[j][0] <= now - t) return euHist[j][1]; return 0; }
function onOnset() { turn = (turn + 1) % 5; }
const histAt = s => levelHist[Math.max(0, levelHist.length - 1 - Math.round(s * 60))] || 0;
const own = i => MNAME[OWN[dolls[i].id]];
const vs = k => F['v_' + k] * clamp(.45 + F.level);
const ALL_FEAT = () => FEAT.concat(VOWELS.map((v, i) => ['v_' + v[0], '모음 ' + v[1], VOW_COL[i]]));
const MODES = [
  { id: 'vowel', row: ['ㅏ ㅓ', 'ㅔ ㅐ', 'ㅗ ㅜ', 'ㅡ', 'ㅣ'], name: '단모음 8개', desc: '팀 포먼트 인식기(02_formant)로 우리말 단모음(ㅏ ㅓ ㅗ ㅜ ㅡ ㅣ ㅔ·ㅐ)을 알아듣고 맡은 인형이 움직여요. ㅏ는 노랑이 오른쪽, ㅓ는 왼쪽으로 허리를 크게 접어요(소리가 이어지는 동안 매달려 있다가 멈추면 튕겨 올라와요). ㅔ·ㅐ(요즘 말에선 같은 소리라 팀 인식기도 하나로 들어요)는 초록이 뛰어요. ㅗ는 분홍이 왼쪽, ㅜ는 오른쪽으로 크게 숙여 포니테일을 쏟아요. ㅡ는 베이지가 떨고, ㅣ는 청록이 목을 늘여요',
    map: () => [
      { d: Math.max(vs('a'), vs('eo')), dir: F.v_a >= F.v_eo ? 1 : -1, clip: F.v_a >= F.v_eo ? 'right' : 'left', tag: 'ㅏ ㅓ → 허리' },
      { d: Math.max(vs('ae'), vs('e') * .6), tag: 'ㅔ ㅐ → 뛰기' },
      { d: Math.max(vs('o'), vs('u')), dir: F.v_o >= F.v_u ? -1 : 1, clip: F.v_o >= F.v_u ? 'left' : 'right', tag: 'ㅗ ㅜ → 고개' },
      { d: vs('eu'), tag: 'ㅡ → 진동' }, { d: vs('i'), tag: 'ㅣ → 목' }] },
  { id: 'dir', row: ['ㅏ 오른쪽', 'ㅓ 왼쪽', 'ㅗ 앞', 'ㅜ 뒤', 'ㅣ 회전'], name: '모음 = 방향 · 다 같이', desc: '다섯 마리가 다 같이 움직여요. ㅏ는 오른쪽, ㅓ는 왼쪽, ㅗ는 앞으로, ㅜ는 뒤로 허리를 접고(소리가 이어지면 매달려 있다가 멈추면 튕겨 올라와요), ㅣ는 제자리에서 한 바퀴 돌아요. ㅡ는 왼쪽부터 차례로 한 바퀴씩 돌고, ㅔ ㅐ는 다 같이 뛰어요. 앰프는 그대로 있고 인형만 움직여요',
    map: () => { const k = V.cur >= 0 ? VOWELS[V.cur][0] : '', D = { a: 'right', eo: 'left', o: 'front', u: 'back', i: 'spin' }, L = { a: 'ㅏ 오른쪽', eo: 'ㅓ 왼쪽', o: 'ㅗ 앞으로', u: 'ㅜ 뒤로', i: 'ㅣ 회전', eu: 'ㅡ 차례로 회전', e: 'ㅔ 뛰기', ae: 'ㅐ 뛰기' };
      return dolls.map((_, i) => k === 'eu' ? { d: euAt(i * .22), clip: 'spin', tag: L.eu } : k === 'e' || k === 'ae' ? { d: vs(k), motor: 'bounce', tag: L[k] }
        : { d: k ? vs(k) : 0, clip: D[k], tag: k ? L[k] : '기다리는 중' }); } },
  { id: 'solo', row: ['', '', '', '', ''], name: '한 마리가 다 하기', desc: '고른 한 마리가 모든 동작을 혼자 해요. ㅏ 오른쪽, ㅓ 왼쪽, ㅗ 앞으로, ㅜ 뒤로 접기, ㅣ 한 바퀴 돌기, ㅔ·ㅐ 뛰기, ㅡ 떨기. 나머지 네 마리는 쉬어요. 아래에서 인형을 고르세요',
    map: () => { const k = V.cur >= 0 ? VOWELS[V.cur][0] : '', D = { a: 'right', eo: 'left', o: 'front', u: 'back', i: 'spin' }, L = { a: 'ㅏ 오른쪽', eo: 'ㅓ 왼쪽', o: 'ㅗ 앞으로', u: 'ㅜ 뒤로', i: 'ㅣ 회전', eu: 'ㅡ 떨기', e: 'ㅔ 뛰기', ae: 'ㅐ 뛰기' };
      return dolls.map((_, i) => i !== soloDoll ? { d: 0, tag: '쉬는 중', dim: true }
        : k === 'eu' ? { d: vs(k), motor: 'vibe', tag: L[k] } : k === 'e' || k === 'ae' ? { d: vs(k), motor: 'bounce', tag: L[k] }
        : { d: k ? vs(k) : 0, clip: D[k], tag: k ? L[k] : '기다리는 중' }); } },
  { id: 'spin', row: ['1', '2', '3', '4', '5'], name: '음절마다 한 바퀴', desc: '소리가 새로 시작될 때마다(음절마다) 다음 인형이 제자리에서 한 바퀴 돌아요. "가 나 다 라 마"처럼 끊어 말해 보세요',
    map: () => dolls.map((_, i) => ({ d: i === turn ? F.level * 1.6 : 0, clip: 'spin', tag: (i === turn ? '도는 중 · ' : '') + '회전', dim: i !== turn })) },
  { id: 'motion', row: ['허리', '뛰기', '고개', '진동', '목'], name: '모터 5종 · 소리 크기', desc: '"아~" 하면 인형마다 안에 넣을 모터 하나씩이 움직여요: 노랑은 허리를 크게 접고, 초록은 뛰고, 분홍은 크게 숙이고, 베이지는 떨고, 청록은 목을 늘여요. 털실은 블렌더에서 한 올씩 중력과 관성으로 계산했어요',
    map: () => dolls.map((_, i) => ({ d: F.level, tag: own(i) })) },
  { id: 'feature', row: ['음높이', '리듬', '크기', '거칠기', '밝기'], name: '음성 요소 5개 = 다섯 마리', desc: '노랑은 음높이(낮으면 왼쪽, 높으면 오른쪽으로 허리를 굽혀요), 초록은 리듬에 맞춰 뛰고, 분홍은 크기만큼 고개를 갸웃, 베이지는 거칠기만큼 떨고, 청록은 밝기만큼 목을 늘여요',
    map: () => [{ d: F.level > .04 ? Math.max(.35, F.level) * F.voiced : 0, dir: (F.pitch - .42) * 3, tag: '음높이 → 허리' }, { d: Math.max(F.onset, F.level * .45), tag: '리듬 → 뛰기' },
      { d: F.level, tag: '크기 → 고개' }, { d: F.noise, tag: '거칠기 → 진동' }, { d: F.level > .04 ? F.bright : 0, tag: '밝기 → 목' }] },
  { id: 'bands', row: ['저음', '중저음', '중음', '중고음', '고음'], name: '주파수 5대역 = 다섯 마리', desc: '왼쪽이 낮은 소리, 오른쪽이 높은 소리. 이퀄라이저처럼 맡은 대역에서만 움직여요',
    map: () => dolls.map((_, i) => ({ d: F['b' + i], tag: ['저음', '중저음', '중음', '중고음', '고음'][i] + ' · ' + own(i) })) },
  { id: 'keys', row: ['낮은음', '', '', '', '높은음'], name: '음높이 건반', desc: '목소리 높이에 해당하는 한 마리만 움직여요. 낮게 "아~" 하면 왼쪽, 높게 하면 오른쪽',
    map: () => { const k = F.voiced > .4 && F.level > .05 ? Math.min(4, Math.floor(F.pitch * 5)) : -1; if (k >= 0) keyDoll = k; return dolls.map((_, i) => ({ d: i === keyDoll ? F.level : 0, tag: (i + 1) + '구간 · ' + own(i), dim: keyDoll >= 0 && i !== keyDoll })); } },
  { id: 'wave', row: ['0초', '+.15', '+.30', '+.45', '+.60'], name: '파도 · 돌림노래', desc: '소리가 왼쪽부터 오른쪽으로 0.15초씩 늦게 전해져요',
    map: () => dolls.map((_, i) => ({ d: histAt(i * .15), tag: (i ? '+' + (i * .15).toFixed(2) + '초 · ' : '지금 · ') + own(i) })) },
  { id: 'turn', row: ['1', '2', '3', '4', '5'], name: '차례로 말하기', desc: '소리가 새로 시작될 때마다(음절마다) 다음 인형이 이어받아요',
    map: () => dolls.map((_, i) => ({ d: i === turn ? F.level : 0, tag: (i === turn ? '말하는 중 · ' : '') + own(i), dim: i !== turn })) },
  { id: 'custom', row: ['직접', '직접', '직접', '직접', '직접'], name: '직접 고르기', desc: '인형마다 소리 요소(모음 포함)를 직접 짝지어 봐요. 움직임은 인형 안에 넣을 모터 그대로예요', map: null },
];
let mode = MODES[0];
const custom = [['v_a', 'bend'], ['v_ae', 'bounce'], ['v_o', 'tilt'], ['v_eu', 'vibe'], ['v_i', 'neck']];

/* ------------------------------------------------------------------ motors (same physics as before) → Blender-rendered frames */
function newState() { return { A: 0, th: 0, thv: 0, ph: 0, phv: 0, ne: 0, nev: 0, lift: 0, liftv: 0, sq: 1, sqv: 0, vx: 0, vr: 0, dir: 1, lastOn: 0, dim: 0 }; }
function servo(x, v, target, k, c, vmax, dt) { const a = k * (target - x) - c * v; v = clamp(v + a * dt, -vmax, vmax); return [x + v * dt, v]; }
const spring = (x, v, target, k, c, dt) => { const a = k * (target - x) - c * v; v += a * dt; return [x + v * dt, v]; };
const G = 9.8 * 2.8 / .3;
function stepMotor(d, item, dt) {
  const m = d.m, amt = +$('#amt').value, drive = clamp(item.d), motion = item.motor || (item.clip ? '' : d.motion);
  m.A = env(m.A, drive, .55, .14);
  const A = Math.min(1.2, m.A * amt);
  if (onsetCount !== m.lastOn) { m.lastOn = onsetCount; m.dir = -m.dir; }
  const dir = item.dir !== undefined ? clamp(item.dir, -1, 1) : m.dir, on = k => motion === k;
  [m.th, m.thv] = servo(m.th, m.thv, on('bend') ? dir * A * MOTOR.bend.max : 0, 160, 15, MOTOR.bend.speed, dt);
  [m.ph, m.phv] = servo(m.ph, m.phv, on('tilt') ? dir * A * MOTOR.tilt.max : 0, 220, 16, MOTOR.tilt.speed, dt);
  [m.ne, m.nev] = servo(m.ne, m.nev, on('neck') ? A * MOTOR.neck.max : 0, 260, 14, 3, dt);
  if (m.lift > 0 || m.liftv > 0) {
    m.liftv -= G * dt; m.lift += m.liftv * dt;
    if (m.lift <= 0) { m.lift = 0; m.sqv += m.liftv * .07; m.liftv = 0; m.rest = .14; }
  } else if ((m.rest = (m.rest || 0) - dt) <= 0 && on('bounce') && A > .1) m.liftv = Math.sqrt(2 * G * MOTOR.bounce.h * Math.min(1.2, A));
  [m.sq, m.sqv] = spring(m.sq, m.sqv, 1, 420, 11, dt);
  const va = on('vibe') ? A * MOTOR.vibe.amp : 0, tn = performance.now();
  m.vx = va * (Math.sin(tn * .113) + .5 * Math.sin(tn * .071)); m.vr = va * .25 * Math.sin(tn * .097);
  m.dim = env(m.dim, item.dim ? 1 : 0, .15, .15);
}
const PX = 1030 / (2 * 15 * Math.tan(18.716 / 2 * Math.PI / 180));   // render pixels per Blender unit at the dolls' depth
// the doll's own motor picks the Blender frame; motors it does not have are shown by moving the whole frame (as the doll would on a turntable)
/* gesture clips rendered in Blender (yarn simulated strand by strand): right / left / front / back fold, and a 360° turn.
   fold: a loud enough sound starts it, it keeps hanging (gentle bob) while the sound lasts and springs back when it stops.
   spin: one full turn, again if the sound is still there. Each clip has its own crop box on the stage. */
const SIDE_OF = { bend: 1, tilt: 1 };
function place(d, P) { Object.assign(d.box.style, { left: P.x / 20 + '%', top: P.y / 10.3 + '%', width: P.w / 20 + '%', height: P.h / 10.3 + '%' }); }
function wantClip(d, item) {
  if (!item) return null;
  let n = item.clip;
  if (!n && !item.motor && SIDE_OF[d.motion]) { const dir = item.dir !== undefined ? item.dir : d.m.dir; n = dir >= 0 ? 'right' : 'left'; }
  if (!n) return null;
  if (d.clips[n] && d.clips[n].ready) return { n, mirror: false };
  const o = { right: 'left', left: 'right' }[n];   // only the other side rendered: show it in a mirror
  if (o && d.clips[o] && d.clips[o].ready) return { n: o, mirror: true };
  return null;
}
function showClip(d, item, dt) {
  const m = d.m, c = d.clip;
  const A = Math.min(1.2, m.A * +$('#amt').value);
  if (c.st === 'rest') {
    const w = A > .3 && wantClip(d, item);
    if (!w) return false;
    Object.assign(c, { st: 'down', n: w.n, mirror: w.mirror }); c.P = d.clips[w.n].meta; c.fr = c.P.marks.down[0]; place(d, c.P);
  }
  const P = c.P, mk = P.marks, cl = d.clips[c.n];
  if (P.kind === 'once') { c.fr += dt * P.fps; if (c.fr >= mk.end - 1) { if (A > .3 && wantClip(d, item)?.n === c.n) c.fr = mk.down[0]; else c.st = 'rest'; } }
  else if (c.st === 'down') { c.fr += dt * P.fps; if (c.fr >= mk.down[1]) { c.st = 'hold'; c.t = 0; } }
  else if (c.st === 'hold') { c.t += dt * P.fps; const L = mk.hold[1] - mk.hold[0] - 1, k = c.t % (2 * L); c.fr = mk.hold[0] + (k < L ? k : 2 * L - k); if (A < .18 && c.t > 4) { c.st = 'up'; c.fr = mk.up[0]; } }
  else if (c.st === 'up') { c.fr += dt * P.fps; if (c.fr >= mk.end - 1) c.st = 'rest'; }
  if (c.st === 'rest') { d.lo = -1; place(d, d.meta); d.box.style.transform = ''; return false; }
  const i = Math.min(cl.frames.length - 1, Math.floor(c.fr));
  if (d.lo !== 'c' + c.n + i) { d.imgA.src = cl.frames[i].src; d.imgB.style.opacity = 0; d.lo = 'c' + c.n + i; }
  d.box.style.transformOrigin = `${(P.axisf * 100).toFixed(2)}% 100%`;
  d.box.style.transform = c.mirror ? 'scaleX(-1)' : '';
  d.box.style.filter = m.dim > .02 ? `brightness(${(1 - .45 * m.dim).toFixed(3)})` : '';
  return true;
}
function show(d, item, dt) {
  if (showClip(d, item, dt)) return;
  const m = d.m, P = d.meta, vals = P.values, n = vals.length;
  let v = 0, extraX = 0, rot = 0, extraUp = 0;
  if (d.id === 'yellow') v = -m.th; else if (d.id === 'pink') v = -m.ph; else if (d.id === 'teal') v = m.ne; else if (d.id === 'green') v = m.lift;
  // motors of other dolls (custom mode) approximated by moving the image
  const still = n === 1;   // only one picture: every motor, the doll's own included, moves the picture as a whole
  if (d.id !== 'green' || still) extraUp = m.lift + (d.id === 'teal' && still ? m.ne * .5 : 0);
  if (d.id !== 'yellow' || still) rot += m.th * .5; if (d.id !== 'pink' || still) rot += m.ph * .3;
  rot += m.vx * .7 + m.vr;   // vibration motor: the doll wobbles on its feet, which stay fixed to the board in the amp
  let lo = 0, f = 0;
  if (n > 1) {
    const t = clamp((v - vals[0]) / (vals[n - 1] - vals[0]), 0, 1) * (n - 1); lo = Math.min(n - 2, Math.floor(t)); f = t - lo;
    if (d.id === 'green') { f = 0; extraUp += v - vals[lo]; }   // lifter: nearest rendered height + the rest as a plain lift
  }
  const A = d.imgA, B = d.imgB; if (!d.frames.length) return;
  if (d.lo !== lo) { A.src = d.frames[lo].src; B.src = d.frames[Math.min(n - 1, lo + 1)].src; d.lo = lo; }
  B.style.opacity = f.toFixed(3);
  const s = d.box.clientHeight / P.h;   // screen px per render px
  d.box.style.transformOrigin = `50% ${((P.foot || P.h) / P.h * 100).toFixed(2)}%`;
  d.box.style.transform = `translate(0px, ${(-(extraUp) * PX * s).toFixed(1)}px) rotate(${(-rot).toFixed(4)}rad) scale(${(1 / Math.sqrt(m.sq)).toFixed(4)}, ${m.sq.toFixed(4)})`;
  d.box.style.filter = m.dim > .02 ? `brightness(${(1 - .45 * m.dim).toFixed(3)})` : '';
}

/* ------------------------------------------------------------------ UI */
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function setMode(m) {
  mode = m; [...$('#modes').children].forEach((c, i) => c.classList.toggle('on', MODES[i] === m));
  $('#custom').hidden = m.id !== 'custom'; $('#modeDesc').textContent = m.desc;
  const sp = $('#soloPick'); if (sp) sp.hidden = m.id !== 'solo';
}
function buildUI() {
  $('#modes').innerHTML = MODES.map(m => `<button class="mode" id="mode_${m.id}"><b>${esc(m.name)}</b><div class="row">${m.row.map((r, i) => `<span style="--dc:${dolls[i].color}">${esc(r) || '·'}</span>`).join('')}</div></button>`).join('');
  [...$('#modes').children].forEach((b, i) => b.onclick = () => setMode(MODES[i]));
  // solo mode: which doll does everything
  const sp = document.createElement('div'); sp.id = 'soloPick'; sp.className = 'solo-pick'; sp.hidden = true;
  sp.innerHTML = dolls.map((d, i) => `<button data-i="${i}" style="--dc:${d.color}">${esc(d.name)}</button>`).join('');
  $('#modes').after(sp);
  const pick = i => { soloDoll = i; [...sp.children].forEach((b, j) => b.classList.toggle('on', j === i)); const row = $('#mode_solo .row'); if (row) [...row.children].forEach((c, j) => c.textContent = j === i ? '전부' : '·'); };
  sp.onclick = e => { const b = e.target.closest('button'); if (b) pick(+b.dataset.i); }; pick(0);
  // calibration to the speaker's own voice (team recogniser)
  const cal = document.createElement('div'); cal.id = 'vtCal'; cal.className = 'vt-cal'; $('#meters').before(cal); vtCalShow();
  setMode(mode);
  const AF = ALL_FEAT();
  $('#customTable').innerHTML = '<tr><td></td><td>소리 요소</td><td>움직임(모터)</td></tr>' + dolls.map((d, i) => `<tr><td><span class="dot" style="background:${d.color}"></span>${esc(d.name)}</td><td><select id="cin_${i}">${AF.map(f => `<option value="${f[0]}">${esc(f[1])}</option>`).join('')}</select></td><td>${esc(MNAME[d.motion])}</td></tr>`).join('');
  dolls.forEach((d, i) => { const a = $('#cin_' + i); a.value = custom[i][0]; a.onchange = () => custom[i][0] = a.value; });
  const MF = [['level', '크기'], ['pitch', '음높이'], ['bright', '밝기(높은 소리)'], ['onset', '리듬(소리 시작)'], ['noise', '거칠기(ㅅ·ㅊ·ㅎ)']];
  $('#meters').innerHTML = `<div class="vowels" id="vowels">${VOWELS.map((v, i) => `<span id="vw_${v[0]}" style="--vc:${VOW_COL[i]}">${v[1]}</span>`).join('')}</div><div class="sep"></div>`
    + MF.map((f, k) => `<span>${esc(f[1])}</span><div class="bar"><i id="m_${f[0]}" style="background:${dolls[k].color}"></i></div><span class="v" id="v_${f[0]}"></span>`).join('');
  $('#labels').innerHTML = dolls.map((d, i) => `<div class="tag" id="tag_${i}" style="--dc:${d.color};left:${((d.meta.x + d.meta.w / 2) / 20).toFixed(2)}%"><span class="c"><i></i></span><span class="t"></span></div>`).join('');
  dolls.forEach((d, i) => d.tagEl = $('#tag_' + i));
  for (const id of ['sens', 'amt', 'gate']) { const e = $('#' + id), v = $('#' + id + 'V'); const u = () => v.textContent = (+e.value).toFixed(2); e.oninput = u; u(); }
  $('#showMap').onchange = e => $('#labels').classList.toggle('off', !e.target.checked);
  $('#btnMic').onclick = () => stream ? stopSource() : startMic();
  $('#btnDemo').onclick = startDemo; $('#btnStop').onclick = () => { stopSource(); setStatus('입력 대기'); };
  $('#file').onchange = e => e.target.files[0] && startFile(e.target.files[0]);
}
const sp = $('#spec'), sx = sp.getContext('2d');
function drawSpec() {
  const r = sp.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
  if (sp.width !== Math.round(r.width * dpr)) { sp.width = Math.round(r.width * dpr); sp.height = Math.round(r.height * dpr); }
  const W = sp.width, H = sp.height, f0 = 60, f1 = 11000, X = f => Math.log(f / f0) / Math.log(f1 / f0) * W;
  sx.clearRect(0, 0, W, H);
  BANDS.forEach((b, i) => { sx.fillStyle = dolls[i].color; sx.globalAlpha = .1 + .35 * F['b' + i]; sx.fillRect(X(b[0]), 0, X(b[1]) - X(b[0]), H); });
  sx.globalAlpha = 1;
  if (analyser && srcNode) {
    const bin = ctx.sampleRate / analyser.fftSize; sx.beginPath(); sx.moveTo(0, H);
    for (let x = 0; x < W; x += 2 * dpr) { const f = f0 * Math.pow(f1 / f0, x / W), v = clamp((fbuf[Math.round(f / bin)] + 100) / 70); sx.lineTo(x, H - v * H * .92); }
    sx.lineTo(W, H); sx.closePath(); sx.fillStyle = 'rgba(244,238,242,.82)'; sx.fill();
    if (V.cur >= 0) for (const fq of [V.f1, V.f2]) { sx.fillStyle = '#ffd35c'; sx.fillRect(X(fq) - dpr, 0, 2 * dpr, H); }
  }
  sx.fillStyle = 'rgba(244,238,242,.55)'; sx.font = `${11 * dpr}px "Noto Sans KR", sans-serif`; sx.textBaseline = 'top';
  [[100, '100Hz'], [500, '500'], [1000, '1k'], [4000, '4k'], [10000, '10k']].forEach(([f, s]) => sx.fillText(s, X(f) + 4 * dpr, 5 * dpr));
}
function updateMeters() {
  for (const f of ['level', 'pitch', 'bright', 'onset', 'noise']) {
    $('#m_' + f).style.width = (F[f] * 100).toFixed(1) + '%';
    $('#v_' + f).textContent = f === 'pitch' ? (F.voiced > .4 ? Math.round(F.hz) + ' Hz' : '–') : F[f].toFixed(2);
  }
  VOWELS.forEach(v => $('#vw_' + v[0]).style.setProperty('--on', F['v_' + v[0]].toFixed(2)));
  $('#vowelNow').textContent = V.cur >= 0 ? VOWELS[V.cur][1] : '';
}

/* ------------------------------------------------------------------ loop */
let last = performance.now();
function frame(now) {
  const dt = Math.min(1 / 30, (now - last) / 1000); last = now;
  analyse(dt); vowelStep();
  { const now = performance.now() / 1000; euHist.push([now, vs('eu')]); while (euHist.length && euHist[0][0] < now - 2) euHist.shift(); }
  const items = mode.id === 'custom' ? custom.map(([f]) => ({ d: F[f], tag: ALL_FEAT().find(x => x[0] === f)[1] + ' → ' + '' })) : mode.map();
  dolls.forEach((d, i) => {
    if (mode.id === 'custom') items[i].tag += MNAME[d.motion];
    stepMotor(d, items[i], dt); show(d, items[i], dt);
    if (d.tagEl) { d.tagEl.querySelector('.t').textContent = items[i].tag; d.tagEl.querySelector('i').style.height = (clamp(items[i].d) * 100).toFixed(0) + '%'; d.tagEl.classList.toggle('dim', d.m.dim > .5); }
  });
  updateMeters(); drawSpec(); $('#live').classList.toggle('on', !!srcNode);
  requestAnimationFrame(frame);
}
const loadImg = src => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error(src)); i.src = src; });
(async function init() {
  try {
    const L = await (await fetch('assets/layers.json')).json(), stageEl = $('#dolls');
    const CLIPS = ['right', 'left', 'front', 'back', 'spin'], jobs = [];
    const getJSON = async u => { const r = await fetch(u, { cache: 'no-store' }); return r.ok ? r.json() : null; };
    for (const lay of L.dolls) {
      // clips rendered in Blender (anim/<doll>/<motion>/); a doll without clips yet shows its still from the band render
      const clips = {};
      const metas = await Promise.all(CLIPS.map(n => getJSON(`anim/${lay.id}/${n}/meta.json`)));
      CLIPS.forEach((n, k) => { if (metas[k]) clips[n] = { meta: metas[k], base: `anim/${lay.id}/${n}/`, frames: [], ready: false }; });
      let meta, base, still;
      const first = Object.values(clips)[0];
      const rest = await getJSON(`anim/${lay.id}/rest.json`);   // high-res standing still, when rendered
      if (first && rest) { meta = { ...first.meta, ...rest, values: [0] }; if (first.meta.foot) meta.foot = first.meta.y + first.meta.foot - rest.y; base = `anim/${lay.id}/`; }
      else if (first) { meta = { ...first.meta, values: [0], frames: [first.meta.frames[0]] }; base = first.base; }
      else {
        for (base of [`poses/${lay.id}/`, `poses_tmp/${lay.id}/`]) if ((meta = await getJSON(base + 'meta.json'))) break;
      }
      const frames = await Promise.all(meta.frames.map(f => loadImg(base + f)));
      const box = document.createElement('div'); box.className = 'doll';
      box.innerHTML = '<img alt=""><img alt="">'; stageEl.appendChild(box);
      const [imgA, imgB] = box.querySelectorAll('img');
      const d = { id: lay.id, name: lay.name, color: lay.color, meta, frames, clips, box, imgA, imgB, lo: -1, m: newState(), motion: OWN[lay.id], clip: { st: 'rest' } };
      place(d, meta); dolls.push(d); show(d);
      $('#loading').textContent = `무대 준비 중… ${dolls.length}/5`;
      for (const n in clips) jobs.push(clips[n]);
    }
    // the clip frames come in the background: the stage is usable at once, each clip joins when it has loaded
    (async () => { for (const cl of jobs) { cl.frames = await Promise.all(cl.meta.frames.map(f => loadImg(cl.base + f))); cl.ready = true; } })();
    window.__vt = { vtFormants, vtClassify, VT, V };
    window.__dolls = dolls; window.__F = F; window.__V = V;
    window.__dbg = { get ctx() { return ctx; }, get analyser() { return analyser; }, setSrc: n => { srcNode = n; }, stopSource, setStatus };
    buildUI(); requestAnimationFrame(frame); $('#loading').classList.add('gone');
  } catch (e) { $('#loading').textContent = '불러오기 실패: ' + e.message; console.error(e); }
})();
