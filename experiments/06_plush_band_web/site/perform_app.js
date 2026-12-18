/* VoiceTypo · 한 마리 공연 (yellow + pink, same moves)
   start: back to the audience → turn to the front → bow → perform;  end: face front → bow → turn away.
   voice → motion: pitch = forward/back bend (team scale A: 180 straight, 210 back 30°, 0 = folded over; low voice → forward, high → back),
   vowel = direction on the circle (8 vowels × 45°; gliding "아~이~" inside one breath: turns along with the pitch → a curve),
   long voice = bounce, loud voice = slight left/right tremble.
   Every (turn, bend) pair is a Cycles render (band5/pose_grid.py); the page blends the two nearest frames.
   Inputs: team recogniser (Seoeun's calibration SVM, sent by Jinhee's bubble_serve.py over WebSocket), browser mic
   (02_formant port + YIN pitch), or a scripted demo. */

const $ = s => document.querySelector(s);
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const QS = new URLSearchParams(location.search);

/* ---- team recogniser (02_formant port, from live_part2.js) ---- */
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

/* ------------------------------------------------------------------ settings */
const S = {
  foldSemis: 10,        // this many semitones BELOW your normal pitch = fully bent forward / folded over (A = 0)
  backSemis: 6,         // this many ABOVE = head thrown back 30° (A = 210)   — low voice bows down, high voice looks up
  gate: .06,            // voice level that counts as voice (0..1)
  loud: .55,            // level that starts the tremble
  longS: 1.0,           // voiced longer than this → bounce
  gapS: .18,            // silence longer than this ends a syllable (the next vowel turns quickly)
  speed: 1.4,           // how fast the doll answers (springs, turns); 1 = calm, 2 = snappy
  homeS: 1.4,           // silence this long → face the audience again, straight
};
// vowel → direction: the full circle split into 8 (45° each), in vowel-chart order going round the mouth
// (아 low → 어 → 오 → 우 back/high → 으 → 이 front/high → 에 → 애 → back to 아). 0° = facing the audience.
// The recognisers (team SVM, 소리짓) give 7 vowels — 에 and 애 come out as 에 — so 애's slot is kept for later.
// change the order with ?vorder=아어오우으이에애
const VORDER = [...(QS.get('vorder') || '아어오우으이에애')].slice(0, 8);
const VDIR = Object.fromEntries(VORDER.map((v, i) => [v, i * 45]));
const HANGUL = ['아', '에', '이', '오', '우', '으', '어', '애'];

/* ------------------------------------------------------------------ input: one feature frame per animation frame */
const IN = { mode: 'none', level: 0, f0: 0, vowel: null, voiced: false, ws: null, wsState: '', wsLast: 0, wsFrame: null, ctx: null, an: null, big: null, buf: null, chunk: null, demoT: 0 };

// YIN pitch on the analyser window
function yin(x, sr) {
  const W = x.length >> 1, tMin = Math.floor(sr / 650), tMax = Math.min(W - 1, Math.floor(sr / 65)), d = new Float32Array(tMax + 1);
  for (let t = tMin; t <= tMax; t++) { let s = 0; for (let i = 0; i < W; i++) { const v = x[i] - x[i + t]; s += v * v; } d[t] = s; }
  let run = 0; for (let t = 1; t < tMin; t++) { let s = 0; for (let i = 0; i < W; i++) { const v = x[i] - x[i + t]; s += v * v; } run += s; }
  let best = -1, bv = 1;
  for (let t = tMin; t <= tMax; t++) { run += d[t]; const c = d[t] * t / (run || 1); if (c < .15) { while (t + 1 <= tMax && d[t + 1] * (t + 1) / (run + d[t + 1]) < c) { t++; run += d[t]; } best = t; bv = c; break; } if (c < bv) { bv = c; best = t; } }
  if (best < 0 || bv > .35) return [0, 0];
  const a = d[best - 1] ?? d[best], b = d[best], c = d[best + 1] ?? d[best], den = a - 2 * b + c, sh = den ? .5 * (a - c) / den : 0;
  return [sr / (best + sh), 1 - bv];
}

async function startMic() {
  stopInput();
  // 48 kHz, like 소리짓 (the hosted recogniser assumes it); some browsers (Firefox) refuse a mic at another rate → fall back to the default
  if (!IN.ctx) { try { IN.ctx = new AudioContext({ sampleRate: 48000 }); } catch (_) { IN.ctx = new AudioContext(); } }
  let ctx = IN.ctx; await ctx.resume();
  const st = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
  IN.stream = st;
  try { IN.src = ctx.createMediaStreamSource(st); }
  catch (_) { try { ctx.close(); } catch (e) { } ctx = IN.ctx = new AudioContext(); await ctx.resume(); IN.src = ctx.createMediaStreamSource(st); }
  IN.an = ctx.createAnalyser(); IN.an.fftSize = 2048; IN.src.connect(IN.an); IN.buf = new Float32Array(2048);
  IN.big = ctx.createAnalyser(); IN.big.fftSize = 16384; IN.src.connect(IN.big); IN.chunk = new Float32Array(16384);
  IN.mode = 'mic'; V.ema.fill(0); V.disp = -1; V.buf = [];
}
// team recogniser over WebSocket. Two kinds of server answer the same way ({vowel, f0, rms, margin, ...} per 10–15 ms hop):
//  · bubble_serve.py on this computer (reads its own mic; ignores what we send)
//  · the hosted recogniser behind a tunnel (needs our mic: raw 48 kHz Float32 PCM, ~20 ms binary frames; ?key= on the URL)
// so the mic is always opened and streamed up; the level meter uses the local mic (no network delay).
async function connectWS(url) {
  await startMic();
  IN.mode = 'ws'; IN.wsUrl = url; IN.wsState = '연결 중…'; IN.wsFrame = null;
  if (!url.includes('key=') && QS.get('key')) url += (url.includes('?') ? '&' : '?') + 'key=' + encodeURIComponent(QS.get('key'));
  try {
    await IN.ctx.audioWorklet.addModule('pcm-up.js');
    IN.up = new AudioWorkletNode(IN.ctx, 'pcm-up', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, channelCountMode: 'explicit' });
    IN.up.port.onmessage = e => { if (IN.ws && IN.ws.readyState === 1) IN.ws.send(e.data.buffer); };
    IN.src.connect(IN.up); const mute = IN.ctx.createGain(); mute.gain.value = 0; IN.up.connect(mute); mute.connect(IN.ctx.destination);
  } catch (e) { console.warn('PCM upstream off:', e); }
  const open = () => {
    if (IN.mode !== 'ws') return;
    let ws; try { ws = new WebSocket(url); } catch (e) { IN.wsState = '주소 오류'; return; }
    IN.ws = ws;
    ws.onopen = () => { IN.wsState = '연결됨'; };
    ws.onmessage = e => {
      let p; try { p = JSON.parse(e.data); } catch (_) { return; }
      if (p.type && p.type !== 'hop') { if (p.type === 'calibrated' && p.ref_f0 > 0) { P.ref = +p.ref_f0; P.refFixed = true; } else if (p.type === 'error') console.warn('[인식 서버]', p.message); return; }
      if (p.error) return; IN.wsFrame = p; IN.wsLast = performance.now();
    };
    ws.onerror = () => { IN.wsState = '연결 실패 — 인식 서버가 켜져 있는지, 주소·열쇠가 맞는지 확인해 주세요'; };
    ws.onclose = () => { IN.ws = null; if (IN.mode === 'ws') { IN.wsState = IN.wsState === '연결됨' ? '끊김 · 다시 연결 중…' : IN.wsState; setTimeout(open, 1500); } };
  };
  open();
}
function startDemo() { stopInput(); IN.mode = 'demo'; IN.demoT = 0; }
function stopInput() {
  IN.mode = 'none'; if (IN.ws) { const w = IN.ws; IN.ws = null; w.onclose = null; w.close(); }
  if (IN.up) { try { IN.up.disconnect(); IN.src && IN.src.disconnect(IN.up); } catch (_) { } IN.up = null; }
  if (IN.stream) { IN.stream.getTracks().forEach(t => t.stop()); IN.stream = null; }
  IN.an = null;
  IN.level = 0; IN.f0 = 0; IN.vowel = null; IN.voiced = false;
}

// scripted demo: [seconds, f0 start, f0 end, level, vowel start, vowel end]  (null vowel = silence)
const DEMO = [
  [1.2, 0, 0, 0, null, null],
  [.55, 200, 200, .45, '어', '어'], [.4, 0, 0, 0, null, null],          // 어!  → 45°
  [.55, 205, 205, .45, '오', '오'], [.4, 0, 0, 0, null, null],          // 오!  → 90°
  [.55, 200, 200, .45, '으', '으'], [.4, 0, 0, 0, null, null],          // 으!  → 180°
  [.55, 205, 205, .45, '아', '아'], [.6, 0, 0, 0, null, null],          // 아!  → 0° (front)
  [.8, 140, 140, .42, '아', '아'], [3.2, 140, 330, .42, '아', '이'], [.9, 0, 0, 0, null, null],   // 아(low, bowed)~~~이~~(high, head back): the curve
  [2.6, 200, 200, .4, '오', '오'], [.7, 0, 0, 0, null, null],           // 오~~~ long: bounce
  [1.6, 210, 215, .9, '에', '에'], [.7, 0, 0, 0, null, null],           // 에! loud: tremble
  [2.2, 220, 420, .5, '이', '이'], [1.6, 0, 0, 0, null, null],          // 이 going high: head thrown back
  [2.4, 170, 105, .4, '우', '우'], [2.2, 0, 0, 0, null, null],          // 우 going very low: folds forward
];
const DEMO_LEN = DEMO.reduce((s, r) => s + r[0], 0);
function demoFrame(t) {
  t %= DEMO_LEN; for (const [d, a, b, l, v0, v1] of DEMO) { if (t < d) { const u = t / d; const v = v0 && v1 && v0 !== v1 ? (u < .5 ? v0 : v1) : v0; return { f0: a ? lerp(a, b, u) * (1 + .004 * Math.sin(t * 31)) : 0, level: l ? l * (1 - Math.exp(-t * 18)) : 0, vowel: v }; } t -= d; }
  return { f0: 0, level: 0, vowel: null };
}

let vowelLast = 0;
function readInput(dt) {
  const now = performance.now();
  if (IN.mode === 'mic' && IN.an) {
    IN.an.getFloatTimeDomainData(IN.buf);
    let s = 0; for (const v of IN.buf) s += v * v; const rms = Math.sqrt(s / IN.buf.length);
    IN.level = clamp(rms * 7); const [f, cl] = IN.level > S.gate * .6 ? yin(IN.buf, IN.ctx.sampleRate) : [0, 0];
    IN.f0 = f; IN.voiced = IN.level > S.gate && f > 0;
    if (now - vowelLast > 50) { vowelLast = now; IN.vowel = micVowel(); }
  } else if (IN.mode === 'ws') {
    let lv = 0; if (IN.an) { IN.an.getFloatTimeDomainData(IN.buf); let s = 0; for (const v of IN.buf) s += v * v; lv = clamp(Math.sqrt(s / IN.buf.length) * 7); }
    const p = IN.wsFrame, stale = now - IN.wsLast > 400;
    IN.level = IN.an ? lv : p && !stale ? clamp((p.rms || 0) * 7) : 0;
    if (!p || stale || p.silence) { IN.f0 = 0; IN.vowel = null; IN.voiced = false; }
    else {
      IN.f0 = p.f0 > 0 ? +p.f0 : 0;
      IN.vowel = HANGUL.includes(p.vowel) && !p.gated ? p.vowel : null;                 // the server's own confidence gate
      IN.voiced = IN.level > S.gate * .5 && (IN.f0 > 0 || !!IN.vowel);
    }
  } else if (IN.mode === 'demo') {
    IN.demoT += dt; const d = demoFrame(IN.demoT); IN.level = d.level; IN.f0 = d.f0; IN.vowel = d.vowel; IN.voiced = d.level > S.gate && d.f0 > 0;
  } else { IN.level *= .9; IN.voiced = false; IN.vowel = null; IN.f0 = 0; }
}
// browser recogniser: team 02_formant port (vtFormants / vtClassify) + the probability EMA with hysteresis
function micVowel() {
  if (!IN.voiced) { V.buf.length = 0; for (let i = 0; i < 7; i++) V.ema[i] *= .55; V.disp = V.disp >= 0 && V.ema[V.disp] < .1 ? -1 : V.disp; return V.disp >= 0 ? HANGUL[V.disp] : null; }
  if (IN.f0 > 50 && IN.f0 < 600) { V.ewm = V.ewm ? .94 * V.ewm + .06 * IN.f0 : IN.f0; V.type = V.ewm < 165 ? 'male' : 'female'; }
  IN.big.getFloatTimeDomainData(IN.chunk);
  const chunk = Array.from(IN.chunk.subarray(IN.chunk.length - Math.round(VT.CHUNK * IN.ctx.sampleRate)));
  const fm = vtFormants(chunk, IN.ctx.sampleRate, V.type); let raw = -1, conf = 0;
  if (fm) {
    V.buf.push([fm.f1, fm.f2, fm.f3]); if (V.buf.length > 3) V.buf.shift();
    const med = k => { const a = V.buf.map(b => b[k]).filter(x => x).sort((p, q) => p - q); return a.length ? a[a.length >> 1] : null; };
    [raw, conf] = vtClassify(med(0), med(1), med(2), V.type);
    if (V.cal) vtCalFeed(fm);
  }
  if (raw >= 0 && conf > .15) for (let i = 0; i < 7; i++) V.ema[i] = .45 * V.ema[i] + .55 * (i === raw ? conf : (1 - conf) / 6);
  else for (let i = 0; i < 7; i++) V.ema[i] *= .78;
  let bi = 0; for (let i = 1; i < 7; i++) if (V.ema[i] > V.ema[bi]) bi = i;
  const be = V.ema[bi];
  if (V.disp < 0) { if (be >= .15) V.disp = bi; } else if (bi === V.disp) { if (be < .10) V.disp = -1; }
  else if (be >= .35 && be > V.ema[V.disp] * 1.25) V.disp = bi; else if (be < .10) V.disp = -1;
  return V.disp >= 0 ? HANGUL[V.disp] : null;
}

/* ------------------------------------------------------------------ the performer (one brain, both dolls follow it) */
const P = {
  state: 'back', t: 0, yaw: 180, A: 180, vA: 0, vY: 0, yawTarget: 180, ATarget: 180,
  spin: null, ref: 0, voicedT: 0, silentT: 9, lastVowel: null, bounce: 0, trem: 0, seq: null,
};
// timed moves for start / end: list of [seconds, yaw from, yaw to, A from, A to]
function runSeq(steps, done) { P.seq = { steps, i: 0, t: 0, done }; }
function doStart() {
  if (P.state !== 'back') return;
  P.state = 'opening';
  runSeq([[.3, 180, 180, 180, 180], [1.5, 180, 360, 180, 180], [.25, 0, 0, 180, 180], [.75, 0, 0, 180, 120], [.35, 0, 0, 120, 120], [.8, 0, 0, 120, 180]],
    () => { P.state = 'perform'; P.yaw = 0; P.yawTarget = 0; P.A = 180; P.ATarget = 180; P.silentT = 9; if (IN.mode === 'demo') IN.demoT = 0; });
}
function doEnd() {
  if (P.state !== 'perform') return;
  P.state = 'closing'; P.spin = null;
  const y = ((P.yaw % 360) + 540) % 360 - 180;           // nearest way back to facing front
  runSeq([[.9, y, 0, P.A, 180], [.3, 0, 0, 180, 180], [.75, 0, 0, 180, 120], [.35, 0, 0, 120, 120], [.8, 0, 0, 120, 180], [.25, 0, 0, 180, 180], [1.5, 0, 180, 180, 180]],
    () => { P.state = 'back'; P.yaw = 180; P.A = 180; P.bounce = 0; P.trem = 0; });
}
const ease = t => t * t * (3 - 2 * t);
function spring(x, v, target, w, dt) { const a = w * w * (target - x) - 2 * w * v; v += a * dt; return [x + v * dt, v]; }   // critically damped

function pitchToA(f0) {
  const st = 12 * Math.log2(f0 / P.ref);
  if (st >= 0) return 180 + 30 * clamp(st / S.backSemis);          // higher → head back, up to 210
  return 180 - 180 * clamp(-st / S.foldSemis);                       // lower → bends forward, down to 0
}

function performStep(dt) {
  if (P.seq) {                                            // scripted opening / closing
    const q = P.seq, s = q.steps[q.i]; q.t += dt; const u = ease(clamp(q.t / s[0]));
    P.yaw = lerp(s[1], s[2], u); P.A = lerp(s[3], s[4], u); P.bounce *= .9; P.trem *= .9;
    if (q.t >= s[0]) { q.i++; q.t = 0; if (q.i >= q.steps.length) { P.seq = null; q.done(); } }
    return;
  }
  if (P.state !== 'perform') return;
  const v = IN.voiced;
  // your normal pitch: learnt slowly from ordinary speech only (high/low excursions must not drag it); the server's calibration wins
  if (v && IN.f0 > 0 && !P.refFixed) { const st = P.ref ? 12 * Math.log2(IN.f0 / P.ref) : 0; if (!P.ref) P.ref = IN.f0; else if (Math.abs(st) < 3.5) P.ref *= 2 ** (st / 12 * (1 - Math.exp(-dt / 5))); }
  if (v) {
    const onset = P.silentT > S.gapS;
    P.voicedT = onset ? 0 : P.voicedT + dt; P.silentT = 0;
    const vw = IN.vowel;
    if (vw) {
      const dir = VDIR[vw];
      // the vowel's own direction on the circle, reached the short way round
      const to = Math.round((P.yaw - dir) / 360) * 360 + dir;
      if (onset || !P.lastVowel) {                                                    // a new syllable: a quick, clean turn to its direction
        if (Math.abs(to - P.yaw) > 1) { P.spin = { from: P.yaw, to, t: 0, d: (.25 + .6 * Math.abs(to - P.yaw) / 180) / S.speed }; }
        P.yawTarget = to;
      } else if (vw !== P.lastVowel && !P.spin) {                                    // gliding to another vowel inside one breath: slow, follows the pitch → a curve
        P.yawTarget = to;
      }
      P.lastVowel = vw;
    }
    if (IN.f0 > 0 && P.ref) P.ATarget = pitchToA(IN.f0);
  } else {
    P.silentT += dt;
    if (P.silentT > S.gapS) P.lastVowel = null;
    if (P.silentT > S.homeS) { P.ATarget = 180; if (!P.spin) P.yawTarget = Math.round(P.yaw / 360) * 360; }
    else if (P.silentT > .35) P.ATarget = lerp(P.ATarget, 180, 1 - Math.exp(-dt * 1.2));
  }
  // turn: spin animation, else a spring (slow enough that a glide draws a curve together with the bend)
  if (P.spin) { const s = P.spin; s.t += dt; const u = clamp(s.t / s.d); const e = u * u * u * (u * (6 * u - 15) + 10); P.yaw = lerp(s.from, s.to, e); P.vY = 0; if (u >= 1) { P.spin = null; P.yaw = s.to; } }
  else [P.yaw, P.vY] = spring(P.yaw, P.vY, P.yawTarget, 2.4 * S.speed, dt);   // ~1.5 s: spread over the glide, so turn + bend draw one curve
  [P.A, P.vA] = spring(P.A, P.vA, P.ATarget, 6.5 * S.speed, dt); P.A = clamp(P.A, 0, 210);
  // long voice → bounce, loud voice → tremble
  P.bounce = lerp(P.bounce, v && P.voicedT > S.longS ? 1 : 0, 1 - Math.exp(-dt * (v ? 4 : 6)));
  P.trem = lerp(P.trem, v && IN.level > S.loud ? clamp((IN.level - S.loud) / (1 - S.loud) * 1.6 + .35) : 0, 1 - Math.exp(-dt * 10));
}

/* ------------------------------------------------------------------ stage */
const ACT = ['yellow', 'pink'], STILL = ['green', 'beige', 'teal'];
const D = {};                                              // per performing doll: grid meta, image cache, two <img>, box
let T0 = performance.now();
function frameKey(y, a) { return String(y).padStart(3, '0') + '_' + String(a).padStart(3, '0'); }
function place(el, b) { Object.assign(el.style, { left: b.x / 20 + '%', top: b.y / 10.3 + '%', width: b.w / 20 + '%', height: b.h / 10.3 + '%' }); }
function pick(d, yaw, A) {
  const g = d.g, ys = g.ystep, levels = g.levels, n = g.yaws.length;
  const fy = (((yaw % 360) + 360) % 360) / ys, iy0 = Math.floor(fy), uy = fy - iy0;
  let ia = 0; while (ia < levels.length - 2 && levels[ia + 1] <= A) ia++;
  const ua = clamp((A - levels[ia]) / (levels[ia + 1] - levels[ia]));
  const Y = i => g.yaws[((i % n) + n) % n];
  // blend along the axis that is further from a rendered frame; snap the other
  if (Math.min(uy, 1 - uy) >= Math.min(ua, 1 - ua)) { const a = levels[ua < .5 ? ia : ia + 1]; return [frameKey(Y(iy0), a), frameKey(Y(iy0 + 1), a), uy]; }
  const y = Y(uy < .5 ? iy0 : iy0 + 1); return [frameKey(y, levels[ia]), frameKey(y, levels[ia + 1]), ua];
}
function nearestLoaded(d, k) {
  if (d.img[k]?.ok) return k;
  const [y, a] = k.split('_').map(Number); let best = null, bd = 1e9;
  for (const kk in d.img) if (d.img[kk].ok) { const [yy, aa] = kk.split('_').map(Number); const dy = Math.min(Math.abs(yy - y), 360 - Math.abs(yy - y)), dd = dy * dy + (aa - a) ** 2 * 2; if (dd < bd) { bd = dd; best = kk; } }
  return best;
}
// decoded frames: a small LRU per doll (full-size frames are ~4 MB decoded); anything not decoded yet is fetched from the HTTP cache
const LRU = 48;
function getDec(d, k) {
  if (!k) return null;
  let e = d.lru.get(k);
  if (e) { d.lru.delete(k); d.lru.set(k, e); return e.complete && e.naturalWidth ? e : null; }
  if (!d.img[k]?.ok) return null;
  e = new Image(); e.src = d.img[k].src; if (e.decode) e.decode().catch(() => { });
  d.lru.set(k, e); if (d.lru.size > LRU) d.lru.delete(d.lru.keys().next().value);
  return null;
}
function fitCanvas(d) {
  const r = d.box.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1), w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (d.cv.width !== w || d.cv.height !== h) { d.cv.width = w; d.cv.height = h; d.drawn = ''; }
}
function drawDoll(d, t) {
  let [k1, k2, u] = pick(d, P.yaw, P.A);
  const a0 = nearestLoaded(d, k1), b0 = nearestLoaded(d, k2); if (!a0) return;
  let A = getDec(d, a0), B = b0 && b0 !== a0 ? getDec(d, b0) : null;
  // neighbours of where we are, so the next frames are decoded before they are needed
  const [y, aa] = a0.split('_').map(Number), g = d.g;
  for (const [dy, da] of [[1, 0], [-1, 0], [0, 1], [0, -1], [2, 0], [-2, 0]]) {
    const yy = ((y + dy * g.ystep) % 360 + 360) % 360, ai = g.levels.indexOf(aa) + da; if (ai >= 0 && ai < g.levels.length) getDec(d, frameKey(yy, g.levels[ai]));
  }
  // …and where the doll is heading (end of a turn, the bend it springs to, halfway), so a fast move never waits for decoding
  const goY = P.spin ? P.spin.to : P.yawTarget;
  for (const f of [1, .5]) { const [p1, p2] = pick(d, lerp(P.yaw, goY, f), lerp(P.A, P.ATarget, f)); getDec(d, nearestLoaded(d, p1)); getDec(d, nearestLoaded(d, p2)); }
  if (!A) { A = d.lastA; u = 0; B = null; } if (!A) return;      // keep the last picture until the new one is decoded
  if (!B) u = 0;
  const sig = A.src + '|' + (B ? B.src : '') + '|' + u.toFixed(2);
  if (sig !== d.drawn) {
    fitCanvas(d); const c = d.cx, W = d.cv.width, H = d.cv.height;
    c.clearRect(0, 0, W, H); c.globalAlpha = 1; c.drawImage(A, 0, 0, W, H);
    if (B && u > .01) { c.globalAlpha = u; c.drawImage(B, 0, 0, W, H); c.globalAlpha = 1; }
    d.drawn = sig; d.lastA = u > .5 && B ? B : A;
  }
  // bounce (up, with a little squash on landing) and tremble (rock about the feet)
  const ph = (t * 2.4) % 1, hop = Math.sin(Math.PI * ph), up = P.bounce * 26 * hop, sq = P.bounce * (ph < .12 || ph > .88 ? .05 : 0);
  const rock = P.trem * 3.2 * Math.sin(t * 2 * Math.PI * 8.5) + P.trem * 1.2 * Math.sin(t * 2 * Math.PI * 13.1);
  d.box.style.transform = `translateY(${(-up / d.g.h * 100).toFixed(2)}%) rotate(${rock.toFixed(2)}deg) scale(${(1 + sq * .6).toFixed(3)},${(1 - sq).toFixed(3)})`;
}
async function loadStage() {
  const getJSON = async u => { const r = await fetch(u, { cache: 'no-store' }); return r.ok ? r.json() : null; };
  const stage = $('#dolls');
  for (const id of STILL) {                                // the rest of the band stands still
    const r = await getJSON(`anim/${id}/rest.json`); if (!r) continue;
    const box = document.createElement('div'); box.className = 'doll still'; box.innerHTML = `<img alt="" src="anim/${id}/rest.webp">`; place(box, r); stage.appendChild(box);
  }
  if (window.VT_3D) {                                      // real-time 3D page: rt3d.js draws the two performers
    $('#loading').textContent = '3D 인형 준비 중…';
    try { await window.VT_3D(); $('#loading').textContent = ''; $('#startBtn').disabled = false; }
    catch (e) { console.error(e); $('#loading').innerHTML = '이 기기에서 3D를 열 수 없어요 — <a href="perform.html" style="color:#ffd35c">그림 버전으로 보기</a>'; }
    return;
  }
  const order = [];
  // phones / small screens get the light set (≈ half the pixels each way)
  const GD = QS.get('hq') === '1' ? 'grid' : QS.get('hq') === '0' || Math.min(screen.width, screen.height) * (devicePixelRatio || 1) < 900 || innerWidth < 700 ? 'grid_s' : 'grid';
  for (const id of ACT) {
    const g = await getJSON(`${GD}/${id}/grid.json`); if (!g) { $('#loading').textContent = `${id} 포즈 그림이 아직 없어요`; continue; }
    const box = document.createElement('div'); box.className = 'doll act'; box.innerHTML = `<canvas aria-label="${id === 'yellow' ? '노랑' : '분홍'} 인형"></canvas>`; place(box, g); stage.appendChild(box);
    box.style.transformOrigin = `${(g.foot_x ?? .5) * 100}% ${(g.foot_y ?? .92) * 100}%`;
    const cv = box.firstChild, d = D[id] = { id, g, box, cv, cx: cv.getContext('2d'), img: {}, lru: new Map(), drawn: '', lastA: null };
    const miss = new Set((g.missing || []).map(([y, a]) => frameKey(y, a)));
    for (const y of g.yaws) for (const a of g.levels) { const k = frameKey(y, a); if (!miss.has(k)) d.img[k] = { src: `${GD}/${id}/${k}.webp`, ok: false }; }
    // load order: back pose → standing turn (for the opening) → facing front, every bend (bow, pitch) → a coarse grid → the rest
    const pri = k => { const [y, a] = k.split('_').map(Number); return y === 180 && a === 180 ? 0 : a === 180 ? 1 : y === 0 ? 2 : (y % 45 === 0 && a % 30 === 0) ? 3 : (y % 45 === 0 || a % 30 === 0) ? 4 : 5; };
    for (const k of Object.keys(d.img)) { d.img[k].pri = pri(k); order.push([d, k]); }
  }
  order.sort((p, q) => p[0].img[p[1]].pri - q[0].img[q[1]].pri);
  // the start button waits for what the opening and the first notes need (pri ≤ 2); the rest keeps loading behind
  const total = order.length; let done = 0, need = order.filter(([d, k]) => d.img[k].pri <= 2).length;
  const ready = () => need <= 0;
  await new Promise(res => {
    let i = 0, running = 0;
    const next = () => {
      while (running < 6 && i < order.length) {
        const [d, k] = order[i++]; running++;
        const im = new Image(); im.onload = im.onerror = () => { d.img[k].ok = im.naturalWidth > 0; running--; done++; if (d.img[k].pri <= 2) need--; $('#loading').textContent = done < total ? `포즈 그림 불러오는 중 ${Math.round(100 * done / total)}%` : ''; if (ready()) { $('#startBtn').disabled = false; res(); } next(); };
        im.src = d.img[k].src;
      }
      if (!order.length) res();
    };
    next();
  });
}

/* ------------------------------------------------------------------ UI */
function hud() {
  const names = { back: '뒤돌아 대기', opening: '앞으로 돌아 인사', perform: '공연 중', closing: '인사하고 뒤돌기' };
  $('#state').textContent = names[P.state];
  $('#vowel').textContent = IN.vowel || '–';
  $('#pitch').textContent = IN.f0 ? `${IN.f0 | 0} Hz` + (P.ref ? ` (${(12 * Math.log2(IN.f0 / P.ref)).toFixed(1)}반음)` : '') : '–';
  $('#bend').textContent = `${Math.round(P.A)}°`; $('#turn').textContent = `${Math.round((((P.yaw % 360) + 540) % 360) - 180)}°`;
  $('#lvl').style.width = (IN.level * 100).toFixed(0) + '%'; $('#lvl').classList.toggle('loud', IN.level > S.loud);
  const dial = $('#dial');
  if (dial) {
    if (!dial.childElementCount) dial.innerHTML = VORDER.map((v, i) => `<span data-v="${v}" style="--a:${i * 45}deg"><b>${v}</b><i>${i * 45}°</i></span>`).join('') + '<em id="dialHand"></em>';
    for (const s of dial.children) if (s.dataset.v) s.classList.toggle('on', s.dataset.v === IN.vowel);
    $('#dialHand').style.transform = `rotate(${(((P.yaw % 360) + 360) % 360).toFixed(1)}deg)`;
  }
  $('#tags').innerHTML = [P.bounce > .3 ? '<span>바운스</span>' : '', P.trem > .3 ? '<span>떨림</span>' : '', P.spin ? '<span>회전</span>' : ''].join('');
  $('#src').textContent = IN.mode === 'ws' ? `팀 인식기 · ${IN.wsState}` : IN.mode === 'mic' ? '브라우저 마이크' : IN.mode === 'demo' ? '데모' : '입력 꺼짐';
  $('#startBtn').hidden = P.state !== 'back'; $('#endBtn').hidden = P.state !== 'perform';
}
function vtCalShow(done) {
  const el = $('#vtCal'); if (!el) return;
  if (IN.mode !== 'mic') { el.innerHTML = ''; return; }
  if (done) { el.innerHTML = '내 목소리에 맞췄어요 <button id="vtCalReset">처음 값으로</button>'; $('#vtCalReset').onclick = () => { V.user = null; vtCalShow(); }; return; }
  if (!V.cal) { el.innerHTML = `<button id="vtCalGo">내 목소리에 맞추기</button> <small>${V.user ? '맞춘 값 사용 중' : '모음 7개를 2초씩 길게'}</small>`; $('#vtCalGo').onclick = vtCalStart; return; }
  const c = V.cal; el.innerHTML = `<b>"${VT.HANGUL[c.i]}~"</b> 길게 (${c.i + 1}/7 · ${Math.min(8, c.buf[c.i].length)}/8) <small>${c.msg}</small> <button id="vtCalStop">그만</button>`;
  $('#vtCalStop').onclick = () => { V.cal = null; vtCalShow(); };
}
function bindUI() {
  $('#startBtn').onclick = () => { if (IN.mode === 'none') useSource($('#srcSel').value); doStart(); };
  $('#endBtn').onclick = doEnd;
  // space bar: start / end (handy while performing), not while typing in a field
  addEventListener('keydown', e => {
    if (e.code !== 'Space' || /INPUT|SELECT|TEXTAREA|BUTTON/.test(document.activeElement?.tagName || '')) return;
    e.preventDefault(); if (P.state === 'back' && !$('#startBtn').disabled) $('#startBtn').click(); else if (P.state === 'perform') doEnd();
  });
  $('#srcSel').value = QS.get('ws') ? 'ws' : 'mic';
  $('#wsUrl').value = QS.get('ws') || 'ws://localhost:8765';
  $('#srcSel').onchange = () => { $('#wsRow').hidden = $('#srcSel').value !== 'ws'; if (IN.mode !== 'none') useSource($('#srcSel').value); };
  $('#wsRow').hidden = $('#srcSel').value !== 'ws';
  $('#wsGo').onclick = () => useSource('ws');
  for (const [id, key, f] of [['sFlip', 'foldSemis', v => v + '반음'], ['sGate', 'gate', v => v], ['sLoud', 'loud', v => v], ['sSpeed', 'speed', v => v + '배']]) {
    const el = $('#' + id), out = el.nextElementSibling; el.value = S[key]; out.textContent = f(S[key]);
    el.oninput = () => { S[key] = +el.value; out.textContent = f(S[key]); };
  }
}
async function useSource(m) {
  try {
    if (m === 'ws') await connectWS($('#wsUrl').value.trim());
    else if (m === 'mic') await startMic();
    else if (m === 'demo') startDemo();
  } catch (e) { $('#loading').textContent = '마이크를 쓸 수 없어요: ' + e.message; stopInput(); }
  vtCalShow();
}

let last = performance.now();
function frame(now) {
  // keep real time even when frames are slow (busy or background tab): step in ≤ 50 ms pieces, up to 1 s at once
  let rest = Math.min(1, (now - last) / 1000); last = now;
  readInput(rest);                                          // the sound is read once per frame
  while (rest > 1e-4) { const dt = Math.min(.05, rest); rest -= dt; performStep(dt); }
  const t = (now - T0) / 1000; for (const id in D) drawDoll(D[id], t);
  hud(); if (V.cal) vtCalShow();
  requestAnimationFrame(frame);
}
bindUI(); loadStage(); requestAnimationFrame(frame);
window.__perf = { P, IN, S, D, doStart, doEnd, useSource };
