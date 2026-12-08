// drum2score web — ブラウザだけでドラム音源を譜面にする
// 音声処理・推論・譜面化をすべてクライアント側で実行（サーバー不要）

const SR = 44100, FPS = 100, HOP = 441, NFFT = 2048;
const LABELS = [35, 38, 47, 42, 49];
// AIモデルの出力チャンネル → 大分類(lab) と 譜面上の楽器(note)
const CHANNELS = [
  { lab: 35, note: 35, thr: 0.22 }, { lab: 38, note: 38, thr: 0.24 }, { lab: 47, note: 50, thr: 0.32 },
  { lab: 42, note: 42, thr: 0.22 }, { lab: 42, note: 46, thr: 0.15 }, { lab: 49, note: 51, thr: 0.22 }, { lab: 49, note: 49, thr: 0.30 },
];
const NCH = CHANNELS.length;
const MERGE = { w: { 46: 2.5, 49: 1.6 }, hhRide: 0.5 };  // MDB Drums で調整
// 譜面上の楽器（GM番号）→ 表示位置・符頭・声部
const CLASSES = {
  35: { name: "Kick",       step: "F", oct: 4, head: null,       voice: 2 },
  38: { name: "Snare",      step: "C", oct: 5, head: null,       voice: 1 },
  50: { name: "High Tom",   step: "E", oct: 5, head: null,       voice: 1 },
  47: { name: "Mid Tom",    step: "D", oct: 5, head: null,       voice: 1 },
  43: { name: "Floor Tom",  step: "A", oct: 4, head: null,       voice: 1 },
  42: { name: "Hi-Hat",     step: "G", oct: 5, head: "x",        voice: 1 },
  46: { name: "Open Hi-Hat",step: "G", oct: 5, head: "circle-x", voice: 1 },
  51: { name: "Ride",       step: "F", oct: 5, head: "x",        voice: 1 },
  49: { name: "Crash",      step: "A", oct: 5, head: "x",        voice: 1 },
};
// パーツ細分類（オープンHH / クラッシュ / ゴースト）のロジスティック回帰。MDB Drums で学習
const SUBCLS = {"ohh":{"mu":[-0.424059,0.640425,0.901458,1.10981,-0.774768,0.574074,0.58008,0.754061,-1.2065,0.585682,0.578821,0.780478,-1.52049,0.587143,0.450975,0.585004,-1.83321,0.505978,0.3004,0.402844,30.1708,18.6971,39.9475,38.3574,38.3574,7.71211,30.9427,26.7659,1.09989,0.495841,3.52246,3.38083,3.38083,2.0421,2.5951,2.69307,0.707934,0.383404,1.41624],"sd":[0.99925,0.202437,1.4235,1.52373,0.767735,0.244542,0.41036,0.722721,0.862085,0.252532,0.471994,0.818165,0.658961,0.230348,0.280315,0.484977,0.730188,0.238708,0.255817,0.349177,5.95646,3.0688,21.572,44.0011,44.0011,3.69841,46.9316,26.6175,0.671946,0.288696,1.82581,0.665802,0.665802,0.546156,1.57768,1.43047,0.239863,0.198319,0.448347],"w":[0.335559,0.355536,-0.18789,0.770055,1.48703,0.617563,0.362857,-0.0739465,-1.92337,0.895501,-0.900755,-0.593765,0.424173,-0.707905,0.277958,0.215724,1.42973,1.00172,1.62316,0.169389,0.432849,-0.725436,-2.78817,-0.176582,-0.637087,-0.890709,-0.32307,-0.967292,-0.314873,1.41528,-1.95755,0.0323294,2.02849,1.18154,0.32966,1.00971,0.665683,-0.290247,0.696891],"b":-3.44151,"th":0.8},"crash":{"mu":[-0.352108,0.703276,0.636154,0.721959,-0.910472,0.734453,0.671925,0.749982,-1.15859,0.813277,0.743226,0.778536,-1.43172,0.695887,0.589431,0.624523,-2.293,0.549325,0.395138,0.458087,29.1548,17.9351,35.4284,53.1022,53.1022,5.34033,78.1387,28.942,1.04896,0.490884,2.4544,3.68438,3.68438,1.78276,3.06571,2.74014,0.699638,0.379752,1.17022],"sd":[0.693593,0.168673,0.290177,0.481784,0.717601,0.161742,0.236288,0.4031,0.559213,0.161305,0.209974,0.311462,0.418944,0.246708,0.335156,0.359256,0.664994,0.233785,0.351219,0.39469,5.83336,2.57602,16.4627,63.4868,63.4868,2.02966,95.3932,32.1171,0.408167,0.290123,1.15178,0.656467,0.656467,0.383907,2.08094,1.39476,0.184548,0.200065,0.396435],"w":[-0.34058,-0.207863,0.576631,0.0416386,-0.945511,0.591546,-0.438545,-0.277191,1.10417,0.175058,-0.014418,-0.184571,0.792415,-0.632897,1.85896,0.6595,0.267234,0.470798,1.26008,-0.104259,-0.804287,-0.0282488,-0.520193,0.807403,0.745774,0.431088,0.473868,0.708077,0.146217,0.315628,0.342775,-0.398339,-0.262986,-1.03661,-1.2864,0.0402109,1.19257,-0.385476,-0.19069],"b":-2.74398,"th":0.9},"ghost":{"mu":[0.0279625,0.613762,0.518963,0.502301,-0.465897,0.678194,0.5382,0.485446,-0.89392,0.786035,0.600654,0.526506,-1.41495,0.846573,0.628646,0.528472,-2.43766,0.803801,0.755197,0.705232,26.6137,18.4251,47.089,71.436,71.436,3.7867,53.3285,0.0,1.00097,0.493629,1.64203,3.99295,3.99295,1.44892,3.51405,0.0,0.684117,0.381865,0.944415],"sd":[0.392415,0.17414,0.250373,0.293158,0.610052,0.163141,0.268986,0.354298,0.586087,0.191247,0.301153,0.398007,0.574863,0.261362,0.376615,0.461981,0.91502,0.407723,0.844896,0.879374,3.09064,1.77125,18.6161,58.1908,58.1908,2.40704,62.8767,1e-06,0.286709,0.288698,0.620813,0.786786,0.786786,0.484798,1.04029,1e-06,0.13657,0.198631,0.232325],"w":[-1.03831,0.118393,-0.534341,0.0392301,0.904187,-0.0571832,0.0403914,0.589279,3.1797,0.834102,0.622065,-0.292042,0.115915,-0.337403,-0.953419,0.941945,-1.96196,-0.0635729,0.384531,-0.533561,-0.306395,-0.652807,-2.68133,-0.264858,0.141035,0.239421,-0.681811,0.0,-0.422637,-0.400332,1.58114,0.508379,0.184027,0.493631,0.987229,0.0,-1.09301,0.210456,-0.528485],"b":-3.50008,"th":0.55}};

const $ = (id) => document.getElementById(id);
const state = { act: null, nFrames: 0, energy: null, title: "", period: null, xml: null, midiEvents: null };
let sessions = null, filterbank = null, osmd = null;  // 2つのモデル（学習の乱数違い）の平均で推論

function status(msg) { $("status").textContent = msg; }
const tick = () => new Promise((r) => setTimeout(r, 0));

// ---------- 1. 音声の読み込み（44.1kHz モノラル） ----------
async function decode(file) {
  const buf = await file.arrayBuffer();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const audio = await ctx.decodeAudioData(buf);
  ctx.close();
  const len = Math.ceil(audio.duration * SR);
  const off = new OfflineAudioContext(1, len, SR);
  const src = off.createBufferSource();
  src.buffer = audio; src.connect(off.destination); src.start();
  const out = await off.startRendering();
  return out.getChannelData(0);
}

// ---------- 2. スペクトログラム（ADTOFと同じ前処理） ----------
function fftMag(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}

async function spectrogram(y) {
  const nb = filterbank.n_bins, rows = filterbank.rows;
  const T = 1 + Math.floor(y.length / HOP);
  const win = new Float32Array(NFFT);
  for (let n = 0; n < NFFT; n++) win[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (NFFT - 1));
  const spec = new Float32Array(T * nb), energy = new Float32Array(T);
  const re = new Float64Array(NFFT), im = new Float64Array(NFFT), mag = new Float64Array(NFFT / 2);
  for (let t = 0; t < T; t++) {
    const start = t * HOP - NFFT / 2;
    for (let n = 0; n < NFFT; n++) {
      const i = start + n;
      re[n] = i >= 0 && i < y.length ? y[i] * win[n] : 0; im[n] = 0;
    }
    fftMag(re, im);
    for (let k = 0; k < NFFT / 2; k++) mag[k] = Math.hypot(re[k], im[k]);
    for (let b = 0; b < nb; b++) {
      const [s, w] = rows[b]; let acc = 0;
      for (let k = 0; k < w.length; k++) acc += w[k] * mag[s + k];
      spec[t * nb + b] = Math.log10(1 + acc); energy[t] += spec[t * nb + b];
    }
    if (t % 2000 === 0) { status(`音を解析中… ${Math.round((t / T) * 100)}%`); await tick(); }
  }
  return { spec, T, nb, energy };
}

// ---------- 3. AI推論（長い曲は分割して処理） ----------
async function infer({ spec, T, nb }) {
  const CH = 3000, OV = 200;
  const act = new Float32Array(T * NCH);
  for (let s = 0; s < T; s += CH) {
    const a = Math.max(0, s - OV), b = Math.min(T, s + CH + OV);
    const input = new ort.Tensor("float32", spec.subarray(a * nb, b * nb), [1, b - a, nb, 1]);
    const outs = [];
    for (const ss of sessions) outs.push((await ss.run({ spec: input })).act.data);
    for (let t = s; t < Math.min(T, s + CH); t++) for (let c = 0; c < NCH; c++) {
      let v = 0; for (const o of outs) v += o[(t - a) * NCH + c]; act[t * NCH + c] = v / outs.length;
    }
    status(`AIで打点を検出中… ${Math.round((Math.min(T, s + CH) / T) * 100)}%`); await tick();
  }
  return act;
}

// ---------- 4. ピーク検出（madmom NotePeakPicking 相当） ----------
function pickPeaks(x, thr) {
  const n = x.length, preAvg = 10, postAvg = 1, preMax = 2, postMax = 1, comb = 2;
  const proc = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let k = i - preAvg; k <= i + postAvg; k++) s += x[Math.min(n - 1, Math.max(0, k))];
    proc[i] = Math.max(0, x[i] - s / (preAvg + 1 + postAvg));
  }
  const peaks = [];
  for (let i = 0; i < n; i++) {
    if (proc[i] < thr) continue;
    let m = -1;
    for (let k = i - preMax; k <= i + postMax; k++) m = Math.max(m, proc[Math.min(n - 1, Math.max(0, k))]);
    if (proc[i] >= m) peaks.push(i);
  }
  const kept = []; let g = [];
  for (const p of peaks) {
    if (g.length && p - g[g.length - 1] > comb) { kept.push(g.reduce((a, b) => (proc[b] > proc[a] ? b : a))); g = []; }
    g.push(p);
  }
  if (g.length) kept.push(g.reduce((a, b) => (proc[b] > proc[a] ? b : a)));
  return kept.map((i) => i / FPS);
}

function detectHits(sens) {
  const cand = [];
  CHANNELS.forEach((ch, c) => {
    const x = new Float32Array(state.nFrames);
    for (let t = 0; t < state.nFrames; t++) x[t] = state.act[t * NCH + c];
    for (const t of pickPeaks(x, Math.min(0.95, ch.thr / sens))) {
      const f = Math.round(t * FPS);
      let e = 0;
      for (let k = f; k <= Math.min(state.nFrames - 1, f + 3); k++) e = Math.max(e, state.energy[k]);
      cand.push({ t, lab: ch.lab, note: ch.note, e, ghost: false, a: x[f] });
    }
  });
  cand.sort((p, q) => p.t - q.t);
  // 同じ大分類（HH同士・シンバル同士）が同時に出たら、重み付きで強い方を残す
  const W = (h) => h.a * (MERGE.w[h.note] || 1);
  let hits = [];
  for (const h of cand) {
    const dup = hits.find((o) => o.lab === h.lab && Math.abs(o.t - h.t) <= 0.03);
    if (!dup) hits.push(h); else if (W(h) > W(dup)) Object.assign(dup, h);
  }
  // ハイハットとライドが同時に出て、片方が明らかに弱いときは弱い方を消す（取り違えノイズ対策）
  if (MERGE.hhRide > 0) {
    const drop = new Set();
    for (const h of hits) if (h.note === 51) for (const o of hits) if ((o.note === 42 || o.note === 46) && Math.abs(o.t - h.t) <= 0.03) {
      if (h.a < o.a * MERGE.hhRide) drop.add(h); else if (o.a < h.a * MERGE.hhRide) drop.add(o);
    }
    hits = hits.filter((h) => !drop.has(h));
  }
  hits.sort((a, b) => a.t - b.t);
  subclassify(hits);
  return hits.sort((a, b) => a.t - b.t);
}

function estimateTempo(hits) {
  if (hits.length < 4) return 0.5;
  const n = Math.ceil(hits[hits.length - 1].t * FPS) + 2;
  const mk = (f) => { const x = new Float32Array(n); hits.filter(f).forEach((h) => (x[Math.round(h.t * FPS)] += 1)); return x; };
  const all = mk(() => true), strong = mk((h) => h.lab === 35 || h.lab === 38), snare = mk((h) => h.lab === 38 && !h.ghost);
  const acCache = new Map();
  const ac = (x, key, L) => { // 自己相関（小数ラグは線形補間、±1フレームの揺れを許容）
    const k = key + ":" + L.toFixed(2);
    if (acCache.has(k)) return acCache.get(k);
    const l0 = Math.floor(L), fr = L - l0; let v = 0;
    for (let i = 0; i + l0 + 2 < n; i++) {
      if (!x[i]) continue;
      const g = (j) => x[i + j] + 0.5 * (x[i + j - 1] + x[i + j + 1]);
      v += x[i] * ((1 - fr) * g(l0) + fr * g(l0 + 1));
    }
    acCache.set(k, v); return v;
  };
  const norm = (x, key) => ac(x, key, 0.0001) || 1;
  let best = { v: -Infinity, L: 50 };
  for (let L = 30; L <= 100; L += 0.5) {
    const bpm = (60 * FPS) / L;
    // 拍・16分の周期性＋「スネアが2拍おき」「キック/スネアが拍頭」を重視して3連解釈との取り違えを防ぐ
    let v = ac(all, "a", L) / norm(all, "a") + 0.5 * ac(all, "a", L / 4) / norm(all, "a")
      + ac(strong, "s", L) / norm(strong, "s") + ac(strong, "s", 2 * L) / norm(strong, "s")
      + 0 * ac(snare, "n", 2 * L) / norm(snare, "n");
    v *= Math.exp(-0.5 * (Math.log2(bpm / 130) / 1.0) ** 2);
    if (v > best.v) best = { v, L };
  }
  return best.L / FPS;
}


// ---------- 4b. パーツの細分類 ----------
const BANDS = [[0, 20], [20, 40], [40, 55], [55, 70], [70, 84]];
function spectralFeatures(f, e) {
  const S = state.spec, nb = 84, T = state.nFrames;
  const rowsMean = (a, b, lo, hi) => { // フレーム[a,b) × 帯域[lo,hi) の平均
    a = Math.max(0, Math.min(T - 1, a)); b = Math.max(1, Math.min(T, b));
    if (b <= a) return null; let s = 0;
    for (let t = a; t < b; t++) for (let k = lo; k < hi; k++) s += S[t * nb + k];
    return s / ((b - a) * (hi - lo));
  };
  const on = new Float32Array(nb);
  { const a = Math.max(0, Math.min(T - 1, f)), b = Math.max(1, Math.min(T, f + 3));
    for (let k = 0; k < nb; k++) { let m = -Infinity; for (let t = a; t < b; t++) m = Math.max(m, S[t * nb + k]); on[k] = m + 1e-3; } }
  const v = [];
  for (const [a, b] of BANDS) {
    let o = 0; for (let k = a; k < b; k++) o += on[k]; o /= b - a;
    v.push(Math.log(o));
    for (const [x, y] of [[4, 8], [8, 16], [16, 30]]) { const m = rowsMean(f + x, f + y, a, b); v.push(m === null ? 0 : m / o); }
  }
  let tot = 0, c = 0, lt = 0, lc = 0;
  for (let k = 0; k < nb; k++) { tot += on[k]; c += on[k] * k; if (k < 45) { lt += on[k]; lc += on[k] * k; } }
  v.push(c / tot, lc / lt, e);
  return v;
}

function subclassify(hits) {
  const byLab = {}; [35, 38, 47, 42, 49].forEach((l) => (byLab[l] = []));
  hits.forEach((h) => { h.f = Math.round(h.t * FPS); byLab[h.lab].push(h); });
  const maxF = Math.max(...hits.map((h) => h.f)) + 1;
  const near = (arr, f) => arr.length ? Math.min(...arr.map((x) => Math.abs(x.f - f))) : 999;
  const median = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
  const feats = (h) => {
    const same = byLab[h.lab], j = same.indexOf(h), es = same.map((x) => x.e);
    const prev = j > 0 ? h.f - same[j - 1].f : 999, nxt = j + 1 < same.length ? same[j + 1].f - h.f : 999;
    const dens = same.filter((x) => Math.abs(x.f - h.f) < 100).length;
    const ctx = [Math.min(prev, 300), Math.min(nxt, 300), dens, Math.min(near(byLab[35], h.f), 300), Math.min(near(byLab[38], h.f), 300),
      h.e / median(es), es.filter((x) => x < h.e).length / es.length, (same.length / maxF) * 100];
    const x = [...spectralFeatures(h.f, h.e), ...ctx];
    return [...x, ...ctx.map((v) => Math.log1p(Math.abs(v)))];
  };
  const prob = (m, x) => { let z = m.b; for (let i = 0; i < x.length; i++) z += m.w[i] * ((x[i] - m.mu[i]) / m.sd[i]); return 1 / (1 + Math.exp(-z)); };
  if (byLab[38].length >= 4) for (const h of byLab[38]) h.ghost = prob(SUBCLS.ghost, feats(h)) > SUBCLS.ghost.th;
  // タム：低域の重心で高い順に並べ、大きな切れ目で最大3グループ（ハイ / ミッド / フロア）
  const toms = byLab[47];
  toms.forEach((h) => (h.note = 50));
  if (toms.length >= 2) {
    const lowc = toms.map((h) => spectralFeatures(h.f, h.e)[21]);
    const order = toms.map((_, i) => i).sort((a, b) => lowc[b] - lowc[a]);
    const gaps = order.slice(1).map((o, i) => [lowc[order[i]] - lowc[o], i]).sort((a, b) => b[0] - a[0]);
    const cuts = gaps.slice(0, 2).filter(([g]) => g > 1.2).map(([, i]) => i).sort((a, b) => a - b);
    const grp = order.map((_, k) => cuts.filter((c) => k > c).length);
    const NOTES = cuts.length === 2 ? [50, 47, 43] : cuts.length === 1 ? [50, 43] : [50];
    order.forEach((o, k) => (toms[o].note = NOTES[grp[k]]));
  }
}

// ---------- 5. 拍の追跡（テンポの揺れに追従する動的計画法） ----------
function onsetEnvelope() {
  const n = state.nFrames, o = new Float32Array(n);
  for (let t = 0; t < n; t++) { let s = 0; for (let c = 0; c < NCH; c++) s += state.act[t * NCH + c]; o[t] = s; }
  let m = 0; for (const v of o) m += v; m /= n;
  let sd = 0; for (const v of o) sd += (v - m) ** 2; sd = Math.sqrt(sd / n) || 1;
  for (let t = 0; t < n; t++) o[t] /= sd;
  return o;
}

function trackBeats(periodSec, firstHit, lastHit) {
  const o = onsetEnvelope(), n = o.length, P = periodSec * FPS, TIGHT = 100;
  const score = new Float64Array(n), back = new Int32Array(n).fill(-1);
  const lo = Math.round(P / 2), hi = Math.round(2 * P);
  for (let t = 0; t < n; t++) {
    let best = -Infinity, arg = -1;
    for (let tau = t - hi; tau <= t - lo; tau++) {
      if (tau < 0) continue;
      const v = score[tau] - TIGHT * Math.log((t - tau) / P) ** 2;
      if (v > best) { best = v; arg = tau; }
    }
    score[t] = o[t] + (arg >= 0 ? Math.max(0, best) : 0);
    back[t] = arg >= 0 && best > 0 ? arg : -1;
  }
  const endLo = Math.max(0, Math.round(lastHit * FPS - P));
  let t = endLo;
  for (let i = endLo; i < Math.min(n, Math.round(lastHit * FPS + P)); i++) if (score[i] > score[t]) t = i;
  const fr = [];
  while (t >= 0) { fr.push(t); t = back[t]; }
  let beats = fr.reverse().map((f) => f / FPS);
  if (beats.length < 2) beats = [firstHit, firstHit + periodSec];
  // 前後に拍を延長（最初の打点の前に余裕を持たせる）
  const head = beats[1] - beats[0], tail = beats[beats.length - 1] - beats[beats.length - 2];
  while (beats[0] > firstHit - 4 * head - 0.01) beats.unshift(beats[0] - head);
  while (beats[beats.length - 1] < lastHit + 2 * tail) beats.push(beats[beats.length - 1] + tail);
  return beats;
}

// 時刻 → 拍位置（小数）
function beatPos(beats, t) {
  let lo = 0, hi = beats.length - 1;
  if (t <= beats[0]) return (t - beats[0]) / (beats[1] - beats[0]);
  if (t >= beats[hi]) return hi + (t - beats[hi]) / (beats[hi] - beats[hi - 1]);
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (beats[m] <= t) lo = m; else hi = m; }
  return lo + (t - beats[lo]) / (beats[lo + 1] - beats[lo]);
}
function beatTime(beats, p) {
  const i = Math.max(0, Math.min(beats.length - 2, Math.floor(p)));
  return beats[i] + (p - i) * (beats[i + 1] - beats[i]);
}

// 小節の頭を推定（キックが1・3拍、スネアが2・4拍に来やすい位置）
function findDownbeat(beats, hits) {
  // キック1拍目・スネア2/4拍目・クラッシュ1拍目・フィル明け・最初の打点を手がかりに小節頭を推定（MDB Drumsで調整）
  const sc = [0, 0, 0, 0];
  const onb = hits.map((h) => { const p = beatPos(beats, h.t), b = Math.round(p); return Math.abs(p - b) <= 0.125 ? b : null; });
  hits.forEach((h, i) => {
    const b = onb[i]; if (b === null) return;
    for (let ph = 0; ph < 4; ph++) {
      const r = (((b - ph) % 4) + 4) % 4;
      if (h.lab === 35) sc[ph] += r === 0 ? 2 : r === 2 ? 1 : 0;
      if (h.lab === 38 && !h.ghost) sc[ph] += r === 1 || r === 3 ? 1.5 : 0;
      if (h.lab === 49) sc[ph] += r === 0 ? 3 : 0;
    }
  });
  const dens = new Map();
  hits.forEach((h) => { if (h.lab === 47 || h.lab === 38) { const b = Math.floor(beatPos(beats, h.t)); dens.set(b, (dens.get(b) || 0) + 1); } });
  for (const [b, d] of dens) if (d >= 3 && (dens.get(b - 1) || 0) >= 2) sc[(((b + 1) % 4) + 4) % 4] += 8;
  const fi = hits.findIndex((h) => h.lab === 35 || h.lab === 49);
  if (fi >= 0 && onb[fi] !== null) sc[((onb[fi] % 4) + 4) % 4] += (3 * hits.length) / 50;
  return sc.indexOf(Math.max(...sc));
}

// ---------- 6. 拍ごとの分割（16分 / 8分3連 / 16分6連）を選んで吸着 ----------
const QT = { ratio: 0.5, ratioSwing: 0.9, ratio6: 0.5, songBias: 1 };
function quantizeBeats(hits, beats, s0, useTriplets) {
  const groups = new Map();
  for (const h of hits) {
    const p = beatPos(beats, h.t) - s0, b = Math.floor(p + 0.125);
    if (b < 0) continue;
    if (!groups.has(b)) groups.set(b, []);
    groups.get(b).push({ ...h, fr: Math.max(0, p - b) });
  }
  const err = (g, s) => g.reduce((a, h) => a + Math.abs(h.fr * s - Math.round(h.fr * s)) / s, 0);
  const out = new Map();
  const cellOf = (b, sub) => {
    if (!out.has(b)) out.set(b, { sub, cells: Array.from({ length: sub }, () => new Map()) });
    return out.get(b);
  };
  const keys = [...groups.keys()].sort((a, b) => a - b);
  let nTrip = 0, nStraight = 0;
  for (const b of keys) { const g = groups.get(b); if (g.every((h) => h.fr < 0.1)) continue; const e4 = err(g, 4), e3 = err(g, 3); if (e3 < e4 * 0.5) nTrip++; else if (e4 < e3 * 0.5) nStraight++; }
  const songTrip = nTrip > nStraight * QT.songBias;
  for (const b of keys) {
    const g = groups.get(b);
    let sub = 4;
    if (useTriplets) {
      const e4 = err(g, 4), e3 = err(g, 3), e6 = err(g, 6);
      const r = songTrip ? QT.ratioSwing : QT.ratio;  // 3連が多い曲では3連寄りに判定
      if (e3 < e4 * r - 0.005) sub = 3;
      if (e6 < Math.min(e4, e3) * QT.ratio6 - 0.005) sub = 6;
    }
    const beat = out.has(b) ? out.get(b) : cellOf(b, sub);
    if (beat.sub !== sub) { // 前の拍から繰り越された頭打ちだけがある場合は分割を差し替え
      const carried = beat.cells[0]; out.delete(b);
      const nb = cellOf(b, sub); carried.forEach((v, k) => nb.cells[0].set(k, v));
    }
    for (const h of g) {
      const k = Math.round(h.fr * sub);
      const target = k >= sub ? cellOf(b + 1, 4).cells[0] : out.get(b).cells[k];
      const prev = target.get(h.note);
      target.set(h.note, prev === undefined ? h.ghost : prev && h.ghost);
    }
  }
  // シャッフル判定
  const tripBeats = [...out.values()].filter((b) => b.sub === 3);
  const swingLike = tripBeats.filter((b) => b.cells[1].size === 0);
  out.shuffle = useTriplets && tripBeats.length >= 4 && swingLike.length >= tripBeats.length * 0.7 && tripBeats.length >= out.size * 0.4;
  if (out.shuffle) for (const b of swingLike) {
    b.sub = 4; b.swing = true; b.cells = [b.cells[0], new Map(), b.cells[2], new Map()];
  }
  return out;
}

// シャッフル表記の拍は、実際の演奏位置（3連の3つ目）で鳴らす
const slotPos = (k, sub, swing) => (swing && k === 2 ? 2 / 3 : k / sub);

// ---------- 7. MusicXML 生成（divisions=12 / 3連・6連対応） ----------
const DIV = 12;
// 休符の高さ：上の声部は五線の上寄り、キックの声部は下寄りに置いて音符と重ならないようにする
const REST_POS = { 1: "<display-step>A</display-step><display-octave>5</display-octave>", 2: "<display-step>E</display-step><display-octave>4</display-octave>" };
// 分割ごとに、セル数 → [音符の種類, 付点, 時間(divisions)]
const NOTATION = {
  4: { 1: ["16th", 0], 2: ["eighth", 0], 3: ["eighth", 1], 4: ["quarter", 0] },
  3: { 1: ["eighth", 0], 2: ["quarter", 0] },
  6: { 1: ["16th", 0], 2: ["eighth", 0], 3: ["eighth", 1], 4: ["quarter", 0] },
};
const TUPLET = { 3: [3, 2, "eighth"], 6: [6, 4, "16th"] };

function noteEl({ notes, cells, sub, voice, beam, tuplet }) {
  const [typ, dot] = NOTATION[sub][cells];
  const dur = (DIV / sub) * cells;
  const dotX = dot ? "<dot/>" : "";
  const tm = TUPLET[sub] ? `<time-modification><actual-notes>${TUPLET[sub][0]}</actual-notes><normal-notes>${TUPLET[sub][1]}</normal-notes><normal-type>${TUPLET[sub][2]}</normal-type></time-modification>` : "";
  const tup = tuplet ? `<notations><tuplet type="${tuplet}" bracket="${tuplet.endsWith("!") ? "yes" : "no"}" show-number="actual"/></notations>`.replace("!", "") : "";
  const stem = voice === 1 ? "up" : "down";
  if (!notes) return `<note><rest>${REST_POS[voice]}</rest><duration>${dur}</duration><voice>${voice}</voice><type>${typ}</type>${dotX}${tm}${tup}</note>`;
  return notes.map(([n, ghost], j) => {
    const c = CLASSES[n];
    const head = ghost ? `<notehead parentheses="yes">${c.head || "normal"}</notehead>` : c.head ? `<notehead>${c.head}</notehead>` : "";
    return `<note>${j ? "<chord/>" : ""}<unpitched><display-step>${c.step}</display-step><display-octave>${c.oct}</display-octave></unpitched>` +
      `<duration>${dur}</duration><instrument id="P1-I${n}"/><voice>${voice}</voice><type${ghost ? ' size="cue"' : ""}>${typ}</type>${dotX}${tm}` +
      `<stem>${stem}</stem>${head}${j ? "" : beam}${j ? "" : tup}${n === 46 ? "<notations><technical><open/></technical></notations>" : ""}</note>`;
  }).join("");
}

// 1拍分の音符列（休符含む）を作る
function beatItems(beat, voice) {
  const { sub, cells } = beat;
  const cell = (k) => [...cells[k]].filter(([n]) => CLASSES[n].voice === voice)
    .sort(([a], [b]) => CLASSES[a].oct - CLASSES[b].oct || CLASSES[a].step.localeCompare(CLASSES[b].step));
  const cs = Array.from({ length: sub }, (_, k) => cell(k));
  if (!cs.some((c) => c.length)) return null;
  const items = [];
  const maxRep = (k) => Math.max(...Object.keys(NOTATION[sub]).map(Number).filter((v) => v <= k));
  for (let k = 0; k < sub;) {
    let nxt = k + 1; while (nxt < sub && !cs[nxt].length) nxt++;
    let len = nxt - k, first = true;
    while (len > 0) {
      const r = maxRep(len);
      items.push({ notes: first && cs[k].length ? cs[k] : null, cells: r, sub, voice });
      len -= r; first = false;
    }
    k = nxt;
  }
  // 連桁
  const beamable = (it) => it.notes && ["16th", "eighth"].includes(NOTATION[sub][it.cells][0]);
  items.forEach((it) => (it.beam = ""));
  for (let i = 0; i < items.length;) {
    let j = i; while (j < items.length && beamable(items[j])) j++;
    if (j - i >= 2) for (let m = i; m < j; m++) {
      const st = m === i ? "begin" : m === j - 1 ? "end" : "continue";
      let bx = `<beam number="1">${st}</beam>`;
      const is16 = (x) => NOTATION[sub][items[x].cells][0] === "16th";
      if (is16(m)) {
        const p = m > i && is16(m - 1), q = m < j - 1 && is16(m + 1);
        bx += `<beam number="2">${p && q ? "continue" : p ? "end" : q ? "begin" : m === j - 1 ? "backward hook" : "forward hook"}</beam>`;
      }
      items[m].beam = bx;
    }
    i = Math.max(j, i + 1);
  }
  if (TUPLET[sub]) {
    const allBeamed = items.every((it) => it.beam);
    items[0].tuplet = "start" + (allBeamed ? "" : "!"); items[items.length - 1].tuplet = "stop" + (allBeamed ? "" : "!");
  }
  return items;
}

const restEl = (dur, voice, typ, measure = false) =>
  `<note><rest${measure ? ' measure="yes"' : ""}>${REST_POS[voice]}</rest><duration>${dur}</duration><voice>${voice}</voice>${measure ? "" : `<type>${typ}</type>`}</note>`;

function measureVoice(beats, m, voice) {
  const per = beats.slice(m * 4, m * 4 + 4).map((b) => (b ? beatItems(b, voice) : null));
  if (per.every((x) => !x)) return restEl(DIV * 4, voice, "whole", true);
  let xml = "";
  for (let q = 0; q < 4; q++) {
    if (!per[q] && q % 2 === 0 && !per[q + 1]) { xml += restEl(DIV * 2, voice, "half"); q++; continue; }
    xml += per[q] ? per[q].map(noteEl).join("") : restEl(DIV, voice, "quarter");
  }
  return xml;
}

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function buildXml(beatMap, bpm, title) {
  const shuffleDir = beatMap.shuffle ? `<direction placement="above"><direction-type><words font-weight="bold">Shuffle</words></direction-type><offset>${DIV * 2}</offset></direction>` : "";
  const last = Math.max(0, ...beatMap.keys());
  const nBars = Math.floor(last / 4) + 1;
  const beats = Array.from({ length: nBars * 4 }, (_, i) => beatMap.get(i) || null);
  const insts = Object.entries(CLASSES).map(([n, c]) => `<score-instrument id="P1-I${n}"><instrument-name>${c.name}</instrument-name></score-instrument>`).join("");
  const midi = Object.keys(CLASSES).map((n) => `<midi-instrument id="P1-I${n}"><midi-channel>10</midi-channel><midi-unpitched>${+n + 1}</midi-unpitched></midi-instrument>`).join("");
  let bars = "";
  for (let m = 0; m < nBars; m++) {
    let body = m === 0
      ? `<attributes><divisions>${DIV}</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>percussion</sign></clef><staff-details><staff-lines>5</staff-lines></staff-details></attributes>` +
        `<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>${bpm}</per-minute></metronome></direction-type><sound tempo="${bpm}"/></direction>`
      : "";
    if (m === 0 && shuffleDir) body += shuffleDir;
    body += measureVoice(beats, m, 1) + `<backup><duration>${DIV * 4}</duration></backup>` + measureVoice(beats, m, 2);
    bars += `<measure number="${m + 1}">${body}</measure>`;
  }
  return `<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n` +
    `<score-partwise version="4.0"><work><work-title>${esc(title)}</work-title></work><part-list><score-part id="P1"><part-name>Drums</part-name>${insts}${midi}</score-part></part-list><part id="P1">${bars}</part></score-partwise>`;
}

// ---------- 8. MIDI 書き出し ----------
function buildMidi(events, bpm) {
  const TPQ = 480, secToTick = (s) => Math.round((s * bpm * TPQ) / 60);
  const ev = [];
  events.forEach(([t, n, vel]) => { ev.push([secToTick(t), 0x99, n, vel || 100]); ev.push([secToTick(t) + 60, 0x89, n, 0]); });
  ev.sort((a, b) => a[0] - b[0] || (a[1] === 0x89 ? -1 : 1));
  const vlq = (v) => { const o = [v & 0x7f]; while ((v >>= 7)) o.unshift((v & 0x7f) | 0x80); return o; };
  const tempo = Math.round(60000000 / bpm);
  const trk = [0, 0xff, 0x51, 3, (tempo >> 16) & 255, (tempo >> 8) & 255, tempo & 255];
  let prev = 0;
  for (const [tk, st, n, v] of ev) { trk.push(...vlq(tk - prev), st, n, v); prev = tk; }
  trk.push(0, 0xff, 0x2f, 0);
  const u32 = (v) => [(v >> 24) & 255, (v >> 16) & 255, (v >> 8) & 255, v & 255];
  return new Uint8Array([0x4d, 0x54, 0x68, 0x64, ...u32(6), 0, 0, 0, 1, TPQ >> 8, TPQ & 255, 0x4d, 0x54, 0x72, 0x6b, ...u32(trk.length), ...trk]);
}

function download(data, name, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([data], { type }));
  a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---------- 画面の更新 ----------
async function render() {
  if (!state.act) return;
  const sens = +$("sens").value, shift = +$("shift").value;
  $("sensVal").textContent = sens.toFixed(1);
  const hits = detectHits(sens);
  if (!hits.length) { status("打点が検出されませんでした。感度を上げてみてください。"); return; }
  if (!state.period) { state.period = estimateTempo(hits); $("bpm").value = Math.round(60 / state.period); }
  const period = 60 / (+$("bpm").value || 60 / state.period);
  const beats = trackBeats(period, hits[0].t, hits[hits.length - 1].t);
  const firstBeat = Math.floor(beatPos(beats, hits[0].t) + 0.125);
  const ph = (((findDownbeat(beats, hits) + shift) % 4) + 4) % 4;
  let s0 = firstBeat - ((((firstBeat - ph) % 4) + 4) % 4);
  s0 = Math.max(0, s0);
  const beatMap = quantizeBeats(hits, beats, s0, $("trip").checked);
  const bpm = Math.round(60 / ((beats[beats.length - 1] - beats[0]) / (beats.length - 1)));
  state.xml = buildXml(beatMap, bpm, state.title);
  state.bpm = bpm;
  state.midiEvents = [];
  for (const [b, { sub, cells, swing }] of beatMap) cells.forEach((cell, k) => cell.forEach((g, n) => state.midiEvents.push([beatTime(beats, s0 + b + slotPos(k, sub, swing)) - beatTime(beats, s0), n, g ? 45 : 100])));
  const cnt = {}; hits.forEach((h) => (cnt[h.note] = (cnt[h.note] || 0) + 1));
  const trip = [...beatMap.values()].filter((b) => b.sub !== 4).length;
  const ghost = hits.filter((h) => h.ghost).length;
  $("summary").textContent = `BPM ${bpm}・検出 ${hits.length}（${Object.keys(CLASSES).filter((l) => cnt[l]).map((l) => `${CLASSES[l].name} ${cnt[l]}`).join(" / ")}）` +
    (beatMap.shuffle ? "・シャッフル" : trip ? `・連符 ${trip}拍` : "") + (ghost ? `・ゴースト ${ghost}` : "");
  $("result").hidden = false;
  if (!osmd) {
    osmd = new opensheetmusicdisplay.OpenSheetMusicDisplay("score", { autoResize: true, drawTitle: false, drawPartNames: false, autoBeam: false });
    osmd.EngravingRules.RenderXMeasuresPerLineAkaSystem = 4;
    osmd.zoom = 0.85;
  }
  await osmd.load(state.xml); osmd.render();
  status("完了しました。BPM・感度・小節の頭を変えると譜面がすぐ更新されます。");
}

async function handleFile(file) {
  try {
    $("result").hidden = true;
    state.title = file.name.replace(/\.[^.]+$/, ""); state.period = null;
    $("shift").value = 0;
    status("準備中…（初回はAIモデルを読み込みます）");
    if (!filterbank) filterbank = await (await fetch("filterbank.json")).json();
    if (!sessions) sessions = await Promise.all(["model.onnx", "model2.onnx"].map((f) => ort.InferenceSession.create(f, { executionProviders: ["wasm"] })));
    status("音声を読み込み中…"); await tick();
    const y = await decode(file);
    const sp = await spectrogram(y);
    state.act = await infer(sp); state.nFrames = sp.T; state.energy = sp.energy; state.spec = sp.spec;
    await render();
  } catch (e) {
    console.error(e); status("エラー: " + (e.message || e) + "（wav / mp3 などの音声ファイルをお試しください）");
  }
}

$("file").addEventListener("change", (e) => e.target.files[0] && handleFile(e.target.files[0]));
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); e.dataTransfer.files[0] && handleFile(e.dataTransfer.files[0]); });
["sens", "bpm", "shift", "trip"].forEach((id) => $(id).addEventListener("change", render));
$("sens").addEventListener("input", () => ($("sensVal").textContent = (+$("sens").value).toFixed(1)));
$("half").addEventListener("click", () => { $("bpm").value = Math.round(+$("bpm").value / 2); render(); });
$("double").addEventListener("click", () => { $("bpm").value = Math.round(+$("bpm").value * 2); render(); });
$("dlXml").addEventListener("click", () => download(state.xml, `${state.title}.musicxml`, "application/vnd.recordare.musicxml+xml"));
$("dlMidi").addEventListener("click", () => download(buildMidi(state.midiEvents, state.bpm), `${state.title}.mid`, "audio/midi"));
