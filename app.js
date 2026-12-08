// drum2score web — ブラウザだけでドラム音源を譜面にする
// 音声処理・推論・譜面化をすべてクライアント側で実行（サーバー不要）

const SR = 44100, FPS = 100, HOP = 441, NFFT = 2048, SUB = 4;
const LABELS = [35, 38, 47, 42, 49];
const BASE_THR = [0.22, 0.24, 0.32, 0.22, 0.30];
const CLASSES = {
  35: { name: "Kick",   step: "F", oct: 4, head: null, voice: 2 },
  38: { name: "Snare",  step: "C", oct: 5, head: null, voice: 1 },
  47: { name: "Tom",    step: "E", oct: 5, head: null, voice: 1 },
  42: { name: "Hi-Hat", step: "G", oct: 5, head: "x",  voice: 1 },
  49: { name: "Cymbal", step: "A", oct: 5, head: "x",  voice: 1 },
};

const $ = (id) => document.getElementById(id);
const state = { act: null, nFrames: 0, title: "", autoBpm: null, xml: null, midiEvents: null };
let session = null, filterbank = null, osmd = null;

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
  const spec = new Float32Array(T * nb);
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
      spec[t * nb + b] = Math.log10(1 + acc);
    }
    if (t % 2000 === 0) { status(`音を解析中… ${Math.round((t / T) * 100)}%`); await tick(); }
  }
  return { spec, T, nb };
}

// ---------- 3. AI推論（長い曲は分割して処理） ----------
async function infer({ spec, T, nb }) {
  const CH = 3000, OV = 200;
  const act = new Float32Array(T * 5);
  for (let s = 0; s < T; s += CH) {
    const a = Math.max(0, s - OV), b = Math.min(T, s + CH + OV);
    const input = new ort.Tensor("float32", spec.subarray(a * nb, b * nb), [1, b - a, nb, 1]);
    const out = (await session.run({ spec: input })).act.data;
    for (let t = s; t < Math.min(T, s + CH); t++)
      for (let c = 0; c < 5; c++) act[t * 5 + c] = out[(t - a) * 5 + c];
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
  const hits = {};
  LABELS.forEach((lab, c) => {
    const x = new Float32Array(state.nFrames);
    for (let t = 0; t < state.nFrames; t++) x[t] = state.act[t * 5 + c];
    hits[lab] = pickPeaks(x, Math.min(0.95, BASE_THR[c] / sens));
  });
  return hits;
}

// ---------- 5. テンポ推定と16分グリッド ----------
function gridScore(times, period, offset) {
  const step = period / SUB; let s = 0;
  for (const t of times) {
    const d = ((((t - offset) / step) % 1) + 1) % 1;
    s += Math.cos(2 * Math.PI * d);
  }
  return s;
}

function estimateTempo(hits) {
  const all = Object.values(hits).flat().sort((a, b) => a - b);
  if (all.length < 4) return { bpm: 120, offset: all[0] || 0 };
  const strong = [...hits[35], ...hits[38]].sort((a, b) => a - b);
  // 打点列の自己相関で拍の長さを推定（120BPM付近を優先）
  const n = Math.ceil(all[all.length - 1] * FPS) + 1, imp = new Float32Array(n);
  all.forEach((t) => (imp[Math.round(t * FPS)] += 1));
  strong.forEach((t) => (imp[Math.round(t * FPS)] += 1));
  let best = { v: -1, lag: 50 };
  for (let lag = 30; lag <= 100; lag++) {
    let v = 0;
    for (let i = 0; i + lag < n; i++) v += imp[i] * (imp[i + lag] + 0.5 * (imp[i + lag - 1] || 0) + 0.5 * (imp[i + lag + 1] || 0));
    const bpm = (60 * FPS) / lag;
    v *= Math.exp(-0.5 * (Math.log2(bpm / 120) / 0.9) ** 2);
    if (v > best.v) best = { v, lag };
  }
  // 細かく調整（±3%）＋位相合わせ
  let res = { s: -Infinity, period: best.lag / FPS, offset: all[0] };
  for (let f = 0.97; f <= 1.03; f += 0.001) {
    const period = (best.lag / FPS) * f;
    for (const off of all.slice(0, 12)) {
      const s = gridScore(all, period, off) + gridScore(strong, period * SUB, off);
      if (s > res.s) res = { s, period, offset: off };
    }
  }
  return { bpm: 60 / res.period, offset: res.offset };
}

function quantize(hits, bpm, offset, shift) {
  const step = 60 / bpm / SUB;
  const start = offset + shift * step;
  const slots = new Map();
  for (const [lab, ts] of Object.entries(hits)) {
    for (const t of ts) {
      let i = Math.round((t - start) / step);
      if (i < 0) continue;
      if (!slots.has(i)) slots.set(i, new Set());
      slots.get(i).add(Number(lab));
    }
  }
  return { slots, step, start };
}

// ---------- 6. MusicXML 生成 ----------
const DUR = { 1: ["16th", false], 2: ["eighth", false], 3: ["eighth", true], 4: ["quarter", false] };

function noteXml(notes, dur, voice, stem, beam = "") {
  const [typ, dot] = DUR[dur], dotX = dot ? "<dot/>" : "";
  if (!notes) return `<note><rest/><duration>${dur}</duration><voice>${voice}</voice><type>${typ}</type>${dotX}</note>`;
  return notes.map((n, j) => {
    const c = CLASSES[n];
    return `<note>${j ? "<chord/>" : ""}<unpitched><display-step>${c.step}</display-step><display-octave>${c.oct}</display-octave></unpitched>` +
      `<duration>${dur}</duration><instrument id="P1-I${n}"/><voice>${voice}</voice><type>${typ}</type>${dotX}` +
      `<stem>${stem}</stem>${c.head ? `<notehead>${c.head}</notehead>` : ""}${beam}</note>`;
  }).join("");
}

function voiceBeat(slots, start, voice) {
  const stem = voice === 1 ? "up" : "down";
  const cells = [];
  for (let k = 0; k < SUB; k++) {
    const s = slots.get(start + k);
    const ns = s ? [...s].filter((n) => CLASSES[n].voice === voice) : [];
    ns.sort((a, b) => CLASSES[a].oct - CLASSES[b].oct || CLASSES[a].step.localeCompare(CLASSES[b].step));
    cells.push(ns);
  }
  if (!cells.some((c) => c.length)) return [noteXml(null, SUB, voice, stem)];
  const items = [];
  for (let k = 0; k < SUB;) {
    let nxt = k + 1; while (nxt < SUB && !cells[nxt].length) nxt++;
    items.push([cells[k].length ? cells[k] : null, nxt - k]); k = nxt;
  }
  const beams = items.map(() => "");
  for (let i = 0; i < items.length;) {
    let j = i; while (j < items.length && items[j][0] && items[j][1] < SUB) j++;
    if (j - i >= 2) for (let m = i; m < j; m++) {
      const st = m === i ? "begin" : m === j - 1 ? "end" : "continue";
      let b = `<beam number="1">${st}</beam>`;
      if (items[m][1] === 1) {
        const p = m > i && items[m - 1][1] === 1, q = m < j - 1 && items[m + 1][1] === 1;
        const st2 = p && q ? "continue" : p ? "end" : q ? "begin" : m === j - 1 ? "backward hook" : "forward hook";
        b += `<beam number="2">${st2}</beam>`;
      }
      beams[m] = b;
    }
    i = Math.max(j, i + 1);
  }
  return items.map(([n, d], m) => noteXml(n, d, voice, stem, beams[m]));
}

const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function buildXml(slots, bpm, title) {
  const perBar = SUB * 4, last = Math.max(0, ...slots.keys());
  const nBars = Math.floor(last / perBar) + 1;
  const insts = Object.entries(CLASSES).map(([n, c]) => `<score-instrument id="P1-I${n}"><instrument-name>${c.name}</instrument-name></score-instrument>`).join("");
  const midi = Object.keys(CLASSES).map((n) => `<midi-instrument id="P1-I${n}"><midi-channel>10</midi-channel><midi-unpitched>${+n + 1}</midi-unpitched></midi-instrument>`).join("");
  let bars = "";
  for (let b = 0; b < nBars; b++) {
    let body = b === 0
      ? `<attributes><divisions>4</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>percussion</sign></clef></attributes>` +
        `<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>${bpm}</per-minute></metronome></direction-type><sound tempo="${bpm}"/></direction>`
      : "";
    for (const v of [1, 2]) {
      if (v === 2) body += `<backup><duration>${perBar}</duration></backup>`;
      for (let beat = 0; beat < 4; beat++) body += voiceBeat(slots, b * perBar + beat * SUB, v).join("");
    }
    bars += `<measure number="${b + 1}">${body}</measure>`;
  }
  return `<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n` +
    `<score-partwise version="4.0"><work><work-title>${esc(title)}</work-title></work><part-list><score-part id="P1"><part-name>Drums</part-name>${insts}${midi}</score-part></part-list><part id="P1">${bars}</part></score-partwise>`;
}

// ---------- 7. MIDI 書き出し ----------
function buildMidi(events, bpm) {
  const TPQ = 480, secToTick = (s) => Math.round((s * bpm * TPQ) / 60);
  const ev = [];
  events.forEach(([t, n]) => { ev.push([secToTick(t), 0x99, n, 100]); ev.push([secToTick(t) + 60, 0x89, n, 0]); });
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
  const total = Object.values(hits).reduce((a, v) => a + v.length, 0);
  if (!total) { status("打点が検出されませんでした。感度を上げてみてください。"); return; }
  if (!state.autoBpm) { state.autoBpm = estimateTempo(hits); $("bpm").value = Math.round(state.autoBpm.bpm); }
  const bpm = +$("bpm").value || state.autoBpm.bpm;
  const { slots, step, start } = quantize(hits, bpm, state.autoBpm.offset, shift);
  state.xml = buildXml(slots, Math.round(bpm), state.title);
  state.midiEvents = [...slots].flatMap(([i, ns]) => [...ns].map((n) => [i * step, n]));
  state.bpm = bpm;
  const counts = LABELS.filter((l) => hits[l].length).map((l) => `${CLASSES[l].name} ${hits[l].length}`).join(" / ");
  $("summary").textContent = `BPM ${Math.round(bpm)}・検出 ${total}（${counts}）`;
  $("result").hidden = false;
  if (!osmd) osmd = new opensheetmusicdisplay.OpenSheetMusicDisplay("score", { autoResize: true, drawTitle: false, autoBeam: true });
  await osmd.load(state.xml); osmd.render();
  status("完了しました。BPMや感度を変えると譜面がすぐ更新されます。");
}

async function handleFile(file) {
  try {
    $("result").hidden = true;
    state.title = file.name.replace(/\.[^.]+$/, ""); state.autoBpm = null;
    $("shift").value = 0;
    status("準備中…（初回はAIモデルを読み込みます）");
    if (!filterbank) filterbank = await (await fetch("filterbank.json")).json();
    if (!session) session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] });
    status("音声を読み込み中…"); await tick();
    const y = await decode(file);
    const sp = await spectrogram(y);
    state.act = await infer(sp); state.nFrames = sp.T;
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
["sens", "bpm", "shift"].forEach((id) => $(id).addEventListener("change", render));
$("sens").addEventListener("input", () => ($("sensVal").textContent = (+$("sens").value).toFixed(1)));
$("half").addEventListener("click", () => { $("bpm").value = Math.round(+$("bpm").value / 2); render(); });
$("double").addEventListener("click", () => { $("bpm").value = Math.round(+$("bpm").value * 2); render(); });
$("dlXml").addEventListener("click", () => download(state.xml, `${state.title}.musicxml`, "application/vnd.recordare.musicxml+xml"));
$("dlMidi").addEventListener("click", () => download(buildMidi(state.midiEvents, state.bpm), `${state.title}.mid`, "audio/midi"));
