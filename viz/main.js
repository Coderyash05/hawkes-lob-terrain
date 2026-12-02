// Hawkes LOB Terrain — Three.js viewer for exported LOBSTER book snapshots and
// out-of-sample walk-forward predictions (see model/export_viz.py).
//
// Axes: x = price (ticks, right = higher), y = depth (log scale), z = time
// (newest column at z = 0, older columns recede to -z).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";

const COLORS = {
  bid: new THREE.Color("#1fa597"), ask: new THREE.Color("#ef6a57"), floor: new THREE.Color("#1d2026"),
  mid: "#f2f2f2", good: "#0aac23", bad: "#dc3c3d", arrow: "#ecebe6", model: "#338ced", base: "#9c9c9c",
};
const TYPES = ["LO_bid", "LO_ask", "MO_buy", "MO_sell", "CX_bid", "CX_ask"];
// colour each event type by the book side it acts on (MO_buy consumes asks)
const TYPE_SIDE = { LO_bid: "bid", CX_bid: "bid", MO_sell: "bid", LO_ask: "ask", CX_ask: "ask", MO_buy: "ask" };

const W = 160;            // visible time columns
const SZ = 0.26;          // z spacing per column
const WIDTH = 26;         // world width of the price window
const HEIGHT = 6;         // world height of p99 depth (sqrt scale)
const ROLL = 100;         // rolling hit-rate window (predictions)
const PRED_HOLD = 0.9;    // seconds a shown prediction is held before the next one
const REVEAL = 0.4;       // seconds until the outcome is revealed

const params = new URLSearchParams(location.search);
const RECORD = params.has("record");

// ---------------------------------------------------------------- DOM
const $ = (id) => document.getElementById(id);
const canvas = $("scene");
const ui = {
  play: $("play"), speed: $("speed"), scrub: $("scrub"), clock: $("clock"), realtime: $("realtime"),
  pClock: $("p-clock"), pMid: $("p-mid"), pSpread: $("p-spread"), train: $("p-train"), pred: $("p-pred"),
  outcome: $("p-outcome"), verdict: $("p-verdict"), hrModel: $("hr-model"), hrBase: $("hr-base"),
  hrSpark: $("hr-spark"), hrOverall: $("hr-overall"), lamRows: $("lam-rows"), lamNote: $("lam-note"),
  src: $("src-note"), loading: $("loading"), ticker: $("title-ticker"), date: $("title-date"),
  labelDef: $("p-label-def"), badge: $("badge-data"), stocks: $("stocks"),
};

// Datasets: the synthetic demo always ships; real tickers exist only if the user
// exported them locally (viz/data/ is git-ignored -- LOBSTER data and anything
// derived from it must not be redistributed).
const DATASETS = { SYNTH: { label: "Synthetic", url: "demo/synthetic.json" } };
async function discoverDatasets(includeReal = true) {
  if (includeReal) try {
    const r = await fetch("data/manifest.json", { cache: "no-store" });
    if (r.ok) for (const tk of (await r.json()).tickers) DATASETS[tk] = { label: tk, url: `data/${tk}.json` };
  } catch { /* synthetic only */ }
  ui.stocks.innerHTML = "";
  for (const [key, d] of Object.entries(DATASETS)) {
    const b = document.createElement("button");
    b.dataset.stock = key; b.textContent = d.label;
    b.addEventListener("click", () => loadStock(key));
    ui.stocks.appendChild(b);
  }
  ui.stocks.classList.toggle("hidden", Object.keys(DATASETS).length < 2);
}
const fmtPrice = (ticks, digits = 2) => D.meta.tick_usd
  ? `$${(ticks * D.meta.tick_usd).toFixed(digits)}` : `${ticks.toFixed(1)} ticks`;

// ---------------------------------------------------------------- three.js scene
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: RECORD });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color("#0f1115");
scene.fog = new THREE.Fog("#0f1115", 38, 75);
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
const HOME = { pos: new THREE.Vector3(-6, 26, 18), target: new THREE.Vector3(0, 1, -11) };
function resetCamera() { camera.position.copy(HOME.pos); controls.target.copy(HOME.target); controls.update(); }
resetCamera();

scene.add(new THREE.HemisphereLight("#dfe7ff", "#1a1a1a", 1.6));
const sun = new THREE.DirectionalLight("#ffffff", 1.6);
sun.position.set(-8, 20, 10);
scene.add(sun);

const world = new THREE.Group();          // terrain + mid line, scrolled in z and shifted in x
scene.add(world);

let terrain = null, midLine = null, P = 0, R = 0, SX = 0;
const midMat = new LineMaterial({ color: COLORS.mid, linewidth: 2.5, depthTest: false, transparent: true });
const midPts = new Float32Array(W * 3);

function buildTerrain(reach) {
  if (terrain) { world.remove(terrain); terrain.geometry.dispose(); }
  if (midLine) { world.remove(midLine); midLine.geometry.dispose(); }
  R = reach; P = 2 * R + 1; SX = WIDTH / (P - 1);
  const n = W * P;
  const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  for (let j = 0; j < W; j++) for (let i = 0; i < P; i++) {
    const v = j * P + i;
    pos[3 * v] = (i - R) * SX;
    pos[3 * v + 2] = -(W - 1 - j) * SZ;
  }
  const idx = [];
  for (let j = 0; j < W - 1; j++) for (let i = 0; i < P - 1; i++) {
    const a = j * P + i, b = a + 1, c = a + P, d = c + 1;
    idx.push(a, c, b, b, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  g.setIndex(idx);
  terrain = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, flatShading: true, side: THREE.DoubleSide }));
  world.add(terrain);

  midLine = new Line2(new LineGeometry(), midMat);
  midLine.renderOrder = 10;
  world.add(midLine);
}

// floor grid
const grid = new THREE.GridHelper(80, 40, "#252932", "#1a1d23");
grid.position.set(0, -0.02, -18);
scene.add(grid);

// ---------------------------------------------------------------- text sprites
const spriteCache = new Map();
function textSprite(text, color = "#cfcfcf", px = 44, weight = 500) {
  const key = `${text}|${color}|${px}|${weight}`;
  if (spriteCache.has(key)) return spriteCache.get(key).clone();
  const c = document.createElement("canvas");
  const ctx = c.getContext("2d");
  ctx.font = `${weight} ${px}px system-ui, Segoe UI, sans-serif`;
  const w = Math.ceil(ctx.measureText(text).width) + 16;
  c.width = w; c.height = px + 16;
  ctx.font = `${weight} ${px}px system-ui, Segoe UI, sans-serif`;
  ctx.fillStyle = color; ctx.textBaseline = "middle";
  ctx.fillText(text, 8, c.height / 2);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  s.scale.set(w / c.height * 0.55, 0.55, 1);
  s.renderOrder = 20;
  spriteCache.set(key, s);
  return s.clone();
}

const priceLabels = new THREE.Group();
const timeLabels = new THREE.Group();
const sideLabels = new THREE.Group();
scene.add(priceLabels, timeLabels, sideLabels);

// ---------------------------------------------------------------- prediction arrow + halo
const arrow = new THREE.Group();
const arrowMat = new THREE.MeshStandardMaterial({ color: COLORS.arrow, emissive: COLORS.arrow, emissiveIntensity: 0.5, roughness: .4 });
const cone = new THREE.Mesh(new THREE.ConeGeometry(0.55, 1.2, 24), arrowMat);
const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 1.1, 16), arrowMat);
shaft.position.y = -0.95;
const upArrow = new THREE.Group(); upArrow.add(cone, shaft);
const ring = new THREE.Mesh(new THREE.TorusGeometry(0.55, 0.14, 12, 32), arrowMat);
ring.rotation.x = Math.PI / 2;
arrow.add(upArrow, ring);
const haloTex = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0, "rgba(255,255,255,1)"); g.addColorStop(0.35, "rgba(255,255,255,.55)"); g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g; ctx.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
})();
const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: haloTex, color: COLORS.good, blending: THREE.AdditiveBlending, transparent: true, depthWrite: false, opacity: 0 }));
halo.scale.set(4.5, 4.5, 1);
arrow.add(halo);
const arrowLabel = new THREE.Group();
arrow.add(arrowLabel);
scene.add(arrow);

// ---------------------------------------------------------------- data
const cache = {};
let D = null;           // current dataset
let ph = 0;             // playhead (fractional frame index)
let playing = !RECORD;
let fps = 4;
let simTime = 0;        // seconds of animation clock (virtual in record mode)
let builtBase = -1;
let shown = null;       // {frame, at}

async function loadStock(tk) {
  if (!cache[tk]) {
    ui.loading.classList.remove("hidden");
    const raw = await (await fetch(DATASETS[tk].url)).json();
    cache[tk] = prepare(raw);
    ui.loading.classList.add("hidden");
  }
  const frac = D ? ph / (D.n - 1) : null;
  D = cache[tk];
  const m = D.meta;
  buildTerrain(Math.min(Math.max(D.reach, 12), 90));
  ph = frac === null ? m.first_prediction_frame : Math.round(frac * (D.n - 1));
  builtBase = -1; shown = null;
  ui.scrub.max = D.n - 1;
  const real = m.kind === "real";
  ui.ticker.textContent = m.display_name; ui.date.textContent = m.date;
  ui.badge.textContent = real ? "REAL DATA · your local LOBSTER files (do not redistribute)"
                              : "SYNTHETIC DATA · Hawkes-driven simulator (not market data)";
  ui.labelDef.textContent = "next 10 events";
  document.title = `${m.display_name} — Hawkes LOB Terrain (${real ? "real" : "synthetic"} data, out-of-sample predictions)`;
  for (const b of document.querySelectorAll(".toggle button")) b.classList.toggle("on", b.dataset.stock === tk);
  const tm = m.test_metrics, mb = m.majority_baseline;
  ui.hrOverall.textContent = `All test folds: accuracy ${tm.accuracy.mean.toFixed(3)} (always-flat ${mb.accuracy.mean.toFixed(3)}), ` +
    `macro-F1 ${tm.macro_f1.mean.toFixed(3)} ± ${tm.macro_f1.std.toFixed(3)} (always-flat ${mb.macro_f1.mean.toFixed(3)}).`;
  ui.src.textContent = `${m.source}. ` + (real ? `${m.ticker} ${m.date} ${m.window[0]}–${m.window[1]}, ` : "") +
    `${m.frames} snapshots (one every ~${m.frame_dt_seconds.toFixed(1)} s), up to 10 occupied levels per side. Model: ${m.model}.`;
  buildLamRows();
  buildSideLabels();
  updateRealtime();
}

function prepare(raw) {
  const n = raw.t.length;
  const mid = new Float64Array(n), cEma = new Float64Array(n);
  for (let f = 0; f < n; f++) mid[f] = (raw.bid[f] + raw.ask[f]) / 2;
  cEma[0] = mid[0];
  for (let f = 1; f < n; f++) cEma[f] = cEma[f - 1] + 0.12 * (mid[f] - cEma[f - 1]);
  const pred = new Int8Array(n).fill(-1);
  for (let f = 0; f < n; f++) if (raw.proba[f]) { const p = raw.proba[f]; pred[f] = p.indexOf(Math.max(...p)); }
  // rolling hit rate via prefix sums over the sequence of predicted frames
  const predCount = new Int32Array(n + 1), hits = [0], flatHits = [0];
  for (let f = 0; f < n; f++) {
    predCount[f + 1] = predCount[f] + (pred[f] >= 0 ? 1 : 0);
    if (pred[f] >= 0) {
      hits.push(hits[hits.length - 1] + (pred[f] === raw.y[f] ? 1 : 0));
      flatHits.push(flatHits[flatHits.length - 1] + (raw.y[f] === 1 ? 1 : 0));
    }
  }
  const dist = [];
  for (let f = 0; f < n; f += 3) {
    const md = (raw.bid[f] + raw.ask[f]) / 2;
    for (let k = 0; k < raw.boff[f].length; k++) {
      if (raw.boff[f][k] >= 0) dist.push(md - (raw.bid[f] - raw.boff[f][k]));
      if (raw.aoff[f][k] >= 0) dist.push(raw.ask[f] + raw.aoff[f][k] - md);
    }
  }
  dist.sort((a, b) => a - b);
  const reach = Math.ceil(dist[Math.floor(0.95 * (dist.length - 1))] || raw.meta.price_reach_ticks);
  let lamMax = 0;
  for (const row of raw.lam) for (const v of row) lamMax = Math.max(lamMax, v);
  return { ...raw, n, mid, cEma, pred, predCount, hits, flatHits, lamMax, reach };
}

// ---------------------------------------------------------------- terrain update
const tmpH = new Float32Array(400), tmpS = new Int8Array(400);
function fillTerrain(base) {
  const pos = terrain.geometry.attributes.position.array;
  const col = terrain.geometry.attributes.color.array;
  const lpos = midPts;
  const c0 = Math.round(D.cEma[base]);
  for (let j = 0; j < W; j++) {
    const f = base - (W - 1 - j);
    tmpH.fill(0, 0, P); tmpS.fill(0, 0, P);
    if (f >= 0) {
      for (let k = 0; k < 10; k++) {
        if (D.boff[f][k] >= 0) {
          const row = D.bid[f] - D.boff[f][k] - c0 + R;
          if (row >= 0 && row < P) { tmpH[row] = D.bsz[f][k]; tmpS[row] = 1; }
        }
        if (D.aoff[f][k] >= 0) {
          const row = D.ask[f] + D.aoff[f][k] - c0 + R;
          if (row >= 0 && row < P) { tmpH[row] = D.asz[f][k]; tmpS[row] = 2; }
        }
      }
    }
    for (let i = 0; i < P; i++) {
      const v = j * P + i;
      const h = tmpH[i] > 0 ? Math.min(1.2, Math.sqrt(tmpH[i] / D.meta.size_p99)) : 0;
      pos[3 * v + 1] = h * HEIGHT;
      const base3 = tmpS[i] === 1 ? COLORS.bid : tmpS[i] === 2 ? COLORS.ask : COLORS.floor;
      const shade = tmpS[i] ? 0.55 + 0.45 * Math.min(1, h) : 1;
      col[3 * v] = base3.r * shade; col[3 * v + 1] = base3.g * shade; col[3 * v + 2] = base3.b * shade;
    }
    const fm = Math.max(f, 0);
    lpos[3 * j] = (D.mid[fm] - c0) * SX;
    lpos[3 * j + 1] = 0.06;
    lpos[3 * j + 2] = -(W - 1 - j) * SZ;
  }
  const first = Math.max(0, (W - 1) - base);
  midLine.geometry.dispose();
  midLine.geometry = new LineGeometry();
  midLine.geometry.setPositions(lpos.subarray(3 * first));
  midLine.computeLineDistances();
  terrain.geometry.attributes.position.needsUpdate = true;
  terrain.geometry.attributes.color.needsUpdate = true;
  terrain.geometry.computeBoundingSphere();
  world.userData.c0 = c0;
}

function centerAt(phv) {
  const b = Math.floor(phv), fr = phv - b;
  const b1 = Math.min(b + 1, D.n - 1);
  return D.cEma[b] * (1 - fr) + D.cEma[b1] * fr;
}

function updatePriceLabels(center) {
  priceLabels.clear();
  const span = 2 * R;
  const step = [1, 2, 5, 10, 20, 25, 50, 100].find((s) => span / s <= 6) || 100;
  const lo = Math.ceil((center - R) / step) * step;
  for (let t = lo; t <= center + R; t += step) {
    const s = textSprite(D.meta.tick_usd ? fmtPrice(t) : `${t}`, "#b9b9b9", 40);
    s.position.set((t - center) * SX, 0.1, 1.6);
    priceLabels.add(s);
  }
  const ax = textSprite(D.meta.tick_usd ? "price →" : "price (ticks) →", "#8a8a8a", 36);
  ax.position.set(WIDTH / 2 + 2.2, 0.1, 1.6);
  priceLabels.add(ax);
}

function buildTimeLabels() {
  timeLabels.clear();
  const fpm = 60 / D.meta.frame_dt_seconds;              // frames per minute
  const every = Math.max(1, Math.round((W / fpm) / 4));  // ~4 labels
  for (let k = 0; k * fpm < W; k += every) {
    const s = textSprite(k === 0 ? "now" : `−${k} min`, "#8a8a8a", 36);
    s.position.set(-WIDTH / 2 - 2.2, 0.1, -k * fpm * SZ);
    timeLabels.add(s);
  }
}

function buildSideLabels() {
  sideLabels.clear();
  const b = textSprite("BIDS", "#1fa597", 48, 700), a = textSprite("ASKS", "#ef6a57", 48, 700);
  b.position.set(-WIDTH * 0.3, 0.3, -(W - 1) * SZ - 1.6);
  a.position.set(WIDTH * 0.3, 0.3, -(W - 1) * SZ - 1.6);
  sideLabels.add(b, a);
}

function setArrowLabel(text, color) {
  arrowLabel.clear();
  if (!text) return;
  const s = textSprite(text, color, 44, 700);
  s.position.set(0, 1.55, 0);
  arrowLabel.add(s);
}

// ---------------------------------------------------------------- panel
function fmtClock(sec) {
  const t = D.meta.t0_seconds + sec;
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  const hms = `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
  return D.meta.kind === "real" ? hms : `sim ${hms}`;
}

function buildLamRows() {
  ui.lamRows.innerHTML = "";
  for (const name of TYPES) {
    const row = document.createElement("div");
    row.className = "lam";
    row.innerHTML = `<span class="name">${name}</span><div class="bar"><i></i></div><span class="mono val">–</span><canvas width="540" height="32"></canvas>`;
    row.querySelector(".bar i").style.background = TYPE_SIDE[name] === "bid" ? "var(--bid)" : "var(--ask)";
    ui.lamRows.appendChild(row);
  }
}

function lamFrac(v) {      // log scale 0.1 .. lamMax
  const lo = Math.log(0.1), hi = Math.log(Math.max(D.lamMax, 1));
  return Math.max(0, Math.min(1, (Math.log(Math.max(v, 0.1)) - lo) / (hi - lo)));
}

function sparkline(cvs, series, colors, y0 = 0, y1 = 1) {
  const ctx = cvs.getContext("2d");
  const w = cvs.width, h = cvs.height;
  ctx.clearRect(0, 0, w, h);
  series.forEach((s, k) => {
    ctx.strokeStyle = colors[k]; ctx.lineWidth = 3; ctx.beginPath();
    let started = false;
    s.forEach((v, i) => {
      if (v === null || Number.isNaN(v)) { started = false; return; }
      const x = (i / Math.max(1, s.length - 1)) * w, y = h - 3 - ((v - y0) / (y1 - y0)) * (h - 6);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

function rolling(f) {
  const k = D.predCount[f + 1];
  if (k === 0) return null;
  const a = Math.max(0, k - ROLL);
  return { model: (D.hits[k] - D.hits[a]) / (k - a), base: (D.flatHits[k] - D.flatHits[a]) / (k - a), n: k - a };
}

function updatePanel(f, revealed) {
  ui.pClock.textContent = fmtClock(D.t[f]);
  ui.clock.textContent = fmtClock(D.t[f]);
  ui.pMid.textContent = fmtPrice(D.mid[f], 3);
  const sp = D.ask[f] - D.bid[f];
  ui.pSpread.textContent = `${sp} tick${sp === 1 ? "" : "s"}` + (D.meta.tick_usd ? ` ($${(sp * D.meta.tick_usd).toFixed(2)})` : "");
  if (!playing || RECORD) ui.scrub.value = f;

  const sf = shown ? shown.frame : f;
  const p = D.proba[sf];
  ui.train.classList.toggle("hidden", !!p);
  ui.pred.classList.toggle("hidden", !p);
  if (p) {
    for (let k = 0; k < 3; k++) {
      $(`pb-${k}`).style.width = `${(p[k] * 100).toFixed(1)}%`;
      $(`pv-${k}`).textContent = p[k].toFixed(2);
    }
    const names = ["down", "flat", "up"];
    const pr = D.pred[sf], y = D.y[sf];
    ui.outcome.textContent = revealed ? `${names[pr]} → ${names[y]}` : `${names[pr]} → …`;
    ui.verdict.className = "verdict" + (revealed ? (pr === y ? " good" : " bad") : "");
    ui.verdict.textContent = revealed ? (pr === y ? "✓ right" : "✗ wrong") : " ";
  }

  const r = rolling(f);
  ui.hrModel.textContent = r ? `${(100 * r.model).toFixed(1)}%` : "–";
  ui.hrBase.textContent = r ? `${(100 * r.base).toFixed(1)}%` : "–";
  // sparkline of the rolling hit rate over the last W frames
  const ms = [], bs = [];
  for (let g = Math.max(0, f - W + 1); g <= f; g++) {
    const rr = D.pred[g] >= 0 ? rolling(g) : null;
    ms.push(rr ? rr.model : null); bs.push(rr ? rr.base : null);
  }
  sparkline(ui.hrSpark, [bs, ms], [COLORS.base, COLORS.model]);

  const rows = ui.lamRows.children;
  for (let k = 0; k < 6; k++) {
    const v = D.lam[f][k];
    rows[k].querySelector(".bar i").style.width = `${(100 * lamFrac(v)).toFixed(1)}%`;
    rows[k].querySelector(".val").textContent = v >= 100 ? v.toFixed(0) : v.toFixed(1);
    const hist = [];
    for (let g = Math.max(0, f - W + 1); g <= f; g++) hist.push(lamFrac(D.lam[g][k]));
    sparkline(rows[k].querySelector("canvas"), [hist], [TYPE_SIDE[TYPES[k]] === "bid" ? "#1fa597" : "#ef6a57"]);
  }
  ui.lamNote.textContent = D.lam_in_sample[f]
    ? "This period is the first training window: λ here is in-sample. Later folds are fitted on earlier data only."
    : "Fitted on each fold's training window only; λ at t uses events strictly before t.";
}

function updateRealtime() {
  ui.realtime.textContent = `≈ ${(fps * D.meta.frame_dt_seconds).toFixed(0)}× real time`;
}

// ---------------------------------------------------------------- main loop
function step(dt) {
  if (!D) return;
  simTime += dt;
  if (playing) {
    ph += dt * fps;
    if (ph >= D.n - 1) ph = D.meta.first_prediction_frame;      // loop
  }
  ph = Math.max(0, Math.min(ph, D.n - 1));
  const base = Math.floor(ph), frac = playing ? ph - base : 0;
  if (base !== builtBase) {
    fillTerrain(base);
    builtBase = base;
    // show a new prediction at most every PRED_HOLD seconds (or immediately when paused)
    if (D.proba[base] && (!shown || !playing || simTime - shown.at >= PRED_HOLD)) shown = { frame: base, at: simTime };
    if (!D.proba[base]) shown = null;
    buildTimeLabels(0);
  }
  const center = centerAt(base + frac);
  world.position.set(-(center - world.userData.c0) * SX, 0, frac * SZ);
  updatePriceLabels(center);
  timeLabels.position.z = frac * SZ;

  // arrow above the current mid at the front edge
  const revealed = shown && (!playing || simTime - shown.at >= REVEAL);
  if (shown) {
    const f = shown.frame, p = D.proba[f], pr = D.pred[f];
    arrow.visible = true;
    arrow.position.set((D.mid[base] - center) * SX, HEIGHT * 1.25, -0.5);
    const conf = p[pr];
    const s = 0.55 + 0.9 * conf;
    arrow.scale.set(s, s, s);
    upArrow.visible = pr !== 1; ring.visible = pr === 1;
    upArrow.rotation.z = pr === 0 ? Math.PI : 0;
    upArrow.position.y = pr === 0 ? -0.4 : 0.4;
    arrowMat.emissiveIntensity = 0.35 + 0.5 * conf + 0.25 * Math.sin(simTime * 6);
    if (revealed) {
      const ok = pr === D.y[f];
      const age = playing ? simTime - shown.at - REVEAL : 0.25;
      halo.material.color.set(ok ? COLORS.good : COLORS.bad);
      halo.material.opacity = Math.max(0.15, Math.exp(-age / 0.45));
      const hs = 4 + 2.5 * Math.exp(-age / 0.3);
      halo.scale.set(hs, hs, 1);
      setArrowLabel(ok ? "✓ right" : "✗ wrong", ok ? COLORS.good : COLORS.bad);
    } else {
      halo.material.opacity = 0;
      setArrowLabel(`P=${conf.toFixed(2)}`, "#d0d0d0");
    }
  } else {
    arrow.visible = false;
  }
  updatePanel(base, revealed);
  controls.update();
  renderer.render(scene, camera);
}

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  midMat.resolution.set(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

let last = performance.now();
function loop(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  step(dt);
  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------- controls
function setPlaying(v) { playing = v; ui.play.textContent = v ? "❚❚" : "▶"; builtBase = -1; }
ui.play.addEventListener("click", () => setPlaying(!playing));
ui.speed.addEventListener("change", () => { fps = +ui.speed.value; updateRealtime(); });
ui.scrub.addEventListener("input", () => { setPlaying(false); ph = +ui.scrub.value; builtBase = -1; });
$("reset").addEventListener("click", resetCamera);
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT" && e.target.type !== "range") return;
  if (e.code === "Space") { e.preventDefault(); setPlaying(!playing); }
  if (e.code === "ArrowRight") { setPlaying(false); ph = Math.min(D.n - 1, Math.floor(ph) + 1); builtBase = -1; }
  if (e.code === "ArrowLeft") { setPlaying(false); ph = Math.max(0, Math.floor(ph) - 1); builtBase = -1; }
});

// ---------------------------------------------------------------- boot + record API
resize();
// record mode (README GIF) never lists local real data unless explicitly asked (&real=1)
await discoverDatasets(!RECORD || params.has("real"));
const want = params.get("stock");
await loadStock(want && DATASETS[want] ? want : "SYNTH");
setPlaying(!RECORD);
if (RECORD) {
  document.body.classList.add("record");
  window.viz = {
    async setStock(tk) { await loadStock(tk); },
    play(v = true) { setPlaying(v); },
    seek(frame) { ph = frame; builtBase = -1; },
    speed(v) { fps = v; ui.speed.value = String(v); updateRealtime(); },
    tick(dt) { step(dt); },
    orbit(theta, phi, radius) {     // spherical camera around the home target
      const t = HOME.target;
      camera.position.set(t.x + radius * Math.sin(phi) * Math.sin(theta), t.y + radius * Math.cos(phi),
                          t.z + radius * Math.sin(phi) * Math.cos(theta));
      controls.target.copy(t); controls.update();
    },
    get frame() { return Math.floor(ph); },
    get meta() { return D.meta; },
  };
  step(0);
  window.vizReady = true;
} else {
  requestAnimationFrame(loop);
}
