// Record the viz to PNG frames with headless Chrome (deterministic virtual clock).
//
//   python -m http.server 8765 -d viz        # in another terminal
//   node viz/tools/record.mjs --out <frames dir> [--stocks SYNTH] [--seconds 26] [--shot] [--chrome <path>]
//
// Then assemble the GIF:  python viz/tools/make_gif.py <frames dir> docs/viz.gif
import fs from "node:fs";
import path from "node:path";
import puppeteer from "puppeteer-core";

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, arr) => {
  if (a.startsWith("--")) acc.push([a.slice(2), arr[i + 1] && !arr[i + 1].startsWith("--") ? arr[i + 1] : true]);
  return acc;
}, []));
const OUT = args.out || "frames";
const URL = args.url || "http://localhost:8765/";
const CHROME = args.chrome || [
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/google-chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
].find((p) => fs.existsSync(p));
const FPS = 10;
const W = 1280, H = 720;

fs.mkdirSync(OUT, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: true,
  args: ["--use-angle=swiftshader"],
});
const page = await browser.newPage();
await page.setViewport({ width: W, height: H, deviceScaleFactor: 1 });
page.on("console", (m) => { if (m.type() === "error") console.error("page:", m.text()); });
page.on("pageerror", (e) => console.error("page error:", e.message));
const wantsReal = String(args.stocks || "SYNTH").split(",").some((s) => s !== "SYNTH");
await page.goto(`${URL}?record=1${wantsReal ? "&real=1" : ""}`, { waitUntil: "networkidle0" });
await page.waitForFunction("window.vizReady === true", { timeout: 60000 });

let n = 0;
async function shot() {
  await page.screenshot({ path: path.join(OUT, `f${String(n++).padStart(4, "0")}.png`) });
}

// scenario: the listed datasets back to back (default: the synthetic demo only -- the public GIF).
// `--stocks AAPL,MSFT` records local real-data JSON; keep that GIF private (LOBSTER terms).
const stocks = String(args.stocks || "SYNTH").split(",");
const SECONDS = args.shot ? 1.2 : Number(args.seconds || 26);
const scenes = stocks.map((stock, k) => ({ stock, seconds: SECONDS / stocks.length, startOffset: 120 + 40 * k }));
let t = 0;
const total = scenes.reduce((s, x) => s + x.seconds, 0);
for (const sc of scenes) {
  await page.evaluate(async (s) => {
    await window.viz.setStock(s.stock);
    window.viz.seek(window.viz.meta.first_prediction_frame + s.startOffset);
    window.viz.speed(4);
    window.viz.play(true);
  }, sc);
  for (let i = 0; i < Math.round(sc.seconds * FPS); i++) {
    const u = t / total;
    await page.evaluate((u) => {
      // short orbit sweep in the first ~4 s (shows the 3D shape), then a static camera
      const k = Math.min(1, u / 0.16), e = k * k * (3 - 2 * k);
      window.viz.orbit(-0.55 + 0.45 * e, 0.86 - 0.12 * e, 33);
      window.viz.tick(1 / 10);
    }, u);
    await shot();
    t += 1 / FPS;
  }
}
await browser.close();
console.log(`wrote ${n} frames to ${OUT}`);
