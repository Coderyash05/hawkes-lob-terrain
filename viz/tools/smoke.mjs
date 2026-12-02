// Interactive smoke test: synthetic demo loads by default, autoplay advances, scrub pauses + seeks,
// space toggles play, dataset toggle works when local real data exists, no page errors.
//   node viz/tools/smoke.mjs --url http://127.0.0.1:8765/ [--shot out.png]
import fs from "node:fs";
import puppeteer from "puppeteer-core";

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const URL = arg("url", "http://127.0.0.1:8765/");
const CHROME = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find((p) => fs.existsSync(p));
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--use-angle=swiftshader"] });
const page = await browser.newPage();
await page.setViewport({ width: 1280, height: 720 });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
// 404s are expected: favicon, and data/manifest.json when no local real data exists
page.on("console", (m) => { if (m.type() === "error" && !m.text().includes("404")) errors.push(m.text()); });
await page.goto(URL, { waitUntil: "networkidle0" });
await page.waitForFunction(() => document.getElementById("loading").classList.contains("hidden"), { timeout: 60000 });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const text = (sel) => page.$eval(sel, (e) => e.textContent);
const check = (name, ok) => { console.log(`${ok ? "PASS" : "FAIL"} ${name}`); if (!ok) process.exitCode = 1; };

check(`synthetic demo is the default (${await text("#title-ticker")})`, (await text("#title-ticker")) === "Synthetic");
check(`synthetic badge shown`, (await text("#badge-data")).startsWith("SYNTHETIC DATA"));
check(`synthetic prices in ticks (${await text("#p-mid")})`, (await text("#p-mid")).endsWith("ticks"));
const c0 = await text("#clock");
await sleep(2500);
const c1 = await text("#clock");
check(`autoplay advances (${c0} -> ${c1})`, c0 !== c1);
await page.$eval("#scrub", (e) => { e.value = 1500; e.dispatchEvent(new Event("input")); });
await sleep(400);
check("scrub pauses playback", (await text("#play")) === "▶");
const c2 = await text("#clock");
check(`scrub seeks (${c2})`, c2 !== c1);
await page.keyboard.press("Space");
await sleep(300);
check("space toggles play", (await text("#play")) === "❚❚");

const buttons = await page.$$eval("#stocks button", (bs) => bs.map((b) => b.dataset.stock));
if (buttons.length > 1) {
  const tk = buttons.find((b) => b !== "SYNTH");
  await page.click(`#stocks button[data-stock="${tk}"]`);
  await page.waitForFunction((t) => document.getElementById("title-ticker").textContent === t, { timeout: 30000 }, tk);
  await sleep(400);
  check(`local real dataset ${tk} loads (mid ${await text("#p-mid")})`, (await text("#p-mid")).startsWith("$"));
  check("real-data badge shown", (await text("#badge-data")).startsWith("REAL DATA"));
} else {
  check("dataset toggle hidden when only synthetic data exists",
    await page.$eval("#stocks", (e) => e.classList.contains("hidden")));
}
if (arg("shot")) await page.screenshot({ path: arg("shot") });
check(`no page errors ${errors.length ? JSON.stringify(errors) : ""}`, errors.length === 0);
await browser.close();
