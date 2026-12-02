// Screenshot a page at a given viewport (headless Chrome via puppeteer-core).
//   node viz/tools/shot.mjs --url http://127.0.0.1:8765/ --out shot.png [--width 1280] [--height 720] [--wait 3000] [--scale 1]
import fs from "node:fs";
import puppeteer from "puppeteer-core";

const arg = (k, d) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? process.argv[i + 1] : d; };
const CHROME = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "/usr/bin/google-chrome",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find((p) => fs.existsSync(p));
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--use-angle=swiftshader"] });
const page = await browser.newPage();
await page.setViewport({ width: Number(arg("width", 1280)), height: Number(arg("height", 720)),
  deviceScaleFactor: Number(arg("scale", 1)) });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
await page.goto(arg("url", "http://127.0.0.1:8765/"), { waitUntil: "networkidle0" });
await new Promise((r) => setTimeout(r, Number(arg("wait", 3000))));
const sel = arg("selector", null);
if (sel) await (await page.$(sel)).screenshot({ path: arg("out", "shot.png") });
else await page.screenshot({ path: arg("out", "shot.png"), fullPage: arg("full", "0") === "1" });
await browser.close();
if (errors.length) { console.error("page errors:", errors); process.exitCode = 1; }
console.log(`saved ${arg("out", "shot.png")}`);
