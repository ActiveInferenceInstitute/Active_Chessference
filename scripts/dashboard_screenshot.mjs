// Drive the dashboard in the pre-installed Chromium and save screenshots.
// Usage: node scripts/dashboard_screenshot.mjs <url> <out.png> [phone.png] [dark.png]
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

// "-" (or a missing argument) skips the optional captures.
const [url, out, phoneArg, darkArg] = process.argv.slice(2);
const phoneOut = phoneArg && phoneArg !== "-" ? phoneArg : null;
const darkOut = darkArg && darkArg !== "-" ? darkArg : null;
const browser = await chromium.launch();
const errors = [];

async function playTwoMoves(page) {
  await page.goto(url);
  await page.waitForSelector('#play-board [data-square="e2"]');
  for (const [from, to] of [["e2", "e4"], ["d2", "d4"]]) {
    const before = await page.locator("#play-moves li").count();
    await page.click(`#play-board [data-square="${from}"]`);
    await page.click(`#play-board [data-square="${to}"]`);
    await page.waitForFunction((n) => document.querySelectorAll("#play-moves li").length >= n + 2, before);
  }
  await page.waitForSelector("#play-table table");
}

const desktop = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 2 });
desktop.on("pageerror", (e) => errors.push(String(e)));
desktop.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
await playTwoMoves(desktop);
await desktop.screenshot({ path: out, fullPage: true });

if (phoneOut) {
  const phone = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  phone.on("pageerror", (e) => errors.push(String(e)));
  await playTwoMoves(phone);
  const overflow = await phone.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  if (overflow > 0) errors.push(`phone layout overflows horizontally by ${overflow}px`);
  await phone.screenshot({ path: phoneOut, fullPage: true });
}

if (darkOut) {
  const dark = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1, colorScheme: "dark" });
  await dark.goto(url);
  await dark.click("#tab-models");
  await dark.waitForSelector("#model-list button");
  await dark.click("#model-list li:nth-child(2) button");
  await dark.waitForSelector("#model-detail .heatmap");
  await dark.screenshot({ path: darkOut, fullPage: false });
}

await browser.close();
if (errors.length) {
  console.error(errors.join("\n"));
  process.exit(1);
}
console.log("ok");
