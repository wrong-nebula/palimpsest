import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { fileURLToPath, pathToFileURL } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");

const CHROME = path.join(
  os.homedir(),
  "Library/Caches/ms-playwright/chromium_headless_shell-1208/chrome-headless-shell-mac-arm64/chrome-headless-shell",
);
const HTML_DIR =
  "/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work/x_cards_build";
const OUT_DIR = path.join(REPO_ROOT, "viewer", "public", "cards");
const PORT = 9344;

const filterArgs = new Set(process.argv.slice(2));
const files = fs
  .readdirSync(HTML_DIR)
  .filter((f) => f.endsWith(".html"))
  .sort()
  .filter((f) => filterArgs.size === 0 || [...filterArgs].some((k) => f.includes(k)));

const TMP_PROFILE =
  "/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/cdp_profile_tmp";
fs.mkdirSync(TMP_PROFILE, { recursive: true });

const proc = spawn(
  CHROME,
  [
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${TMP_PROFILE}`,
    "--headless",
    "--hide-scrollbars",
    "--no-sandbox",
    "--disable-gpu",
    "--font-render-hinting=none",
  ],
  { stdio: ["ignore", "ignore", "pipe"] }
);

const wsUrl = await new Promise((resolve, reject) => {
  let buf = "";
  const timer = setTimeout(() => reject(new Error("Chrome CDP startup timeout")), 10000);
  proc.stderr.on("data", (chunk) => {
    buf += chunk.toString();
    const m = buf.match(/ws:\/\/127\.0\.0\.1:\d+\/devtools\/browser\/[a-z0-9-]+/i);
    if (m) {
      clearTimeout(timer);
      resolve(m[0]);
    }
  });
});

// Create page target via HTTP JSON endpoint
const newTabResp = await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" });
const tabInfo = await newTabResp.json();
const ws = new WebSocket(tabInfo.webSocketDebuggerUrl);
await new Promise((res, rej) => {
  ws.addEventListener("open", res, { once: true });
  ws.addEventListener("error", rej, { once: true });
});

let nextId = 1;
const pending = new Map();
const events = new Map();

ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data.toString());
  if (msg.id && pending.has(msg.id)) {
    const { resolve, reject } = pending.get(msg.id);
    pending.delete(msg.id);
    if (msg.error) reject(new Error(msg.error.message));
    else resolve(msg.result);
  } else if (msg.method && events.has(msg.method)) {
    const cbs = events.get(msg.method);
    events.delete(msg.method);
    cbs.forEach((fn) => fn(msg.params));
  }
});

function send(method, params = {}) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

function onceEvent(method) {
  return new Promise((resolve) => {
    const arr = events.get(method) || [];
    arr.push(resolve);
    events.set(method, arr);
  });
}

await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", {
  width: 1200,
  height: 675,
  deviceScaleFactor: 2,
  mobile: false,
});

fs.mkdirSync(OUT_DIR, { recursive: true });

for (const fname of files) {
  const slug = fname.replace(/\.html$/, "");
  const fileUrl = pathToFileURL(path.join(HTML_DIR, fname)).href;
  const loadP = onceEvent("Page.loadEventFired");
  await send("Page.navigate", { url: fileUrl });
  await loadP;
  await send("Runtime.evaluate", {
    expression: `Promise.all([document.fonts.ready, ...Array.from(document.images).map(i => i.decode().catch(() => {}))]).then(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))`,
    awaitPromise: true,
  });
  const shot = await send("Page.captureScreenshot", {
    format: "png",
    clip: { x: 0, y: 0, width: 1200, height: 675, scale: 1 },
  });
  const outPath = path.join(OUT_DIR, `${slug}.png`);
  fs.writeFileSync(outPath, Buffer.from(shot.data, "base64"));
  const kb = Math.round(fs.statSync(outPath).size / 1024);
  console.log(`[Card PNG] ${slug}.png (${kb} KB)`);
}

ws.close();
proc.kill("SIGTERM");
setTimeout(() => {
  fs.rmSync(TMP_PROFILE, { recursive: true, force: true });
}, 300);
