// Headless smoke test: build the frontend, serve dist/ from an in-process
// static server (no external preview subprocess to orphan), drive it with
// playwright-core (Brave locally if present, else bundled Chromium), and
// assert the wizard's first screen renders.
//
// Browser choice:
//   1. $PLAYWRIGHT_BRAVE_PATH (explicit)
//   2. Brave at the default install path (Windows/macOS/Linux guesses)
//   3. playwright-core's bundled Chromium (needs `npx playwright-core install chromium`)
import { execSync } from "node:child_process";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const guiDir = dirname(dirname(fileURLToPath(import.meta.url)));
const distDir = join(guiDir, "dist");
const PORT = 4173;
const BASE = `http://127.0.0.1:${PORT}/`;

function braveCandidates() {
  const list = [];
  if (process.platform === "win32") {
    list.push("C:\\Program Files\\BraveSoftware\\Brave-Browser\\Application\\brave.exe");
    if (process.env.LOCALAPPDATA) {
      list.push(join(process.env.LOCALAPPDATA, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"));
    }
  } else if (process.platform === "darwin") {
    list.push("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser");
  } else {
    list.push("/usr/bin/brave-browser", "/usr/bin/brave");
  }
  return list;
}

function resolveBrowserExe() {
  if (process.env.PLAYWRIGHT_BRAVE_PATH) return process.env.PLAYWRIGHT_BRAVE_PATH;
  for (const p of braveCandidates()) {
    if (existsSync(p)) return p;
  }
  return undefined; // playwright-core bundled chromium
}

const MIME = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
  ".map": "application/json",
};

async function startServer() {
  const server = createServer(async (req, res) => {
    try {
      const urlPath = decodeURIComponent(new URL(req.url ?? "/", "http://x").pathname);
      let rel = normalize(urlPath).replace(/^(\.\.[/\\])+/, "");
      if (rel === "/" || rel === "\\" || rel === "") rel = "index.html";
      let file = join(distDir, rel);
      let data;
      try {
        data = await readFile(file);
      } catch {
        file = join(distDir, "index.html");
        data = await readFile(file);
      }
      res.writeHead(200, { "Content-Type": MIME[extname(file)] || "application/octet-stream" });
      res.end(data);
    } catch (e) {
      res.writeHead(500, { "Content-Type": "text/plain" });
      res.end(String(e));
    }
  });
  await new Promise((resolve) => server.listen(PORT, "127.0.0.1", resolve));
  return server;
}

async function main() {
  console.log("building frontend (npm run build)…");
  execSync("npm run build", { cwd: guiDir, stdio: "inherit" });

  const server = await startServer();
  console.log(`static server on ${BASE}`);
  let browser;
  try {
    const exe = resolveBrowserExe();
    console.log(`launching ${exe ?? "bundled chromium"} (headless)…`);
    browser = await chromium.launch({
      executablePath: exe,
      headless: true,
      timeout: 60_000,
      args: ["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--disable-extensions"],
    });
    const page = await browser.newPage();
    page.on("pageerror", (e) => console.log("[pageerror]", String(e)));
    await page.goto(BASE, { waitUntil: "domcontentloaded", timeout: 30_000 });
    await page.getByRole("heading", { name: "WeightSmithy Wizard" }).waitFor({ timeout: 15_000 });
    await page.getByRole("heading", { name: "Environment check" }).waitFor({ timeout: 15_000 });
    await page.screenshot({ path: join(guiDir, "e2e", "smoke.png") });
    console.log("SMOKE PASSED (screenshot: e2e/smoke.png)");
  } finally {
    if (browser) await browser.close().catch(() => {});
    server.close();
  }
}

main().catch((e) => {
  console.error("SMOKE FAILED:", e);
  process.exit(1);
});
