// UFO flight console relay: the same console page for everyone, view only.
// Only the PC that is on the drone's WiFi runs flights (console.py on localhost). That PC pushes here:
// the page, the live state, camera frames and the flight files. Visitors get the page with no run/stop/connect.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";

const PORT = +(process.env.PORT || 3600);
const TOKEN = process.env.UFO_TOKEN || "";
const DIR = process.env.DATA_DIR || "/var/lib/ufo-relay";
const MAX_TOTAL_MB = +(process.env.MAX_TOTAL_MB || 800);
const MEDIA = path.join(DIR, "media");
fs.mkdirSync(MEDIA, { recursive: true });

const readJson = (f, d) => { try { return JSON.parse(fs.readFileSync(path.join(DIR, f), "utf8")); } catch { return d; } };
let page = fs.existsSync(path.join(DIR, "page.html")) ? fs.readFileSync(path.join(DIR, "page.html"), "utf8") : null;
let runs = readJson("runs.json", []);
let flows = readJson("flows.json", {});
let state = null, stateT = 0, frame = null, frameT = 0;
const viewers = new Set();

const MEDIA_RE = /^\d{8}\/[\w.-]+\.(mp4|csv|jpg|json)$/;
const CTYPE = { mp4: "video/mp4", csv: "text/plain; charset=utf-8", jpg: "image/jpeg", json: "application/json; charset=utf-8" };

function send(res, code, body = "", ctype = "application/json") {
  res.writeHead(code, { "Content-Type": ctype, "Cache-Control": "no-store" });
  res.end(body);
}

function body(req, limit) {
  return new Promise((ok, bad) => {
    const parts = []; let n = 0;
    req.on("data", c => { n += c.length; if (n > limit) { bad(new Error("too big")); req.destroy(); } else parts.push(c); });
    req.on("end", () => ok(Buffer.concat(parts)));
    req.on("error", bad);
  });
}

function viewPage() {
  if (!page) return "<!doctype html><meta charset=utf-8><body style='background:#14171c;color:#ddd;font-family:sans-serif;direction:rtl;padding:30px'>המחשב שמחובר לרחפן עוד לא התחבר לשרת.</body>";
  return page.replace("<script>", "<script>window.VIEW=1;</script><script>");
}

function viewState() {
  const age = stateT ? (Date.now() - stateT) / 1000 : 99;
  if (!state) return { pc_age: age, running: false, options: [], log: [], current: null, tele: {}, internet: false, drone_age: 99, video_age: 99 };
  const s = { ...state, pc_age: age };
  if (age > 5) { s.drone_age = 99; s.video_age = 99; s.running = false; }
  return s;
}

function trimMedia() {
  const files = [];
  for (const day of fs.readdirSync(MEDIA)) {
    for (const f of fs.readdirSync(path.join(MEDIA, day))) {
      const p = path.join(MEDIA, day, f), st = fs.statSync(p);
      files.push({ p, size: st.size, t: st.mtimeMs });
    }
  }
  let total = files.reduce((a, f) => a + f.size, 0);
  files.sort((a, b) => a.t - b.t);
  while (total > MAX_TOTAL_MB * 1e6 && files.length) { const f = files.shift(); fs.unlinkSync(f.p); total -= f.size; }
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, "http://x");
  const p = url.pathname;
  try {
    if (req.method === "GET") {
      if (p === "/") return send(res, 200, viewPage(), "text/html; charset=utf-8");
      if (p === "/state") return send(res, 200, JSON.stringify(viewState()));
      if (p === "/runs") return send(res, 200, JSON.stringify(runs));
      if (p === "/flow") {                          // flowcharts are made on the drone PC and pushed here
        const doc = flows[url.searchParams.get("p") || ""] || null;
        return send(res, 200, JSON.stringify({ doc, building: false, queued: !doc, error: null, flying: false }));
      }
      if (p.startsWith("/media/")) {
        const rel = decodeURIComponent(p.slice(7));
        const f = path.join(MEDIA, rel);
        if (!MEDIA_RE.test(rel) || !fs.existsSync(f)) return send(res, 404, "{}");
        const size = fs.statSync(f).size, ctype = CTYPE[rel.split(".").pop()];
        const m = /bytes=(\d*)-(\d*)/.exec(req.headers.range || "");
        if (m) {                                   // video seeking in the replay needs ranges
          const a = m[1] ? +m[1] : 0, b = m[2] ? Math.min(+m[2], size - 1) : size - 1;
          res.writeHead(206, { "Content-Type": ctype, "Content-Range": `bytes ${a}-${b}/${size}`, "Accept-Ranges": "bytes", "Content-Length": b - a + 1 });
          return fs.createReadStream(f, { start: a, end: b }).pipe(res);
        }
        res.writeHead(200, { "Content-Type": ctype, "Content-Length": size, "Accept-Ranges": "bytes" });
        return fs.createReadStream(f).pipe(res);
      }
      if (p === "/stream") {
        res.writeHead(200, { "Content-Type": "multipart/x-mixed-replace; boundary=f", "Cache-Control": "no-store" });
        viewers.add(res);
        if (frame) writeFrame(res, frame);
        req.on("close", () => viewers.delete(res));
        return;
      }
      if (p === "/push/have") {
        if (!TOKEN || req.headers["x-token"] !== TOKEN) return send(res, 403, "{}");
        const have = [];
        for (const day of fs.readdirSync(MEDIA)) for (const f of fs.readdirSync(path.join(MEDIA, day))) have.push(`${day}/${f}`);
        return send(res, 200, JSON.stringify(have));
      }
      return send(res, 404, "{}");
    }
    if (req.method === "POST") {
      if (!p.startsWith("/push/")) return send(res, 403, JSON.stringify({ ok: false, why: "view only" }));
      if (!TOKEN || req.headers["x-token"] !== TOKEN) return send(res, 403, "{}");
      if (p === "/push/frame") {
        frame = await body(req, 400e3); frameT = Date.now();
        for (const v of viewers) writeFrame(v, frame);
        return send(res, 200, "{}");
      }
      if (p === "/push/state") {
        const d = JSON.parse((await body(req, 2e6)).toString("utf8"));
        state = d.state; stateT = Date.now();
        if (d.runs) { runs = d.runs; fs.writeFileSync(path.join(DIR, "runs.json"), JSON.stringify(runs)); }
        if (d.flows) { flows = d.flows; fs.writeFileSync(path.join(DIR, "flows.json"), JSON.stringify(flows)); }
        return send(res, 200, "{}");
      }
      if (p === "/push/page") {
        page = (await body(req, 2e6)).toString("utf8");
        fs.writeFileSync(path.join(DIR, "page.html"), page);
        return send(res, 200, "{}");
      }
      if (p === "/push/media") {
        const rel = url.searchParams.get("f") || "";
        if (!MEDIA_RE.test(rel)) return send(res, 400, "{}");
        const data = await body(req, 80e6);
        fs.mkdirSync(path.join(MEDIA, rel.split("/")[0]), { recursive: true });
        fs.writeFileSync(path.join(MEDIA, rel), data);
        trimMedia();
        return send(res, 200, "{}");
      }
      return send(res, 404, "{}");
    }
    send(res, 405, "{}");
  } catch (e) {
    send(res, 500, JSON.stringify({ error: String(e.message || e) }));
  }
});

function writeFrame(res, b) {
  try { res.write(`--f\r\nContent-Type: image/jpeg\r\nContent-Length: ${b.length}\r\n\r\n`); res.write(b); res.write("\r\n"); }
  catch { viewers.delete(res); }
}

server.listen(PORT, "127.0.0.1", () => console.log(`ufo relay on ${PORT}`));
