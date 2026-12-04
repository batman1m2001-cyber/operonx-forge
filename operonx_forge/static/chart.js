// Metric charts: one small line chart per metric (one series each: the title names it, no legend).
import { h, s, fmtNum } from "./lib.js";

const fmtTick = (v) => { const a = Math.abs(v); if (a === 0) return "0"; if (a >= 1e6 || a < 1e-3) return v.toExponential(1).replace("e+", "e"); return String(+v.toPrecision(3)); };

export function metricCharts(rows) {
  if (!rows.length) return [];
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))].filter((k) => k !== "step" && k !== "t" && rows.some((r) => typeof r[k] === "number"));
  const series = keys.map((k) => [k, rows.map((r, n) => ({ x: r.step ?? n, y: r[k] })).filter((p) => typeof p.y === "number" && isFinite(p.y))]);
  const once = series.filter(([, pts]) => pts.length === 1);
  if (!keys.length) return [];
  const showTable = h("button", { onclick: () => { tbl.hidden = !tbl.hidden; showTable.textContent = tbl.hidden ? "Show as table" : "Hide table"; } }, "Show as table");
  const tbl = h("div", { class: "card", hidden: true, style: "max-height:320px;overflow:auto;margin-top:12px" }, h("table", {},
    h("thead", {}, h("tr", {}, h("th", {}, "step"), keys.map((k) => h("th", { class: "num" }, k)))),
    h("tbody", {}, rows.slice(-500).map((r, n) => h("tr", {}, h("td", {}, r.step ?? n), keys.map((k) => h("td", { class: "num" }, r[k] == null ? "" : fmtNum(r[k]))))))));
  return [h("h3", { class: "row" }, "Metrics", h("span", { class: "dim", style: "text-transform:none;letter-spacing:0;font-weight:400" }, `${rows.length} points`)),
    h("div", { class: "charts" }, series.filter(([, pts]) => pts.length > 1).map(([k, pts]) => lineChart(k, pts))),
    once.length ? h("dl", { class: "facts", style: "margin-top:12px" }, once.map(([k, pts]) => h("div", {}, h("dt", {}, k), h("dd", {}, fmtNum(pts[0].y) + (pts[0].x != null ? ` (step ${pts[0].x})` : ""))))) : "",
    h("div", { style: "margin-top:8px" }, showTable), tbl];
}
function niceTicks(lo, hi, n = 3) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const step0 = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(step0)), step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const a = Math.floor(lo / step) * step, out = [];
  for (let v = a; v <= hi + step * 0.5; v += step) out.push(+v.toPrecision(12));
  return out;
}
export function lineChart(name, pts) {
  const W = 340, H = 150, L = 44, R = 10, T = 8, B = 22;
  let draw = pts;
  if (pts.length > 600) { const k = Math.ceil(pts.length / 600); draw = pts.filter((_, n) => n % k === 0 || n === pts.length - 1); }
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const x0 = Math.min(...xs), x1 = Math.max(...xs) === x0 ? x0 + 1 : Math.max(...xs);
  const yt = niceTicks(Math.min(...ys), Math.max(...ys));
  const y0 = yt[0], y1 = yt[yt.length - 1];
  const X = (x) => L + (x - x0) / (x1 - x0) * (W - L - R), Y = (y) => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0", "aria-label": `${name} over ${pts.length} steps, last ${fmtNum(ys[ys.length - 1])}` });
  for (const v of yt) {
    svg.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: "var(--grid)", "stroke-width": 1 }));
    const t = s("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end", "font-size": 10.5, fill: "var(--ink-2)" }); t.textContent = fmtTick(v); svg.append(t);
  }
  svg.append(s("line", { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: "var(--axis)", "stroke-width": 1 }));
  for (const [v, anchor] of [[x0, "start"], [x1, "end"]]) { const t = s("text", { x: X(v), y: H - 6, "text-anchor": anchor, "font-size": 10.5, fill: "var(--ink-2)" }); t.textContent = fmtNum(v); svg.append(t); }
  svg.append(s("path", { d: draw.map((p, n) => (n ? "L" : "M") + X(p.x).toFixed(1) + "," + Y(p.y).toFixed(1)).join(""), fill: "none", stroke: "var(--series-1)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  const cross = s("line", { y1: T, y2: H - B, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" });
  const dot = s("circle", { r: 4, fill: "var(--series-1)", stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" });
  const hit = s("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  svg.append(cross, dot, hit);
  const tip = h("div", { class: "tip" });
  const box = h("div", { class: "card chart" }, h("div", { class: "title" }, name, h("span", {}, "last " + fmtNum(ys[ys.length - 1]))), svg, tip);
  let cur = pts.length - 1;
  const show = (n) => {
    cur = Math.max(0, Math.min(pts.length - 1, n)); const p = pts[cur];
    cross.setAttribute("x1", X(p.x)); cross.setAttribute("x2", X(p.x)); dot.setAttribute("cx", X(p.x)); dot.setAttribute("cy", Y(p.y));
    cross.setAttribute("visibility", "visible"); dot.setAttribute("visibility", "visible");
    tip.replaceChildren(h("b", {}, fmtNum(p.y)), h("br"), h("span", { class: "k" }), h("span", { class: "dim" }, `${name} · step ${p.x}`));
    tip.style.display = "block";
    const r = svg.getBoundingClientRect(), px = X(p.x) / W * r.width;
    tip.style.left = Math.min(Math.max(px + 14 - 0, 8), r.width - tip.offsetWidth + 6) + "px"; tip.style.top = "30px";
  };
  const hide = () => { cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); tip.style.display = "none"; };
  const nearest = (ev) => {
    const r = svg.getBoundingClientRect(), x = x0 + ((ev.clientX - r.left) / r.width * W - L) / (W - L - R) * (x1 - x0);
    let lo = 0, hi = pts.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (pts[m].x < x) lo = m; else hi = m; }
    return Math.abs(pts[lo].x - x) <= Math.abs(pts[hi].x - x) ? lo : hi;
  };
  hit.addEventListener("pointermove", (ev) => show(nearest(ev)));
  hit.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", () => show(cur)); svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", (ev) => { if (ev.key === "ArrowLeft") { show(cur - 1); ev.preventDefault(); } if (ev.key === "ArrowRight") { show(cur + 1); ev.preventDefault(); } });
  return box;
}

