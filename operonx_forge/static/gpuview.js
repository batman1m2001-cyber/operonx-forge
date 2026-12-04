// GPU use, from nvidia-smi samples ({t, gpus:[{utilization.gpu, memory.used, memory.total, power.draw, temperature.gpu}]}):
// four tiles (now + a line over time) and plain hints on what to change. Used by pod sessions (U3) and runs (U4).
import { h, s } from "./lib.js";

const F = { util: "utilization.gpu", used: "memory.used", total: "memory.total", power: "power.draw", temp: "temperature.gpu" };
const gb = (mib) => mib == null ? "–" : (mib / 1024).toFixed(mib < 10240 ? 1 : 0);
const avg = (xs) => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
// in use: a CUDA context holds a few hundred MiB, so any process on the card or any busy % counts (a big card
// running a small model is still in use: that is what the "smaller card" hint is for)
const inUse = (x) => (x[F.used] ?? 0) >= 256 || (x[F.util] ?? 0) > 0;
// seconds between samples: runs sample every 5 s, pods every 2 s, so counts alone mean different times
const step = (samples) => samples.length < 2 ? 0 : (samples[samples.length - 1].t - samples[0].t) / (samples.length - 1);

function spark(values, max) {
  const W = 200, H = 38, n = values.length;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  if (n < 2) return svg;
  const pts = values.map((v, i) => `${((i / (n - 1)) * W).toFixed(1)},${(H - 2 - (Math.min(v ?? 0, max) / max) * (H - 4)).toFixed(1)}`);
  svg.append(s("polygon", { points: `0,${H} ${pts.join(" ")} ${W},${H}`, class: "area" }), s("polyline", { points: pts.join(" "), class: "line" }));
  return svg;
}

// what the samples say, in words: only claims the numbers support
// gpus: [{name, vram_gb, price}] in stock (/api/gpus), price: what this one costs; with both, the "smaller card" hint names one
export function gpuHints(samples, { gpus = [], price = null } = {}) {
  const g = samples.map((x) => x.gpus[0]).filter(Boolean), dt = step(samples);
  if (g.length * dt < 30) return [];  // under 30 s of samples: too little to say anything
  const total = g[g.length - 1][F.total], peak = Math.max(...g.map((x) => x[F.used] ?? 0));
  const busy = g.filter(inUse);  // the time something was on the card
  const util = avg(busy.map((x) => x[F.util] ?? 0)), busyS = busy.length * dt;
  const out = [];
  if (!busy.length) return [{ tone: "idle", text: "Nothing has used the GPU yet." }];
  if (peak >= 0.95 * total) out.push({ tone: "warn", text: `VRAM peaked at ${gb(peak)} of ${gb(total)} GB: one step from out-of-memory. Lower the batch size or sequence length, or take a bigger card.` });
  else if (peak < 0.5 * total) {
    const need = Math.max(8, (peak / 1024) * 1.3);  // 30% headroom
    const fit = price != null && gpus.filter((x) => x.vram_gb >= need && x.vram_gb * 1024 < total && x.price < price).sort((a, b) => a.price - b.price)[0];
    out.push({ tone: "info", text: `VRAM peaked at ${gb(peak)} of ${gb(total)} GB: ` + (fit
      ? `an ${fit.name} (${fit.vram_gb} GB, $${fit.price}/h instead of $${price}/h) fits it, or raise the batch size to use this card.`
      : price != null && gpus.length ? `no cheaper card in stock fits it, so raise the batch size (or run more at once) to use this one.`
      : `a card with ${Math.ceil(need / 4) * 4} GB would do, or raise the batch size to use this one.`) });
  }
  if (util != null && util < 40 && busyS >= 30) out.push({ tone: "warn", text: `The GPU was busy ${util.toFixed(0)}% of the time while loaded: it waits on something else (data loading, CPU work, small batches).` });
  if (!out.length) out.push({ tone: "good", text: `Well used: ${util.toFixed(0)}% busy, VRAM up to ${gb(peak)} of ${gb(total)} GB.` });
  return out;
}

// one run's GPU use in numbers (compare page): peak VRAM, VRAM size, average util while loaded
export function gpuStats(samples) {
  const g = samples.map((x) => x.gpus[0]).filter(Boolean);
  if (!g.length) return null;
  const total = g[g.length - 1][F.total], busy = g.filter(inUse);
  return { peak_gb: Math.max(...g.map((x) => x[F.used] ?? 0)) / 1024, total_gb: total / 1024, util: avg(busy.map((x) => x[F.util] ?? 0)) };
}

export function gpuPanel({ title = "GPU", wide = false } = {}) {
  const tiles = h("div", { class: "gtiles" }), hints = h("div", { class: "ghints" }), name = h("span", { class: "dim" });
  const el = h("div", { class: "card gpanel" + (wide ? " wide" : "") }, h("div", { class: "gtitle" }, h("b", {}, title), name), tiles, hints);
  return {
    el,
    set(samples, gpuName, ctx) {
      name.textContent = gpuName || "";
      const g = samples.map((x) => x.gpus[0]).filter(Boolean);
      if (!g.length) { tiles.replaceChildren(h("div", { class: "dim" }, (ctx && ctx.empty) || "no GPU samples yet (every 2 s once the pod is up)")); hints.replaceChildren(); return; }
      const last = g[g.length - 1], total = last[F.total] || 1, tail = g.slice(-300);
      const maxPower = Math.max(100, ...tail.map((x) => x[F.power] ?? 0));
      const tile = (label, now, unit, values, max, sub) => h("div", { class: "gtile" },
        h("div", { class: "glabel" }, label), h("div", { class: "gnow" }, now, h("small", {}, unit)), spark(values, max), h("div", { class: "gsub" }, sub));
      tiles.replaceChildren(
        tile("busy", (last[F.util] ?? 0).toFixed(0), "%", tail.map((x) => x[F.util]), 100, `avg ${avg(tail.map((x) => x[F.util] ?? 0)).toFixed(0)}%`),
        tile("VRAM", gb(last[F.used]), ` / ${gb(total)} GB`, tail.map((x) => x[F.used]), total, `peak ${gb(Math.max(...g.map((x) => x[F.used] ?? 0)))} GB`),
        tile("power", (last[F.power] ?? 0).toFixed(0), " W", tail.map((x) => x[F.power]), maxPower, `peak ${Math.max(...g.map((x) => x[F.power] ?? 0)).toFixed(0)} W`),
        tile("temp", (last[F.temp] ?? 0).toFixed(0), " °C", tail.map((x) => x[F.temp]), 100, `peak ${Math.max(...g.map((x) => x[F.temp] ?? 0)).toFixed(0)} °C`));
      hints.replaceChildren(...gpuHints(samples, ctx).map((x) => h("div", { class: "ghint " + x.tone }, x.text)));
    },
  };
}
