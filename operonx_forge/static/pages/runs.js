// Runs: every forge.toml job that went to a GPU, with its log, metrics and outputs.
import { h, api, post, toast, money, mb, ago, when, dur, stateBadge, every, head, table, action } from "../lib.js";
import { logView } from "../logview.js";
import { metricCharts } from "../chart.js";
import { refreshMeter } from "../app.js";
import { gpuPanel, gpuStats } from "../gpuview.js";

export async function pageRuns(main) {
  const picked = new Set();
  const cmp = h("button", { disabled: true, onclick: () => location.hash = "#/compare/" + [...picked].join(",") }, "Compare");
  const drawCmp = () => { cmp.disabled = picked.size < 2; cmp.replaceChildren(picked.size ? `Compare ${picked.size}` : "Compare"); };
  main.append(...head("Runs", { sub: "jobs that ran on a GPU · tick 2 or more to compare", actions: [cmp] }));
  const box = h("div", {}, h("div", { class: "card empty" }, "loading…"));
  main.append(box);
  const load = async () => {
    const runs = await api("/runs?n=60");
    if (!runs.length) return box.replaceChildren(h("div", { class: "card empty" }, h("div", { class: "big" }, "No runs yet"), h("div", {}, "Runs started from a project show up here.")));
    box.replaceChildren(table([
      { label: "", cls: "pick", cell: (r) => h("input", { type: "checkbox", "aria-label": "compare " + r.run_id, checked: picked.has(r.run_id) || null,
        onclick: (e) => { e.stopPropagation(); e.target.checked ? picked.add(r.run_id) : picked.delete(r.run_id); drawCmp(); } }) },
      { label: "run", cls: "mono", cell: (r) => h("a", { href: "#/run/" + r.run_id }, r.run_id) },
      { label: "job", cell: (r) => [r.job, h("span", { class: "dim" }, " · " + r.project)] },
      { label: "state", cell: (r) => stateBadge(r.state) },
      { label: "GPU", cell: (r) => [r.gpu || "–", r.price ? h("span", { class: "dim" }, ` $${r.price}/h`) : ""] },
      { label: "cost", num: true, cell: (r) => money(r.cost_usd) },
      { label: "started", cls: "dim", cell: (r) => ago(r.created_at) },
      { label: "result", cls: "trunc", cell: (r) => r.final
        ? (r.error ? h("span", { class: "err", title: r.error }, r.error.slice(0, 90)) : Object.values(r.registered || {}).map((v) => h("a", { href: "#/model/" + v.split("@")[0], onclick: (e) => e.stopPropagation() }, v + " ")))
        : h("span", { class: "dim" }, r.heartbeat_at ? "heartbeat " + ago(r.heartbeat_at) : "") },
    ], runs, (r) => location.hash = "#/run/" + r.run_id));
  };
  await load(); every(10000, load);
}

export async function pageRun(main, id) {
  const top = h("div"), facts = h("div"), charts = h("div"), log = logView({ empty: "(no log yet)" });
  const gpu = gpuPanel({ title: "GPU use", wide: true }), gpuBox = h("div");
  main.append(top, facts, gpuBox, charts, h("h3", {}, "Log"), log.el);
  let offset = 0, final = false, metricsLen = -1, gpuLen = -1;
  const gpuList = await api("/gpus").catch(() => []);
  const loadLog = async () => {
    const r = await api(`/runs/${id}/log?offset=${offset}`);
    if (r.text) { log.append(r.text); offset = r.offset; }
    else if (!offset) log.set("");
  };
  const load = async () => {
    const d = await api("/runs/" + id); const i = d.info, sp = d.spec;
    final = i.final;
    top.replaceChildren(...head(id, {
      crumb: ["Runs", "#/runs"], sub: stateBadge(i.state),
      actions: i.final ? [] : [action("Cancel run", { cls: "danger",
        confirm: `Cancel run ${id}? Its pod is deleted now. A cancelled run uploads no final checkpoint; resume starts from the last synced one.`,
        run: () => post(`/runs/${id}/cancel`), done: () => { toast("cancelled"); load(); refreshMeter(); } })],
    }));
    const f = [
      ["job", `${i.job} · ${i.project}`], ["GPU", i.gpu ? `${i.gpu} (${i.cloud}) $${i.price}/h` : "–"],
      ["cost", money(i.cost_usd)], ["created", when(i.created_at)],
      i.final ? ["ended", when(i.ended_at)] : ["deadline", i.deadline_at ? ago(i.deadline_at) + " (" + when(i.deadline_at) + ")" : "–"],
      i.final ? null : ["heartbeat", ago(i.heartbeat_at)],
      ["code", sp.code ? sp.code.slice(0, 12) : "–"], ["pod", i.pod_id || "–"],
      ["forge check", sp.check_skipped ? h("span", { class: "chip warn" }, "skipped on purpose") : sp.checked ? h("span", { class: "chip good" }, "✓ passed " + ago(sp.checked.at)) : "–"],
      ["started from", sp.via === "ui" ? "this page" : "the CLI"],
      i.resume_from ? ["resumed from", h("a", { href: "#/run/" + i.resume_from, class: "mono" }, i.resume_from)] : null,
    ].filter(Boolean);
    const extra = [];
    if (i.error) extra.push(h("h3", {}, "Error"), h("div", { class: "card pad" }, h("pre", { class: "err" }, i.error)));
    const outs = Object.entries(i.outputs || {});
    if (outs.length) extra.push(h("h3", {}, "Outputs"), table([
      { label: "output", cell: ([n]) => n }, { label: "kind", cls: "dim", cell: ([, o]) => o.kind },
      { label: "size", num: true, cell: ([, o]) => mb(o.bytes) }, { label: "files", num: true, cell: ([, o]) => String(o.files ?? "–") },
      { label: "registered", cell: ([n]) => { const reg = (i.registered || {})[n]; return reg ? h("a", { href: "#/model/" + reg.split("@")[0] }, reg) : h("span", { class: "dim" }, i.final ? "not registered" : ""); } },
    ], outs));
    extra.push(h("h3", {}, "Params and inputs"), h("div", { class: "card pad" }, h("div", { class: "kv mono" },
      Object.entries(sp.params || {}).flatMap(([k, v]) => [h("span", {}, k), h("span", {}, JSON.stringify(v))]),
      Object.entries(sp.inputs || {}).flatMap(([k, v]) => [h("span", {}, "input " + k), h("span", {}, v.ref || JSON.stringify(v))]))));
    const tm = Object.entries(i.timings || {});
    if (tm.length) extra.push(h("details", { style: "margin-top:12px" }, h("summary", {}, "timings"), h("div", { class: "kv mono", style: "margin-top:8px" }, tm.flatMap(([k, v]) => [h("span", {}, k), h("span", {}, dur(v))]))));
    facts.replaceChildren(h("dl", { class: "facts" }, f.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))), ...extra);
    const gs = d.gpu || [];
    if (gs.length !== gpuLen) {
      gpuLen = gs.length;
      gpuBox.replaceChildren(...(gs.length || !i.final ? [h("h3", {}, "GPU"), gpu.el] : []));
      gpu.set(gs, i.gpu, { gpus: gpuList, price: i.price, empty: i.final ? "no GPU samples for this run" : "no GPU samples yet (every 5 s, uploaded with the heartbeat)" });
    }
    if (d.metrics.length !== metricsLen) { metricsLen = d.metrics.length; charts.replaceChildren(...metricCharts(d.metrics)); }
  };
  await Promise.all([load(), loadLog()]);
  log.toEnd();
  every(4000, async () => { if (!final) { await loadLog(); await load(); } });
}

// Compare: 2+ runs side by side (time, cost, GPU use, the last value of each metric)
const last = (metrics) => {
  const out = {};
  for (const m of metrics) for (const [k, v] of Object.entries(m)) if (typeof v === "number" && !["step", "t", "time", "epoch"].includes(k)) out[k] = v;
  return out;
};
const fmt = (v) => v == null ? "–" : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(3) : v.toPrecision(3);

export async function pageCompare(main, ids) {
  const list = decodeURIComponent(ids || "").split(",").filter(Boolean).slice(0, 8);
  main.append(...head(`Compare ${list.length} runs`, { sub: "time, cost, GPU use and the last value of each metric" }));
  const ds = await Promise.all(list.map((id) => api("/runs/" + id).catch((e) => ({ error: e.message, id }))));
  const runs = ds.filter((d) => d.info).map((d) => ({ ...d, g: gpuStats(d.gpu || []), last: last(d.metrics || []) }));
  if (!runs.length) return main.append(h("div", { class: "card empty" }, "none of these runs could be read"));
  const keys = [...new Set(runs.flatMap((r) => Object.keys(r.last)))].sort();
  const took = (i) => i.started_at || i.created_at ? ((i.ended_at || Date.now() / 1000) - (i.started_at || i.created_at)) : null;
  const rows = [
    ["job", (r) => `${r.info.job} · ${r.info.project}`],
    ["state", (r) => stateBadge(r.info.state)],
    ["GPU", (r) => r.info.gpu ? `${r.info.gpu} · $${r.info.price}/h` : "–"],
    ["time", (r) => dur(took(r.info)), (r) => took(r.info)],
    ["cost", (r) => money(r.info.cost_usd), (r) => r.info.cost_usd],
    ["peak VRAM", (r) => r.g ? `${r.g.peak_gb.toFixed(1)} of ${r.g.total_gb.toFixed(0)} GB` : "–", (r) => r.g && r.g.peak_gb],
    ["GPU busy (avg)", (r) => r.g && r.g.util != null ? r.g.util.toFixed(0) + "%" : "–"],
    ["params", (r) => h("span", { class: "mono dim" }, Object.entries(r.spec.params || {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(" "))],
    ...keys.map((k) => [k, (r) => fmt(r.last[k]), null, true]),
  ];
  main.append(h("div", { class: "card scroll" }, h("table", { class: "cmp" },
    h("thead", {}, h("tr", {}, h("th", {}, ""), runs.map((r) => h("th", {}, h("a", { href: "#/run/" + r.info.run_id, class: "mono" }, r.info.run_id))))),
    h("tbody", {}, rows.map(([label, cell, low, metric]) => {
      const vals = low ? runs.map(low) : null, best = vals && vals.every((v) => v != null) ? Math.min(...vals) : null;
      return h("tr", { class: metric ? "metric" : "" }, h("th", { class: metric ? "mono" : "" }, label),
        runs.map((r, n) => h("td", { class: [metric ? "num" : "", vals && best != null && vals[n] === best && runs.length > 1 ? "best" : ""].join(" ").trim() || null }, cell(r))));
    })))));
  const bad = ds.filter((d) => d.error);
  if (bad.length) main.append(h("div", { class: "dim", style: "margin-top:8px" }, "not read: " + bad.map((d) => d.id).join(", ")));
}
