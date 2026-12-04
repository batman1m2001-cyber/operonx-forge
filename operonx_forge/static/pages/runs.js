// Runs: every forge.toml job that went to a GPU, with its log, metrics and outputs.
import { h, api, post, toast, money, mb, ago, when, dur, stateBadge, every, head, table, action } from "../lib.js";
import { metricCharts } from "../chart.js";
import { refreshMeter } from "../app.js";

export async function pageRuns(main) {
  main.append(...head("Runs", { sub: "jobs that ran on a GPU" }));
  const box = h("div", {}, h("div", { class: "card empty" }, "loading…"));
  main.append(box);
  const load = async () => {
    const runs = await api("/runs?n=60");
    if (!runs.length) return box.replaceChildren(h("div", { class: "card empty" }, h("div", { class: "big" }, "No runs yet"), h("div", {}, "Runs started from a project show up here.")));
    box.replaceChildren(table([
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
  const top = h("div"), facts = h("div"), charts = h("div"), logBox = h("pre", {}), logWrap = h("div", { class: "log" }, logBox);
  main.append(top, facts, charts, h("h3", {}, "Log"), logWrap);
  let offset = 0, final = false, metricsLen = -1;
  const loadLog = async () => {
    const r = await api(`/runs/${id}/log?offset=${offset}`);
    if (r.text) {
      const stick = logWrap.scrollTop + logWrap.clientHeight >= logWrap.scrollHeight - 30;
      if (!offset) logBox.textContent = "";
      logBox.append(r.text); offset = r.offset;
      if (stick) logWrap.scrollTop = logWrap.scrollHeight;
    } else if (!offset) logBox.textContent = "(no log yet)";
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
    if (d.metrics.length !== metricsLen) { metricsLen = d.metrics.length; charts.replaceChildren(...metricCharts(d.metrics)); }
  };
  await Promise.all([load(), loadLog()]);
  logWrap.scrollTop = logWrap.scrollHeight;
  every(4000, async () => { if (!final) { await loadLog(); await load(); } });
}
