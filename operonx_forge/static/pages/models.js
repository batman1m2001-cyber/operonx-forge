// Models and datasets in the registry, with each version's lineage.
import { h, api, money, mb, ago, when, dur, fmtNum, head, table } from "../lib.js";

export async function pageModels(main) {
  main.append(...head("Models", { sub: "models and datasets in the registry" }));
  const rows = await api("/models");
  if (!rows.length) return main.append(h("div", { class: "card empty" }, h("div", { class: "big" }, "The registry is empty"), h("div", {}, "A run's outputs are registered here when it succeeds.")));
  main.append(table([
    { label: "name", cell: (m) => h("a", { href: "#/model/" + m.name }, m.name) },
    { label: "kind", cls: "dim", cell: (m) => m.kind },
    { label: "latest", num: true, cell: (m) => "v" + m.latest },
    { label: "versions", num: true, cell: (m) => String(m.versions) },
    { label: "size", num: true, cell: (m) => mb(m.bytes) },
    { label: "created", cls: "dim", cell: (m) => ago(m.created_at) },
    { label: "aliases", cell: (m) => Object.entries(m.aliases || {}).map(([a, v]) => h("span", { class: "chip" }, `${a} → v${v}`)) },
  ], rows, (m) => location.hash = "#/model/" + m.name));
}

export async function pageModel(main, name) {
  const d = await api("/models/" + encodeURIComponent(name));
  const aliasOf = (v) => Object.entries(d.aliases).filter(([, x]) => x === v).map(([a]) => h("span", { class: "chip ember" }, a));
  main.append(...head(name, { crumb: ["Models", "#/models"] }));
  for (const m of d.versions) {
    const lin = m.lineage || {};
    const facts = [
      ["kind", m.kind], ["size", `${mb(m.bytes)} · ${m.file_count} files`], ["created", when(m.created_at)],
      m.base ? ["base", m.base] : null,
      lin.run_id ? ["run", h("a", { href: "#/run/" + lin.run_id, class: "mono" }, lin.run_id)] : ["source", "pushed by hand"],
      lin.gpu ? ["GPU", `${lin.gpu} (${lin.cloud}) $${lin.price}/h`] : null,
      lin.cost_usd != null ? ["run cost", money(lin.cost_usd) + (lin.job_s ? ` · job ${dur(lin.job_s)}` : "")] : null,
      lin.code ? ["code", lin.code.slice(0, 12)] : null,
      ["content", (m.content_sha || "").slice(0, 16)],
    ].filter(Boolean);
    const met = Object.entries(m.metrics || {}).filter(([k]) => k !== "t");  // t: the time the line was logged
    main.append(h("div", { class: "card pad", style: "margin-bottom:12px" },
      h("div", { class: "row", style: "margin-bottom:10px" }, h("b", { style: "font-size:15px" }, `${name}@${m.version}`), aliasOf(m.version)),
      h("dl", { class: "facts" }, facts.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))),
      (lin.params || met.length || lin.inputs) ? h("div", { class: "kv mono", style: "margin-top:12px" },
        Object.entries(lin.params || {}).flatMap(([k, v]) => [h("span", {}, "param " + k), h("span", {}, JSON.stringify(v))]),
        Object.entries(lin.inputs || {}).flatMap(([k, v]) => [h("span", {}, "input " + k), h("span", {}, v.ref || JSON.stringify(v))]),
        met.flatMap(([k, v]) => [h("span", {}, "metric " + k), h("span", {}, fmtNum(v))])) : "",
      h("details", { style: "margin-top:10px" }, h("summary", {}, `files (${m.file_count})`),
        h("table", { style: "margin-top:6px" }, h("tbody", {}, m.files.map((f) => h("tr", {}, h("td", { class: "mono" }, f.path), h("td", { class: "num" }, mb(f.size)), h("td", { class: "mono dim" }, (f.sha256 || "").slice(0, 12)))))),
        m.file_count > m.files.length ? h("div", { class: "dim" }, `… and ${m.file_count - m.files.length} more`) : "")));
  }
}
