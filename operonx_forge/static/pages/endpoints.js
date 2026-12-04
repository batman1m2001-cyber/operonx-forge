// Endpoints: registered models served on RunPod Serverless.
import { h, api, post, toast, ago, stateBadge, head } from "../lib.js";
import { route } from "../app.js";

export async function pageEndpoints(main) {
  main.append(...head("Endpoints", { sub: "models served on RunPod Serverless" }));
  const d = await api("/endpoints");
  if (!d.available) return main.append(h("div", { class: "card empty" }, "Serving needs RunPod: it has no --local mode."));
  if (!d.deployments.length) return main.append(h("div", { class: "card empty" }, h("div", { class: "big" }, "No deployments"), h("div", {}, "Create one with ", h("span", { class: "mono" }, "forge serve up <name> --model <ref>"), ".")));
  for (const x of d.deployments) {
    const w = (x.health || {}).workers || {};
    const billed = (w.running || 0) + (w.initializing || 0);
    const workers = x.health ? Object.entries(w).filter(([, v]) => v).map(([k, v]) => `${k} ${v}`).join(", ") || "none" : "–";
    const live = x.status !== "down" && x.endpoint_id;
    const act = (label, cls, msg, path, done) => h("button", { class: cls, onclick: async (e) => {
      if (!confirm(msg)) return; e.target.disabled = true; toast(label + "…", 600000);
      try { const r = await post(path); toast(done(r)); route(); } catch (err) { toast(label + ": " + err.message); e.target.disabled = false; }
    } }, label);
    main.append(h("div", { class: "card dep" },
      h("div", { class: "top" }, h("span", { class: "name" }, x.name), stateBadge(x.status), h("span", { class: "dim" }, `${x.model} (${x.kind})`),
        live ? h("div", { class: "row" },
          act("Warm", "", `Wake ${x.name}? This starts a worker (billed per second, ~$0.58–0.75/h) until ${x.idle_s}s after the last request: usually 2–6 min, about $0.02–0.08.`, `/endpoints/${x.name}/warm`, (r) => `${x.name} is awake (${r.seconds}s)`),
          act("Take down", "danger", `Delete the endpoint of ${x.name}? Apps using it stop working. The model stays in the registry and on the volume; serve up brings it back.`, `/endpoints/${x.name}/down`, () => `${x.name} is down`)) : ""),
      h("dl", { class: "facts", style: "margin-top:12px" }, [
        ["workers now", h("span", {}, workers, billed ? h("b", { class: "err" }, ` · ${billed} billed`) : "")],
        ["endpoint", x.endpoint_id || "–"], ["GPU pools", (x.pools || []).join(", ")],
        ["scaling", `0..${x.max_workers} workers, idle ${x.idle_s}s`], ["context", String(x.max_model_len)],
        ["updated", ago(x.updated_at)],
      ].map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))),
      x.error ? h("pre", { class: "err", style: "margin-top:10px" }, x.error) : "",
      x.resources_yaml ? h("details", { style: "margin-top:10px" }, h("summary", {}, "operonx resources.yaml"),
        h("div", { class: "row", style: "margin-top:6px;align-items:flex-start" }, h("pre", { class: "card pad", style: "flex:1" }, x.resources_yaml),
          h("button", { onclick: () => navigator.clipboard.writeText(x.resources_yaml).then(() => toast("copied")) }, "Copy"))) : ""));
  }
}
