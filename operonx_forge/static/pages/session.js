// Pod sessions (PLATFORM_PLAN U3): open a GPU pod with a project's code, use it from here, let it go.
// The page talks only to this box; the box talks to the pod's agent with a token the page never sees.
import { h, api, post, toast, money, ago, dur, stateBadge, every, head, table } from "../lib.js";
import { refreshMeter } from "../app.js";
import { logView } from "../logview.js";
import { gpuPanel } from "../gpuview.js";

const STOCK = { HIGH: "high", MEDIUM: "medium", LOW: "low" };
const OPENAI = { method: "POST", path: "/v1/chat/completions",
  body: JSON.stringify({ model: "default", messages: [{ role: "user", content: "Say hello in five words." }], max_tokens: 64 }, null, 2) };

export function openPodDialog(project) {
  let shown = null, timer = 0, seq = 0;
  const gpu = h("select", { name: "gpu" }, h("option", { value: "" }, "loading GPUs…"));
  const price = h("input", { name: "max_price", inputmode: "decimal", autocomplete: "off" });
  const hours = h("input", { name: "hours", inputmode: "decimal", autocomplete: "off" });
  const idle = h("input", { name: "idle_min", inputmode: "numeric", autocomplete: "off" });
  const ports = h("input", { name: "ports", autocomplete: "off", spellcheck: "false", placeholder: "8000" });
  const setup = h("input", { name: "setup", autocomplete: "off", spellcheck: "false", placeholder: "optional, e.g. pip install -r requirements.txt" });
  const plan = h("div", { class: "plan" }, h("span", { class: "dim" }, "planning…"));
  const today = h("div", { class: "today" }), msg = h("div", { class: "msg" });
  const ok = h("button", { class: "primary", type: "submit", disabled: true }, "Open pod");
  const cancel = h("button", { type: "button", onclick: () => dlg.close() }, "Cancel");
  const form = h("form", { method: "dialog" },
    h("div", {}, h("h2", {}, "Open a pod"), h("div", { class: "dim", style: "font-size:13px;margin-top:2px" }, `${project}'s code on a GPU, with a console here`)),
    h("label", { class: "field" }, "GPU", gpu),
    h("div", { class: "two" }, h("label", { class: "field" }, "Max $/h", price), h("label", { class: "field" }, "Hours (hard deadline)", hours)),
    h("div", { class: "two" },
      h("label", { class: "field" }, "Stop when idle (min)", idle, h("span", { class: "hint" }, "idle = this page closed")),
      h("label", { class: "field" }, "Ports to open", ports, h("span", { class: "hint" }, "your server's, comma separated"))),
    h("label", { class: "field" }, "Setup command", setup),
    plan, today, msg, h("div", { class: "buttons" }, cancel, ok));
  const dlg = h("dialog", { class: "rundlg" }, form);
  const query = () => new URLSearchParams(Object.entries({ gpu: gpu.value, max_price: price.value.trim(), hours: hours.value.trim() }).filter(([, v]) => v)).toString();
  const draw = (o) => {
    const p = o.plan, t = o.today;
    shown = p ? p.worst_case_usd : null;
    if (p) plan.replaceChildren(
      h("div", { class: "worst" }, h("span", {}, "Worst case"), h("b", {}, money(p.worst_case_usd))),
      h("div", { class: "dim" }, `If it runs all ${hours.value || o.defaults.hours} h at the dearest GPU it may get. It stops sooner when idle; you pay for the minutes it is up.`),
      h("div", { class: "tries" }, "Tries in order: " + p.candidates.map((c) => `${c.gpu_name} ${c.cloud === "secure" ? "(secure) " : ""}$${c.price}/h`).join(" · ")));
    else plan.replaceChildren(h("div", { class: "err" }, o.plan_error));
    const left = t.cap_usd - t.committed_usd, over = p && p.worst_case_usd > left + 1e-9;
    today.replaceChildren(
      h("div", { class: "capbar" }, h("i", { style: `width:${Math.min(100, (t.committed_usd / t.cap_usd) * 100).toFixed(1)}%` }),
        p ? h("i", { class: "this" + (over ? " over" : ""), style: `width:${Math.max(0, Math.min(100 - (t.committed_usd / t.cap_usd) * 100, (p.worst_case_usd / t.cap_usd) * 100)).toFixed(1)}%` }) : ""),
      h("div", { class: "dim" }, `Today ${money(t.committed_usd)} of the ${money(t.cap_usd)} daily cap`, over ? h("b", { class: "err" }, ` · this pod does not fit (${money(left)} left)`) : ""));
    ok.disabled = !p || over;
    ok.replaceChildren(p ? `Open pod · up to ${money(p.worst_case_usd)}` : "Open pod");
  };
  const refresh = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const n = ++seq; ok.disabled = true;
      try { const o = await api(`/projects/${project}/session-options?${query()}`); if (n === seq) draw(o); }
      catch (e) { if (n === seq) plan.replaceChildren(h("div", { class: "err" }, e.message)); }
    }, 250);
  };
  (async () => {
    try {
      const o = await api(`/projects/${project}/session-options`);
      const seen = new Set();
      gpu.replaceChildren(h("option", { value: "" }, "Cheapest in stock (in price order)"), ...o.gpus.filter((g) => !seen.has(g.gpu_id) && seen.add(g.gpu_id)).map((g) => {
        const all = o.gpus.filter((x) => x.gpu_id === g.gpu_id);
        return h("option", { value: g.gpu_id }, `${g.name} · ${g.vram_gb} GB · from $${Math.min(...all.map((x) => x.price))}/h · stock ${all.map((x) => STOCK[x.stock] || x.stock).join("/")}`);
      }));
      price.value = o.defaults.max_price; hours.value = o.defaults.hours; idle.value = o.defaults.idle_min; ports.value = o.defaults.ports.join(", ");
      draw(o);
      gpu.addEventListener("change", () => {
        const all = o.gpus.filter((x) => x.gpu_id === gpu.value);
        if (all.length) { const lo = Math.min(...all.map((x) => x.price)); if (+price.value < lo) price.value = lo; }
        refresh();
      });
      price.addEventListener("input", refresh); hours.addEventListener("input", refresh);
    } catch (e) { plan.replaceChildren(h("div", { class: "err" }, e.message)); }
  })();
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (shown == null) return;
    ok.disabled = cancel.disabled = true; const old = ok.textContent;
    ok.replaceChildren(h("span", { class: "spin" }), "Opening…"); msg.className = "msg"; msg.textContent = "";
    try {
      const x = await post(`/projects/${project}/sessions`, { gpu: gpu.value, max_price: price.value.trim(), hours: hours.value.trim(),
        idle_min: idle.value.trim(), ports: ports.value, setup: setup.value.trim(), confirm_usd: shown });
      dlg.close(); refreshMeter(); location.hash = "#/session/" + x.sid;
    } catch (x) { msg.className = "msg err"; msg.textContent = x.message; ok.disabled = cancel.disabled = false; ok.replaceChildren(old); }
  });
  dlg.addEventListener("close", () => { clearTimeout(timer); dlg.remove(); });
  document.body.append(dlg);
  dlg.showModal();
}

export function sessionsTable(list) {
  return table([
    { label: "pod", cls: "mono", cell: (x) => h("a", { href: "#/session/" + x.sid }, x.sid) },
    { label: "state", cell: (x) => stateBadge(x.state) },
    { label: "project", cell: (x) => x.project },
    { label: "GPU", cell: (x) => x.gpu_name || "–" },
    { label: "$/h", num: true, cell: (x) => x.price != null ? "$" + x.price : "–" },
    { label: "cost", num: true, cell: (x) => money(x.cost_usd) },
    { label: "opened", cls: "dim", cell: (x) => ago(x.created_at) },
    { label: "", cls: "dim", cell: (x) => x.ended_reason || "" },
  ], list, (x) => location.hash = "#/session/" + x.sid);
}

const left = (t) => { const s = t - Date.now() / 1000; return s <= 0 ? "now" : s < 5400 ? Math.ceil(s / 60) + " min" : (s / 3600).toFixed(1) + " h"; };

export async function pageSession(main, sid) {
  const top = h("div"), facts = h("div"), body = h("div", { class: "sess" });
  main.append(top, facts, body);
  let x = await api("/sessions/" + sid), built = false, stateSeen = null;
  const startLog = logView({ empty: "(nothing yet)" });

  // console: one command at a time on screen, the history beside it
  const out = logView({ empty: "(no output yet)" });
  const cmdIn = h("input", { class: "mono", placeholder: "nvidia-smi", autocomplete: "off", spellcheck: "false", "aria-label": "command" });
  const runBtn = h("button", { class: "primary", type: "submit" }, "Run");
  const stopCmd = h("button", { type: "button", class: "small", disabled: true }, "Stop command");
  const hist = h("div", { class: "hist" }), cmdHead = h("div", { class: "cmdhead dim" }, "no command yet");
  let sel = null, offset = 0, history = [];
  const pick = (c) => { sel = c.id; offset = 0; out.set(""); drawHist(); readOut(); };
  const drawHist = () => {
    hist.replaceChildren(...history.slice().reverse().map((c) => h("button", { type: "button", class: "hitem" + (c.id === sel ? " on" : ""), onclick: () => pick(c), title: c.cmd },
      h("span", { class: "hstate " + (c.running ? "run" : c.exit === 0 ? "ok" : "bad") }), h("span", { class: "mono" }, c.cmd))));
    const c = history.find((y) => y.id === sel);
    cmdHead.replaceChildren(...(c ? [h("span", { class: "mono" }, "$ " + c.cmd), " ", h("span", { class: "dim" }, c.running ? "running" : `exit ${c.exit} · ${dur((c.ended_at || 0) - c.started_at)}`)] : ["no command yet"]));
    stopCmd.disabled = !c || !c.running;
  };
  const readOut = async () => {
    if (!sel) return;
    try {
      const r = await api(`/sessions/${sid}/exec/${sel}?offset=${offset}`);
      if (r.text) { if (offset === 0) out.set(r.text); else out.append(r.text); }
      offset = r.offset;
      const c = history.find((y) => y.id === sel);
      if (c && c.running !== r.running) { Object.assign(c, { running: r.running, exit: r.exit, ended_at: r.ended_at }); drawHist(); }
    } catch (e) { /* the state poll says what is wrong */ }
  };
  const cmdForm = h("form", { class: "cmdline", onsubmit: async (e) => {
    e.preventDefault();
    const cmd = cmdIn.value.trim(); if (!cmd) return;
    runBtn.disabled = true;
    try { const r = await post(`/sessions/${sid}/exec`, { cmd }); history.push({ id: r.id, cmd, running: true, started_at: Date.now() / 1000 }); cmdIn.value = ""; pick({ id: r.id }); }
    catch (x) { toast(x.message, 8000); }
    runBtn.disabled = false; cmdIn.focus();
  } }, h("span", { class: "prompt" }, "$"), cmdIn, runBtn);
  stopCmd.onclick = async () => { try { await post(`/sessions/${sid}/exec/${sel}/stop`); toast("stopping the command"); } catch (x) { toast(x.message); } };

  // ports: the proxy URL of each, and a box that sends one request from this box
  const portsBox = h("div");
  const drawPorts = () => {
    const urls = x.urls || {};
    portsBox.replaceChildren(...x.ports.map((p) => {
      const method = h("select", { class: "small-sel" }, ["GET", "POST", "PUT", "DELETE"].map((m) => h("option", { value: m }, m)));
      const path = h("input", { class: "mono", value: "/", spellcheck: "false", "aria-label": "path" });
      const reqBody = h("textarea", { class: "mono", rows: 5, spellcheck: "false", placeholder: "request body (JSON), for POST/PUT" });
      const res = h("div", { class: "tres" });
      const send = h("button", { class: "primary", type: "submit" }, "Send");
      const preset = h("button", { type: "button", class: "small", onclick: () => { method.value = OPENAI.method; path.value = OPENAI.path; reqBody.value = OPENAI.body; } }, "OpenAI chat");
      const form = h("form", { class: "tform", onsubmit: async (e) => {
        e.preventDefault(); send.disabled = true; res.replaceChildren(h("span", { class: "spin" }), " waiting for the pod…");
        try {
          const r = await post(`/sessions/${sid}/test`, { port: p, method: method.value, path: path.value, body: reqBody.value.trim() || null });
          let text = r.body ?? r.error ?? "";
          try { text = JSON.stringify(JSON.parse(text), null, 2); } catch { /* not JSON: as it came */ }
          res.replaceChildren(h("div", { class: "row" }, r.status ? h("span", { class: "chip " + (r.ok ? "good" : "bad") }, "HTTP " + r.status) : h("span", { class: "chip bad" }, "no answer"),
            h("span", { class: "dim" }, `${r.ms} ms`), r.headers && r.headers["content-type"] ? h("span", { class: "dim mono" }, r.headers["content-type"]) : "",
            r.truncated ? h("span", { class: "chip warn" }, "cut at 64 KB") : ""), h("pre", { class: "log tbody" }, text || "(empty body)"));
        } catch (x) { res.replaceChildren(h("div", { class: "err" }, x.message)); }
        send.disabled = false;
      } }, h("div", { class: "treq" }, method, path, send), reqBody, h("div", { class: "row" }, preset, h("span", { class: "dim", style: "font-size:12px" }, "sent from this box, through RunPod's proxy")), res);
      return h("div", { class: "card pad port" },
        h("div", { class: "row" }, h("b", {}, `port ${p}`), urls[p] ? h("a", { href: urls[p], target: "_blank", rel: "noopener", class: "mono trunc" }, urls[p]) : h("span", { class: "dim" }, "once the pod is up")),
        form);
    }));
  };

  const gpu = gpuPanel({ title: "GPU" });
  const gpuList = await api("/gpus").catch(() => []);
  let samples = [], since = 0;
  const readGpu = async () => {
    try { const r = await api(`/sessions/${sid}/gpu?since=${since}`); if (r.samples.length) { samples = samples.concat(r.samples).slice(-1800); since = samples[samples.length - 1].t; } gpu.set(samples, r.name, { gpus: gpuList, price: x.price }); }
    catch (e) { /* shown by the state poll */ }
  };

  const drawTop = () => {
    const live = ["starting", "running"].includes(x.state);
    top.replaceChildren(...head(`Pod on ${x.gpu_name || "a GPU"}`, {
      sub: h("span", { class: "row" }, stateBadge(x.state), h("a", { href: "#/project/" + x.project }, x.project),
        h("span", { class: "dim mono" }, x.sid), x.state === "starting" ? h("span", { class: "dim" }, "creating the pod and waiting for its agent (a few minutes)") : ""),
      actions: live ? [
        x.state === "running" ? h("button", { onclick: async (e) => { const b = e.currentTarget; b.disabled = true;
          try { const r = await post(`/sessions/${sid}/push`, { pull: true }); toast(`${r.said.join(" · ")}${r.said.length ? " · " : ""}${r.files} files on the pod in ${r.seconds} s`); } catch (x) { toast("push: " + x.message, 8000); }
          b.disabled = false; } }, "Pull + push code") : null,
        h("button", { class: "danger", onclick: async (e) => {
          if (!confirm("Stop this pod? It is deleted: what is only on the pod is lost.")) return;
          e.currentTarget.disabled = true;
          try { x = await post(`/sessions/${sid}/stop`); toast("pod stopped and deleted"); refreshMeter(); draw(); } catch (x) { toast(x.message, 8000); }
        } }, "Stop pod")] : [],
    }));
    const a = x.agent;
    facts.replaceChildren(h("dl", { class: "facts" }, [
      ["GPU", x.gpu_name ? `${x.gpu_name} · $${x.price}/h (${x.cloud})` : "–"],
      ["cost so far", money(x.cost_usd)],
      ["up", x.pod_created_at ? dur((x.ended_at || Date.now() / 1000) - x.pod_created_at) : "–"],
      live && x.deadline_at ? ["deleted in", left(x.deadline_at) + " at most"] : ["ended", x.ended_reason || "–"],
      ["idle stop", `${x.idle_min} min after this page closes`],
      a ? ["folder", h("span", { class: "mono" }, a.workdir)] : null,
    ].filter(Boolean).map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))));
  };

  const draw = () => {
    drawTop();
    if (x.state === stateSeen && built) return;
    stateSeen = x.state; built = true;
    if (x.state === "running") {
      body.replaceChildren(
        h("div", { class: "sessgrid" },
          h("div", { class: "card pad console" }, h("div", { class: "row between" }, h("b", {}, "Console"), stopCmd), cmdForm,
            h("div", { class: "cbody" }, hist, h("div", { class: "cout" }, cmdHead, out.el))),
          gpu.el),
        h("h3", {}, "Ports"), portsBox,
        h("details", {}, h("summary", {}, "How this pod started"), startLog.el));
      drawPorts(); cmdIn.focus();
    } else {
      body.replaceChildren(h("h3", {}, x.state === "starting" ? "Starting" : "Log"), startLog.el);
      if (x.state !== "starting") { body.prepend(gpu.el); gpu.el.classList.add("wide"); gpu.el.style.marginBottom = "12px"; readGpu(); }
      if (x.error) body.prepend(h("div", { class: "card pad err", style: "margin-bottom:12px" }, x.error));
    }
  };

  const load = async () => {
    x = await api("/sessions/" + sid);
    startLog.set((x.log || []).join("\n"));
    if (x.agent && !history.length && x.agent.commands.length) {
      history = x.agent.commands; pick(history[history.length - 1]);
    } else if (x.agent) {
      for (const c of x.agent.commands) { const mine = history.find((y) => y.id === c.id); if (mine) Object.assign(mine, c); else history.push(c); }
      drawHist();
    }
    draw();
  };
  await load();
  every(4000, () => ["starting", "running"].includes(x.state) && load().catch(() => {}));
  every(1500, () => x.state === "running" && sel && readOut());
  every(2000, () => x.state === "running" && readGpu());
  if (x.state === "running") readGpu();
}
