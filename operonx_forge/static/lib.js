// Small helpers shared by every page. All server text goes in with textContent, never innerHTML.
export const $ = (s) => document.querySelector(s);

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null && k !== false) el.append(k instanceof Node ? k : String(k));
  return el;
}
const svgNS = "http://www.w3.org/2000/svg";
export function s(tag, attrs) { const el = document.createElementNS(svgNS, tag); for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v); return el; }

export async function api(path, opts) {
  const r = await fetch("/api" + path, opts);
  const data = await r.json().catch(() => ({ error: "HTTP " + r.status }));
  if (!r.ok) throw new Error(data.error || "HTTP " + r.status);
  return data;
}
export const post = (path, body) => api(path, {
  method: "POST", headers: { "X-Forge-UI": "1", "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export function toast(msg, ms = 4000) { const t = $("#toast"); t.textContent = msg; t.style.display = "block"; clearTimeout(toast.t); toast.t = setTimeout(() => t.style.display = "none", ms); }

export const money = (v) => v == null ? "–" : v < 0.01 && v > 0 ? "$" + v.toFixed(4) : "$" + v.toFixed(v < 1 ? 3 : 2);
export const mb = (b) => b == null ? "–" : b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : (b / 1e6).toFixed(b < 1e7 ? 2 : 0) + " MB";
export function ago(t) {
  if (!t) return "–";
  const d = Date.now() / 1000 - t, a = Math.abs(d);
  if (a < 5) return "just now";
  const v = a < 90 ? Math.round(a) + "s" : a < 5400 ? Math.round(a / 60) + " min" : a < 172800 ? (a / 3600).toFixed(1) + " h" : Math.round(a / 86400) + " d";
  return d >= 0 ? v + " ago" : "in " + v;
}
export const when = (t) => t ? new Date(t * 1000).toLocaleString() : "–";
export const dur = (sec) => sec == null ? "–" : sec < 90 ? Math.round(sec) + " s" : sec < 5400 ? (sec / 60).toFixed(1) + " min" : (sec / 3600).toFixed(2) + " h";
export const fmtNum = (v) => typeof v !== "number" ? String(v) : Math.abs(v) >= 1000 || Number.isInteger(v) ? v.toLocaleString() : Math.abs(v) >= 1 ? v.toFixed(3) : v.toPrecision(4);

const STATES = {
  succeeded: "good", failed: "critical", crashed: "critical", lost: "critical",
  deadline: "serious", cancelled: "warning", no_capacity: "warning", not_started: "idle",
  ready: "good", down: "idle", new: "idle", RUNNING: "live", EXITED: "idle",
  started: "good", check_failed: "critical", queued: "idle", ended: "idle", starting: "live", running: "live",
};
export function stateBadge(st) {
  return h("span", { class: "state " + (STATES[st] || "live") }, h("i", { "aria-hidden": "true" }), st || "?");
}

// page lifetime: intervals a page starts are stopped when the route changes
let timers = [];
export function every(ms, fn) { timers.push(setInterval(fn, ms)); }
export function clearTimers() { timers.forEach(clearInterval); timers = []; }

// the page heading, as studio draws it: title, a muted line under it, actions on the right.
// Where you are lives in the bar's crumbs, so `crumb` is accepted and not drawn.
export function head(title, { sub, actions } = {}) {
  return [h("div", { class: "head" },
    h("div", { class: "titles" }, h("h1", {}, title), sub ? h("div", { class: "sub" }, sub) : null),
    actions && actions.length ? h("div", { class: "actions" }, actions) : null)];
}

export function table(cols, rows, onRow) {
  return h("div", { class: "card scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.num ? "num" : "" }, c.label)))),
    h("tbody", {}, rows.map((r) => h("tr", { class: onRow ? "click" : "", onclick: onRow ? () => onRow(r) : null },
      cols.map((c) => h("td", { class: [c.num ? "num" : "", c.cls || ""].join(" ").trim() || null }, c.cell(r))))))));
}

// a button that runs an async action once, with a confirm and a toast
export function action(label, { cls = "", confirm: ask, run, done, busy }) {
  const b = h("button", { class: cls, onclick: async (e) => {
    e.stopPropagation();
    if (ask && !confirm(ask)) return;
    b.disabled = true; const old = b.textContent;
    b.replaceChildren(h("span", { class: "spin" }), busy || label + "…");
    try { const r = await run(); if (done) done(r); } catch (x) { toast(label + ": " + x.message, 8000); }
    b.disabled = false; b.replaceChildren(old);
  } }, label);
  return b;
}

// a <dialog> with a form; submit(values, setMsg) returns true to close
export function formDialog(title, fields, { submitLabel = "Save", submit }) {
  const inputs = {};
  const msg = h("div", { class: "msg" });
  const ok = h("button", { class: "primary", type: "submit" }, submitLabel);
  const cancel = h("button", { type: "button", onclick: () => dlg.close() }, "Cancel");
  const rows = fields.map((f) => {
    if (Array.isArray(f)) return h("div", { class: "two" }, f.map(field));
    return field(f);
  });
  function field(f) {
    inputs[f.name] = h("input", { name: f.name, placeholder: f.placeholder || "", value: f.value || "", required: f.required, autocomplete: "off", spellcheck: "false" });
    return h("label", { class: "field" }, f.label, inputs[f.name], f.hint ? h("span", { class: "hint" }, f.hint) : null);
  }
  const form = h("form", { method: "dialog" }, h("h2", {}, title), rows, msg, h("div", { class: "buttons" }, cancel, ok));
  const dlg = h("dialog", {}, form);
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const values = Object.fromEntries(Object.entries(inputs).map(([k, el]) => [k, el.value.trim()]));
    ok.disabled = cancel.disabled = true; const old = ok.textContent;
    ok.replaceChildren(h("span", { class: "spin" }), "Working…"); msg.className = "msg dim"; msg.textContent = "";
    try { if (await submit(values, (t) => { msg.textContent = t; })) dlg.close(); }
    catch (x) { msg.className = "msg err"; msg.textContent = x.message; }
    ok.disabled = cancel.disabled = false; ok.replaceChildren(old);
  });
  dlg.addEventListener("close", () => dlg.remove());
  document.body.append(dlg);
  dlg.showModal();
  inputs[fields.flat()[0].name].focus();
  return dlg;
}
