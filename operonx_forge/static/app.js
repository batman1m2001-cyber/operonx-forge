// The shell, the same as operonx studio's: glass bar with crumbs and the money meter, an icon rail, one framed page.
import { $, h, s, api, post, toast, money, ago, clearTimers } from "./lib.js";
import { pageProjects, pageProject } from "./pages/projects.js";
import { pageRuns, pageRun, pageCompare } from "./pages/runs.js";
import { pagePods } from "./pages/pods.js";
import { pageModels, pageModel } from "./pages/models.js";
import { pageEndpoints } from "./pages/endpoints.js";
import { pageSettings } from "./pages/settings.js";
import { pageLaunch } from "./pages/launch.js";
import { pageSession } from "./pages/session.js";

// line icons, drawn like studio's (18px, 1.75 stroke)
const ICONS = {
  projects: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
  runs: "M6 4.5v15l13-7.5z",
  pods: "M4 5h16v6H4zM4 13h16v6H4zM8 8h.01M8 16h.01",
  models: "M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 12l8-4.5M12 12v9M12 12L4 7.5",
  endpoints: "M3 12h4l2.5-6 5 12 2.5-6h4",
  settings: "M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0M16 4v4M10 10v4M18 16v4",
  sync: "M20 11a8 8 0 0 0-14.6-4.5M4 4v4h4M4 13a8 8 0 0 0 14.6 4.5M20 20v-4h-4",
  wide: "M6 6l6 6-6 6M13 6l6 6-6 6",
  slim: "M18 6l-6 6 6 6M11 6l-6 6 6 6",
};
export function icon(name) {
  const svg = s("svg", { viewBox: "0 0 24 24", "aria-hidden": "true", class: "ic" });
  svg.append(s("path", { d: ICONS[name] }));
  return svg;
}
const NAV = [["projects", "Projects"], ["runs", "Runs"], ["pods", "Pods"], ["models", "Models"], ["endpoints", "Endpoints"]];
const NAV2 = [["settings", "Settings"]];
const LABEL = Object.fromEntries([...NAV, ...NAV2]);
const counts = {};

function railItem([id, label], on) {
  return h("a", { href: "#/" + id, class: id === on ? "active" : "", title: label, "aria-current": id === on ? "page" : null },
    icon(id), h("span", { class: "label" }, label), counts[id] ? h("span", { class: "count" }, String(counts[id])) : null);
}
function drawNav(on) {
  $("#nav").replaceChildren(...NAV.map((n) => railItem(n, on)));
  $("#nav2").replaceChildren(...NAV2.map((n) => railItem(n, on)));
}
let current = "projects";
export function setCount(page, n) { counts[page] = n; drawNav(current); }

// the rail: slim icons by default, labels on demand (kept), as in studio
const wide = () => document.body.classList.contains("railwide");
function drawToggle() {
  const t = $("#railtoggle"), w = wide();
  t.replaceChildren(icon(w ? "slim" : "wide"), h("span", { class: "label" }, "Hide labels"));
  t.title = w ? "Hide labels" : "Show labels"; t.setAttribute("aria-label", t.title);
}
if (localStorage.getItem("forge:rail") === "wide") document.body.classList.add("railwide");
$("#railtoggle").addEventListener("click", () => {
  document.body.classList.toggle("railwide");
  localStorage.setItem("forge:rail", wide() ? "wide" : "slim"); drawToggle();
});
drawToggle();

// what is costing money right now, always in view
export async function refreshMeter() {
  try {
    const m = await api("/summary");
    setCount("pods", m.pods.length);
    const sy = m.sync || {};
    const pill = (k, v, cls, title) => h("span", { class: "pill " + (cls || ""), title: title || null }, h("b", {}, v), h("span", {}, k));
    const btn = h("button", { class: "iconbtn", title: "Sync now: deletes stray pods, registers finished runs, zeroes pinned endpoint workers", "aria-label": "Sync now",
      onclick: async () => { btn.disabled = true; btn.classList.add("busy"); try { toast(syncText(await post("/sync"))); route(); refreshMeter(); } catch (x) { toast("sync: " + x.message); } btn.disabled = false; btn.classList.remove("busy"); } }, icon("sync"));
    $("#meter").replaceChildren(
      pill("/h", money(m.burn_per_h), m.burn_per_h > 0 ? "hot" : "", "what running pods and endpoint workers cost per hour"),
      pill(m.pods.length === 1 ? "pod" : "pods", String(m.pods.length), m.pods.length ? "hot" : ""),
      m.balance != null ? pill("left", "$" + m.balance.toFixed(2), "wide", "RunPod balance") : null,
      pill("sync", sy.error ? "failed" : sy.at ? ago(sy.at).replace(" ago", "") : "–", (sy.error ? "bad " : "") + "wide", sy.error ? "sync failed: " + sy.error : "last sync"),
      btn);
  } catch (e) { $("#meter").replaceChildren(h("span", { class: "pill bad" }, h("b", {}, "offline"), h("span", {}, e.message))); }
}
function syncText(r) {
  const parts = [];
  for (const k of r.killed || []) parts.push(`deleted pod ${k.pod} (${k.reason})`);
  for (const [rid, d] of Object.entries(r.registered || {})) parts.push(`run ${rid}: registered ${Object.values(d).join(", ")}`);
  for (const e of r.endpoints || []) if (e.action !== "none") parts.push(`endpoint ${e.endpoint}: ${e.action}`);
  return parts.length ? parts.join(" · ") : "sync: nothing to do";
}

const PAGES = {
  projects: pageProjects, project: pageProject, runs: pageRuns, run: pageRun, pods: pagePods,
  models: pageModels, model: pageModel, endpoints: pageEndpoints, settings: pageSettings, launch: pageLaunch, session: pageSession, compare: pageCompare,
};
const PARENT = { project: "projects", run: "runs", model: "models", launch: "runs", session: "pods", compare: "runs" };

export async function route() {
  clearTimers();
  const [, page = "projects", arg] = location.hash.split("/");
  const fn = PAGES[page] || pageProjects;
  current = PARENT[page] || (PAGES[page] ? page : "projects");
  drawNav(current);
  const crumbs = [h("a", { href: "#/" + current }, LABEL[current])];
  const here = page === "compare" ? `Compare ${decodeURIComponent(arg || "").split(",").filter(Boolean).length} runs` : decodeURIComponent(arg || "");
  if (arg && PARENT[page]) crumbs.push(h("span", { class: "sep", "aria-hidden": "true" }, "/"), h("span", { class: "here" }, here));
  $("#crumbs").replaceChildren(h("span", { class: "sep", "aria-hidden": "true" }, "/"), ...crumbs);
  document.title = (arg && PARENT[page] ? here + " — " : LABEL[current] + " — ") + "operonx forge";
  $("#frame").scrollTop = 0;
  const main = $("#main"); main.replaceChildren();
  try { await fn(main, arg ? decodeURIComponent(arg) : undefined); }
  catch (e) { main.append(h("div", { class: "card empty err" }, e.message)); }
}

window.addEventListener("hashchange", route);
drawNav(current);
route(); refreshMeter(); setInterval(refreshMeter, 15000);
api("/projects").then((p) => setCount("projects", p.length)).catch(() => {});
