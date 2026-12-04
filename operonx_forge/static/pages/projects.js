// Projects: repos cloned on this box (docs/PLATFORM_PLAN.md U1).
import { h, api, post, toast, ago, when, head, table, action, formDialog } from "../lib.js";
import { setCount } from "../app.js";
import { runDialog } from "./launch.js";
import { openPodDialog, sessionsTable } from "./session.js";

const short = (url) => url.replace(/^https:\/\//, "").replace(/^github\.com\//, "").replace(/\.git$/, "");
const sha7 = (c) => (c && c.sha ? c.sha.slice(0, 7) : "–");

function addDialog() {
  formDialog("Add a project", [
    { name: "url", label: "Git repo", placeholder: "https://github.com/owner/repo", required: true,
      hint: "Cloned on this box. Private repos need GITHUB_TOKEN (Settings)." },
    [{ name: "branch", label: "Branch", value: "main" },
     { name: "subdir", label: "Folder in the repo", placeholder: "optional, e.g. examples/qlora-sft" }],
    { name: "name", label: "Name", placeholder: "from the repo or folder name" },
  ], {
    submitLabel: "Clone",
    submit: async (v, say) => {
      say("Cloning…");
      const p = await post("/projects", v);
      toast(`${p.name} added (${sha7(p.commit)})`);
      location.hash = "#/project/" + p.name;
      return true;
    },
  });
}

function jobChips(p) {
  if (p.error) return [h("span", { class: "chip bad" }, "forge.toml has an error")];
  if (!p.forge_toml) return [h("span", { class: "chip" }, "no forge.toml · pod sessions only")];
  return p.jobs.map((j) => h("span", { class: "chip " + (j.checked_at ? "good" : ""), title: j.checked_at ? "passed forge check " + ago(j.checked_at) : "not checked yet" },
    (j.checked_at ? "✓ " : "") + j.name));
}

export async function pageProjects(main) {
  const list = await api("/projects");
  setCount("projects", list.length);
  main.append(...head("Projects", { sub: "your code, ready to run on a GPU", actions: [h("button", { class: "primary", onclick: addDialog }, "+ Add project")] }));
  if (!list.length) {
    return main.append(h("div", { class: "card empty" },
      h("div", { class: "big" }, "No projects yet"),
      h("div", {}, "Add a git repo: training code with a forge.toml, or any code you want to try on a GPU."),
      h("div", { class: "row" }, h("button", { class: "primary", onclick: addDialog }, "+ Add project"))));
  }
  main.append(h("div", { class: "grid" }, list.map((p) => h("div", { class: "card proj", onclick: () => location.hash = "#/project/" + p.name },
    h("div", { class: "name" }, p.name),
    h("div", { class: "repo" }, short(p.url), " · ", p.branch, p.subdir ? " · " + p.subdir : ""),
    h("div", { class: "commit" }, h("span", { class: "mono dim" }, sha7(p.commit)), h("span", { class: "subject" }, p.commit.subject || ""), h("span", { class: "dim" }, ago(p.commit.at))),
    h("div", { class: "foot" }, jobChips(p), h("span", { style: "margin-left:auto" }),
      action("Pull", { cls: "small", run: () => post(`/projects/${p.name}/pull`), done: (r) => { toast(r.changed ? `${p.name}: now at ${sha7(r.commit)}` : `${p.name}: already up to date`); location.hash === "#/projects" ? pageReload(main) : null; } }))))));
}

function pageReload(main) { main.replaceChildren(); pageProjects(main).catch((e) => main.append(h("div", { class: "card empty err" }, e.message))); }

export async function pageProject(main, name) {
  const p = await api("/projects/" + encodeURIComponent(name));
  const reload = () => { main.replaceChildren(); return pageProject(main, name); };
  main.append(...head(p.name, {
    crumb: ["Projects", "#/projects"], sub: p.description || null,
    actions: [
      h("button", { class: "primary", onclick: () => openPodDialog(p.name), title: "this code on a GPU pod, with a console and port tests here" }, "Open pod"),
      action("Pull", { run: () => post(`/projects/${p.name}/pull`), done: (r) => { toast(r.changed ? `now at ${sha7(r.commit)}` : "already up to date"); reload(); } }),
      action("Remove", { cls: "danger", confirm: `Remove ${p.name} from this box? Only the local clone is deleted: the repo, its runs and models stay.`,
        run: () => post(`/projects/${p.name}/remove`), done: () => { toast(`${p.name} removed`); location.hash = "#/projects"; } }),
    ],
  }));
  main.append(h("dl", { class: "facts" }, [
    ["repo", h("a", { href: p.url, target: "_blank", rel: "noopener" }, short(p.url))],
    ["branch", p.branch], p.subdir ? ["folder", p.subdir] : null,
    ["commit", h("span", { class: "line1", title: p.commit.subject || "" }, h("span", { class: "mono" }, sha7(p.commit)), " ", p.commit.subject || "")],
    ["committed", `${ago(p.commit.at)} by ${p.commit.author || "?"}`],
    ["pulled", ago(p.pulled_at)],
  ].filter(Boolean).map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))));

  const mine = (await api("/sessions").catch(() => [])).filter((x) => x.project === p.name);
  if (mine.length) main.append(h("h3", {}, "Pods"), sessionsTable(mine.slice(0, 5)));
  main.append(h("h3", {}, "Jobs"));
  if (p.error) return main.append(h("div", { class: "card pad" }, h("pre", { class: "err" }, p.error)));
  if (!p.forge_toml) {
    return main.append(h("div", { class: "card empty" }, h("div", { class: "big" }, "No forge.toml"),
      h("div", {}, "Without one there are no jobs to run, but Open pod puts this code on a GPU with a console here.")));
  }
  main.append(table([
    { label: "job", cell: (j) => h("b", {}, j.name) },
    { label: "command", cls: "mono trunc", cell: (j) => j.run },
    { label: "GPU", cell: (j) => j.gpu.length ? j.gpu.join(", ") : h("span", { class: "dim" }, `cheapest ≥ ${j.min_vram_gb} GB`) },
    { label: "max $/h", num: true, cell: (j) => "$" + j.max_price.toFixed(2) },
    { label: "max hours", num: true, cell: (j) => String(j.max_hours) },
    { label: "outputs", cell: (j) => Object.entries(j.outputs).map(([k, o]) => h("span", { class: "chip" }, o.register ? `${k} → ${o.register}` : k)) },
    { label: "check", cell: (j) => j.checked_at ? h("span", { class: "chip good", title: when(j.checked_at) }, "✓ passed " + ago(j.checked_at)) : h("span", { class: "chip" }, "not checked") },
    { label: "", cell: (j) => h("button", { class: "primary small", onclick: () => runDialog(p.name, j.name) }, "Run") },
  ], p.jobs));
  if (p.serve.length) main.append(h("h3", {}, "Deployments"), h("div", { class: "row" }, p.serve.map((n) => h("span", { class: "chip" }, n))));
}
