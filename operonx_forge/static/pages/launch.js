// Run a job from the page (PLATFORM_PLAN U2): the Run dialog and the "starting" screen.
// The backend re-plans and enforces every limit (launcher.py); this page shows them and sends the worst
// case it showed, so a price change between showing and starting is refused, not spent.
import { h, api, post, toast, money, ago, stateBadge, every, head } from "../lib.js";
import { refreshMeter } from "../app.js";
import { logView } from "../logview.js";

const STOCK = { HIGH: "high", MEDIUM: "medium", LOW: "low", NONE: "none" };

export function runDialog(project, job) {
  let shown = null, timer = 0, seq = 0;
  const gpu = h("select", { name: "gpu" }, h("option", { value: "" }, "loading GPUs…"));
  const price = h("input", { name: "max_price", inputmode: "decimal", autocomplete: "off" });
  const hours = h("input", { name: "max_hours", inputmode: "decimal", autocomplete: "off" });
  const skip = h("input", { type: "checkbox", name: "skip" });
  const plan = h("div", { class: "plan" }, h("span", { class: "dim" }, "planning…"));
  const checkLine = h("div", { class: "checkline" });
  const today = h("div", { class: "today" });
  const msg = h("div", { class: "msg" });
  const ok = h("button", { class: "primary", type: "submit", disabled: true }, "Start");
  const cancel = h("button", { type: "button", onclick: () => dlg.close() }, "Cancel");
  const form = h("form", { method: "dialog" },
    h("div", {}, h("h2", {}, `Run ${job}`), h("div", { class: "dim", style: "font-size:13px;margin-top:2px" }, project)),
    h("label", { class: "field" }, "GPU", gpu),
    h("div", { class: "two" },
      h("label", { class: "field" }, "Max $/h per GPU", price),
      h("label", { class: "field" }, "Hours (hard deadline)", hours)),
    plan, checkLine, today, msg, h("div", { class: "buttons" }, cancel, ok));
  const dlg = h("dialog", { class: "rundlg" }, form);

  const query = () => {
    const q = new URLSearchParams();
    if (gpu.value) q.set("gpu", gpu.value);
    if (price.value.trim()) q.set("max_price", price.value.trim());
    if (hours.value.trim()) q.set("max_hours", hours.value.trim());
    return q.toString();
  };
  const draw = (o) => {
    const p = o.plan, t = o.today;
    shown = p ? p.worst_case_usd : null;
    if (p) {
      const tries = p.candidates.slice(0, 4).map((c) => `${c.gpu_name} ${c.cloud === "secure" ? "(secure) " : ""}$${c.price}/h`).join(" · ");
      plan.replaceChildren(
        h("div", { class: "worst" }, h("span", {}, "Worst case"), h("b", {}, money(p.worst_case_usd))),
        h("div", { class: "dim" }, `${p.max_hours} h at most + ${Math.round(o.grace_h * 60)} min for the final upload, at the dearest GPU it may get. `
          + "You pay for the minutes the pod is up."),
        h("div", { class: "tries" }, `Tries in order: ${tries}${p.candidates.length > 4 ? ` · +${p.candidates.length - 4} more` : ""}`));
    } else plan.replaceChildren(h("div", { class: "err" }, o.plan_error));
    const left = t.cap_usd - t.committed_usd;
    const over = p && p.worst_case_usd > left + 1e-9;
    today.replaceChildren(
      h("div", { class: "capbar" }, h("i", { style: `width:${Math.min(100, (t.committed_usd / t.cap_usd) * 100).toFixed(1)}%` }),
        p ? h("i", { class: "this" + (over ? " over" : ""), style: `width:${Math.max(0, Math.min(100 - (t.committed_usd / t.cap_usd) * 100, (p.worst_case_usd / t.cap_usd) * 100)).toFixed(1)}%` }) : ""),
      h("div", { class: "dim" }, `Today ${money(t.committed_usd)} of the ${money(t.cap_usd)} daily cap`,
        over ? h("b", { class: "err" }, ` · this start does not fit (${money(left)} left)`) : ""));
    if (o.checked) checkLine.replaceChildren(h("span", { class: "chip good" }, "✓ passed forge check " + ago(o.checked.at)));
    else checkLine.replaceChildren(
      h("div", {}, h("span", { class: "chip warn" }, "not checked"), " ", h("span", { class: "dim" }, "forge check runs on this box first (free, a few minutes); the run starts only if it passes.")),
      h("label", { class: "check" }, skip, "Skip the check (the model's lineage records it)"));
    ok.disabled = !p || over;
    ok.replaceChildren(p ? `Start · up to ${money(p.worst_case_usd)}` : "Start");
  };
  const refresh = () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const n = ++seq; ok.disabled = true;
      try { const o = await api(`/projects/${project}/jobs/${job}/options?${query()}`); if (n === seq) draw(o); }
      catch (e) { if (n === seq) plan.replaceChildren(h("div", { class: "err" }, e.message)); }
    }, 250);
  };

  (async () => {
    try {
      const o = await api(`/projects/${project}/jobs/${job}/options`);
      const auto = o.job.gpu.length ? `As forge.toml says (${o.job.gpu.join(", ")})` : `Cheapest that fits (≥ ${o.job.min_vram_gb} GB, in price order)`;
      const seen = new Set();
      gpu.replaceChildren(h("option", { value: "" }, auto), ...o.gpus.filter((g) => !seen.has(g.gpu_id) && seen.add(g.gpu_id)).map((g) => {
        const all = o.gpus.filter((x) => x.gpu_id === g.gpu_id);
        const lo = Math.min(...all.map((x) => x.price));
        const stock = all.map((x) => STOCK[x.stock] || x.stock).join("/");
        return h("option", { value: g.gpu_id }, `${g.name} · ${g.vram_gb} GB · from $${lo}/h · stock ${stock}`);
      }));
      price.value = o.job.max_price; hours.value = o.job.max_hours;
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
    ok.replaceChildren(h("span", { class: "spin" }), "Starting…"); msg.className = "msg"; msg.textContent = "";
    try {
      const x = await post(`/projects/${project}/jobs/${job}/run`, {
        gpu: gpu.value, max_price: price.value.trim(), max_hours: hours.value.trim(), skip_check: skip.checked, confirm_usd: shown });
      dlg.close(); location.hash = "#/launch/" + x.launch_id;
    } catch (x) { msg.className = "msg err"; msg.textContent = x.message; ok.disabled = cancel.disabled = false; ok.replaceChildren(old); }
  });
  dlg.addEventListener("close", () => { clearTimeout(timer); dlg.remove(); });
  document.body.append(dlg);
  dlg.showModal();
}

const STEP = { queued: "Queued", checking: "Running forge check on this box", starting: "Uploading code and creating the pod",
  started: "Started", check_failed: "forge check failed", failed: "Not started", no_capacity: "No GPU free" };

export async function pageLaunch(main, id) {
  const top = h("div"), facts = h("div"), log = logView(), after = h("div");
  main.append(top, facts, after, h("h3", {}, "Log"), log.el);
  let done = false;
  const load = async () => {
    const x = await api("/launches/" + id);
    done = !["queued", "checking", "starting"].includes(x.state);
    top.replaceChildren(...head(`Starting ${x.job}`, { sub: h("span", { class: "row" }, stateBadge(x.state), h("span", { class: "dim" }, STEP[x.state] || "")) }));
    facts.replaceChildren(h("dl", { class: "facts" }, [
      ["project", h("a", { href: "#/project/" + x.project }, x.project)], ["job", x.job],
      ["GPU", x.gpu_name ? `${x.gpu_name} $${x.price}/h` : (x.gpu || "cheapest that fits")],
      ["worst case", money(x.worst_case_usd)], ["hours", String(x.max_hours)], ["check", x.check],
      x.run_id ? ["run", h("a", { href: "#/run/" + x.run_id, class: "mono" }, x.run_id)] : null,
    ].filter(Boolean).map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))));
    log.set(x.log.join("\n"));
    if (x.error) after.replaceChildren(h("div", { class: "card pad", style: "margin-top:14px" }, h("pre", { class: "err" }, x.error),
      h("div", { class: "row", style: "margin-top:10px" }, h("button", { onclick: () => runDialog(x.project, x.job) }, "Try again"),
        h("a", { href: "#/project/" + x.project }, "back to " + x.project))));
    if (x.run_id) { refreshMeter(); toast(`${x.job} is running on ${x.gpu_name}`); location.replace("#/run/" + x.run_id); }
  };
  await load();
  every(1500, async () => { if (!done) await load(); });
}
