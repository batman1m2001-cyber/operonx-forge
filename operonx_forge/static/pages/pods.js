// Pods: your pod sessions (opened from a project) and everything alive on the RunPod account right now.
import { h, api, money, ago, stateBadge, every, head, table } from "../lib.js";
import { sessionsTable } from "./session.js";

export async function pagePods(main) {
  main.append(...head("Pods", { sub: "GPUs you are paying for right now" }));
  const sess = h("div"), box = h("div", {}, h("div", { class: "card empty" }, "loading…"));
  main.append(sess, box);
  const load = async () => {
    const [m, ss] = await Promise.all([api("/summary"), api("/sessions")]);
    const list = ss.sessions || ss;
    sess.replaceChildren(...(list.length ? [h("h3", { style: "margin-top:0" }, "Your pod sessions"), sessionsTable(list.slice(0, 20)), h("h3", {}, "On the RunPod account")] : []));
    if (!m.pods.length) return box.replaceChildren(h("div", { class: "card empty" }, h("div", { class: "big" }, "No pods running"), h("div", {}, "Nothing is billing. Pods appear here while a run or a session is on a GPU.")));
    box.replaceChildren(table([
      { label: "pod", cls: "mono", cell: (x) => x.pod.id },
      { label: "state", cell: (x) => stateBadge(x.pod.status) },
      { label: "GPU", cell: (x) => x.pod.gpu || "–" },
      { label: "$/h", num: true, cell: (x) => money(x.pod.cost_per_hr) },
      { label: "up", cls: "dim", cell: (x) => ago(x.pod.created_at) },
      { label: "run or session", cls: "mono", cell: (x) => x.run_id ? h("a", { href: "#/run/" + x.run_id }, x.run_id)
        : x.session_id ? h("a", { href: "#/session/" + x.session_id }, x.session_id) : "–" },
      { label: "phase", cls: "dim", cell: (x) => x.phase || "–" },
    ], m.pods, (x) => location.hash = x.run_id ? "#/run/" + x.run_id : x.session_id ? "#/session/" + x.session_id : location.hash));
  };
  await load(); every(10000, load);
}
