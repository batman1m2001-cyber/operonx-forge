// Pods: what is alive on the RunPod account right now. Opening a pod from a project comes in U3.
import { h, api, money, ago, stateBadge, every, head, table } from "../lib.js";

export async function pagePods(main) {
  main.append(...head("Pods", { sub: "GPUs you are paying for right now" }));
  const box = h("div", {}, h("div", { class: "card empty" }, "loading…"));
  main.append(box);
  const load = async () => {
    const m = await api("/summary");
    if (!m.pods.length) return box.replaceChildren(h("div", { class: "card empty" }, h("div", { class: "big" }, "No pods running"), h("div", {}, "Nothing is billing. Pods appear here while a run or a session is on a GPU.")));
    box.replaceChildren(table([
      { label: "pod", cls: "mono", cell: (x) => x.pod.id },
      { label: "state", cell: (x) => stateBadge(x.pod.status) },
      { label: "GPU", cell: (x) => x.pod.gpu || "–" },
      { label: "$/h", num: true, cell: (x) => money(x.pod.cost_per_hr) },
      { label: "up", cls: "dim", cell: (x) => ago(x.pod.created_at) },
      { label: "run", cls: "mono", cell: (x) => x.run_id ? h("a", { href: "#/run/" + x.run_id }, x.run_id) : "–" },
      { label: "phase", cls: "dim", cell: (x) => x.phase || "–" },
    ], m.pods, (x) => x.run_id && (location.hash = "#/run/" + x.run_id)));
  };
  await load(); every(10000, load);
}
