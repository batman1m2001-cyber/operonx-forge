// Settings: which keys this box has (names only, never values), where things live, the spend cap.
import { h, api, money, head } from "../lib.js";

const WHAT = {
  RUNPOD_API_KEY: "rent pods, manage endpoints", R2_ACCOUNT_ID: "storage for code, runs and models",
  R2_ACCESS_KEY_ID: "storage", R2_SECRET_ACCESS_KEY: "storage", R2_BUCKET: "storage",
  HF_TOKEN: "download gated models", HF_TOKEN_READ: "a read-only token for pods (safer)",
  RUNPOD_SERVE_KEY: "for apps calling your endpoints", GITHUB_TOKEN: "clone private repos (fine-grained, read-only contents)",
};

export async function pageSettings(main) {
  const [st, today] = await Promise.all([api("/settings"), api("/today")]);
  main.append(...head("Settings", { sub: "keys come from Infisical (env dev); add or change them there" }));
  main.append(h("dl", { class: "facts" }, [
    ["storage", st.store], ["compute", st.compute], ["daily spend cap", money(st.daily_cap_usd) + " (FORGE_DAILY_CAP_USD)"],
    ["today", `${money(today.committed_usd)} committed · ${money(today.left_usd)} left`],
    ["projects on this box", h("span", { class: "mono" }, st.projects_dir)],
  ].map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))));
  main.append(h("h3", {}, "Keys"), h("div", { class: "card" }, Object.entries(st.keys).map(([k, on]) => h("div", { class: "keyrow" },
    h("span", { class: "chip " + (on ? "good" : "") }, on ? "set" : "missing"), h("span", { class: "mono" }, k), h("span", { class: "dim" }, WHAT[k] || "")))));
}
