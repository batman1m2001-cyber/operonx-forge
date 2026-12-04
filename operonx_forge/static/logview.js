// One log view for every log on the page (launch steps, run output): readable by default, raw on demand.
// - tqdm progress: the many redraws of one bar collapse into one line with a small bar;
// - "[forge 10:39:49 +1s]" and "10:34:06 ok" prefixes become a tag, a dim time and a status mark;
// - {'loss': '3.0', ...} metric dicts become key/value pairs;
// - errors, warnings and successes colour their line; numbers, paths, `code` and URLs are picked out.
// Built from DOM nodes only (textContent), never innerHTML: log text is untrusted.
import { h } from "./lib.js";

const ESC = /\x1b\[[0-9;]*[A-Za-z]|(?<=^|\s)(?:\[A)+|(?:\[A)+$/g;
const PROGRESS = /^(.*?):?\s*(\d{1,3})%\|[^|]*\|\s*([\d.]+[kMG]?)\/([\d.]+[kMG]?)\s*\[([^\]]*)\]\s*$/;
const FORGE = /^\[forge(?: (\d\d:\d\d:\d\d) \+(\d+)s)?\]\s?/;
const STAMP = /^(\d\d:\d\d:\d\d) (?:(ok|FAIL) +)?/;
const RULE = /^((?:§\d+|[A-Z]\d+(?:\/[A-Z]\d+)?) [^:]{1,32}):/;
const DICT = /^(.*?)(\{'[^{}]*\})\s*$/;
const PAIR = /'([^']+)':\s*('([^']*)'|[^,}]+)/g;
const TOK = new RegExp([
  /(?<url>https?:\/\/[^\s'"<>)]+)/, /(?<code>`[^`\n]+`)/,
  /(?<path>(?<![\w.])(?:~|\.{1,2})?\/(?:[\w.@+-]+\/)*[\w.@+-]+)/,
  /(?<bad>\b(?:FAIL(?:ED)?|ERROR|Error|Traceback|[A-Z]\w*(?:Error|Exception)|NoCapacity|refused|failed|cancelled|killed|OOM|exit [1-9]\d*)\b)/,
  /(?<warn>\b(?:WARN(?:ING)?|[Ww]arning|skipped|deprecated)\b)/,
  /(?<good>\b(?:passed|succeeded|saved|uploaded|registered|exit 0)\b|✓)/,
  /(?<num>\$\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?(?:e-?\d+)?(?:\s?(?:%|ms|s|min|h|GB|MB|KB|MiB|GiB|B\/s|MB\/s|it\/s|\/h))?(?![\w.]))/,
].map((r) => r.source).join("|"), "g");

function words(text) {
  const out = []; let at = 0;
  for (const m of text.matchAll(TOK)) {
    if (m.index > at) out.push(text.slice(at, m.index));
    const [kind] = Object.entries(m.groups).find(([, v]) => v !== undefined);
    out.push(kind === "url" ? h("a", { href: m[0], target: "_blank", rel: "noopener", class: "lx-url" }, m[0]) : h("span", { class: "lx-" + kind }, m[0]));
    at = m.index + m[0].length;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

function tone(text) {
  if (/\b(?:FAIL|ERROR|Error|Traceback|[A-Z]\w*(?:Error|Exception)|exit [1-9])/.test(text)) return "bad";
  if (/\b(?:WARN|[Ww]arning)\b/.test(text)) return "warn";
  return "";
}

function dict(src) {
  const kids = [];
  for (const m of src.matchAll(PAIR)) {
    if (kids.length) kids.push(h("span", { class: "lx-sep" }, " · "));
    kids.push(h("span", { class: "lx-key" }, m[1]), " ", h("span", { class: "lx-val" }, m[3] ?? m[2].trim()));
  }
  return kids.length ? kids : [src];
}

// One line -> { node, bar } where bar is the progress label (to replace the previous redraw of the same bar).
function render(raw) {
  let text = raw.replace(ESC, "").replace(/^\s{6,}/, "").trimEnd();  // tqdm redraws leave padding behind
  if (!text.trim()) return null;
  const p = text.match(PROGRESS);
  if (p) {
    const label = p[1].trim() || "progress", pct = Math.min(100, +p[2]);
    const [eta, rate] = p[5].split(",").map((x) => x.trim());
    return { bar: label, node: h("div", { class: "lx lx-prog" + (pct >= 100 ? " done" : "") },
      h("span", { class: "lx-plabel" }, label),
      h("span", { class: "lx-pbar" }, h("i", { style: `width:${pct}%` })),
      h("span", { class: "lx-num" }, `${p[3]}/${p[4]}`), h("span", { class: "lx-dim" }, `${pct}% · ${eta}${rate ? " · " + rate : ""}`)) };
  }
  const kids = [];
  let cls = tone(text);
  let m = text.match(FORGE);
  if (m) {
    kids.push(h("span", { class: "lx-tag" }, "forge"));
    if (m[1]) kids.push(" ", h("span", { class: "lx-time" }, m[1]), " ", h("span", { class: "lx-dim" }, `+${m[2]}s`));
    text = text.slice(m[0].length);
    kids.push(" ");
  } else if ((m = text.match(STAMP))) {
    kids.push(h("span", { class: "lx-time" }, m[1]));
    if (m[2]) { kids.push(" ", h("span", { class: "lx-mark " + (m[2] === "ok" ? "ok" : "bad") }, m[2] === "ok" ? "✓" : "✕")); if (m[2] === "FAIL") cls = "bad"; }
    text = text.slice(m[0].length);
    kids.push(" ");
  }
  if (text.startsWith("$ ")) {
    kids.push(h("span", { class: "lx-prompt" }, "$"), " ", h("span", { class: "lx-cmd" }, text.slice(2)));
    return { node: h("div", { class: "lx cmd" }, ...kids) };
  }
  const r = text.match(RULE);
  if (r) { kids.push(h("span", { class: "lx-rule" }, r[1]), h("span", { class: "lx-dim" }, ":"), " "); text = text.slice(r[0].length).trimStart(); }
  const d = text.match(DICT);
  if (d) kids.push(...words(d[1]), h("span", { class: "lx-dict" }, ...dict(d[2])));
  else kids.push(...words(text));
  return { node: h("div", { class: "lx" + (cls ? " " + cls : "") }, ...kids) };
}

// The view: set(text) replaces everything, append(chunk) adds streamed text (a partial last line waits for its end).
export function logView({ empty = "…" } = {}) {
  const pretty = h("div", { class: "lx-body" }), raw = h("pre", { class: "lx-raw" });
  const toggle = h("button", { type: "button", class: "lx-toggle", title: "show the log exactly as written" }, "raw");
  const wrap = h("div", { class: "log lxv" }, toggle, pretty, raw);
  let all = "", tail = "", lastBar = null, lastNode = null, showRaw = false;
  toggle.onclick = () => { showRaw = !showRaw; wrap.classList.toggle("is-raw", showRaw); toggle.classList.toggle("on", showRaw); };
  const stick = () => wrap.scrollTop + wrap.clientHeight >= wrap.scrollHeight - 30;
  const add = (chunk) => {
    const parts = (tail + chunk).split(/\r\n|\r|\n/);
    tail = parts.pop();
    for (const line of parts) {
      const x = render(line);
      if (!x) continue;
      if (x.bar && x.bar === lastBar && lastNode) lastNode.replaceWith(x.node);
      else pretty.append(x.node);
      lastBar = x.bar || null; lastNode = x.node;
    }
  };
  const flushTail = () => { if (tail) { const t = tail; tail = ""; add(t + "\n"); } };
  const api = {
    el: wrap,
    set(text) {
      if (text === all) return;
      const s = stick();
      all = text; tail = ""; lastBar = lastNode = null; pretty.replaceChildren(); add(text); flushTail();
      raw.textContent = text || empty;
      if (!text) pretty.replaceChildren(h("div", { class: "lx lx-dim" }, empty));
      if (s) wrap.scrollTop = wrap.scrollHeight;
    },
    append(chunk) {
      if (!chunk) return;
      const s = stick();
      if (!all) pretty.replaceChildren();
      all += chunk; add(chunk); raw.textContent = all;
      if (s) wrap.scrollTop = wrap.scrollHeight;
    },
    toEnd() { wrap.scrollTop = wrap.scrollHeight; },
  };
  return api;
}
