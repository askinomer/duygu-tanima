// Ortak yardımcılar: DOM, sayı biçimi, model ve sınıf adları.

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
      else if (k === "html") el.innerHTML = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else if (k === "dataset") Object.assign(el.dataset, v);
      else el.setAttribute(k, v === true ? "" : v);
    }
  }
  append(el, kids);
  return el;
}

function append(el, kids) {
  for (const c of kids) {
    if (c == null || c === false) continue;
    if (Array.isArray(c)) append(el, c);
    else el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

/** Türkçe ondalık: 79.17 -> "79,2", eksi işareti tipografik. */
export function fmt(x, d = 1) {
  if (x == null || Number.isNaN(x)) return "–";
  const s = Math.abs(x).toFixed(d).replace(".", ",");
  return (x < 0 && Number(s.replace(",", ".")) !== 0 ? "−" : "") + s;
}
export const pct = (x, d = 1) => (x == null ? "–" : fmt(100 * x, d));
export const signed = (x, d = 1) => (x > 0 ? "+" : "") + fmt(x, d);
export const thousands = (n) => n.toLocaleString("tr-TR");
/** p değeri, Python'daki gibi yarımı çifte yuvarlayarak (results/paired.md ile aynı). */
export function pval(p) {
  if (p < 0.001) return "< 0,001";
  const x = p * 1000, f = Math.floor(x), d = x - f;
  const r = Math.abs(d - 0.5) < 1e-9 ? (f % 2 === 0 ? f : f + 1) : Math.round(x);
  return fmt(r / 1000, 3);
}

export function secs(s) {
  if (s == null) return "–";
  if (s < 90) return `${fmt(s, 0)} sn`;
  const m = s / 60;
  return m < 90 ? `${fmt(m, m < 10 ? 1 : 0)} dk` : `${fmt(m / 60, 1)} sa`;
}
export function clock(sec) {
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

// Rapor şekilleriyle aynı renkler
export const COLORS = {
  baseline_bilstm: "#a3a097",
  baseline_bilstm_aug: "#5f5d57",
  wavlm_large_frozen_wls: "#2a78d6",
  wavlm_large_frozen_wls_aug: "#174f96",
  wavlm_large_ft2: "#e0703c",
};
export const C = {
  blue: "#2a78d6", blue2: "#174f96", orange: "#e0703c", grey: "#a3a097", grey2: "#5f5d57",
  green: "#2c8a57", red: "#c0432b", amber: "#c98f1e", ravdess: "#3c6e8f", emodb: "#c08a2e",
  ink: "#1f1e1c", ink2: "#4c4a45", muted: "#878479",
};

export const MAIN_MODELS = ["baseline_bilstm", "wavlm_large_frozen_wls", "wavlm_large_ft2"];
export const ALL_MODELS = ["baseline_bilstm", "baseline_bilstm_aug", "wavlm_large_frozen_wls",
  "wavlm_large_frozen_wls_aug", "wavlm_large_ft2"];

export const TEST_TR = { ravdess: "Temiz", ravdess_snr10: "10 dB gürültü", ravdess_snr0: "0 dB gürültü", emodb: "EmoDB" };
export const SRC_TR = { R: "RAVDESS", E: "EmoDB", RE: "RAVDESS + EmoDB" };

/** Veri yardımcıları: sayfalar bu nesneyi kullanır. */
export function makeData(raw) {
  const idx = new Map(raw.summary.map((r) => [`${r.exp}|${r.model}|${r.test}`, r]));
  return {
    ...raw,
    S: (exp, model, test = "ravdess") => idx.get(`${exp}|${model}|${test}`),
    label: (m) => raw.models[m]?.label ?? m,
    long: (m) => raw.models[m]?.long ?? m,
    tr: (c) => raw.tr[c] ?? c,
    cm: (exp, model, test) => raw.confusion[`${exp}|${model}|${test}`],
  };
}

export function legend(items) {
  return h("div", { class: "legend" }, items.map((it) =>
    h("span", null, h("i", { class: it.kind || "", style: it.kind === "dash" ? { borderColor: it.color } : { background: it.color } }), it.label)));
}

export function seg(options, value, onChange) {
  const el = h("div", { class: "seg", role: "group" });
  const draw = (v) => {
    el.replaceChildren(...options.map(([val, label]) =>
      h("button", { type: "button", class: val === v ? "on" : "", "aria-pressed": String(val === v),
        onclick: () => { draw(val); onChange(val); } }, label)));
  };
  draw(value);
  return el;
}

export function select(options, value, onChange, attrs = {}) {
  const el = h("select", { ...attrs, onchange: (e) => onChange(e.target.value) },
    options.map(([v, l]) => h("option", { value: v, selected: String(v) === String(value) }, l)));
  return el;
}

export function figure({ title, controls, body, caption, legendEl }) {
  return h("figure", null,
    (title || controls) ? h("div", { class: "fig-head" }, title ? h("div", { class: "fig-title" }, title) : null, controls || null) : null,
    legendEl || null,
    body,
    caption ? h("figcaption", { html: caption }) : null);
}

export function table(head, rows, { cls = "data", numCols = [] } = {}) {
  return h("div", { class: "table-wrap" },
    h("table", { class: cls },
      h("thead", null, h("tr", null, head.map((t, i) => h("th", { class: numCols.includes(i) ? "num" : "" , html: t })))),
      h("tbody", null, rows.map((r) => h("tr", { class: r.cls || "" },
        (r.cells || r).map((c, i) => h("td", { class: numCols.includes(i) ? "num" : "", html: c })))))));
}

export function pager(prev, next) {
  return h("nav", { class: "pager", "aria-label": "Sayfa geçişi" },
    prev ? h("a", { href: `#/${prev.id}`, class: "prev" }, h("div", { class: "d" }, "← Önceki"), h("div", { class: "t" }, prev.title)) : null,
    next ? h("a", { href: `#/${next.id}`, class: "next" }, h("div", { class: "d" }, "Sonraki →"), h("div", { class: "t" }, next.title)) : null);
}

export const ICONS = {
  play: '<svg width="14" height="14" viewBox="0 0 14 14"><path d="M3 1.8v10.4L12 7z" fill="currentColor"/></svg>',
  stop: '<svg width="12" height="12" viewBox="0 0 12 12"><rect x="1.5" y="1.5" width="9" height="9" rx="1" fill="currentColor"/></svg>',
  pause: '<svg width="12" height="12" viewBox="0 0 12 12"><rect x="2" y="1.5" width="3" height="9" fill="currentColor"/><rect x="7" y="1.5" width="3" height="9" fill="currentColor"/></svg>',
};

// Türkçe ek: tek ondalıklı sayılarda okunuş son rakama göre ("79,2" -> "iki" -> 79,2'ye).
const ABL = { 0: "dan", 1: "den", 2: "den", 3: "ten", 4: "ten", 5: "ten", 6: "dan", 7: "den", 8: "den", 9: "dan" };
const DAT = { 0: "a", 1: "e", 2: "ye", 3: "e", 4: "e", 5: "e", 6: "ya", 7: "ye", 8: "e", 9: "a" };
const LOC = { 0: "da", 1: "de", 2: "de", 3: "te", 4: "te", 5: "te", 6: "da", 7: "de", 8: "de", 9: "da" };
/** ek("79,2", "e") -> "79,2'ye"; tür: "den" (ayrılma), "e" (yönelme), "de" (bulunma) */
// 0 ile biten tam sayılarda okunuş onlar basamağına göre: 10 on, 20 yirmi, 40 kırk …
const TENS = { 1: [0, "dan", "a", "da"], 2: [0, "den", "ye", "de"], 3: [0, "dan", "a", "da"], 4: [0, "tan", "a", "ta"],
  5: [0, "den", "ye", "de"], 6: [0, "tan", "a", "ta"], 7: [0, "ten", "e", "te"], 8: [0, "den", "e", "de"], 9: [0, "dan", "a", "da"] };
export function ek(s, kind) {
  s = String(s);
  const k = kind === "den" ? 1 : kind === "de" ? 3 : 2;
  if (!s.includes(",") && /[1-9]0$/.test(s)) return `${s}'${TENS[s.at(-2)][k]}`;
  if (!s.includes(",") && /00$/.test(s)) return `${s}'${["", "den", "e", "de"][k]}`;
  const table = kind === "den" ? ABL : kind === "de" ? LOC : DAT;
  return `${s}'${table[s.at(-1)] ?? ""}`;
}
