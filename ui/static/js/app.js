// Uygulama: veri yükleme, sayfa yönlendirme (hash), yan menü, klavye ile gezinme, model durumu.

import { h, makeData, pager } from "./util.js";
import { hideTip } from "./charts.js";
import * as overview from "./pages/overview.js";
import * as data from "./pages/data.js";
import * as models from "./pages/models.js";
import * as results from "./pages/results.js";
import * as leakage from "./pages/leakage.js";
import * as cross from "./pages/cross.js";
import * as noise from "./pages/noise.js";
import * as layers from "./pages/layers.js";
import * as explorer from "./pages/explorer.js";
import * as demo from "./pages/demo.js";

export const PAGES = [
  { id: "", title: "Genel bakış", group: "Proje", mod: overview },
  { id: "veri", title: "Veri ve protokol", mod: data },
  { id: "modeller", title: "Modeller ve eğitim", mod: models },
  { id: "sonuclar", title: "WavLM ve baseline", group: "Sonuçlar", n: "1", mod: results },
  { id: "sizinti", title: "Konuşmacı sızıntısı", n: "2", mod: leakage },
  { id: "capraz", title: "Veri setleri arası", n: "3", mod: cross },
  { id: "gurultu", title: "Gürültü ve veri artırma", n: "4", mod: noise },
  { id: "katmanlar", title: "Katman analizi", n: "", mod: layers },
  { id: "kayitlar", title: "Kayıt gezgini", group: "İnceleme", mod: explorer, wide: true },
  { id: "demo", title: "Canlı deneme", mod: demo },
];

const ctx = {
  data: null,
  status: { model: { state: "waiting", message: "" }, audio: { ravdess: 0, emodb: 0 }, files: {} },
  _utts: null,
  cleanup: [],
  utterances() {
    if (!this._utts) this._utts = fetch("/api/utterances").then((r) => r.json());
    return this._utts;
  },
  go(path) { location.hash = `#/${path}`; },
};

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, query] = raw.split("?");
  const params = Object.fromEntries(new URLSearchParams(query || ""));
  return { id: path, params };
}

function renderNav(activeId) {
  const nav = document.getElementById("nav");
  nav.replaceChildren(...PAGES.flatMap((p) => [
    p.group ? h("div", { class: "group" }, p.group) : null,
    h("a", { href: `#/${p.id}`, class: p.id === activeId ? "active" : "", "aria-current": p.id === activeId ? "page" : null },
      h("span", { class: "n" }, p.n || ""), p.title),
  ].filter(Boolean)));
}

let current = null;
function route() {
  const { id, params } = parseHash();
  const i = Math.max(0, PAGES.findIndex((p) => p.id === id));
  const page = PAGES[i];
  hideTip();
  for (const fn of ctx.cleanup.splice(0)) { try { fn(); } catch (e) { console.error(e); } }
  const el = document.getElementById("page");
  const sameScroll = current === page.id;
  current = page.id;
  el.className = page.wide ? "page wide" : "page";
  el.replaceChildren();
  document.title = page.id ? `${page.title} · Konuşmadan Duygu Tanıma` : "Konuşmadan Duygu Tanıma";
  renderNav(page.id);
  document.body.classList.remove("nav-open");
  try {
    page.mod.render(el, ctx, params);
  } catch (e) {
    console.error(e);
    el.append(h("p", { class: "err" }, `Sayfa çizilirken hata oluştu: ${e.message}`));
  }
  el.append(pager(PAGES[i - 1], PAGES[i + 1]));
  if (!sameScroll) window.scrollTo(0, 0);
}

function step(dir) {
  const { id } = parseHash();
  const i = Math.max(0, PAGES.findIndex((p) => p.id === id));
  const j = i + dir;
  if (j >= 0 && j < PAGES.length) ctx.go(PAGES[j].id);
}

function renderStatus() {
  const m = ctx.status.model;
  const label = {
    ready: "Canlı model hazır",
    loading: "Canlı model yükleniyor",
    waiting: "Canlı model yükleniyor",
    unavailable: "Canlı model kurulu değil",
    setup: "WavLM ağırlıkları hazırlanmadı",
    error: "Canlı model yüklenemedi",
    disabled: "Canlı model kapalı",
  }[m.state] || m.state;
  const row = document.getElementById("model-status");
  row.replaceChildren(h("span", { class: `dot ${m.state}` }), h("a", { href: "#/demo", title: m.message || "" }, label));
  document.getElementById("report-link").hidden = !ctx.status.files?.["rapor.pdf"];
}

async function pollStatus() {
  try {
    const r = await fetch("/api/status");
    ctx.status = await r.json();
    renderStatus();
    window.dispatchEvent(new CustomEvent("model-status", { detail: ctx.status }));
  } catch { /* sunucu kapalı olabilir */ }
  const st = ctx.status.model.state;
  setTimeout(pollStatus, st === "loading" || st === "waiting" ? 2500 : 15000);
}

async function boot() {
  document.getElementById("menu-btn").addEventListener("click", () => document.body.classList.toggle("nav-open"));
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "SELECT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
    if (e.key === "ArrowRight") { step(1); e.preventDefault(); }
    if (e.key === "ArrowLeft") { step(-1); e.preventDefault(); }
  });
  try {
    const r = await fetch("/api/data");
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    ctx.data = makeData(await r.json());
  } catch (e) {
    document.getElementById("page").replaceChildren(h("div", { class: "loading-page" },
      h("p", null, "Sonuçlar yüklenemedi. Arayüzü ", h("code", null, "python ui/server.py"), " ile başlattığınızdan emin olun."),
      h("p", { class: "err" }, String(e))));
    return;
  }
  await pollStatus();
  window.addEventListener("hashchange", route);
  route();
}

boot();
