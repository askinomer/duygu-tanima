// Canlı model ve veri seti kayıtları için ortak işler.

import { h, fmt, pct } from "./util.js";
import { decodeToMono, encodeWav } from "./audio.js";
import { probBars } from "./charts.js";

/** Demo modelinin doğrulama oyuncuları (eğitimde kullanılmadı): RAVDESS kat 6 ve EmoDB kat 5. */
export const HELDOUT = { ravdess: new Set(["R21", "R22", "R23", "R24"]), emodb: new Set(["E15", "E16"]) };

const cache = new Map();
/** Veri seti kaydını sunucudan alır: ham baytlar + çözülmüş mono örnekler. */
export async function fetchUtt(corpus, id) {
  const key = `${corpus}/${id}`;
  if (!cache.has(key)) {
    cache.set(key, (async () => {
      const r = await fetch(`/api/audio/${corpus}/${encodeURIComponent(id)}`);
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
      const bytes = await r.arrayBuffer();
      const { samples, sr } = await decodeToMono(bytes);
      return { bytes, samples, sr };
    })());
    cache.get(key).catch(() => cache.delete(key));
  }
  return cache.get(key);
}

/** body: WAV baytları ya da {samples, sr}. */
export async function predict(body) {
  const blob = body instanceof ArrayBuffer || body instanceof Blob ? body : encodeWav(body.samples, body.sr);
  const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: blob });
  const j = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
  if (j.status !== "ok" && j.status !== "uncertain") throw new Error(j.message || "Kayıt analiz edilemedi.");
  const top = j.probs.indexOf(Math.max(...j.probs));
  return { ...j, top, topClass: j.classes[top] };
}

export function modelReady(ctx) { return ctx.status.model.state === "ready"; }

/** Canlı model çıktısı: büyük etiket + olasılık çubukları. trueClass verilirse doğru/yanlış işareti. */
export function resultView(D, res, { trueClass = null, compact = false } = {}) {
  const labels = res.classes.map(D.tr);
  const ti = trueClass ? res.classes.indexOf(trueClass) : null;
  const ok = ti != null && ti >= 0 ? ti === res.top : null;
  return h("div", null,
    h("div", { class: "result-top" },
      h("div", { class: "emo", style: compact ? { fontSize: "24px" } : null }, labels[res.top],
        ok == null ? null : h("span", { class: `verdict ${ok ? "ok" : "no"}` }, ok ? "doğru" : `gerçek: ${D.tr(trueClass)}`)),
      h("div", { class: "conf" }, res.status === "uncertain" ? "belirsiz · " : "",
        res.score_kind === "calibrated_probability" ? `%${fmt(100 * res.probs[res.top], 0)} olasılık (kalibre)` : `model skoru ${fmt(100 * res.probs[res.top], 0)}`)),
    probBars(labels, res.probs, { trueIdx: ti >= 0 ? ti : null }),
    compact ? null : h("div", { class: "result-meta" },
      `Ses ${fmt(res.duration, 1)} sn; konuşma algılama (VAD) ile baş ve son kırpıldıktan sonra ${fmt(res.used, 1)} sn modele verildi`,
      res.windows && res.windows.length > 1 ? ` (${res.windows.length} parça hâlinde). ` : ". ",
      `İşlem süresi ${fmt(res.elapsed, 2)} sn.`, res.score_kind === "calibrated_probability" ? "" : " Skorlar kalibre edilmemiştir."));
}

export function statusNote(ctx) {
  const m = ctx.status.model;
  if (m.state === "ready") return null;
  const text = {
    loading: "Canlı model yükleniyor; birkaç saniye içinde hazır olur.",
    waiting: "Canlı model yükleniyor; birkaç saniye içinde hazır olur.",
  }[m.state] || m.message || "Canlı model kullanılamıyor.";
  return h("p", { class: "note" }, h("span", { class: `dot ${m.state}`, style: { marginRight: "8px" } }), text);
}

export { pct };
