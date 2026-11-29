import { h, fmt, seg, select, SRC_TR, ICONS, clock } from "../util.js";
import { probBars } from "../charts.js";
import { Waveform, Player } from "../audio.js";
import { fetchUtt, predict, modelReady, resultView, HELDOUT, statusNote } from "../live.js";

const argmax = (p) => p.indexOf(Math.max(...p));
const OUTCOMES = [
  ["", "Tüm sonuçlar"],
  ["w_ok", "WavLM doğru"],
  ["w_no", "WavLM yanlış"],
  ["b_no_w_ok", "Baseline yanlış, WavLM doğru"],
  ["b_ok_w_no", "Baseline doğru, WavLM yanlış"],
  ["both_no", "İkisi de yanlış"],
];

export function render(el, ctx, params) {
  const D = ctx.data;
  el.append(
    h("div", { class: "kicker" }, "İnceleme"),
    h("h1", null, "Kayıt gezgini"),
    h("p", { class: "lead" }, "Her kaydın, kendi test katındayken modellerden aldığı tahmin. Bu tahminler eğitimde o kaydı (ve o oyuncuyu) hiç görmemiş modellerden geliyor."));
  const body = h("div", null, h("p", { class: "note" }, "Kayıtlar yükleniyor…"));
  el.append(body);
  ctx.utterances().then((U) => build(body, ctx, U, params)).catch((e) => body.replaceChildren(h("p", { class: "err" }, String(e))));
}

function build(root, ctx, U, params) {
  const D = ctx.data;
  const st = {
    c: params.c === "emodb" ? "emodb" : "ravdess",
    src: ["R", "E", "RE"].includes(params.src) ? params.src : "RE",
    emo: "", spk: "", int: "", out: "", q: "",
    fm: params.m || null, fy: params.y != null ? +params.y : null, fp: params.p != null ? +params.p : null,
    sel: null, limit: 250,
  };
  const player = new Player();
  let wave = null;
  ctx.cleanup.push(() => { player.stop(); wave?.destroy(); });

  const filtersEl = h("div", { class: "filters" });
  const chipEl = h("div", { style: { margin: "0 0 10px" } });
  const tableEl = h("div", { class: "list-scroll" });
  const moreEl = h("div", { style: { marginTop: "10px" } });
  const detailEl = h("aside", { class: "detail" });
  root.replaceChildren(h("div", { class: "explorer" }, h("div", { class: "list" }, filtersEl, chipEl, tableEl, moreEl), detailEl));

  const block = () => U[st.c];
  const classes = () => block().classes;
  const key = (m) => (st.c === "emodb" ? `${m}|${st.src}` : m);
  const cols = () => {
    const base = ["baseline_bilstm", "wavlm_large_frozen_wls"];
    if (st.c === "ravdess" && st.fm && !base.includes(st.fm)) base.push(st.fm);
    return base;
  };
  const pred = (r, m) => { const p = r.p[key(m)]; return p ? argmax(p) : null; };

  const rows = () => {
    const B = "baseline_bilstm", W = "wavlm_large_frozen_wls";
    const q = st.q.trim().toLowerCase();
    return block().rows.filter((r) => {
      if (!r.p[key(W)]) return false;
      if (st.emo !== "" && r.y !== +st.emo) return false;
      if (st.spk && r.spk !== st.spk) return false;
      if (st.int && r.int !== st.int) return false;
      if (q && !r.id.toLowerCase().includes(q)) return false;
      if (st.fm && st.fy != null && st.fp != null) {
        if (r.y !== st.fy || pred(r, st.fm) !== st.fp) return false;
      }
      const b = pred(r, B) === r.y, w = pred(r, W) === r.y;
      switch (st.out) {
        case "w_ok": return w;
        case "w_no": return !w;
        case "b_no_w_ok": return !b && w;
        case "b_ok_w_no": return b && !w;
        case "both_no": return !b && !w;
        default: return true;
      }
    });
  };

  const drawFilters = () => {
    const spks = [...new Set(block().rows.map((r) => r.spk))].sort();
    filtersEl.replaceChildren(...[
      seg([["ravdess", "RAVDESS · 8 sınıf"], ["emodb", "EmoDB · 6 sınıf"]], st.c, (v) => {
        Object.assign(st, { c: v, emo: "", spk: "", int: "", fm: null, fy: null, fp: null, sel: null, limit: 250 }); refresh();
      }),
      st.c === "emodb" ? select([["R", "eğitim: RAVDESS"], ["E", "eğitim: EmoDB"], ["RE", "eğitim: ikisi"]], st.src, (v) => { st.src = v; refresh(); }, { title: "Modelin eğitildiği veri" }) : null,
      select([["", "Tüm duygular"], ...classes().map((c, i) => [String(i), D.tr(c)])], st.emo, (v) => { st.emo = v; st.limit = 250; drawList(); }),
      select([["", st.c === "emodb" ? "Tüm konuşmacılar" : "Tüm oyuncular"], ...spks.map((s) => [s, s])], st.spk, (v) => { st.spk = v; st.limit = 250; drawList(); }),
      st.c === "ravdess" ? select([["", "Her şiddet"], ["normal", "normal şiddet"], ["strong", "güçlü şiddet"]], st.int, (v) => { st.int = v; drawList(); }) : null,
      select(OUTCOMES, st.out, (v) => { st.out = v; st.limit = 250; drawList(); }),
      h("span", { class: "count" })].filter(Boolean));
  };

  const drawChip = () => {
    if (!(st.fm && st.fy != null && st.fp != null)) { chipEl.replaceChildren(); return; }
    const c = classes();
    chipEl.replaceChildren(h("span", { class: "chip" },
      `${D.label(st.fm)}${st.c === "emodb" ? ` (eğitim: ${SRC_TR[st.src]})` : ""}: gerçek ${D.tr(c[st.fy])} → tahmin ${D.tr(c[st.fp])}`,
      h("button", { type: "button", title: "Filtreyi kaldır", onclick: () => { st.fm = st.fy = st.fp = null; refresh(); } }, "×")));
  };

  const drawList = () => {
    const list = rows();
    filtersEl.querySelector(".count").textContent = `${list.length.toLocaleString("tr-TR")} kayıt`;
    const c = classes();
    const cs = cols();
    const shown = list.slice(0, st.limit);
    const tbody = h("tbody", null, shown.map((r) => {
      const tr = h("tr", { class: st.sel === r.id ? "sel" : "", dataset: { id: r.id }, onclick: () => selectRow(r.id) },
        h("td", null, h("span", { class: "uid" }, r.id)),
        h("td", null, r.spk),
        h("td", null, D.tr(c[r.y])),
        st.c === "ravdess" ? h("td", { class: "muted" }, r.int === "strong" ? "güçlü" : "normal") : null,
        cs.map((m) => {
          const p = pred(r, m);
          if (p == null) return h("td", { class: "muted" }, "–");
          return h("td", null, h("span", { class: "pred-cell" }, h("i", { class: `b ${p === r.y ? "ok" : "no"}` }), D.tr(c[p])));
        }),
        h("td", { class: "muted", title: r.audio ? "ses dosyası var" : "ses dosyası yok" }, r.audio ? "♪" : ""));
      return tr;
    }));
    tableEl.replaceChildren(h("table", { class: "rows" },
      h("thead", null, h("tr", null, h("th", null, "Kayıt"), h("th", null, st.c === "emodb" ? "Konuşmacı" : "Oyuncu"), h("th", null, "Gerçek"),
        st.c === "ravdess" ? h("th", null, "Şiddet") : null,
        cs.map((m) => h("th", null, D.label(m).replace(" dondurulmuş", ""))), h("th", null, ""))),
      tbody));
    moreEl.replaceChildren(list.length > st.limit
      ? h("button", { class: "btn small", type: "button", onclick: () => { st.limit += 500; drawList(); } }, `${(list.length - st.limit).toLocaleString("tr-TR")} kayıt daha göster`)
      : h("span", { class: "note" }, list.length ? "" : "Bu filtrelerle eşleşen kayıt yok."));
    if (!st.sel && shown.length) selectRow(shown[0].id, false);
    else if (st.sel && !list.some((r) => r.id === st.sel) && shown.length) selectRow(shown[0].id, false);
  };

  const selectRow = (id, scroll = true) => {
    st.sel = id;
    tableEl.querySelectorAll("tr.sel").forEach((t) => t.classList.remove("sel"));
    const tr = tableEl.querySelector(`tr[data-id="${CSS.escape(id)}"]`);
    if (tr) { tr.classList.add("sel"); if (scroll) tr.scrollIntoView({ block: "nearest" }); }
    drawDetail(block().rows.find((r) => r.id === id));
  };

  const drawDetail = (r) => {
    player.stop(); wave?.destroy(); wave = null;
    if (!r) { detailEl.replaceChildren(h("p", { class: "note" }, "Soldan bir kayıt seçin.")); return; }
    const c = classes();
    const isR = st.c === "ravdess";
    const text = isR ? D.dataset.ravdess_text[r.text] : D.dataset.emodb_text[r.text];
    const meta = h("table", { class: "kv" }, h("tbody", null,
      kv(isR ? "Oyuncu" : "Konuşmacı", `${r.spk} (${r.g === "f" ? "kadın" : "erkek"})`),
      kv("Gerçek duygu", h("b", null, D.tr(c[r.y]))),
      isR ? kv("Şiddet", r.int === "strong" ? "güçlü" : "normal") : null,
      kv("Cümle", text ? `“${text}”` : r.text),
      kv("Süre", `${fmt(r.dur, 2)} sn (kırpma sonrası)`),
      kv("Test katı", r.fold != null ? `kat ${r.fold + 1}` : "–")));

    const audioBox = h("div", { style: { margin: "14px 0 4px" } });
    const liveBox = h("div");
    if (r.audio) {
      const canvas = h("canvas");
      const playBtn = h("button", { class: "icon-btn", type: "button", "aria-label": "Çal", html: ICONS.play, disabled: true });
      const timeEl = h("span", { class: "muted tabular" }, "");
      audioBox.append(h("div", { class: "wave" }, canvas), h("div", { class: "audio-bar" }, playBtn, timeEl));
      wave = new Waveform(canvas);
      const myWave = wave;
      fetchUtt(st.c, r.id).then((a) => {
        if (wave !== myWave) return;
        wave.set(a.samples, a.sr);
        timeEl.textContent = clock(a.samples.length / a.sr);
        playBtn.disabled = false;
        playBtn.onclick = () => {
          if (player.playing) { player.stop(); playBtn.innerHTML = ICONS.play; wave.progress = null; wave.draw(); return; }
          playBtn.innerHTML = ICONS.stop;
          player.play(a.samples, a.sr, {
            onTick: (p) => { wave.progress = p; wave.draw(); timeEl.textContent = `${clock(p * a.samples.length / a.sr)} / ${clock(a.samples.length / a.sr)}`; },
            onEnd: () => { playBtn.innerHTML = ICONS.play; wave.progress = null; wave.draw(); timeEl.textContent = clock(a.samples.length / a.sr); },
          });
        };
      }).catch((e) => audioBox.replaceChildren(h("p", { class: "note" }, `Ses açılamadı: ${e.message}`)));

      const inCommon = D.classes.common6.includes(c[r.y]);
      const runBtn = h("button", { class: "btn small", type: "button", disabled: !modelReady(ctx) }, "Canlı modelle çalıştır");
      runBtn.onclick = async () => {
        runBtn.disabled = true;
        liveBox.replaceChildren(h("p", { class: "note" }, h("span", { class: "spinner" }), " çalışıyor"));
        try {
          const a = await fetchUtt(st.c, r.id);
          const res = await predict(a.bytes);
          const held = HELDOUT[st.c].has(r.spk);
          liveBox.replaceChildren(h("div", { class: "model-out" },
            h("div", { class: "mh" }, h("b", null, "Canlı demo modeli (6 sınıf)"), h("span", { class: "note" }, held ? "bu oyuncu eğitimde yoktu" : "bu oyuncu demo modelinin eğitiminde vardı")),
            resultView(D, res, { trueClass: inCommon ? c[r.y] : null, compact: true })));
        } catch (e) { liveBox.replaceChildren(h("p", { class: "err" }, e.message)); }
        runBtn.disabled = false;
      };
      audioBox.append(h("div", { class: "audio-bar" }, runBtn, modelReady(ctx) ? null : statusNote(ctx)));
    } else {
      audioBox.append(h("p", { class: "note" }, "Bu kaydın ses dosyası bu bilgisayarda yok (data/raw/ altına veri setini açınca dinlenebilir)."));
    }

    const outs = isR
      ? block().models.map((m) => ({ title: D.label(m), p: r.p[m] }))
      : ["baseline_bilstm", "wavlm_large_frozen_wls"].map((m) => ({ title: `${D.label(m)} · eğitim: ${SRC_TR[st.src]}`, p: r.p[`${m}|${st.src}`] }));
    detailEl.replaceChildren(
      h("div", { class: "uid", style: { fontSize: "14px", color: "var(--ink)", fontWeight: 600 } }, r.id),
      meta, audioBox, liveBox,
      h("div", { style: { marginTop: "6px" } }, outs.filter((o) => o.p).map((o) => {
        const top = argmax(o.p);
        return h("div", { class: "model-out" },
          h("div", { class: "mh" }, h("b", null, o.title), h("span", { class: `mark ${top === r.y ? "ok" : "no"}` }, top === r.y ? "doğru" : "yanlış")),
          probBars(c.map(D.tr), o.p, { trueIdx: r.y }));
      })),
      h("p", { class: "note", style: { marginTop: "8px" } }, "● gerçek etiket. Olasılıklar, kaydın test edildiği kattaki modelden."));
  };

  const refresh = () => { drawFilters(); drawChip(); drawList(); };
  refresh();

  const onKey = (e) => {
    if (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const trs = [...tableEl.querySelectorAll("tbody tr")];
    const i = trs.findIndex((t) => t.dataset.id === st.sel);
    const j = Math.max(0, Math.min(trs.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)));
    if (trs[j]) { selectRow(trs[j].dataset.id); e.preventDefault(); }
  };
  document.addEventListener("keydown", onKey);
  ctx.cleanup.push(() => document.removeEventListener("keydown", onKey));
}

function kv(k, v) { return h("tr", null, h("th", null, k), h("td", null, v)); }
