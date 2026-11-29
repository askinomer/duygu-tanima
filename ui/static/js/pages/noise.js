import { h, fmt, pct, signed, pval, figure, legend, select, COLORS, ICONS } from "../util.js";
import { chartBox, lines } from "../charts.js";
import { Waveform, Player, addNoise } from "../audio.js";
import { fetchUtt, predict, modelReady, HELDOUT, statusNote } from "../live.js";

const CONDS = ["ravdess", "ravdess_snr10", "ravdess_snr0"];
const MODELS = ["baseline_bilstm", "baseline_bilstm_aug", "wavlm_large_frozen_wls", "wavlm_large_frozen_wls_aug"];

export function render(el, ctx) {
  const D = ctx.data, cl = ctx.cleanup;
  const S = (m, t) => D.S("ravdess8_spk", m, t);

  el.append(
    h("div", { class: "kicker" }, h("b", null, "Soru 4"), " · Sonuçlar"),
    h("h1", null, "Veri artırma gürültüye dayanıklılığı artırıyor mu?"),
    h("p", { class: "lead" }, "Test kayıtlarına 10 dB ve 0 dB sinyal-gürültü oranında pembe gürültü ekledik. Temiz sesle eğitilen modeller gürültüde hızla çöküyor; ",
      "eğitimde gürültü, hız ve ses düzeyi değişimi gören modeller ise başarısının büyük kısmını koruyor."));

  const chart = chartBox((w) => lines({
    width: w, height: 320, xs: [0, 1, 2], catLabels: ["Temiz", "10 dB", "0 dB"], yMin: 0, yMax: 100, yLabel: "UAR (%)",
    refs: [{ y: 12.5, label: "şans %12,5", labelLeft: true }],
    series: MODELS.map((m) => ({ color: COLORS[m], values: CONDS.map((c) => 100 * S(m, c).uar), dash: m.endsWith("_aug") ? null : "5 4",
      endLabel: D.label(m).replace("WavLM dondurulmuş", "WavLM") })),
    tips: (i) => `<div class="t">${["Temiz", "SNR 10 dB", "SNR 0 dB"][i]}</div>` + MODELS.map((m) => `${D.label(m)}: <b>%${pct(S(m, CONDS[i]).uar)}</b> ± ${pct(S(m, CONDS[i]).uar_sd)}`).join("<br>"),
  }), cl);
  el.append(figure({
    title: "Gürültü düzeyine göre UAR, RAVDESS konuşmacıdan bağımsız",
    legendEl: legend(MODELS.map((m) => ({ label: D.label(m), color: COLORS[m], kind: m.endsWith("_aug") ? "line" : "dash" }))),
    body: chart,
    caption: "Kesikli: yalnız temiz sesle eğitim. Düz: veri artırmalı eğitim. Gürültü testte ekleniyor, modeller aynı katlarda eğitildi.",
  }));

  const pa = (a, b, t) => D.paired.find((p) => p.a === a && p.b === b && p.test === t);
  el.append(h("div", { class: "table-wrap" }, h("table", { class: "data" },
    h("thead", null, h("tr", null, h("th", null, "Model"), h("th", { class: "num" }, "Temiz"), h("th", { class: "num" }, "10 dB"), h("th", { class: "num" }, "0 dB"))),
    h("tbody", null, MODELS.map((m) => h("tr", { class: m === "wavlm_large_frozen_wls_aug" ? "em" : "" },
      h("td", null, h("span", { class: "swatch", style: { background: COLORS[m] } }), D.label(m)),
      CONDS.map((c) => h("td", { class: "num" }, pct(S(m, c).uar), h("span", { class: "sd" }, ` ± ${pct(S(m, c).uar_sd)}`)))))))));

  const rows = [
    ["WavLM: artırmalı − artırmasız", "wavlm_large_frozen_wls_aug", "wavlm_large_frozen_wls"],
    ["Baseline: artırmalı − artırmasız", "baseline_bilstm_aug", "baseline_bilstm"],
  ];
  el.append(h("h3", null, "Artırmanın etkisi (eşleştirilmiş, 6 kat)"),
    h("div", { class: "table-wrap" }, h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", null, ""), ...CONDS.map((c) => h("th", { class: "num" }, ["Temiz", "10 dB", "0 dB"][CONDS.indexOf(c)])))),
      h("tbody", null, rows.map(([lab, a, b]) => h("tr", null, h("td", null, lab), CONDS.map((c) => {
        const p = pa(a, b, c);
        return h("td", { class: "num" }, p ? `${signed(p.diff)} puan` : "–", p ? h("span", { class: "sd" }, ` · ${p.wins}/${p.n} kat · p ${pval(p.p)}`) : null);
      })))))),
    h("p", null, "Veri artırma temiz seste WavLM'i değiştirmiyor (+0,5 puan, anlamlı değil), 10 dB'de ise her katta iyileştiriyor. ",
      "0 dB'de (gürültü ile konuşma eşit güçte) iki model de zorlanıyor; WavLM'in katlar arası sapması burada çok büyük."));

  // ---------------------------------------------------------------- dinleme
  el.append(h("h2", null, "Kendiniz dinleyin"));
  const wrap = h("div");
  el.append(wrap);
  const draw = () => listen(wrap, ctx);
  draw();
  const onStatus = () => draw();
  window.addEventListener("model-status", onStatus, { once: false });
  cl.push(() => window.removeEventListener("model-status", onStatus));
}

let listenState = null;
async function listen(wrap, ctx) {
  const D = ctx.data;
  if (listenState?.wrap === wrap && listenState.modelState === ctx.status.model.state) return;
  listenState?.player?.stop();
  listenState?.wave?.destroy();
  const st = { wrap, modelState: ctx.status.model.state, player: new Player() };
  listenState = st;
  ctx.cleanup.push(() => { st.player.stop(); st.wave?.destroy(); if (listenState === st) listenState = null; });
  if (!ctx.status.audio.ravdess) {
    wrap.replaceChildren(h("p", { class: "note" }, "Bu bölüm RAVDESS ses dosyalarını kullanıyor; bilgisayarda bulunamadı. ",
      "Zenodo'dan indirdiğiniz Audio_Speech_Actors_01-24.zip dosyasını data/raw/ravdess/ altına açıp sunucuyu yeniden başlatın."));
    return;
  }
  const U = await ctx.utterances();
  const cls = D.classes.common6;
  const pool = U.ravdess.rows.filter((r) => HELDOUT.ravdess.has(r.spk) && r.audio && cls.includes(D.classes.ravdess[r.y]));
  let emo = "angry";
  const pick = () => {
    const c = pool.filter((r) => D.classes.ravdess[r.y] === emo);
    return c[Math.floor(Math.random() * c.length)];
  };
  let utt = pool.find((r) => r.id === "03-01-05-02-01-01-21") || pick();
  const SNRS = [null, 20, 10, 5, 0];
  let cur = 0, base = null;
  const versions = new Map();
  const results = new Map();

  const canvas = h("canvas");
  st.wave = new Waveform(canvas);
  const info = h("div", { class: "small" });
  const playBtn = h("button", { class: "icon-btn", type: "button", "aria-label": "Çal", html: ICONS.play });
  const cells = h("div", { class: "snr-grid" });
  const runBtn = h("button", { class: "btn primary", type: "button" }, "Beş sürümü de modelle sına");
  const err = h("div", { class: "err" });

  const version = (i) => {
    if (!versions.has(i)) versions.set(i, SNRS[i] == null ? base.samples : addNoise(base.samples, SNRS[i], 1000 + i));
    return versions.get(i);
  };
  const drawCells = () => {
    cells.replaceChildren(...SNRS.map((snr, i) => {
      const r = results.get(i);
      const ok = r && r !== "…" ? r.topClass === D.classes.ravdess[utt.y] : null;
      return h("div", { class: `snr-cell ${i === cur ? "on" : ""}`, onclick: () => { cur = i; drawCells(); show(true); } },
        h("div", { class: "h" }, snr == null ? "Temiz" : `${snr} dB`),
        h("div", { class: `p ${ok == null ? "" : ok ? "ok" : "no"}` }, r === "…" ? h("span", { class: "spinner" }) : r ? `${D.tr(r.topClass)} %${fmt(100 * r.probs[r.top], 0)}` : ""));
    }));
  };
  const show = (play) => {
    st.player.stop();
    const x = version(cur);
    st.wave.set(x, base.sr);
    if (play) togglePlay();
  };
  const togglePlay = () => {
    if (st.player.playing) { st.player.stop(); playBtn.innerHTML = ICONS.play; st.wave.progress = null; st.wave.draw(); return; }
    playBtn.innerHTML = ICONS.stop;
    st.player.play(version(cur), base.sr, {
      onTick: (p) => { st.wave.progress = p; st.wave.draw(); },
      onEnd: () => { playBtn.innerHTML = ICONS.play; st.wave.progress = null; st.wave.draw(); },
    });
  };
  playBtn.addEventListener("click", togglePlay);

  const load = async () => {
    versions.clear(); results.clear(); err.textContent = "";
    info.replaceChildren(h("span", { class: "spinner" }), " yükleniyor");
    try { base = await fetchUtt("ravdess", utt.id); } catch (e) { err.textContent = e.message; return; }
    const t = D.dataset.ravdess_text[utt.text];
    info.replaceChildren(h("span", { class: "uid" }, utt.id), ` · ${utt.spk} · gerçek duygu: `, h("b", null, D.tr(D.classes.ravdess[utt.y])),
      ` · ${utt.int === "strong" ? "güçlü" : "normal"} şiddet · “${t}”`);
    drawCells(); show(false);
  };
  runBtn.addEventListener("click", async () => {
    runBtn.disabled = true; err.textContent = "";
    for (let i = 0; i < SNRS.length; i++) { results.set(i, "…"); drawCells();
      try { results.set(i, await predict({ samples: version(i), sr: base.sr })); } catch (e) { results.delete(i); err.textContent = e.message; break; }
      drawCells();
    }
    runBtn.disabled = false;
  });

  const emoSel = h("select", { onchange: (e) => { emo = e.target.value; utt = pick(); load(); } },
    cls.map((c) => h("option", { value: c, selected: c === emo }, D.tr(c))));
  const ready = modelReady(ctx);
  if (!ready) runBtn.disabled = true;
  wrap.replaceChildren(
    h("p", null, "Demo modelinin eğitimde hiç görmediği oyunculardan (R21–R24) bir kayıt seçin. Pembe gürültü tarayıcıda, deneydeki gibi sinyal gücüne göre ölçeklenerek ekleniyor. ",
      "Her sürümü dinleyebilir, sonra canlı modelin tahminlerini karşılaştırabilirsiniz."),
    h("div", { class: "controls" }, h("span", null, h("label", null, "Duygu"), emoSel),
      h("button", { class: "btn small", type: "button", onclick: () => { utt = pick(); load(); } }, "Başka kayıt")),
    info,
    h("div", { class: "wave", style: { marginTop: "10px" } }, canvas),
    h("div", { class: "audio-bar" }, playBtn, "Seçili sürümü çal"),
    cells,
    h("div", { class: "audio-bar", style: { marginTop: "14px" } }, runBtn, ready ? null : statusNote(ctx)),
    err,
    h("p", { class: "note", style: { marginTop: "10px" } }, "Canlı model demo modelidir: WavLM dondurulmuş, artırmalı veriyle ve 6 sınıfta eğitildi. Bu yüzden tablodaki 8 sınıflı sonuçlarla birebir karşılaştırılmaz."));
  load();
}
