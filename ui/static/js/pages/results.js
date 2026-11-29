import { h, fmt, pct, signed, pval, figure, legend, seg, select, COLORS, ALL_MODELS, MAIN_MODELS, TEST_TR, ek } from "../util.js";
import { chartBox, hbars, lines, vbars, heatTable } from "../charts.js";

export function render(el, ctx, params) {
  const D = ctx.data, cl = ctx.cleanup;
  const S = (m, t = "ravdess") => D.S("ravdess8_spk", m, t);
  const models = ALL_MODELS.filter((m) => S(m));
  const base = S("baseline_bilstm"), wav = S("wavlm_large_frozen_wls"), ft = S("wavlm_large_ft2");
  const P = (a, b, t = "ravdess") => D.paired.find((p) => p.a === a && p.b === b && p.test === t);

  el.append(
    h("div", { class: "kicker" }, h("b", null, "Soru 1"), " · Sonuçlar"),
    h("h1", null, "WavLM, klasik yönteme göre ne kazandırıyor?"),
    h("p", { class: "lead" },
      `Konuşmacıdan bağımsız 6 katlı testte dondurulmuş WavLM-Large %${pct(wav.uar)} UAR'a ulaşıyor; baseline %${ek(pct(base.uar), "de")} kalıyor. `,
      `Üst iki katmanı fine-tune ettiğimiz model (%${pct(ft.uar)}) baseline'ı rahatça geçiyor ama dondurulmuş modelin gerisinde.`));

  // ---------------------------------------------------------------- ana grafik
  const SUB = { baseline_bilstm: "log-Mel + CNN-BiLSTM", baseline_bilstm_aug: "veri artırmalı", wavlm_large_frozen_wls: "ağırlıklı katman toplamı",
    wavlm_large_frozen_wls_aug: "veri artırmalı", wavlm_large_ft2: "üst 2 katman eğitildi" };
  let metric = "uar";
  const MET = { uar: "UAR", acc: "Accuracy", f1: "Macro-F1" };
  const main = chartBox((w) => hbars({
    width: w, max: 100, chance: 12.5, chanceLabel: "şans %12,5", rowH: 44,
    rows: models.map((m) => {
      const r = S(m);
      return { label: D.label(m), sub: SUB[m], value: 100 * r[metric], sd: 100 * r[metric + "_sd"], color: COLORS[m],
        tip: `<div class="t">${D.label(m)}</div>${MET[metric]}: <b>%${pct(r[metric])}</b> ± ${pct(r[metric + "_sd"])}<div class="m">6 kat: ${r.folds.map((f) => pct(f[metric])).join(" · ")}</div>` };
    }),
  }), cl);
  el.append(figure({
    title: "RAVDESS, 8 sınıf, konuşmacıdan bağımsız test",
    controls: seg(Object.entries(MET), metric, (v) => { metric = v; main.redraw(); }),
    body: main,
    caption: "Çubuk: 6 katın ortalaması, çizgi: ± standart sapma. Her kat farklı 4 oyuncunun 240 kaydı. Kesikli çizgi şans düzeyi.",
  }));

  // ---------------------------------------------------------------- katlara göre
  const foldModels = ["baseline_bilstm", "wavlm_large_ft2", "wavlm_large_frozen_wls"];
  const foldChart = chartBox((w) => lines({
    width: w, height: 280, xs: [0, 1, 2, 3, 4, 5], catLabels: D.dataset.ravdess_folds.map((f, k) => `Kat ${k + 1}`),
    yMin: 20, yMax: 100, yLabel: "UAR (%)",
    series: foldModels.map((m) => ({ name: D.label(m), color: COLORS[m], values: S(m).folds.map((f) => 100 * f.uar), endLabel: D.label(m).replace("WavLM ", "") })),
    tips: (i) => `<div class="t">Kat ${i + 1} · test: ${D.dataset.ravdess_folds[i].join(", ")}</div>` +
      foldModels.map((m) => `${D.label(m)}: <b>%${pct(S(m).folds[i].uar)}</b>`).join("<br>"),
  }), cl);
  const pw = P("wavlm_large_frozen_wls", "baseline_bilstm"), pf = P("wavlm_large_ft2", "wavlm_large_frozen_wls");
  el.append(h("h2", null, "Kat kat karşılaştırma"),
    figure({
      title: "Her katın test UAR'ı",
      legendEl: legend(foldModels.map((m) => ({ label: D.label(m), color: COLORS[m], kind: "line" }))),
      body: foldChart,
      caption: (() => {
        const u = wav.folds.map((f) => 100 * f.uar), lo = Math.min(...u), hi = Math.max(...u);
        return `WavLM ${pw.n} katın ${pw.wins}'sında da baseline'ın üstünde (ortalama fark +${fmt(pw.diff)} puan). ` +
          (pf.wins === 0 ? "Kısmi fine-tune ise hiçbir katta dondurulmuş modeli geçemiyor" : `Kısmi fine-tune dondurulmuş modeli ${pf.wins}/${pf.n} katta geçiyor`) +
          ` (ortalama ${fmt(pf.diff)} puan). ` +
          `Aynı model bir oyuncu grubunda %${fmt(hi)}, diğerinde %${fmt(lo)} alabiliyor; tek bir bölmeyle verilen sonuç bu yüzden yanıltıcı olabilir.`;
      })(),
    }));

  // ---------------------------------------------------------------- tablo
  el.append(h("h3", null, "Tüm metrikler"),
    h("div", { class: "table-wrap" }, h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", null, "Model"), ...["Accuracy (%)", "UAR (%)", "Macro-F1 (%)"].map((t) => h("th", { class: "num" }, t)))),
      h("tbody", null, models.map((m) => {
        const r = S(m);
        return h("tr", { class: m === "wavlm_large_frozen_wls" ? "em" : "" },
          h("td", null, h("span", { class: "swatch", style: { background: COLORS[m] } }), D.label(m), h("div", { class: "note" }, D.long(m))),
          ...["acc", "uar", "f1"].map((k) => h("td", { class: "num" }, pct(r[k]), h("span", { class: "sd" }, ` ± ${pct(r[k + "_sd"])}`))));
      })))));

  // ---------------------------------------------------------------- istatistik
  const NAMES = { wavlm_large_frozen_wls: "WavLM", wavlm_large_ft2: "Fine-tune", baseline_bilstm: "Baseline",
    wavlm_large_frozen_wls_aug: "WavLM + artırma", baseline_bilstm_aug: "Baseline + artırma" };
  el.append(h("h3", null, "Eşleştirilmiş testler"),
    h("p", null, "İki model aynı 6 katta test edildiği için her katın farkı ayrı bir gözlem. Farkların işaretine ve büyüklüğüne bakan Wilcoxon işaretli sıra testi uygulandı."),
    h("div", { class: "table-wrap" }, h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", null, "Karşılaştırma (A − B)"), h("th", null, "Test"), h("th", { class: "num" }, "Ort. fark (puan)"),
        h("th", { class: "num" }, "A'nın önde olduğu kat"), h("th", { class: "num" }, "Kat farkları"), h("th", { class: "num" }, "p"))),
      h("tbody", null, D.paired.map((p) => h("tr", null,
        h("td", null, `${NAMES[p.a]} − ${NAMES[p.b]}`), h("td", null, TEST_TR[p.test]),
        h("td", { class: "num" }, signed(p.diff)), h("td", { class: "num" }, `${p.wins}/${p.n}`),
        h("td", { class: "num note" }, p.per_fold.map((x) => signed(x, 0)).join("  ")),
        h("td", { class: "num", style: { fontWeight: p.p < 0.05 ? 600 : 400 } }, pval(p.p))))))),
    h("p", { class: "note" }, "6 katla iki yönlü testin ulaşabileceği en küçük p değeri 2/64 = 0,031; yani altı katın altısında aynı yön. Kalın: p < 0,05."));

  // ---------------------------------------------------------------- karışıklık matrisi
  let cmModel = params.m && S(params.m) ? params.m : "wavlm_large_frozen_wls";
  let cmTest = "ravdess";
  const classes = D.classes.ravdess;
  const cmBox = h("div");
  const drawCm = () => {
    const cm = D.cm("ravdess8_spk", cmModel, cmTest);
    if (!cm) { cmBox.replaceChildren(h("p", { class: "note" }, "Bu model için bu koşulda sonuç yok.")); return; }
    const tot = cm.counts.map((r) => r.reduce((a, b) => a + b, 0));
    cmBox.replaceChildren(heatTable({
      rows: classes.map(D.tr), cols: classes.map(D.tr), rowAxis: "gerçek", colAxis: "tahmin",
      cell: (i, j) => {
        const v = cm.counts[i][j] / tot[i];
        return { v, text: v >= 0.005 ? fmt(100 * v, 0) : "", fg: i === j ? null : null,
          tip: `<div class="t">gerçek: ${D.tr(classes[i])} → tahmin: ${D.tr(classes[j])}</div>${cm.counts[i][j]} / ${tot[i]} kayıt (%${fmt(100 * v, 1)})<div class="m">tıklayın: bu kayıtları gezginde açın</div>` };
      },
      onCell: (i, j) => ctx.go(`kayitlar?c=ravdess&m=${cmModel}&y=${i}&p=${j}`),
    }));
  };
  drawCm();
  const recallBox = chartBox((w) => {
    const rec = (m) => { const cm = D.cm("ravdess8_spk", m, "ravdess"); return cm.counts.map((r, i) => 100 * r[i] / r.reduce((a, b) => a + b, 0)); };
    return vbars({ width: w, height: 300, categories: classes.map(D.tr), yMax: 100, ref: 12.5, refLabel: "şans %12,5", refLeft: true,
      series: MAIN_MODELS.map((m) => ({ name: D.label(m), color: COLORS[m], values: rec(m) })), valueLabels: w > 640, decimals: 0,
      tips: (ci, si) => `<div class="t">${D.tr(classes[ci])} · ${D.label(MAIN_MODELS[si])}</div>duyarlılık: <b>%${fmt(rec(MAIN_MODELS[si])[ci], 1)}</b>` });
  }, cl);

  el.append(h("h2", null, "Hangi duygular karışıyor?"),
    h("div", { class: "cm-layout" },
      figure({
        title: "Karışıklık matrisi",
        controls: h("div", { class: "controls", style: { margin: 0 } },
          select(models.map((m) => [m, D.label(m)]), cmModel, (v) => { cmModel = v; drawCm(); }),
          select([["ravdess", "Temiz"], ["ravdess_snr10", "10 dB gürültü"], ["ravdess_snr0", "0 dB gürültü"]], cmTest, (v) => { cmTest = v; drawCm(); })),
        body: cmBox,
        caption: "Satır yüzdesi: her gerçek duygunun tahminlere dağılımı, 6 katın test tahminleri birleşik. Bir hücreye tıklayınca o kayıtlar Kayıt gezgininde açılır.",
      }),
      figure({
        title: "Duygu başına duyarlılık",
        legendEl: legend(MAIN_MODELS.map((m) => ({ label: D.label(m), color: COLORS[m] }))),
        body: recallBox,
        caption: "WavLM'de en zor sınıf üzüntü; sakin, nötr ve korku ile karışıyor. Baseline düşük enerjili duygularda (nötr, üzgün) çok zayıf, öfkede ise WavLM'e yaklaşıyor.",
      })));

  // ---------------------------------------------------------------- alt gruplar
  const groups = ["tümü", "kadın", "erkek", "normal şiddet", "güçlü şiddet"];
  const bd = (m, g) => D.breakdown.find((b) => b.model === m && b.group === g);
  const subBox = chartBox((w) => vbars({ width: w, height: 280, categories: groups, yMax: 100,
    series: MAIN_MODELS.map((m) => ({ name: D.label(m), color: COLORS[m], values: groups.map((g) => 100 * bd(m, g).uar) })),
    tips: (ci, si) => { const b = bd(MAIN_MODELS[si], groups[ci]); return `<div class="t">${D.label(MAIN_MODELS[si])} · ${groups[ci]}</div>UAR: <b>%${pct(b.uar)}</b><div class="m">${b.n} kayıt</div>`; } }), cl);
  const wf = bd("wavlm_large_frozen_wls", "kadın"), wm = bd("wavlm_large_frozen_wls", "erkek");
  el.append(h("h2", null, "Alt gruplar"),
    figure({
      title: "Cinsiyet ve duygu şiddetine göre UAR",
      legendEl: legend(MAIN_MODELS.map((m) => ({ label: D.label(m), color: COLORS[m] }))),
      body: subBox,
      caption: `Güçlü şiddetle seslendirilen duygular her modelde daha kolay tanınıyor. Kadın oyuncularda WavLM %${pct(wf.uar)}, erkeklerde %${pct(wm.uar)}. ` +
        "Her cinsiyette yalnız 12 oyuncu olduğu için bu farkı temkinli yorumluyoruz. UAR'lar 6 katın tahminleri birleştirilerek hesaplandı.",
    }));
}
