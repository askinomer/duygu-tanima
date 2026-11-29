import { h, fmt, pct, figure, seg, C, ek } from "../util.js";
import { chartBox, lines, vbars } from "../charts.js";

export function render(el, ctx) {
  const D = ctx.data, cl = ctx.cleanup, P = D.probe;
  const L = P.mean.length;
  const xs = [...Array(L).keys()];
  const mean = P.mean.map((v) => 100 * v), sd = P.sd.map((v) => 100 * v);
  const best = mean.indexOf(Math.max(...mean));
  const wls = D.S("ravdess8_spk", "wavlm_large_frozen_wls");
  const ft = D.S("ravdess8_spk", "wavlm_large_ft2");

  el.append(
    h("div", { class: "kicker" }, "Sonuçlar · Ek analiz"),
    h("h1", null, "Duygu bilgisi WavLM'in hangi katmanında?"),
    h("p", { class: "lead" }, "WavLM'in 25 katman çıktısının (transformer girişi + 24 katman) her biri üzerinde ayrı bir doğrusal sınıflandırıcı (lojistik regresyon) eğittik. ",
      `En iyi sonuç ${best}. katmanda (%${fmt(mean[best])}); son katmanda başarı %${ek(fmt(mean[L - 1]), "e")} iniyor.`));

  let showFolds = false;
  const chart = chartBox((w) => lines({
    width: w, height: 320, xs, xMin: 0, xMax: L - 1, xTicks: xs.filter((x) => x % 2 === 0), yMin: 40, yMax: 90,
    xLabel: "WavLM-Large katmanı (0 = transformer girişi, 24 = son katman)", yLabel: "UAR (%)",
    refs: [{ y: 100 * wls.uar, label: `25 katmanın ağırlıklı toplamı: %${pct(wls.uar)}`, labelLeft: true }],
    series: [
      ...(showFolds ? P.folds.map((f) => ({ xs, values: f.map((v) => 100 * v), color: "#cfccc2", width: 1, marker: false })) : []),
      { xs, values: mean, color: C.blue, band: showFolds ? null : [mean.map((m, i) => m - sd[i]), mean.map((m, i) => m + sd[i])], markerR: 3 },
    ],
    marks: [{ x: best, y: mean[best], color: C.blue, label: `katman ${best}: %${fmt(mean[best])}`, dy: -12 },
      { x: L - 1, y: mean[L - 1], color: C.grey2, label: `son katman: %${fmt(mean[L - 1])}`, anchor: "end", dx: -10, dy: 18 }],
    tips: (i) => `<div class="t">Katman ${i}</div>UAR: <b>%${fmt(mean[i])}</b> ± ${fmt(sd[i])}<div class="m">kat: ${P.folds.map((f) => pct(f[i], 0)).join(" · ")}</div>`,
  }), cl);
  el.append(figure({
    title: "Katman başına doğrusal sınıflandırıcı, RAVDESS 8 sınıf, 6 kat",
    controls: seg([[false, "Ortalama ± std"], [true, "Her kat ayrı"]], showFolds, (v) => { showFolds = v; chart.redraw(); }),
    body: chart,
    caption: "Her katman çıktısı zaman ekseninde ortalama ve std ile özetlenip z-skorlandı; sınıf dengeli lojistik regresyon (C = 0,1) eğitildi. Kesikli çizgi, tüm katmanları birlikte kullanan dondurulmuş modelin sonucu.",
  }));

  // ---------------------------------------------------------------- öğrenilen ağırlıklar
  const LW = D.layer_weights;
  const opts = [["ravdess8_spk|wavlm_large_frozen_wls", "8 sınıf modeli"], ["ravdess8_spk|wavlm_large_frozen_wls_aug", "artırmalı"], ["demo", "demo modeli"]];
  let which = opts[0][0];
  const getW = () => which === "demo" ? ctx.status.model.layer_weights : LW[which]?.mean;
  const wChart = chartBox((w) => {
    const ws = getW();
    if (!ws) return document.createTextNode("Demo modelinin ağırlıkları canlı model yüklendiğinde görünür.");
    return vbars({ width: w, height: 240, categories: xs.map(String), yMax: Math.ceil(Math.max(...ws) * 100 / 2) * 2 / 100 + 0.01, yMin: 0,
      series: [{ color: C.orange, values: ws }], valueLabels: false, rotate: false, groupGap: 0.3,
      ref: 1 / L, refLabel: "eşit ağırlık (1/25)", fmtY: (t) => fmt(t, 2),
      tips: (ci) => `<div class="t">Katman ${ci}</div>ağırlık: <b>${fmt(ws[ci], 3)}</b>` });
  }, cl);
  const onStatus = () => { if (which === "demo") wChart.redraw(); };
  window.addEventListener("model-status", onStatus);
  cl.push(() => window.removeEventListener("model-status", onStatus));

  el.append(h("h2", null, "Ağırlıklı toplam hangi katmanları seçiyor?"),
    figure({
      title: "Öğrenilen katman ağırlıkları (softmax), 6 katın ortalaması",
      controls: seg(opts, which, (v) => { which = v; wChart.redraw(); }),
      body: wChart,
      caption: "Dondurulmuş modelde 25 katmanın çıktısı öğrenilen ağırlıklarla toplanıyor. Ağırlıklar eşit başlıyor (1/25 = 0,04); eğitim sonunda orta katmanlar (yaklaşık 8–16) öne çıkıyor, en alttaki ve en üstteki katmanlar eşit ağırlığın altında kalıyor. Bu, yukarıdaki katman analiziyle tutarlı.",
    }),
    h("div", { class: "callout" },
      h("p", null, h("b", null, "Kısmi fine-tune neden geride kaldı? "),
        `Fine-tune modelinde yalnız en üstteki iki katman (23–24) eğitildi ve sınıflandırıcı yalnız son katmanı görüyor. `,
        `Oysa duygu bilgisi orta katmanlarda yoğun; üst katmanlar ön eğitim görevine (maskelenmiş birim tahmini) özelleşmiş. `,
        `GPU'suz bütçeyle 10 epoch'luk eğitim bu boşluğu kapatmaya yetmedi: %${pct(ft.uar)}, dondurulmuş modelin %${pct(wls.uar)} sonucunun altında.`),
      h("p", null, "Daha fazla katmanı açmak ya da fine-tune edilen modele de ağırlıklı katman toplamı eklemek denenebilecek sonraki adımlar.")));
}
