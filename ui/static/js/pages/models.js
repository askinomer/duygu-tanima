import { h, fmt, pct, secs, figure, select, seg, COLORS, ek } from "../util.js";
import { chartBox, lines } from "../charts.js";

export function render(el, ctx) {
  const D = ctx.data, T = D.training;
  const tr = (m) => T[`ravdess8_spk|${m}`];
  const cl = ctx.cleanup;

  el.append(
    h("div", { class: "kicker" }, "Proje"),
    h("h1", null, "Modeller ve eğitim"),
    h("p", { class: "lead" }, "Üç modeli aynı kayıtlar, aynı katlar ve aynı erken durdurma ölçütüyle (doğrulama UAR'ı) eğittik. ",
      "Fark yalnızca sesin nasıl temsil edildiğinde: el yapımı log-Mel spektrogram ya da önceden eğitilmiş WavLM'in iç katmanları."),

    h("div", { class: "lane" }, h("div", { class: "lane-title" }, "(a) Baseline", h("span", null, "log-Mel + CNN-BiLSTM")),
      flow([["log-Mel", "64 bant, 10 ms adım", "data"], ["2 × Conv1D", "zamanı 4'e böler", "trained"], ["2 × BiLSTM", "128 birim / yön", "trained"],
        ["Dikkat havuzlaması", "kareleri ağırlıklandırır", "trained"], ["Duygu", "8 ya da 6 sınıf", "trained"]])),
    h("div", { class: "lane" }, h("div", { class: "lane-title" }, "(b1) WavLM-Large, dondurulmuş", h("span", null, "ağırlıklı katman toplamı (SUPERB tarzı)")),
      flow([["CNN özellik çıkarıcı", "7 katman, 20 ms kare", "frozen"], ["Transformer", "24 katman, 1024 boyut", "frozen"],
        ["25 gizli durum", "her biri ort. + std havuzlama", "frozen"], ["Katman ağırlıkları", "softmax(w), 25 sayı", "trained"], ["MLP", "2048 → 256 → C", "trained"]])),
    h("div", { class: "lane" }, h("div", { class: "lane-title" }, "(b2) WavLM-Large, kısmi fine-tune", h("span", null, "yalnız üst 2 katman eğitilir")),
      flow([["Katman 1–22", "çıktı bir kez hesaplanıp önbelleğe alınır", "frozen"], ["Katman 23–24", "önceden eğitilmiş ağırlıklardan başlar", "trained"],
        ["LayerNorm → 256", "doğrusal izdüşüm", "trained"], ["Zaman ortalaması", "maskeli", "trained"], ["Duygu", "C sınıf", "trained"]])),
    h("div", { class: "key" }, h("span", null, h("i", { class: "k-data" }), "girdi / el yapımı öznitelik"),
      h("span", null, h("i", { class: "k-frozen" }), "dondurulmuş"), h("span", null, h("i", { class: "k-trained" }), "eğitilen")),
  );

  // ---------------------------------------------------------------- ayrıntı tablosu
  const b = tr("baseline_bilstm"), w = tr("wavlm_large_frozen_wls"), f = tr("wavlm_large_ft2");
  const cfg = f?.config || {};
  el.append(h("h2", null, "Eğitim ayarları"),
    h("div", { class: "table-wrap" }, h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", null, ""), h("th", null, "Baseline"), h("th", null, "WavLM dondurulmuş"), h("th", null, "WavLM kısmi fine-tune"))),
      h("tbody", null,
        r("Girdi", "64 bantlı log-Mel (25 ms pencere, 10 ms adım), eğitim kümesinden z-skor",
          "25 katmanın zaman ortalaması + std'si (25 × 2048), katman ve boyut başına z-skor",
          `katman ${cfg.cache_layer ?? 22} çıktısı (kare düzeyi, 1024 boyut), eğitimde en çok ${fmt((cfg.crop ?? 150) / 50, 0)} sn`),
        r("Eğitilen parametre", "0,75 milyon", "0,53 milyon (WavLM'in 315 milyonu sabit)", "≈ 25,5 milyon (2 transformer katmanı + baş)"),
        r("Optimizasyon", "Adam, lr 1e-3, batch 32", "AdamW, lr 1e-3, ağırlık azaltma 1e-2, batch 64",
          `AdamW, gövde lr ${sci(cfg.lr ?? 5e-5)}, baş lr ${sci(cfg.lr_head ?? 1e-3)}, %10 ısınma + doğrusal azalma, batch ${cfg.bs ?? 16}`),
        r("Erken durdurma", "en çok 60 epoch, sabır 10", "en çok 300 epoch, sabır 30", `en çok ${cfg.epochs ?? 10} epoch, sabır ${cfg.patience ?? 3}`),
        r("Düzenleme", "3 sn rastgele kesit, SpecAugment (2 frekans + 2 zaman maskesi), dropout 0,3, gradyan kırpma 5",
          "dropout 0,2 / 0,3", "dropout 0,1 (katman içi) / 0,2 (baş), gradyan kırpma 1"),
        r("Kayıp", "sınıf ağırlıklı çapraz entropi", "sınıf ağırlıklı çapraz entropi", "sınıf ağırlıklı çapraz entropi"),
        r("Ortalama epoch", fmt(b?.mean_epochs, 1), fmt(w?.mean_epochs, 1), fmt(f?.mean_epochs, 1)),
        r("Kat başına süre", secs(b?.mean_seconds), secs(w?.mean_seconds), secs(f?.mean_seconds)),
      ))),
    h("p", { class: "note" }, "Süreler 2 çekirdekli, GPU'suz makinede ölçüldü; WavLM için özellik çıkarımı (kayıt başına yaklaşık 0,7 sn, bir kez yapılır) dahil değil."));

  el.append(h("div", { class: "callout warm" },
    h("p", null, h("b", null, "GPU olmadan nasıl sığdı? "), "WavLM'in dondurulmuş kısmının çıktısı her kayıt için bir kez hesaplanıp diske yazıldı. ",
      "Dondurulmuş modelde sınıflandırıcı bu önbellek üzerinde kat başına yarım dakikada eğitiliyor. ",
      "Kısmi fine-tune'da da ilk 22 katmanın çıktısı önbellekte; eğitim yalnız son iki katmandan geçiyor. Bu kısayolun tam modelle aynı çıktıyı verdiği sayısal olarak doğrulandı.")));

  // ---------------------------------------------------------------- veri artırma
  el.append(h("h2", null, "Veri artırma"),
    h("p", null, "Gürültüye dayanıklılık deneyinde (Soru 4) eğitim kayıtlarına rastgele bozulmalar uygulandı. Dış gürültü veri setine ihtiyaç kalmasın diye renkli gürültü sentetik üretildi."),
    h("div", { class: "table-wrap" }, h("table", { class: "data compact", style: { maxWidth: "760px" } },
      h("thead", null, h("tr", null, h("th", null, "Dönüşüm"), h("th", null, "Ayrıntı"), h("th", { class: "num" }, "Olasılık"))),
      h("tbody", null,
        h("tr", null, h("td", null, "Hız değişimi"), h("td", null, "0,9–1,1 kat (tempo ve perde birlikte, Kaldi tarzı)"), h("td", { class: "num" }, "0,5")),
        h("tr", null, h("td", null, "Renkli gürültü"), h("td", null, "beyaz, pembe ya da kahverengi; SNR 5–20 dB"), h("td", { class: "num" }, "0,8")),
        h("tr", null, h("td", null, "Kazanç"), h("td", null, "±6 dB"), h("td", { class: "num" }, "1,0")),
        h("tr", null, h("td", null, "SpecAugment"), h("td", null, "yalnız baseline, her zaman: 2 frekans (≤ 8 bant) + 2 zaman (≤ 20 kare) maskesi"), h("td", { class: "num" }, "1,0"))))),
    h("p", { class: "note" }, "Baseline her adımda yeni bozulma görüyor. WavLM'de özellikler önceden çıkarıldığı için her eğitim kaydının iki artırılmış kopyası hazırlanıp eğitime eklendi."));

  // ---------------------------------------------------------------- öğrenme eğrileri
  const choices = ["baseline_bilstm", "baseline_bilstm_aug", "wavlm_large_frozen_wls", "wavlm_large_frozen_wls_aug", "wavlm_large_ft2"].filter((m) => tr(m));
  let model = "wavlm_large_ft2", fold = 0, metric = "val_uar";
  const info = h("div", { class: "small", style: { marginTop: "6px" } });
  const box = chartBox((wd) => {
    const run = tr(model);
    const maxEp = Math.max(...run.folds.map((x) => x[metric === "val_uar" ? "val_uar" : "loss"].length));
    const vals = run.folds.flatMap((x) => (metric === "val_uar" ? x.val_uar.map((v) => 100 * v) : x.loss));
    const yMax = metric === "val_uar" ? 100 : Math.ceil(Math.max(...vals) * 2) / 2;
    const series = run.folds.map((fd, k) => {
      const v = metric === "val_uar" ? fd.val_uar.map((x) => 100 * x) : fd.loss;
      return { xs: v.map((_, i) => i + 1), values: v, color: k === fold ? COLORS[model] : "#cfccc2", width: k === fold ? 2.2 : 1.2,
        marker: k === fold && v.length < 40, markerR: 2.6, opacity: k === fold ? 1 : 0.9 };
    });
    series.push(series.splice(fold, 1)[0]); // seçili kat en üstte
    const fd = run.folds[fold];
    const marks = metric === "val_uar" ? [{ x: fd.best_epoch, y: 100 * fd.best_val_uar, color: COLORS[model], label: `en iyi: epoch ${fd.best_epoch}, %${pct(fd.best_val_uar)}`, anchor: fd.best_epoch > maxEp * 0.7 ? "end" : "start", dx: fd.best_epoch > maxEp * 0.7 ? -8 : 8 }] : [];
    return lines({ width: wd, height: 300, xMin: 1, xMax: maxEp, yMin: 0, yMax, series, marks,
      xLabel: "epoch", yLabel: metric === "val_uar" ? "doğrulama UAR (%)" : "eğitim kaybı",
      fmtY: metric === "val_uar" ? null : (t) => fmt(t, 1) });
  }, cl);
  const updateInfo = () => {
    const fd = tr(model).folds[fold];
    info.replaceChildren(`Kat ${fold + 1}: ${fd.epochs_run} epoch çalıştı, en iyi doğrulama UAR'ı epoch ${ek(fd.best_epoch, "de")} (%${pct(fd.best_val_uar)}); `,
      `test için bu epoch'un ağırlıkları kullanıldı. Süre: ${secs(fd.train_seconds)}.`);
  };
  updateInfo();
  const redraw = () => { box.redraw(); updateInfo(); };
  const foldSeg = seg([0, 1, 2, 3, 4, 5].map((k) => [k, String(k + 1)]), fold, (v) => { fold = v; redraw(); });
  el.append(h("h2", null, "Öğrenme eğrileri"),
    figure({
      title: "Eğitim süreci, RAVDESS konuşmacıdan bağımsız",
      controls: h("div", { class: "controls", style: { margin: 0 } },
        select(choices.map((m) => [m, D.label(m)]), model, (v) => { model = v; redraw(); }),
        seg([["val_uar", "Doğrulama UAR"], ["loss", "Eğitim kaybı"]], metric, (v) => { metric = v; redraw(); }),
        h("span", null, h("label", null, "Kat"), foldSeg)),
      body: h("div", null, box, info),
      caption: "Gri çizgiler diğer beş kat. Erken durdurma doğrulama UAR'ına göre yapıldı: sabır süresi boyunca iyileşme olmazsa eğitim kesildi ve en iyi epoch'un ağırlıkları geri yüklendi.",
    }));
}

function flow(items) {
  const out = h("div", { class: "flow" });
  items.forEach(([t, sub, kind], i) => {
    if (i) out.append(h("div", { class: "arrow", "aria-hidden": "true" }));
    out.append(h("div", { class: `box ${kind === "data" ? "" : kind}` }, t, h("small", null, sub)));
  });
  return out;
}
function r(k, ...cells) {
  return h("tr", null, h("th", { style: { fontWeight: 500, color: "var(--ink-2)", whiteSpace: "nowrap" } }, k), cells.map((c) => h("td", null, c)));
}
function sci(x) { return typeof x === "number" ? x.toExponential(0) : x; }
