import { h, fmt, thousands, figure, legend, C, seg } from "../util.js";
import { chartBox, vbars, histogram } from "../charts.js";

const ORDER = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised", "boredom"];

export function render(el, ctx) {
  const D = ctx.data, ds = D.dataset, R = ds.corpora.ravdess, E = ds.corpora.emodb;
  const cl = ctx.cleanup;

  el.append(
    h("div", { class: "kicker" }, "Proje"),
    h("h1", null, "Veri ve değerlendirme protokolü"),
    h("p", { class: "lead" }, "İki herkese açık, oyunculu duygu veri seti kullandık. Değerlendirmede en çok dikkat ettiğimiz nokta, ",
      "test edilen konuşmacının sesini modelin eğitimde hiç duymamış olmasıydı."),

    h("h2", null, "Veri setleri"),
    h("div", { class: "table-wrap" }, h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", null, ""), h("th", null, h("span", { class: "swatch", style: { background: C.ravdess } }), "RAVDESS"),
        h("th", null, h("span", { class: "swatch", style: { background: C.emodb } }), "EmoDB"))),
      h("tbody", null,
        row("Dil", "İngilizce (Kuzey Amerika aksanı)", "Almanca"),
        row("Konuşmacı", `${R.speakers} oyuncu (${R.female} kadın, ${R.male} erkek)`, `${E.speakers} oyuncu (${E.female} kadın, ${E.male} erkek)`),
        row("Kayıt", thousands(R.n), thousands(E.n)),
        row("Duygular", `${Object.keys(R.emotions).length}: ` + ORDER.filter((e) => R.emotions[e]).map(D.tr).join(", "),
          `${Object.keys(E.emotions).length}: ` + ORDER.filter((e) => E.emotions[e]).map(D.tr).join(", ")),
        row("Metin", "2 sabit cümle, her biri 2 tekrar", "10 sabit cümle"),
        row("Şiddet", "normal ve güçlü (nötrde yalnız normal)", "–"),
        row("Örnekleme hızı", `${R.orig_sr.map((x) => fmt(x / 1000, 0)).join(", ")} kHz → 16 kHz`, `${E.orig_sr.map((x) => fmt(x / 1000, 0)).join(", ")} kHz`),
        row("Ortalama süre", `${fmt(R.dur_raw.mean, 2)} sn → ${fmt(R.dur.mean, 2)} sn kırpma sonrası`, `${fmt(E.dur_raw.mean, 2)} sn → ${fmt(E.dur.mean, 2)} sn kırpma sonrası`),
        row("Lisans", "CC BY-NC-SA 4.0 (Zenodo)", "araştırma için serbest"))))
  );

  const emoChart = chartBox((w) => vbars({
    width: w, height: 270,
    categories: ORDER.map(D.tr),
    series: [
      { name: "RAVDESS", color: C.ravdess, values: ORDER.map((e) => R.emotions[e] ?? null) },
      { name: "EmoDB", color: C.emodb, values: ORDER.map((e) => E.emotions[e] ?? null) },
    ],
    yMax: 200, ticks: [0, 50, 100, 150, 200], decimals: 0,
    tips: (ci, si) => `<div class="t">${si ? "EmoDB" : "RAVDESS"} · ${D.tr(ORDER[ci])}</div>${[R, E][si].emotions[ORDER[ci]] ?? 0} kayıt`,
  }), cl);
  const durChart = chartBox((w) => histogram({
    width: w, height: 270, step: ds.hist_step, xMax: 6,
    series: [{ name: "RAVDESS", color: C.ravdess, counts: R.hist }, { name: "EmoDB", color: C.emodb, counts: E.hist }],
    xLabel: "süre (sn, sessizlik kırpıldıktan sonra)", yLabel: "kayıt",
  }), cl);
  el.append(h("div", { class: "two" },
    figure({ title: "Duygu dağılımı", legendEl: legend([{ label: "RAVDESS", color: C.ravdess }, { label: "EmoDB", color: C.emodb }]), body: emoChart,
      caption: `RAVDESS'te her duygu ${R.emotions.happy} kayıt; nötr yalnızca normal şiddette olduğu için ${R.emotions.neutral}. ` +
        `EmoDB dengesiz: öfke ${E.emotions.angry}, tiksinme ${E.emotions.disgust} kayıt. Bu yüzden ana metrik olarak UAR kullanıldı.` }),
    figure({ title: "Süre dağılımı", legendEl: legend([{ label: "RAVDESS", color: C.ravdess }, { label: "EmoDB", color: C.emodb }]), body: durChart,
      caption: `Kırpma sonrası medyan süre RAVDESS'te ${fmt(R.dur.median, 2)} sn, EmoDB'de ${fmt(E.dur.median, 2)} sn. 6 sn'den uzun ${E.hist.slice(24).reduce((a, b) => a + b, 0)} EmoDB kaydı grafiğe sığmıyor.` })));

  el.append(
    h("h3", null, "Ön işleme"),
    h("ol", { class: "plain" },
      h("li", null, "RAVDESS'ten yalnız ses-konuşma kayıtları alındı (şarkı ve video dosyaları dışarıda)."),
      h("li", null, "Kayıtlar tek kanala indirildi ve 16 kHz'e yeniden örneklendi (", h("code", null, "soxr_hq"), "). WavLM 16 kHz bekliyor."),
      h("li", null, "Baştaki ve sondaki sessizlik 30 dB eşikle kırpıldı. Kırpma 0,5 sn'den kısa bırakırsa kaydın aslı korundu."),
      h("li", null, "Etiket, konuşmacı ve cinsiyet dosya adlarından çözüldü (RAVDESS: ", h("code", null, "03-01-05-02-01-01-12"), ", EmoDB: ", h("code", null, "03a01Wa"), ")."),
      h("li", null, "İki veri setinde ortak olan altı duygu (nötr, mutlu, üzgün, öfkeli, korkmuş, tiksinmiş) çapraz deneyler için ayrıca işaretlendi.")));

  // ---------------------------------------------------------------- katlar
  el.append(h("h2", null, "Konuşmacıdan bağımsız 6 katlı çapraz doğrulama"),
    h("p", null, "24 RAVDESS oyuncusu dörder kişilik 6 kata ayrıldı; her katta 2 kadın ve 2 erkek var (tek numaralı oyuncular erkek, çiftler kadın). ",
      "Her turda bir kat test, bir sonraki kat doğrulama (erken durdurma) için ayrılıyor, kalan 16 oyuncuyla model eğitiliyor. ",
      "Altı tur sonunda her oyuncu tam bir kez test edilmiş oluyor."));

  let round = 0;
  const foldsEl = h("div", { class: "folds" });
  const summaryEl = h("div", { class: "fold-summary" });
  const drawFolds = () => {
    const val = (round + 1) % 6;
    foldsEl.replaceChildren(...ds.ravdess_folds.map((actors, k) =>
      h("div", { class: `fold ${k === round ? "test" : k === val ? "val" : ""}` },
        h("div", { class: "fh" }, h("b", null, `Kat ${k + 1}`), h("span", null, k === round ? "test" : k === val ? "doğrulama" : "eğitim")),
        h("div", { class: "actors" }, actors.map((a) => h("div", { class: "actor", title: ds.gender[a] === "f" ? "kadın" : "erkek" },
          a, h("sup", null, ds.gender[a] === "f" ? "K" : "E")))))));
    const tr = ds.ravdess_folds.filter((_, k) => k !== round && k !== val).flat();
    summaryEl.replaceChildren(
      h("span", null, h("i", { style: { background: C.blue } }), `Test: ${ds.ravdess_folds[round].join(", ")} (240 kayıt)`),
      h("span", null, h("i", { style: { background: "#f2d690" } }), `Doğrulama: ${ds.ravdess_folds[val].join(", ")} (240 kayıt)`),
      h("span", null, h("i", { style: { background: "#e6e4dc" } }), `Eğitim: ${tr.length} oyuncu (${tr.length * 60} kayıt)`));
  };
  const rounds = seg([0, 1, 2, 3, 4, 5].map((k) => [k, `Tur ${k + 1}`]), 0, (v) => { round = v; drawFolds(); });
  drawFolds();
  el.append(figure({ title: "Bir turda kim nerede?", controls: rounds, body: h("div", null, foldsEl, summaryEl),
    caption: "Turlar arasında geçiş yaparak test ve doğrulama katlarının nasıl kaydığını görebilirsiniz. Her oyuncunun 60 kaydı (8 duygu × 2 cümle × tekrar ve şiddet) hep aynı katta kalıyor." }));

  el.append(h("h3", null, "EmoDB katları"),
    h("p", null, "EmoDB'nin 10 konuşmacısı 5 kata ayrıldı, her katta 1 erkek ve 1 kadın var. Çapraz veri seti deneylerinde EmoDB'nin k. katı RAVDESS'in k. katıyla eşleştirildi."),
    h("div", { class: "table-wrap" }, h("table", { class: "data compact", style: { maxWidth: "640px" } },
      h("thead", null, h("tr", null, h("th", null, "Kat"), h("th", null, "Konuşmacılar"), h("th", { class: "num" }, "Kayıt (7 sınıf)"))),
      h("tbody", null, ds.emodb_folds.map((f, k) => h("tr", null, h("td", null, String(k + 1)),
        h("td", null, f.map((s) => `${s} (${ds.gender[s] === "f" ? "K" : "E"})`).join(" + ")),
        h("td", { class: "num" }, String(ds.emodb_fold_sizes[k]))))))));

  // ---------------------------------------------------------------- metrikler
  el.append(h("h2", null, "Metrikler"),
    h("p", null, h("b", null, "UAR"), " (unweighted average recall, ağırlıksız ortalama duyarlılık) ana metrik. Her duygu için doğru tanınan kayıtların oranı ayrı hesaplanıyor, sonra sınıflar eşit ağırlıkla ortalanıyor:"),
    h("div", { class: "callout", style: { fontFamily: "var(--serif)", fontSize: "17px" } },
      "UAR = (1 / C) · Σ", h("sub", null, "c"), " (doğru", h("sub", null, "c"), " / n", h("sub", null, "c"), ")"),
    h("p", null, "Böylece kalabalık bir sınıfı iyi tanımak, az örnekli bir sınıfı hiç tanımamayı örtemiyor. Her şeyi tek bir sınıfa atayan bir modelin UAR'ı şans düzeyinde kalır: 8 sınıfta %12,5, 6 sınıfta %16,7."),
    h("ul", { class: "plain" },
      h("li", null, h("b", null, "Accuracy"), ": tüm kayıtlar içinde doğru tahmin oranı (dengesiz sınıflarda yanıltıcı olabilir)."),
      h("li", null, h("b", null, "Macro-F1"), ": her sınıfın F1 skorunun ortalaması; hem duyarlılığı hem kesinliği hesaba katar."),
      h("li", null, "Tablolardaki değerler kat ortalaması ± standart sapma. İki model aynı katlarda karşılaştırıldığı için farklar kat bazında eşleştirilmiş Wilcoxon işaretli sıra testiyle sınandı.")));
}

function row(k, a, b) {
  return h("tr", null, h("th", { style: { fontWeight: 500, color: "var(--ink-2)", whiteSpace: "nowrap" } }, k), h("td", null, a), h("td", null, b));
}
