import { h, fmt, pct, figure, legend, SRC_TR, C, COLORS } from "../util.js";
import { chartBox, vbars, heatTable } from "../charts.js";

const SRCS = ["R", "E", "RE"];
const TESTS = ["ravdess", "emodb"];
const TNAME = { ravdess: "RAVDESS", emodb: "EmoDB" };

export function render(el, ctx) {
  const D = ctx.data, cl = ctx.cleanup;
  const S = (m, src, t) => D.S(`cross6_${src}`, m, t);
  const W = "wavlm_large_frozen_wls", B = "baseline_bilstm";

  el.append(
    h("div", { class: "kicker" }, h("b", null, "Soru 3"), " · Sonuçlar"),
    h("h1", null, "Bir veri setinde eğitilen model diğerinde çalışıyor mu?"),
    h("p", { class: "lead" },
      "İki veri setinin ortak altı duygusunda (nötr, mutlu, üzgün, öfkeli, korkmuş, tiksinmiş) modeli bir setle eğitip diğerinde test ettik. ",
      "Dil (İngilizce / Almanca), oyuncular, cümleler ve kayıt koşulları değişiyor. 6 sınıfta şans düzeyi %16,7."));

  let sel = { m: W, i: 0, j: 1 };
  const cmBox = h("div");
  const tables = h("div", { class: "two" });

  const drawTables = () => {
    tables.replaceChildren(...[B, W].map((m) => h("div", null,
      h("div", { class: "fig-title", style: { marginBottom: "8px" } }, h("span", { class: "swatch", style: { background: COLORS[m] } }), D.label(m)),
      heatTable({
        cls: "big", rows: SRCS.map((s) => `Eğitim: ${SRC_TR[s]}`), cols: TESTS.map((t) => `Test: ${TNAME[t]}`),
        selected: sel.m === m ? [sel.i, sel.j] : null,
        cell: (i, j) => {
          const r = S(m, SRCS[i], TESTS[j]);
          const inDomain = SRCS[i].includes(TESTS[j] === "ravdess" ? "R" : "E");
          return { v: (r.uar - 0.1) / 0.9, text: pct(r.uar), sub: `± ${pct(r.uar_sd)}`,
            tip: `<div class="t">${SRC_TR[SRCS[i]]} → ${TNAME[TESTS[j]]}</div>UAR: <b>%${pct(r.uar)}</b> ± ${pct(r.uar_sd)}<div class="m">${inDomain ? "test veri seti eğitimde de var (farklı konuşmacılar)" : "test veri seti eğitimde hiç yok"} · tıklayın: karışıklık matrisi</div>` };
        },
        onCell: (i, j) => { sel = { m, i, j }; drawTables(); drawCm(); },
      }))));
  };
  const drawCm = () => {
    const src = SRCS[sel.i], test = TESTS[sel.j];
    const cm = D.cm(`cross6_${src}`, sel.m, test);
    const cls = D.classes.common6;
    const tot = cm.counts.map((r) => r.reduce((a, b) => a + b, 0));
    cmBox.replaceChildren(
      h("div", { class: "small", style: { marginBottom: "8px" } }, h("b", null, D.label(sel.m)), ` · eğitim: ${SRC_TR[src]} → test: ${TNAME[test]} · UAR %${pct(S(sel.m, src, test).uar)}`),
      heatTable({
        rows: cls.map(D.tr), cols: cls.map(D.tr), rowAxis: "gerçek", colAxis: "tahmin",
        cell: (i, j) => { const v = cm.counts[i][j] / (tot[i] || 1); return { v, text: v >= 0.005 ? fmt(100 * v, 0) : "", tip: `${D.tr(cls[i])} → ${D.tr(cls[j])}: ${cm.counts[i][j]} / ${tot[i]}` }; },
        onCell: test === "emodb" ? (i, j) => ctx.go(`kayitlar?c=emodb&src=${src}&m=${sel.m}&y=${i}&p=${j}`) : null,
      }));
  };
  drawTables(); drawCm();
  el.append(figure({ title: "Ortak 6 sınıfta UAR (%), 5 kat ortalaması ± std", body: tables,
    caption: "Satır: hangi veriyle eğitildi. Sütun: hangi veride test edildi. “RAVDESS → EmoDB” ve “EmoDB → RAVDESS” hücrelerinde test veri seti eğitimde hiç yok. Bir hücreye tıklayınca aşağıda o durumun karışıklık matrisi açılır." }));
  el.append(figure({ title: "Seçili hücrenin karışıklık matrisi", body: cmBox,
    caption: "Satır yüzdesi, 5 katın test tahminleri birleşik. EmoDB testlerinde bir hücreye tıklayınca o kayıtlar Kayıt gezgininde açılır." }));

  // ---------------------------------------------------------------- düşüş
  const drop = [
    { m: W, test: "emodb", own: "E", other: "R" }, { m: W, test: "ravdess", own: "R", other: "E" },
    { m: B, test: "emodb", own: "E", other: "R" }, { m: B, test: "ravdess", own: "R", other: "E" },
  ];
  const cats = drop.map((d) => `${D.label(d.m).replace(" dondurulmuş", "")} · test ${TNAME[d.test]}`);
  const dropChart = chartBox((w) => vbars({
    width: w, height: 290, categories: cats, yMax: 100, ref: 100 / 6, refLabel: "şans %16,7", refLeft: true, groupGap: 0.3,
    series: [
      { name: "kendi verisiyle eğitim", color: C.blue, values: drop.map((d) => 100 * S(d.m, d.own, d.test).uar) },
      { name: "diğer veri setiyle eğitim", color: C.orange, values: drop.map((d) => 100 * S(d.m, d.other, d.test).uar) },
      { name: "ikisiyle birlikte", color: C.green, values: drop.map((d) => 100 * S(d.m, "RE", d.test).uar) },
    ],
    tips: (ci, si) => { const d = drop[ci], src = [d.own, d.other, "RE"][si]; return `<div class="t">${cats[ci]}</div>eğitim: ${SRC_TR[src]}<br>UAR: <b>%${pct(S(d.m, src, d.test).uar)}</b>`; },
  }), cl);
  const wR = S(W, "R", "emodb").uar, wE = S(W, "E", "emodb").uar, bR = S(B, "R", "emodb").uar;
  el.append(h("h2", null, "Başka veri setine geçince ne kadar kayıp var?"),
    figure({ legendEl: legend([{ label: "kendi verisiyle eğitim", color: C.blue }, { label: "diğer veri setiyle eğitim", color: C.orange }, { label: "ikisiyle birlikte eğitim", color: C.green }]),
      body: dropChart,
      caption: `RAVDESS ile eğitilen WavLM, EmoDB'de %${pct(wR)} alıyor. Bu, EmoDB ile eğitilen modelden (%${pct(wE)}) ${fmt(100 * (wE - wR))} puan düşük, ama şansın çok üstünde. ` +
        `Baseline ise RAVDESS'ten EmoDB'ye geçince şans düzeyine iniyor (%${pct(bR)}). İki veri setiyle birlikte eğitmek her durumda en iyi sonucu veriyor.` }),
    h("div", { class: "callout" }, h("p", null, h("b", null, "Çıkarım: "),
      "Önceden eğitilmiş temsiller dil ve kayıt koşulu değişikliğine çok daha dayanıklı. Yine de alan kayması büyük; genelleme için eğitim verisinin çeşitliliği belirleyici. ",
      "Demo modelini de bu yüzden iki veri setiyle birlikte eğittik.")),
    h("h3", null, "Kurulum ayrıntısı"),
    h("ul", { class: "plain" },
      h("li", null, "EmoDB 5 kata ayrıldı; k. tur için EmoDB'nin k. katı ve RAVDESS'in k. katı test, (k+1). katları doğrulama."),
      h("li", null, "RAVDESS testleri bu yüzden 20 oyuncuyu kapsıyor (R01–R20); R21–R24 bu deneyde yalnız eğitim ve doğrulamada."),
      h("li", null, "EmoDB'nin sıkılmış, RAVDESS'in sakin ve şaşkın sınıfları bu deneyde kullanılmadı.")));
}
