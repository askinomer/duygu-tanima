import { h, fmt, pct, figure, legend, seg, C, ek } from "../util.js";
import { chartBox, vbars, heatTable } from "../charts.js";

export function render(el, ctx) {
  const D = ctx.data, cl = ctx.cleanup, ds = D.dataset;
  const ms = ["baseline_bilstm", "wavlm_large_frozen_wls"];
  const spk = (m) => D.S("ravdess8_spk", m), rnd = (m) => D.S("ravdess8_rnd", m);
  const gain = (m) => 100 * (rnd(m).uar - spk(m).uar);

  el.append(
    h("div", { class: "kicker" }, h("b", null, "Soru 2"), " · Sonuçlar"),
    h("h1", null, "Rastgele bölme başarıyı ne kadar şişiriyor?"),
    h("p", { class: "lead" },
      "Kayıtları konuşmacıya bakmadan rastgele katlara dağıtınca aynı oyuncunun kayıtları hem eğitimde hem testte bulunuyor. ",
      `Bu durumda baseline ${fmt(gain("baseline_bilstm"))}, WavLM ${fmt(gain("wavlm_large_frozen_wls"))} puan daha yüksek görünüyor. `,
      "Model duygunun yanında kişinin sesini de ezberlediği için bu fark gerçek bir başarı değil."));

  const chart = chartBox((w) => vbars({
    width: w, height: 300, categories: ms.map((m) => D.label(m)), yMax: 100, ref: 12.5, refLabel: "şans %12,5", groupGap: 0.42,
    series: [
      { name: "Konuşmacıdan bağımsız", color: C.blue, values: ms.map((m) => 100 * spk(m).uar), sd: ms.map((m) => 100 * spk(m).uar_sd) },
      { name: "Rastgele (sızıntılı)", color: C.orange, values: ms.map((m) => 100 * rnd(m).uar), sd: ms.map((m) => 100 * rnd(m).uar_sd) },
    ],
    tips: (ci, si) => {
      const r = si ? rnd(ms[ci]) : spk(ms[ci]);
      return `<div class="t">${D.label(ms[ci])} · ${si ? "rastgele bölme" : "konuşmacıdan bağımsız"}</div>UAR: <b>%${pct(r.uar)}</b> ± ${pct(r.uar_sd)}<div class="m">kat: ${r.folds.map((f) => pct(f.uar)).join(" · ")}</div>`;
    },
  }), cl);
  el.append(figure({
    title: "Aynı model, aynı kayıtlar, iki farklı bölme",
    legendEl: legend([{ label: "Konuşmacıdan bağımsız 6 kat", color: C.blue }, { label: "Rastgele 6 kat (duyguya göre tabakalı)", color: C.orange }]),
    body: chart,
    caption: `İki bölmede de eğitim, doğrulama ve test kümelerinin boyutları aynı (960 / 240 / 240). Tek fark, test oyuncularının eğitimde bulunup bulunmaması. ` +
      `Rastgele bölmede WavLM'in katlar arası std'si %${ek(pct(rnd("wavlm_large_frozen_wls").uar_sd), "e")} iniyor, çünkü her katta 24 oyuncunun hepsi var.`,
  }));

  // ---------------------------------------------------------------- oyuncu x kat matrisi
  const af = ds.actor_fold;
  let mode = "rnd";
  const box = h("div");
  const draw = () => {
    const M = af[mode];
    box.replaceChildren(heatTable({
      cls: "tiny", rows: af.actors.map((a) => `${a} ${ds.gender[a] === "f" ? "K" : "E"}`), cols: [1, 2, 3, 4, 5, 6].map((k) => `Kat ${k}`),
      cell: (i, j) => ({ v: M[i][j] / 60, text: M[i][j] ? String(M[i][j]) : "",
        tip: `<div class="t">${af.actors[i]}</div>${M[i][j]} kaydı kat ${j + 1}'de` }),
    }));
  };
  draw();
  const spread = af.rnd.map((r) => r.filter((x) => x > 0).length);
  el.append(h("h2", null, "Sızıntı nereden geliyor?"),
    h("div", { class: "two" },
      figure({
        title: "Her oyuncunun 60 kaydı hangi katta?",
        controls: seg([["spk", "Konuşmacıdan bağımsız"], ["rnd", "Rastgele"]], mode, (v) => { mode = v; draw(); }),
        body: box,
        caption: `Konuşmacıdan bağımsız bölmede her oyuncu tek bir katta. Rastgele bölmede bir oyuncunun kayıtları ortalama ${fmt(spread.reduce((a, b) => a + b, 0) / spread.length, 1)} kata dağılıyor; ` +
          "yani test edilen her kişinin yaklaşık 40 kaydı eğitimde de var.",
      }),
      h("div", null,
        h("h3", { style: { marginTop: "22px" } }, "Neden önemli?"),
        h("p", null, "RAVDESS'te her oyuncu aynı iki cümleyi okuyor. Bir kişinin perdesi, tınısı ve konuşma tarzı tüm kayıtlarında ortak. ",
          "Rastgele bölmede model test kaydının sahibini eğitimden tanıyor ve o kişinin diğer kayıtlarına benzetmek kolaylaşıyor."),
        h("p", null, "Gerçek kullanımda sistem hep yeni insanlarla karşılaşır. Bu yüzden ana sonuçlarımızın hepsini konuşmacıdan bağımsız bölmeyle raporladık."),
        h("div", { class: "callout" }, h("p", null, "Literatürde RAVDESS için verilen %90 üstü sonuçları okurken hangi bölmenin kullanıldığına bakmak gerekiyor: ",
          `aynı WavLM modeli rastgele bölmede %${pct(rnd("wavlm_large_frozen_wls").uar)}, konuşmacıdan bağımsız bölmede %${pct(spk("wavlm_large_frozen_wls").uar)} alıyor.`)),
        h("p", { class: "note" }, "Şişme baseline'da daha büyük. Konuşmacıdan bağımsız testte zayıf kalan bir model, tanıdık seslerden daha çok yararlanıyor olabilir."))));
}
