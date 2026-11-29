import { h, fmt, pct, pval, thousands, ek } from "../util.js";

export function render(el, ctx) {
  const D = ctx.data;
  const wav = D.S("ravdess8_spk", "wavlm_large_frozen_wls");
  const base = D.S("ravdess8_spk", "baseline_bilstm");
  const ft = D.S("ravdess8_spk", "wavlm_large_ft2");
  const pair = D.paired.find((p) => p.test === "ravdess" && p.a === "wavlm_large_frozen_wls" && p.b === "baseline_bilstm");
  const rnd = (m) => 100 * (D.S("ravdess8_rnd", m).uar - D.S("ravdess8_spk", m).uar);
  const cross = (src, m, t) => D.S(`cross6_${src}`, m, t);
  const n = (c) => D.dataset.corpora[c];
  const spk = n("ravdess").speakers + n("emodb").speakers;

  el.append(
    h("div", { class: "kicker" }, "Ses İşleme dersi · Dönem projesi · Konu 8"),
    h("h1", null, "Konuşmadan Duygu Tanıma"),
    h("p", { class: "lead" },
      "Kısa bir konuşma kaydından konuşanın duygusunu tahmin eden bir sistem geliştirdik. Etiketsiz konuşmayla önceden ",
      "eğitilmiş WavLM-Large modelini klasik log-Mel + BiLSTM yöntemiyle aynı veri ve aynı bölmeler üzerinde karşılaştırdık. ",
      "Deneyler İngilizce RAVDESS ve Almanca EmoDB veri setlerinde, konuşmacıdan bağımsız çapraz doğrulamayla yapıldı."),
    h("div", { class: "byline" },
      h("span", null, h("b", null, "Ömer Faruk Aşkın"), " · 23181616758"),
      h("span", null, h("b", null, "Göktuğ Ercedoğan"), " · 21181616014")),

    h("div", { class: "figures" },
      h("div", null, h("div", { class: "v" }, pct(wav.uar), h("small", null, "%")),
        h("div", { class: "l" }, "WavLM-Large, UAR"), h("div", { class: "s" }, "8 sınıf, sesi hiç duyulmamış konuşmacılar")),
      h("div", null, h("div", { class: "v" }, pct(base.uar), h("small", null, "%")),
        h("div", { class: "l" }, "log-Mel + BiLSTM, UAR"), h("div", { class: "s" }, "aynı 6 kat, aynı test kayıtları")),
      h("div", null, h("div", { class: "v" }, `${pair.wins}/${pair.n}`),
        h("div", { class: "l" }, `katta WavLM önde (ort. +${fmt(pair.diff)} puan)`), h("div", { class: "s" }, `Wilcoxon işaretli sıra testi, p = ${pval(pair.p)}`)),
      h("div", null, h("div", { class: "v" }, thousands(n("ravdess").n + n("emodb").n)),
        h("div", { class: "l" }, "kayıt, " + spk + " konuşmacı"), h("div", { class: "s" }, `RAVDESS ${thousands(n("ravdess").n)} + EmoDB ${n("emodb").n}`))),
    h("p", { class: "note" }, "UAR (ağırlıksız ortalama duyarlılık): her duygunun ayrı ayrı doğru tanınma oranının ortalaması. 8 sınıfta şans düzeyi %12,5."),

    h("h2", null, "Araştırma soruları"),
    h("ol", { class: "questions" },
      q("Önceden eğitilmiş WavLM, klasik log-Mel + BiLSTM'e göre ne kadar kazandırıyor?",
        `Konuşmacıdan bağımsız testte UAR %${ek(pct(base.uar), "den")} %${ek(pct(wav.uar), "e")} çıkıyor (+${fmt(pair.diff)} puan). ` +
        `Üst iki katmanı fine-tune etmek (%${pct(ft.uar)}) dondurulmuş modeli geçemedi.`, "sonuclar"),
      q("Konuşmacıları karıştıran rastgele bölme başarıyı ne kadar şişiriyor?",
        `Baseline'da ${fmt(rnd("baseline_bilstm"))}, WavLM'de ${fmt(rnd("wavlm_large_frozen_wls"))} puan. ` +
        "Aynı kişinin kayıtları hem eğitimde hem testte olunca model duygunun yanında kişiyi de öğreniyor.", "sizinti"),
      q("Bir veri setinde eğitilen model başka dildeki veri setinde ne kadar çalışıyor?",
        `WavLM'de RAVDESS → EmoDB %${pct(cross("R", "wavlm_large_frozen_wls", "emodb").uar)}, EmoDB → RAVDESS %${pct(cross("E", "wavlm_large_frozen_wls", "ravdess").uar)}. ` +
        `İki veri setiyle birlikte eğitilen model ikisinde de en iyi sonucu veriyor (%${pct(cross("RE", "wavlm_large_frozen_wls", "ravdess").uar)} / %${pct(cross("RE", "wavlm_large_frozen_wls", "emodb").uar)}).`, "capraz"),
      q("Veri artırma gürültülü sese dayanıklılığı artırıyor mu?",
        `Evet. 10 dB pembe gürültüde WavLM %${ek(pct(D.S("ravdess8_spk", "wavlm_large_frozen_wls", "ravdess_snr10").uar), "den")} ` +
        `%${ek(pct(D.S("ravdess8_spk", "wavlm_large_frozen_wls_aug", "ravdess_snr10").uar), "e")}, baseline %${ek(pct(D.S("ravdess8_spk", "baseline_bilstm", "ravdess_snr10").uar), "den")} ` +
        `%${ek(pct(D.S("ravdess8_spk", "baseline_bilstm_aug", "ravdess_snr10").uar), "e")} çıkıyor; temiz seste başarı düşmüyor.`, "gurultu")),

    h("h2", null, "Demo sistemi"),
    h("p", null, "Canlı deneme sayfasındaki model, iki veri setinin ortak altı duygusuyla (nötr, mutlu, üzgün, öfkeli, korkmuş, tiksinmiş) eğitildi. ",
      "WavLM gövdesi hiç değişmiyor; yalnızca katman ağırlıkları ve küçük bir sınıflandırıcı öğreniliyor."),
    h("div", { class: "flow" },
      box("Ses kaydı", "mikrofon ya da dosya"), arrow(),
      box("Ön işleme", "16 kHz mono, sessizlik kırpma"), arrow(),
      box("WavLM-Large", "24 transformer katmanı", "frozen"), arrow(),
      box("Havuzlama", "her katmanda ort. + std", "frozen"), arrow(),
      box("Katman ağırlıkları", "25 katmanın ağırlıklı toplamı", "trained"), arrow(),
      box("MLP", "2048 → 256 → 6", "trained"), arrow(),
      box("Duygu", "6 sınıf olasılığı")),
    h("div", { class: "key" }, h("span", null, h("i", { class: "k-frozen" }), "dondurulmuş (önceden eğitilmiş)"),
      h("span", null, h("i", { class: "k-trained" }), "bu projede eğitilen")),

    h("h2", null, "Bu arayüzde"),
    h("table", { class: "kv" }, h("tbody", null,
      kv("Veri ve protokol", "İki veri seti, ön işleme ve konuşmacıdan bağımsız 6 katlı bölmenin nasıl kurulduğu.", "veri"),
      kv("Modeller ve eğitim", "Üç modelin mimarisi, eğitim ayarları, öğrenme eğrileri ve hesaplama süreleri.", "modeller"),
      kv("Sonuçlar 1–4", "Her araştırma sorusu için grafikler, tablolar ve istatistik testleri. Tüm sayılar results/ klasöründeki kat sonuçlarından hesaplanıyor.", "sonuclar"),
      kv("Katman analizi", "Duygu bilgisinin WavLM'in hangi katmanlarında yoğunlaştığı.", "katmanlar"),
      kv("Kayıt gezgini", "1.440 RAVDESS ve 454 EmoDB kaydının tek tek tahminleri; hangi kayıtta hangi model yanıldı.", "kayitlar"),
      kv("Canlı deneme", "Mikrofondan ya da dosyadan ses verip demo modelini çalıştırma.", "demo"))),
  );
}

function q(question, answer, link) {
  return h("li", null, h("div", { class: "q" }, question), h("div", { class: "a" }, answer),
    h("a", { class: "go", href: `#/${link}` }, "Sonuçlar →"));
}
function box(title, sub, kind = "") {
  return h("div", { class: `box ${kind}` }, title, h("small", null, sub));
}
function arrow() { return h("div", { class: "arrow", "aria-hidden": "true" }); }
function kv(k, v, link) {
  return h("tr", null, h("th", null, h("a", { href: `#/${link}` }, k)), h("td", null, v));
}
