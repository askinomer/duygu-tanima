import { h, fmt, pct, ICONS, clock } from "../util.js";
import { Waveform, Player, Recorder, decodeToMono, audioCtx } from "../audio.js";
import { fetchUtt, predict, modelReady, resultView, HELDOUT } from "../live.js";

const MAX_REC = 12; // sn

export function render(el, ctx) {
  const D = ctx.data;
  const dm = D.demo_model;
  el.append(
    h("div", { class: "kicker" }, "İnceleme"),
    h("h1", null, "Canlı deneme"),
    h("p", { class: "lead" }, "Bir cümle söyleyin ya da bir ses dosyası verin; demo modeli altı duygudan hangisini duyduğunu tahmin etsin. ",
      "Model RAVDESS ve EmoDB oyuncu kayıtlarıyla eğitildi; doğal konuşmada ve Türkçede başarı düşebilir."));

  const statusEl = h("div", { class: "status-line" });
  el.append(statusEl);
  const drawStatus = () => {
    const m = ctx.status.model;
    const text = {
      ready: ctx.status.model.info?.kind === "v2"
        ? [h("b", null, "v2 modeli hazır. "), `Model seçim (doğrulama) kümesinde korpus UAR: ${Object.entries(ctx.status.model.info.val_per_corpus_uar || {}).map(([k, v]) => `${k} %${pct(v)}`).join(", ")}. Test sonuçları için koşu klasöründeki eval/test/report.md.`]
        : [h("b", null, "Model hazır. "), `Eski demo modeli doğrulama oyuncularında (eğitimde yoktu) RAVDESS %${pct(dm?.val?.ravdess?.uar)}, EmoDB %${pct(dm?.val?.emodb?.uar)} UAR aldı (bu oyuncular model seçiminde kullanıldı; ayrı test kümesi yok).`],
      loading: [h("b", null, "Model yükleniyor. "), "WavLM-Large belleğe alınıyor; bu sırada kayıt yapabilirsiniz."],
      waiting: [h("b", null, "Model yükleniyor. "), "WavLM-Large belleğe alınıyor; bu sırada kayıt yapabilirsiniz."],
      setup: [h("b", null, "Orijinal WavLM-Large ağırlıkları gerekiyor. "), "Demo modeli bu ağırlıklarla eğitildi. Proje klasöründe bir kez ",
        h("code", null, "python src/convert_wavlm.py --download"), " çalıştırıp (≈1,3 GB) sunucuyu yeniden başlatın."],
      unavailable: [h("b", null, "Canlı model kurulu değil. "), "Proje klasöründe ", h("code", null, "pip install -r requirements.txt"), " çalıştırıp sunucuyu yeniden başlatın."],
      error: [h("b", null, "Model yüklenemedi. "), m.message],
      disabled: [h("b", null, "Canlı model kapalı. "), "Sunucu --no-model ile başlatıldı."],
    }[m.state] || [m.message];
    statusEl.replaceChildren(h("span", { class: `dot ${m.state}` }), h("div", null, ...text));
    analyzeBtn.disabled = !modelReady(ctx) || !cur || busy;
  };

  // ---------------------------------------------------------------- durum
  let cur = null;     // {samples, sr, bytes?, name, source, trueClass?, held?}
  let busy = false;
  const history = [];
  const player = new Player();
  const rec = new Recorder();
  let recording = false, recTimer = 0, recStart = 0;
  ctx.cleanup.push(() => { player.stop(); if (recording) rec.cancel(); clearInterval(recTimer); });

  // ---------------------------------------------------------------- giriş paneli
  const tabsEl = h("div", { class: "tabs", role: "tablist" });
  const inputEl = h("div");
  let tab = "mic";
  const TABS = [["mic", "Mikrofon"], ["file", "Dosya"], ["data", "Veri setinden"]];
  const drawTabs = () => {
    tabsEl.replaceChildren(...TABS.map(([k, l]) => h("button", { type: "button", role: "tab", class: k === tab ? "on" : "", "aria-selected": String(k === tab),
      onclick: () => { if (recording) return; tab = k; drawTabs(); drawInput(); } }, l)));
  };

  const canvas = h("canvas");
  const wave = new Waveform(canvas);
  ctx.cleanup.push(() => wave.destroy());
  const emptyEl = h("div", { class: "empty" }, "Henüz ses yok");
  const playBtn = h("button", { class: "icon-btn", type: "button", "aria-label": "Çal", html: ICONS.play, disabled: true });
  const timeEl = h("span", { class: "tabular" }, "");
  const nameEl = h("span", { class: "muted" }, "");
  const analyzeBtn = h("button", { class: "btn primary", type: "button", disabled: true }, "Duyguyu tahmin et");
  const errEl = h("div", { class: "err" });

  playBtn.addEventListener("click", () => {
    if (!cur) return;
    if (player.playing) { player.stop(); playBtn.innerHTML = ICONS.play; wave.progress = null; wave.draw(); return; }
    playBtn.innerHTML = ICONS.stop;
    const total = cur.samples.length / cur.sr;
    player.play(cur.samples, cur.sr, {
      onTick: (p) => { wave.progress = p; wave.draw(); timeEl.textContent = `${clock(p * total)} / ${clock(total)}`; },
      onEnd: () => { playBtn.innerHTML = ICONS.play; wave.progress = null; wave.draw(); timeEl.textContent = clock(total); },
    });
  });

  const setAudio = (a, { auto = true } = {}) => {
    player.stop();
    cur = a;
    emptyEl.hidden = true;
    wave.set(a.samples, a.sr);
    playBtn.disabled = false; playBtn.innerHTML = ICONS.play;
    timeEl.textContent = clock(a.samples.length / a.sr);
    nameEl.textContent = a.name;
    errEl.textContent = "";
    drawStatus();
    if (auto && modelReady(ctx)) analyze();
  };

  // mikrofon
  const recBtn = h("button", { class: "rec-btn", type: "button", "aria-label": "Kaydı başlat" }, h("i"));
  const recTime = h("div", { class: "time" }, "0:00");
  const meter = h("div", { class: "meter" }, h("i"));
  const recHint = h("div", { class: "hint" }, `Kayda başlamak için düğmeye basın. 2–4 saniyelik tek bir cümle yeterli; en çok ${MAX_REC} sn.`);
  const stopRec = async () => {
    if (!recording) return;
    recording = false;
    clearInterval(recTimer);
    recBtn.classList.remove("on");
    recBtn.setAttribute("aria-label", "Kaydı başlat");
    meter.firstChild.style.width = "0";
    recHint.textContent = "Kayıt işleniyor…";
    try {
      const a = await rec.stop();
      recHint.textContent = "Yeniden kaydetmek için düğmeye basın.";
      setAudio({ ...a, name: `Mikrofon kaydı, ${new Date().toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" })}`, source: "Mikrofon" });
    } catch (e) { recHint.textContent = ""; errEl.textContent = `Kayıt çözülemedi: ${e.message}`; }
  };
  recBtn.addEventListener("click", async () => {
    if (recording) return stopRec();
    errEl.textContent = "";
    try {
      audioCtx();
      player.stop();
      await rec.start((lvl) => { meter.firstChild.style.width = `${Math.min(100, lvl * 400)}%`; });
    } catch (e) {
      errEl.textContent = e.name === "NotAllowedError" ? "Mikrofon izni verilmedi. Tarayıcının adres çubuğundan izin verebilirsiniz." : `Mikrofon açılamadı: ${e.message}`;
      return;
    }
    recording = true;
    recBtn.classList.add("on");
    recBtn.setAttribute("aria-label", "Kaydı durdur");
    recHint.textContent = "Kaydediliyor. Bitirmek için tekrar basın.";
    recStart = performance.now();
    recTimer = setInterval(() => {
      const t = (performance.now() - recStart) / 1000;
      recTime.textContent = clock(t);
      if (t >= MAX_REC) stopRec();
    }, 100);
  });

  // dosya
  const fileInput = h("input", { type: "file", accept: "audio/*,.wav,.mp3,.m4a,.ogg,.flac,.webm", hidden: true });
  const loadFile = async (f) => {
    if (!f) return;
    errEl.textContent = "";
    try {
      const a = await decodeToMono(await f.arrayBuffer());
      setAudio({ ...a, name: f.name, source: "Dosya" });
    } catch (e) { errEl.textContent = `Dosya çözülemedi (${f.name}). Tarayıcının açabildiği bir ses biçimi deneyin: wav, mp3, m4a, ogg.`; }
  };
  fileInput.addEventListener("change", () => loadFile(fileInput.files[0]));
  const drop = h("div", { class: "drop", tabindex: "0", role: "button", onclick: () => fileInput.click(),
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } } },
    "Ses dosyasını buraya bırakın ya da ", h("b", null, "bilgisayardan seçin"), h("div", { class: "note", style: { marginTop: "6px" } }, "wav, mp3, m4a, ogg, flac"));
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); loadFile(e.dataTransfer.files[0]); });

  // veri setinden
  const dataEl = h("div");
  let dsCorpus = "ravdess", dsEmo = "";
  const drawData = async () => {
    const have = ctx.status.audio[dsCorpus];
    const U = await ctx.utterances();
    const cls = D.classes.common6;
    const block = U[dsCorpus];
    const pool = block.rows.filter((r) => r.audio && HELDOUT[dsCorpus].has(r.spk) && cls.includes(block.classes[r.y]));
    const pick = async () => {
      const c = pool.filter((r) => dsEmo === "" || block.classes[r.y] === dsEmo);
      if (!c.length) return;
      const r = c[Math.floor(Math.random() * c.length)];
      errEl.textContent = "";
      try {
        const a = await fetchUtt(dsCorpus, r.id);
        const text = dsCorpus === "ravdess" ? D.dataset.ravdess_text[r.text] : D.dataset.emodb_text[r.text];
        setAudio({ ...a, name: `${r.id} · ${r.spk} · “${text}”`, source: dsCorpus === "ravdess" ? "RAVDESS" : "EmoDB", trueClass: block.classes[r.y] });
      } catch (e) { errEl.textContent = e.message; }
    };
    dataEl.replaceChildren(
      h("p", { class: "small", style: { marginTop: 0 } }, "Demo modelinin eğitiminde kullanılmayan oyunculardan rastgele bir kayıt: RAVDESS'te R21–R24, EmoDB'de 15 ve 16 numaralı konuşmacılar."),
      !have ? h("p", { class: "note" }, "Bu veri setinin ses dosyaları bilgisayarda bulunamadı (data/raw/ altına açın).") :
        h("div", { class: "controls" },
          h("div", { class: "seg" }, ...[["ravdess", "RAVDESS"], ["emodb", "EmoDB"]].map(([k, l]) =>
            h("button", { type: "button", class: k === dsCorpus ? "on" : "", onclick: () => { dsCorpus = k; drawData(); } }, l))),
          h("select", { onchange: (e) => { dsEmo = e.target.value; } }, h("option", { value: "" }, "Herhangi bir duygu"),
            cls.map((c) => h("option", { value: c, selected: c === dsEmo }, D.tr(c)))),
          h("button", { class: "btn", type: "button", onclick: pick }, "Rastgele kayıt getir")));
  };

  const drawInput = () => {
    if (tab === "mic") inputEl.replaceChildren(h("div", { class: "rec" }, recBtn, h("div", null, recTime, meter, recHint)));
    else if (tab === "file") inputEl.replaceChildren(drop, fileInput);
    else { inputEl.replaceChildren(dataEl); drawData(); }
  };
  drawTabs(); drawInput();

  // ---------------------------------------------------------------- sonuç paneli
  const resultEl = h("div", { class: "placeholder" }, "Bir ses kaydı verdiğinizde tahmin burada görünecek.");
  const histEl = h("div");

  const analyze = async () => {
    if (!cur || busy || !modelReady(ctx)) return;
    busy = true; drawStatus();
    const a = cur;
    resultEl.className = "";
    resultEl.replaceChildren(h("div", { class: "placeholder" }, h("span", { class: "spinner" }), " WavLM çalışıyor…"));
    try {
      const res = await predict(a.bytes || { samples: a.samples, sr: a.sr });
      if (cur !== a) return;
      wave.trim = res.trim; wave.draw();
      resultEl.replaceChildren(resultView(D, res, { trueClass: a.trueClass }));
      history.unshift({ a, res });
      drawHistory();
    } catch (e) {
      resultEl.replaceChildren(h("p", { class: "err" }, e.message));
    } finally { busy = false; drawStatus(); }
  };
  analyzeBtn.addEventListener("click", analyze);

  const drawHistory = () => {
    if (!history.length) { histEl.replaceChildren(); return; }
    histEl.replaceChildren(h("h2", null, "Bu oturumdaki denemeler"),
      h("div", { class: "table-wrap" }, h("table", { class: "data" },
        h("thead", null, h("tr", null, h("th", null, "#"), h("th", null, "Kaynak"), h("th", null, "Kayıt"), h("th", { class: "num" }, "Süre"),
          h("th", null, "Tahmin"), h("th", { class: "num" }, "Skor"), h("th", null, "Gerçek"), h("th", null, ""), h("th", null, ""))),
        h("tbody", null, history.map(({ a, res }, i) => {
          const ok = a.trueClass ? res.topClass === a.trueClass : null;
          return h("tr", null, h("td", { class: "muted" }, String(history.length - i)), h("td", null, a.source),
            h("td", { style: { maxWidth: "320px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }, title: a.name }, a.name),
            h("td", { class: "num" }, `${fmt(res.duration, 1)} sn`), h("td", null, h("b", null, D.tr(res.topClass))),
            h("td", { class: "num" }, `%${fmt(100 * res.probs[res.top], 0)}`),
            h("td", null, a.trueClass ? D.tr(a.trueClass) : h("span", { class: "muted" }, "–")),
            h("td", null, ok == null ? "" : h("span", { class: `mark ${ok ? "ok" : "no"}` }, ok ? "doğru" : "yanlış")),
            h("td", null, h("button", { class: "btn small", type: "button", onclick: () => { setAudio(a, { auto: false }); wave.trim = res.trim; wave.draw(); resultEl.replaceChildren(resultView(D, res, { trueClass: a.trueClass })); window.scrollTo({ top: 0, behavior: "smooth" }); } }, "Aç")));
        })))));
  };

  el.append(h("div", { class: "demo" },
    h("section", { class: "panel" },
      h("div", { class: "ph" }, h("b", null, "Ses")),
      h("div", { class: "pb" }, tabsEl, inputEl,
        h("div", { class: "wave", style: { marginTop: "18px" } }, canvas, emptyEl),
        h("div", { class: "audio-bar" }, playBtn, timeEl, nameEl),
        h("div", { class: "audio-bar", style: { marginTop: "14px" } }, analyzeBtn),
        errEl)),
    h("section", { class: "panel" },
      h("div", { class: "ph" }, h("b", null, "Tahmin"), h("span", { class: "note" }, "6 sınıf")),
      h("div", { class: "pb" }, resultEl))),
    h("p", { class: "note", style: { marginTop: "12px" } }, "Dalga biçiminde soluk kalan baş ve son kısımlar, modele verilmeden önce sessizlik olarak kırpılan bölgeler. ",
      "Ses yalnız bu bilgisayardaki yerel sunucuya gönderilir, hiçbir yere kaydedilmez."),
    histEl,
    h("h2", null, "Nasıl çalışıyor?"),
    h("ol", { class: "plain" },
      h("li", null, "Tarayıcı sesi çözüp tek kanallı WAV olarak yerel sunucuya gönderiyor."),
      h("li", null, "Sunucu sesi 16 kHz'e çeviriyor, konuşma algılama (Silero VAD) ile konuşma yoksa sınıflandırma yapmadan durumu bildiriyor, varsa baş ve son sessizliği kırpıyor. Uzun kayıtlar 8 sn'lik parçalarla değerlendiriliyor."),
      h("li", null, "WavLM-Large'ın 25 katman çıktısının zaman ortalaması ve standart sapması alınıyor (25 × 2048)."),
      h("li", null, "Eğitimde öğrenilen katman ağırlıklarıyla toplanıyor, küçük bir sinir ağı altı duygu için skor veriyor (kalibrasyon yoksa bu skorlar olasılık değildir).")),
    h("p", { class: "note" }, `Demo modeli ${dm ? dm.n_train.toLocaleString("tr-TR") : "–"} eğitim örneğiyle (RAVDESS'in artırılmış kopyaları dahil) ${dm ? dm.epochs : "–"} epoch eğitildi.`));

  drawStatus();
  const onStatus = () => drawStatus();
  window.addEventListener("model-status", onStatus);
  ctx.cleanup.push(() => window.removeEventListener("model-status", onStatus));
}
