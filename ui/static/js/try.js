// Sade deneme ekranı: dosya yükle ya da mikrofonla kaydet -> tek "Analiz et" -> sonuç.
// Mikrofon yalnız kullanıcı düğmeye basınca açılır. Yeni kayıt seçilince önceki sonuç ve
// yanıtı beklenen istek geçersiz sayılır (eski sonuç yeni kayda aitmiş gibi gösterilmez).

import { decodeToMono, encodeWav, Recorder } from "./audio.js";

const TR = { neutral: "Nötr", happy: "Mutlu", sad: "Üzgün", angry: "Öfkeli", fearful: "Korkmuş", disgust: "Tiksinmiş" };
const $ = (id) => document.getElementById(id);
const fmt = (x, d = 1) => Number(x).toLocaleString("tr-TR", { minimumFractionDigits: d, maximumFractionDigits: d });

const el = {
  upload: $("upload-btn"), rec: $("rec-btn"), file: $("file"), audio: $("audio"), player: $("player"),
  name: $("name"), dur: $("dur"), recBox: $("rec"), recTime: $("rec-time"), level: $("level"),
  inputErr: $("input-err"), analyze: $("analyze-btn"), state: $("state"), result: $("result"),
  label: $("label"), sub: $("sub"), details: $("details"), bars: $("bars"), scoreNote: $("score-note"),
  policy: $("policy"), model: $("model"), modelText: $("model-text"),
};

const S = { clip: null, reqId: 0, ctrl: null, busy: false, status: null, recorder: null, recTimer: 0, url: null };

function limits() {
  return S.status?.model?.limits || { max_seconds: 120, record_seconds: 30, max_upload_mb: 25, min_speech_seconds: 1 };
}
function modelReady() { return S.status?.model?.state === "ready"; }

function setInputError(msg) { el.inputErr.textContent = msg || ""; el.inputErr.hidden = !msg; }
function setState(msg, spin = false) {
  el.state.replaceChildren();
  if (spin) { const s = document.createElement("span"); s.className = "spinner"; el.state.append(s); }
  el.state.append(document.createTextNode(msg || ""));
}
function refreshButton() {
  const tooLong = S.clip && S.clip.duration > limits().max_seconds;
  el.analyze.disabled = !S.clip || S.busy || !modelReady() || !!tooLong || !!S.recorder;
}
function clearResult() {
  el.result.hidden = true;
  el.label.textContent = ""; el.sub.textContent = "";
  el.details.hidden = true; el.details.open = false; el.bars.replaceChildren();
}

/** Yeni ses: önceki sonucu ve bekleyen isteği geçersiz kıl. */
function setClip(clip) {
  S.reqId += 1;
  if (S.ctrl) { S.ctrl.abort(); S.ctrl = null; }
  S.busy = false;
  clearResult();
  setInputError("");
  setState("");
  S.clip = clip;
  if (S.url) URL.revokeObjectURL(S.url);
  S.url = clip ? URL.createObjectURL(clip.blob) : null;
  el.audio.hidden = !clip;
  if (clip) {
    el.player.src = S.url;
    el.name.textContent = clip.name;
    el.dur.textContent = clip.duration != null ? `${fmt(clip.duration)} sn` : "";
    const L = limits();
    if (clip.duration != null && clip.duration > L.max_seconds) {
      setInputError(`Kayıt ${fmt(clip.duration, 0)} sn; en fazla ${L.max_seconds} sn kabul ediliyor. Daha kısa bir parça seçin.`);
    }
  } else {
    el.player.removeAttribute("src");
  }
  refreshButton();
}

el.upload.addEventListener("click", () => el.file.click());
el.file.addEventListener("change", async () => {
  const f = el.file.files?.[0];
  el.file.value = "";
  if (!f) return;
  const L = limits();
  if (f.size > L.max_upload_mb * 1024 * 1024) {
    setClip(null);
    setInputError(`Dosya çok büyük (${fmt(f.size / 2 ** 20, 0)} MB); en fazla ${L.max_upload_mb} MB.`);
    return;
  }
  const bytes = await f.arrayBuffer();
  let duration = null;
  try { const d = await decodeToMono(bytes); duration = d.samples.length / d.sr; } catch { /* sunucu karar verir */ }
  setClip({ blob: new Blob([bytes], { type: f.type || "application/octet-stream" }), bytes, name: f.name, duration, source: "file" });
  if (duration == null) setState("Tarayıcı bu dosyayı oynatamadı; yine de sunucuda denenebilir.");
});

async function startRec() {
  setClip(null);
  try {
    S.recorder = new Recorder();
    await S.recorder.start((rms) => { el.level.style.width = `${Math.min(100, rms * 400)}%`; });
  } catch (e) {
    S.recorder = null;
    const denied = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
    setInputError(denied ? "Mikrofon izni verilmedi. Tarayıcı ayarlarından izin verip tekrar deneyin ya da dosya yükleyin."
      : `Mikrofon açılamadı: ${e?.message || e}`);
    refreshButton();
    return;
  }
  const t0 = performance.now();
  el.recBox.hidden = false;
  el.rec.textContent = "Kaydı bitir";
  el.rec.classList.add("recording");
  el.upload.disabled = true;
  S.recTimer = setInterval(() => {
    const t = (performance.now() - t0) / 1000;
    el.recTime.textContent = `${fmt(t)} sn / en fazla ${limits().record_seconds} sn`;
    if (t >= limits().record_seconds) stopRec();
  }, 100);
  refreshButton();
}

async function stopRec() {
  if (!S.recorder) return;
  clearInterval(S.recTimer);
  const r = S.recorder;
  S.recorder = null;
  el.recBox.hidden = true;
  el.rec.textContent = "Mikrofonla kaydet";
  el.rec.classList.remove("recording");
  el.upload.disabled = false;
  try {
    const { samples, sr } = await r.stop();
    const blob = encodeWav(samples, sr);
    setClip({ blob, bytes: null, name: "Mikrofon kaydı", duration: samples.length / sr, source: "mic" });
  } catch (e) {
    setInputError(`Kayıt alınamadı: ${e?.message || e}`);
    refreshButton();
  }
}
el.rec.addEventListener("click", () => (S.recorder ? stopRec() : startRec()));

function bar(name, v, top) {
  const row = document.createElement("div");
  row.className = top ? "bar top" : "bar";
  const n = document.createElement("span"); n.textContent = name;
  const tr = document.createElement("span"); tr.className = "track";
  const fi = document.createElement("span"); fi.className = "fill"; fi.style.width = `${(100 * v).toFixed(1)}%`;
  tr.append(fi);
  const val = document.createElement("span"); val.className = "v"; val.textContent = fmt(100 * v, 0);
  row.append(n, tr, val);
  return row;
}

function showResult(r) {
  el.result.hidden = false;
  el.label.className = "label";
  const st = r.status;
  if (st === "ok" || st === "uncertain") {
    const top = TR[r.top_label] || r.top_label;
    if (st === "ok") {
      el.label.textContent = TR[r.label] || r.label;
      el.sub.textContent = r.mixed_windows ? `Kayıt ${r.windows.length} parçada değerlendirildi; parçalarda farklı duygular görüldü.` : "";
    } else {
      el.label.textContent = "Belirsiz";
      el.label.className = "label muted";
      el.sub.textContent = `Model emin değil. En yakın tahmin: ${top}.`;
    }
    el.bars.replaceChildren(...r.classes.map((c, i) => [c, r.scores[i], i]).sort((a, b) => b[1] - a[1])
      .map(([c, v, i]) => bar(TR[c] || c, v, i === r.top)));
    el.scoreNote.textContent = r.score_kind === "calibrated_probability"
      ? "Değerler kalibrasyon kümesinde ayarlanmış olasılıklardır; tek bir kayıtta doğruluk garantisi değildir."
      : "Değerler kalibre edilmemiş model skorlarıdır (olasılık ya da doğruluk garantisi değildir).";
    el.details.hidden = false;
  } else {
    el.label.className = "label muted";
    el.label.textContent = ["no_speech", "too_little_speech", "silent"].includes(st) ? "Konuşma algılanamadı" : "Analiz edilemedi";
    el.sub.textContent = r.message || "";
  }
}

el.analyze.addEventListener("click", async () => {
  if (el.analyze.disabled || !S.clip) return;
  const id = ++S.reqId;
  const clip = S.clip;
  S.busy = true;
  S.ctrl = new AbortController();
  refreshButton();
  clearResult();
  setState("Analiz ediliyor…", true);
  try {
    const resp = await fetch("/api/predict", { method: "POST", body: clip.blob, signal: S.ctrl.signal,
      headers: { "Content-Type": clip.blob.type || "application/octet-stream" } });
    const j = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
    if (id !== S.reqId) return; // bu arada yeni kayıt seçildi
    if (!resp.ok) throw new Error(j.error || `HTTP ${resp.status}`);
    showResult(j);
    setState(`${fmt(j.elapsed, 2)} sn'de işlendi.`);
  } catch (e) {
    if (id !== S.reqId || e.name === "AbortError") return;
    setState("");
    setInputError(`${e.message} Tekrar denemek için “Analiz et”e basın.`);
  } finally {
    if (id === S.reqId) { S.busy = false; S.ctrl = null; refreshButton(); }
  }
});

function renderModel() {
  const m = S.status?.model || { state: "waiting" };
  el.model.querySelector(".dot").className = `dot ${m.state}`;
  const text = {
    ready: m.info?.kind === "v2" ? `Model hazır (v2${m.info.calibrated ? ", kalibre" : ""}).` : "Model hazır (eski demo modeli, kalibre değil).",
    loading: "Model yükleniyor…", waiting: "Model yükleniyor…",
  }[m.state] || m.message || "Model kullanılamıyor.";
  el.modelText.textContent = text;
  el.modelText.title = m.message || "";
  const L = limits();
  el.policy.textContent = `Ses yalnız bu bilgisayardaki yerel sunucuda işlenir ve diske kaydedilmez. 3–8 saniyelik net bir konuşma önerilir; `
    + `en az ${fmt(L.min_speech_seconds)} sn konuşma gerekir, en fazla ${L.max_seconds} sn kabul edilir (uzun kayıtlar ${fmt(L.window_seconds || 8, 0)} sn'lik parçalarla değerlendirilir). `
    + `Mikrofon kaydı ${L.record_seconds} sn'de durur.`;
  refreshButton();
}

async function poll() {
  try { S.status = await (await fetch("/api/status")).json(); } catch { /* sunucu kapalı */ }
  renderModel();
  const st = S.status?.model?.state;
  setTimeout(poll, st === "loading" || st === "waiting" ? 2000 : 15000);
}
poll();
