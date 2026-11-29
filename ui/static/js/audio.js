// Tarayıcı tarafı ses işleri: çözme, WAV'a çevirme, dalga biçimi çizimi, kayıt, oynatma, gürültü.

let actx = null;
export function audioCtx() {
  if (!actx) actx = new (window.AudioContext || window.webkitAudioContext)();
  if (actx.state === "suspended") actx.resume();
  return actx;
}

/** Herhangi bir ses dosyasını (wav, mp3, m4a, ogg, webm) mono Float32Array'e çözer. */
export async function decodeToMono(arrayBuffer) {
  const buf = await audioCtx().decodeAudioData(arrayBuffer.slice(0));
  const n = buf.length, ch = buf.numberOfChannels;
  const out = new Float32Array(n);
  for (let c = 0; c < ch; c++) {
    const d = buf.getChannelData(c);
    for (let i = 0; i < n; i++) out[i] += d[i] / ch;
  }
  return { samples: out, sr: buf.sampleRate };
}

/** 16 bit PCM mono WAV. */
export function encodeWav(samples, sr) {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE");
  w(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

// ---------------------------------------------------------------- oynatma
export class Player {
  constructor() { this.src = null; this.t0 = 0; this.dur = 0; this.raf = 0; }
  get playing() { return !!this.src; }
  play(samples, sr, { onTick, onEnd } = {}) {
    this.stop();
    const c = audioCtx();
    const b = c.createBuffer(1, samples.length, sr);
    b.copyToChannel(samples, 0);
    const src = c.createBufferSource();
    src.buffer = b;
    src.connect(c.destination);
    src.onended = () => { if (this.src === src) { this.src = null; cancelAnimationFrame(this.raf); onEnd?.(); } };
    this.src = src; this.t0 = c.currentTime; this.dur = b.duration;
    src.start();
    const tick = () => {
      if (this.src !== src) return;
      onTick?.(Math.min(1, (c.currentTime - this.t0) / this.dur));
      this.raf = requestAnimationFrame(tick);
    };
    tick();
  }
  stop() {
    if (this.src) { const s = this.src; this.src = null; try { s.stop(); } catch { /* zaten durdu */ } }
    cancelAnimationFrame(this.raf);
  }
}

// ---------------------------------------------------------------- dalga biçimi
export class Waveform {
  constructor(canvas) {
    this.canvas = canvas;
    this.samples = null; this.sr = 16000; this.trim = null; this.progress = null;
    this.ro = new ResizeObserver(() => this.draw());
    this.ro.observe(canvas);
  }
  set(samples, sr) { this.samples = samples; this.sr = sr; this.trim = null; this.progress = null; this.draw(); }
  draw() {
    const cv = this.canvas, dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (!W) return;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
    const g = cv.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const mid = H / 2;
    const x = this.samples;
    if (!x || !x.length) return;
    g.fillStyle = "#e6e4dc"; g.fillRect(0, mid, W, 1);
    let peak = 0;
    for (let i = 0; i < x.length; i += 8) peak = Math.max(peak, Math.abs(x[i]));
    const scale = (H / 2 - 6) / Math.max(peak, 0.02);
    const dur = x.length / this.sr;
    const [ta, tb] = this.trim || [0, dur];
    const per = x.length / W;
    for (let px = 0; px < W; px++) {
      const a = Math.floor(px * per), b = Math.min(x.length, Math.floor((px + 1) * per));
      let lo = 0, hi = 0;
      for (let i = a; i < b; i++) { const v = x[i]; if (v < lo) lo = v; if (v > hi) hi = v; }
      const t = (px / W) * dur;
      const inside = t >= ta && t <= tb;
      const played = this.progress != null && px / W <= this.progress;
      g.fillStyle = !inside ? "#cfccc2" : played ? "#174f96" : "#3c3b37";
      const y0 = mid - hi * scale, y1 = mid - lo * scale;
      g.fillRect(px, y0, 1, Math.max(1, y1 - y0));
    }
    if (this.trim) {
      g.fillStyle = "rgba(160, 156, 145, 0.10)";
      g.fillRect(0, 0, (ta / dur) * W, H);
      g.fillRect((tb / dur) * W, 0, W - (tb / dur) * W, H);
      g.strokeStyle = "#a3a097"; g.setLineDash([3, 3]); g.lineWidth = 1;
      for (const t of [ta, tb]) { const px = Math.round((t / dur) * W) + 0.5; g.beginPath(); g.moveTo(px, 4); g.lineTo(px, H - 4); g.stroke(); }
      g.setLineDash([]);
    }
    if (this.progress != null && this.progress > 0 && this.progress < 1) {
      g.fillStyle = "#2a78d6"; g.fillRect(Math.round(this.progress * W), 0, 1.5, H);
    }
  }
  destroy() { this.ro.disconnect(); }
}

// ---------------------------------------------------------------- mikrofon
export class Recorder {
  async start(onLevel) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const c = audioCtx();
    const src = c.createMediaStreamSource(this.stream);
    this.an = c.createAnalyser();
    this.an.fftSize = 1024;
    src.connect(this.an);
    const buf = new Float32Array(this.an.fftSize);
    const loop = () => {
      if (!this.an) return;
      this.an.getFloatTimeDomainData(buf);
      let s = 0;
      for (const v of buf) s += v * v;
      onLevel?.(Math.sqrt(s / buf.length));
      this.raf = requestAnimationFrame(loop);
    };
    loop();
    this.chunks = [];
    const mime = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"].find((m) => window.MediaRecorder?.isTypeSupported?.(m));
    this.mr = new MediaRecorder(this.stream, mime ? { mimeType: mime } : undefined);
    this.mr.ondataavailable = (e) => { if (e.data.size) this.chunks.push(e.data); };
    this.mr.start();
  }
  stop() {
    return new Promise((resolve, reject) => {
      if (!this.mr) return reject(new Error("kayıt başlamadı"));
      this.mr.onstop = async () => {
        cancelAnimationFrame(this.raf);
        this.an = null;
        this.stream.getTracks().forEach((t) => t.stop());
        try {
          const blob = new Blob(this.chunks, { type: this.mr.mimeType });
          resolve(await decodeToMono(await blob.arrayBuffer()));
        } catch (e) { reject(e); }
      };
      this.mr.stop();
    });
  }
  cancel() {
    cancelAnimationFrame(this.raf);
    this.an = null;
    try { this.mr?.stop(); } catch { /* yok */ }
    this.stream?.getTracks().forEach((t) => t.stop());
  }
}

// ---------------------------------------------------------------- gürültü
/** Tohumlu rastgele sayı üreteci (mulberry32) ve Box-Muller ile normal dağılım. */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Pembe gürültü (Paul Kellet süzgeci, ~1/f güç), sıfır ortalama, birim std. */
export function pinkNoise(n, seed = 1) {
  const r = rng(seed);
  const out = new Float32Array(n);
  let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
  for (let i = 0; i < n; i++) {
    const u1 = Math.max(r(), 1e-12), u2 = r();
    const w = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    b0 = 0.99886 * b0 + w * 0.0555179; b1 = 0.99332 * b1 + w * 0.0750759;
    b2 = 0.969 * b2 + w * 0.153852; b3 = 0.8665 * b3 + w * 0.3104856;
    b4 = 0.55 * b4 + w * 0.5329522; b5 = -0.7616 * b5 - w * 0.016898;
    out[i] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
    b6 = w * 0.115926;
  }
  let m = 0;
  for (const v of out) m += v;
  m /= n;
  let sd = 0;
  for (let i = 0; i < n; i++) { out[i] -= m; sd += out[i] * out[i]; }
  sd = Math.sqrt(sd / n) || 1;
  for (let i = 0; i < n; i++) out[i] /= sd;
  return out;
}

/** augment.add_noise ile aynı: sinyal gücüne göre SNR ayarı, tepe 0,99'u geçerse ölçekle. */
export function addNoise(samples, snrDb, seed = 1) {
  const n = samples.length;
  const noise = pinkNoise(n, seed);
  let p = 0;
  for (const v of samples) p += v * v;
  p = p / n + 1e-12;
  const k = Math.sqrt(p / 10 ** (snrDb / 10));
  const out = new Float32Array(n);
  let peak = 0;
  for (let i = 0; i < n; i++) { out[i] = samples[i] + noise[i] * k; peak = Math.max(peak, Math.abs(out[i])); }
  if (peak > 0.99) for (let i = 0; i < n; i++) out[i] *= 0.99 / peak;
  return out;
}
