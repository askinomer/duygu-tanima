// Küçük SVG grafik kütüphanesi: yatay/dikey çubuk, çizgi, histogram ve ısı tablosu.
// Grafikler kapsayıcının genişliğine göre yeniden çizilir (ResizeObserver).

import { h, fmt } from "./util.js";

const NS = "http://www.w3.org/2000/svg";

export function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === "text") el.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c) el.appendChild(c);
  return el;
}

/** Kapsayıcı genişliği değiştikçe draw(width) ile yeniden çizer. */
export function responsive(el, draw, cleanup) {
  let last = 0;
  const run = (force) => {
    const w = Math.round(el.clientWidth);
    if (w > 0 && (force || Math.abs(w - last) > 2)) {
      last = w;
      el.replaceChildren(draw(w));
    }
  };
  const ro = new ResizeObserver(() => run(false));
  ro.observe(el);
  requestAnimationFrame(() => run(false));
  if (cleanup) cleanup.push(() => ro.disconnect());
  return { redraw: () => run(true) };
}

export function chartBox(draw, cleanup, minHeight) {
  const el = h("div", { class: "chart-box", style: minHeight ? { minHeight: `${minHeight}px` } : null });
  const ctl = responsive(el, draw, cleanup);
  el.redraw = ctl.redraw;
  return el;
}

// ---------------------------------------------------------------- ipucu kutusu
const tipEl = () => document.getElementById("tip");
export function showTip(evt, html) {
  const t = tipEl();
  t.innerHTML = html;
  t.classList.add("on");
  moveTip(evt);
}
export function moveTip(evt) {
  const t = tipEl();
  const pad = 14;
  const w = t.offsetWidth, hgt = t.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
  if (y + hgt > window.innerHeight - 8) y = evt.clientY - hgt - pad;
  t.style.left = `${x}px`;
  t.style.top = `${y}px`;
}
export function hideTip() { tipEl().classList.remove("on"); }
export function tip(el, html) {
  el.addEventListener("mouseenter", (e) => showTip(e, typeof html === "function" ? html() : html));
  el.addEventListener("mousemove", moveTip);
  el.addEventListener("mouseleave", hideTip);
  return el;
}

// ---------------------------------------------------------------- ölçek
export const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo;
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((st) => span / st <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

// ---------------------------------------------------------------- yatay çubuk
/**
 * rows: [{label, sub, value, sd, color, tip}]
 */
export function hbars({ width, rows, max = 100, chance, chanceLabel, labelW = 210, rowH = 40, decimals = 1, unit = "" }) {
  const stacked = width < 560; // dar ekranda etiket çubuğun üstünde
  if (stacked) rowH = Math.max(rowH, 50);
  const left = stacked ? 4 : Math.min(labelW, Math.max(120, width * 0.36));
  const right = 64, top = chance != null ? 22 : 6, bottom = 26;
  const H = top + rows.length * rowH + bottom;
  const x = lin(0, max, left, width - right);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${width} ${H}`, width, height: H });
  for (const t of niceTicks(0, max, width < 520 ? 4 : 5)) {
    svg.append(s("line", { x1: x(t), x2: x(t), y1: top - 4, y2: H - bottom, class: "grid" }),
      s("text", { x: x(t), y: H - 8, "text-anchor": "middle", class: "axis-label", text: fmt(t, 0) }));
  }
  rows.forEach((r, i) => {
    const y0 = top + i * rowH, bh = Math.min(16, rowH * 0.42), cy = stacked ? y0 + rowH - bh / 2 - 6 : y0 + rowH / 2;
    const g = s("g", { class: "series" });
    if (stacked) {
      const t = s("text", { x: left, y: y0 + 15, class: "cat strong", text: r.label });
      if (r.sub) t.append(s("tspan", { class: "axis-label", style: "font-weight:400", text: `  ${r.sub}` }));
      g.append(t);
    } else {
      g.append(s("text", { x: left - 12, y: r.sub ? cy - 3 : cy + 4, "text-anchor": "end", class: "cat strong", text: r.label }));
      if (r.sub) g.append(s("text", { x: left - 12, y: cy + 12, "text-anchor": "end", class: "axis-label", text: r.sub }));
    }
    g.append(s("rect", { x: x(0), y: cy - bh / 2, width: Math.max(0, x(r.value) - x(0)), height: bh, fill: r.color, rx: 1.5, class: "bar" }));
    let end = x(r.value);
    if (r.sd) {
      const a = x(Math.max(0, r.value - r.sd)), b = x(Math.min(max, r.value + r.sd));
      g.append(s("line", { x1: a, x2: b, y1: cy, y2: cy, stroke: "#3b3a36", "stroke-width": 1 }),
        s("line", { x1: a, x2: a, y1: cy - 4, y2: cy + 4, stroke: "#3b3a36" }),
        s("line", { x1: b, x2: b, y1: cy - 4, y2: cy + 4, stroke: "#3b3a36" }));
      end = b;
    }
    g.append(s("text", { x: end + 7, y: cy + 4, class: "val", text: fmt(r.value, decimals) + unit }));
    const hit = s("rect", { x: 0, y: y0, width, height: rowH, class: "hit" });
    if (r.tip) tip(hit, r.tip);
    g.append(hit);
    svg.append(g);
  });
  svg.append(s("line", { x1: x(0), x2: x(0), y1: top - 4, y2: H - bottom, class: "base" }));
  if (chance != null) {
    svg.append(s("line", { x1: x(chance), x2: x(chance), y1: top - 6, y2: H - bottom, class: "ref" }),
      s("text", { x: x(chance) + 4, y: top - 9, class: "axis-label", text: chanceLabel || `şans ${fmt(chance, 1)}` }));
  }
  return svg;
}

// ---------------------------------------------------------------- dikey gruplu çubuk
/**
 * categories: [label], series: [{name, color, values[], sd?[]}]
 */
export function vbars({ width, height = 300, categories, series, yMax = 100, yMin = 0, yLabel, ref, refLabel, refLeft = false,
  valueLabels = true, decimals = 1, rotate = null, tips, onBar, ticks, groupGap = 0.24, fmtY }) {
  const rot = rotate ?? (width / categories.length < 70);
  const left = 46, right = 10, top = 18, bottom = rot ? 70 : 34;
  const W = width, H = height;
  const x0 = left, x1 = W - right;
  const band = (x1 - x0) / categories.length;
  const inner = band * (1 - groupGap);
  const bw = inner / series.length;
  const y = lin(yMin, yMax, H - bottom, top);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H });
  for (const t of ticks || niceTicks(yMin, yMax, 5)) {
    svg.append(s("line", { x1: x0, x2: x1, y1: y(t), y2: y(t), class: "grid" }),
      s("text", { x: x0 - 8, y: y(t) + 4, "text-anchor": "end", class: "axis-label", text: fmtY ? fmtY(t) : fmt(t, 0) }));
  }
  if (yLabel) svg.append(s("text", { x: 12, y: top + (H - top - bottom) / 2, transform: `rotate(-90 12 ${top + (H - top - bottom) / 2})`, "text-anchor": "middle", class: "axis-label", text: yLabel }));
  const showVals = valueLabels && bw >= 24;
  categories.forEach((cat, ci) => {
    const gx = x0 + ci * band + (band - inner) / 2;
    series.forEach((sr, si) => {
      const v = sr.values[ci];
      if (v == null || Number.isNaN(v)) return;
      const bx = gx + si * bw + 1, w = Math.max(1, bw - 2);
      const g = s("g", { class: "series" });
      g.append(s("rect", { x: bx, y: Math.min(y(v), y(yMin)), width: w, height: Math.abs(y(yMin) - y(v)), fill: sr.color, rx: 1.5, class: "bar", opacity: sr.opacity ?? 1 }));
      let top_ = y(v);
      const sd = sr.sd?.[ci];
      if (sd) {
        const a = y(Math.min(yMax, v + sd)), b = y(Math.max(yMin, v - sd)), cx = bx + w / 2;
        g.append(s("line", { x1: cx, x2: cx, y1: a, y2: b, stroke: "#3b3a36" }),
          s("line", { x1: cx - 3, x2: cx + 3, y1: a, y2: a, stroke: "#3b3a36" }),
          s("line", { x1: cx - 3, x2: cx + 3, y1: b, y2: b, stroke: "#3b3a36" }));
        top_ = a;
      }
      if (showVals) g.append(s("text", { x: bx + w / 2, y: top_ - 5, "text-anchor": "middle", class: "val", text: fmt(v, decimals) }));
      const hit = s("rect", { x: bx, y: top, width: w, height: H - bottom - top, class: "hit", style: onBar ? "cursor:pointer" : null });
      if (tips) tip(hit, () => tips(ci, si));
      if (onBar) hit.addEventListener("click", () => onBar(ci, si));
      g.append(hit);
      svg.append(g);
    });
    const cx = x0 + ci * band + band / 2;
    if (rot) svg.append(s("text", { x: cx, y: H - bottom + 14, "text-anchor": "end", transform: `rotate(-35 ${cx} ${H - bottom + 14})`, class: "cat", text: cat }));
    else svg.append(s("text", { x: cx, y: H - bottom + 19, "text-anchor": "middle", class: "cat", text: cat }));
  });
  svg.append(s("line", { x1: x0, x2: x1, y1: y(yMin), y2: y(yMin), class: "base" }));
  if (ref != null) {
    svg.append(s("line", { x1: x0, x2: x1, y1: y(ref), y2: y(ref), class: "ref" }));
    if (refLabel) svg.append(s("text", { x: refLeft ? x0 + 4 : x1, y: y(ref) - 5, "text-anchor": refLeft ? "start" : "end", class: "axis-label", text: refLabel }));
  }
  return svg;
}

// ---------------------------------------------------------------- çizgi
/**
 * xs: sayısal x değerleri (ortak) ya da series[i].xs
 * series: [{name, color, values, xs?, band?: [lo[], hi[]], width?, opacity?, dash?, marker?, endLabel?}]
 */
export function lines({ width, height = 280, xs, xMin, xMax, xTicks, xFmt, xLabel, yMin = 0, yMax = 100, yTicks, yLabel,
  series, refs = [], marks = [], tips, fmtY, catLabels }) {
  const left = 46, right = series.some((s_) => s_.endLabel) ? 92 : 16, top = 16, bottom = xLabel ? 46 : 30;
  const W = width, H = height;
  const allX = xs || series.flatMap((s_) => s_.xs);
  const lo = xMin ?? Math.min(...allX), hi = xMax ?? Math.max(...allX);
  const pad = catLabels ? 0.5 : 0;
  const x = lin(lo - pad, hi + pad, left, W - right);
  const y = lin(yMin, yMax, H - bottom, top);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H });
  for (const t of yTicks || niceTicks(yMin, yMax, 5)) {
    svg.append(s("line", { x1: left, x2: W - right, y1: y(t), y2: y(t), class: "grid" }),
      s("text", { x: left - 8, y: y(t) + 4, "text-anchor": "end", class: "axis-label", text: fmtY ? fmtY(t) : fmt(t, 0) }));
  }
  const xt = xTicks || (catLabels ? catLabels.map((_, i) => i) : niceTicks(lo, hi, Math.min(10, Math.floor(W / 70))));
  for (const t of xt) {
    svg.append(s("text", { x: x(t), y: H - bottom + 18, "text-anchor": "middle", class: catLabels ? "cat" : "axis-label",
      text: catLabels ? catLabels[t] : (xFmt ? xFmt(t) : fmt(t, 0)) }));
  }
  svg.append(s("line", { x1: left, x2: W - right, y1: H - bottom, y2: H - bottom, class: "base" }));
  if (xLabel) svg.append(s("text", { x: left + (W - left - right) / 2, y: H - 6, "text-anchor": "middle", class: "axis-label", text: xLabel }));
  if (yLabel) svg.append(s("text", { x: 12, y: top + (H - top - bottom) / 2, transform: `rotate(-90 12 ${top + (H - top - bottom) / 2})`, "text-anchor": "middle", class: "axis-label", text: yLabel }));
  for (const r of refs) {
    svg.append(s("line", { x1: left, x2: W - right, y1: y(r.y), y2: y(r.y), class: "ref", stroke: r.color || null }));
    if (r.label) svg.append(s("text", { x: r.labelLeft ? left + 6 : W - right - 4, y: y(r.y) - 5, "text-anchor": r.labelLeft ? "start" : "end", class: "axis-label", text: r.label }));
  }
  const endLabels = [];
  for (const sr of series) {
    const sx = sr.xs || xs;
    if (sr.band) {
      const [blo, bhi] = sr.band;
      const pts = sx.map((v, i) => `${x(v)},${y(bhi[i])}`).concat(sx.map((v, i) => `${x(v)},${y(blo[i])}`).reverse());
      svg.append(s("polygon", { points: pts.join(" "), fill: sr.color, opacity: 0.13 }));
    }
    const d = sx.map((v, i) => (sr.values[i] == null ? null : `${x(v)},${y(sr.values[i])}`)).filter(Boolean);
    svg.append(s("polyline", { points: d.join(" "), fill: "none", stroke: sr.color, "stroke-width": sr.width ?? 2,
      opacity: sr.opacity ?? 1, "stroke-dasharray": sr.dash || null, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    if (sr.marker !== false) {
      sx.forEach((v, i) => {
        if (sr.values[i] == null) return;
        const c = s("circle", { cx: x(v), cy: y(sr.values[i]), r: sr.markerR ?? 3.2, fill: "#fff", stroke: sr.color, "stroke-width": 1.8, opacity: sr.opacity ?? 1 });
        svg.append(c);
      });
    }
    if (sr.endLabel) {
      const i = sr.values.length - 1;
      endLabels.push({ y: y(sr.values[i]), x: x(sx[i]) + 8, text: sr.endLabel, color: sr.color });
    }
  }
  // uç etiketlerinin üst üste binmesini önle
  endLabels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < endLabels.length; i++) if (endLabels[i].y - endLabels[i - 1].y < 14) endLabels[i].y = endLabels[i - 1].y + 14;
  for (const l of endLabels) svg.append(s("text", { x: l.x, y: l.y + 4, class: "val", fill: l.color, style: `fill:${l.color};font-weight:600`, text: l.text }));
  for (const m of marks) {
    svg.append(s("circle", { cx: x(m.x), cy: y(m.y), r: m.r || 5, fill: m.color || "#1f1e1c", stroke: "#fff", "stroke-width": 1.5 }));
    if (m.label) svg.append(s("text", { x: x(m.x) + (m.dx ?? 8), y: y(m.y) + (m.dy ?? -8), "text-anchor": m.anchor || "start", class: "val", style: "font-weight:600", text: m.label }));
  }
  if (tips) {
    // dikey tarama: en yakın x değerinde ipucu
    const grid = xs || series[0].xs;
    const hl = s("line", { y1: top, y2: H - bottom, stroke: "#c9c6bb", "stroke-width": 1, opacity: 0 });
    svg.append(hl);
    const hit = s("rect", { x: left, y: top, width: W - left - right, height: H - top - bottom, class: "hit" });
    hit.addEventListener("mousemove", (e) => {
      const r = svg.getBoundingClientRect();
      const px = (e.clientX - r.left) * (W / r.width);
      let best = 0;
      grid.forEach((v, i) => { if (Math.abs(x(v) - px) < Math.abs(x(grid[best]) - px)) best = i; });
      hl.setAttribute("x1", x(grid[best])); hl.setAttribute("x2", x(grid[best])); hl.setAttribute("opacity", 1);
      showTip(e, tips(best));
    });
    hit.addEventListener("mouseleave", () => { hideTip(); hl.setAttribute("opacity", 0); });
    svg.append(hit);
  }
  return svg;
}

// ---------------------------------------------------------------- histogram
export function histogram({ width, height = 220, step, series, xMax, xLabel, yLabel }) {
  const n = Math.ceil(xMax / step);
  const left = 42, right = 10, top = 12, bottom = 42;
  const yMaxRaw = Math.max(...series.flatMap((s_) => s_.counts.slice(0, n)));
  const yMax = niceTicks(0, yMaxRaw, 4).at(-1) < yMaxRaw ? yMaxRaw * 1.1 : niceTicks(0, yMaxRaw, 4).at(-1);
  const x = lin(0, xMax, left, width - right);
  const y = lin(0, yMax, height - bottom, top);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, width, height });
  for (const t of niceTicks(0, yMax, 4)) {
    svg.append(s("line", { x1: left, x2: width - right, y1: y(t), y2: y(t), class: "grid" }),
      s("text", { x: left - 8, y: y(t) + 4, "text-anchor": "end", class: "axis-label", text: fmt(t, 0) }));
  }
  for (let t = 0; t <= xMax; t += 1) svg.append(s("text", { x: x(t), y: height - bottom + 16, "text-anchor": "middle", class: "axis-label", text: fmt(t, 0) }));
  for (const sr of series) {
    for (let i = 0; i < n; i++) {
      const c = sr.counts[i] || 0;
      if (!c) continue;
      const r = s("rect", { x: x(i * step) + 0.5, y: y(c), width: Math.max(1, x(step) - x(0) - 1), height: y(0) - y(c), fill: sr.color, opacity: 0.62 });
      tip(r, `<div class="t">${sr.name}</div>${fmt(i * step, 2)}–${fmt((i + 1) * step, 2)} sn: <b>${c}</b> kayıt`);
      svg.append(r);
    }
  }
  svg.append(s("line", { x1: left, x2: width - right, y1: y(0), y2: y(0), class: "base" }));
  if (xLabel) svg.append(s("text", { x: left + (width - left - right) / 2, y: height - 6, "text-anchor": "middle", class: "axis-label", text: xLabel }));
  if (yLabel) svg.append(s("text", { x: 11, y: top + (height - top - bottom) / 2, transform: `rotate(-90 11 ${top + (height - top - bottom) / 2})`, "text-anchor": "middle", class: "axis-label", text: yLabel }));
  return svg;
}

// ---------------------------------------------------------------- ısı tablosu (HTML)
const RAMP = ["#ffffff", "#eaf2fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"];
function hex(c) { return [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)); }
export function ramp(t) {
  t = Math.max(0, Math.min(1, t));
  const p = t * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(p)), f = p - i;
  const a = hex(RAMP[i]), b = hex(RAMP[i + 1]);
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
}

/**
 * rows/cols: etiketler; cell(i, j) -> {v: 0..1 renk, text, sub, tip, cls}
 */
export function heatTable({ rows, cols, cell, onCell, cls = "", rowAxis, colAxis, selected }) {
  const head = h("tr", null, h("th", { class: "axis" , html: rowAxis && colAxis ? `${rowAxis} ↓ &nbsp; ${colAxis} →` : "" }), cols.map((c) => h("th", { html: c })));
  const body = rows.map((r, i) => h("tr", null, h("th", { html: r }), cols.map((_, j) => {
    const c = cell(i, j);
    if (!c) return h("td", null);
    const td = h("td", {
      class: [onCell ? "click" : "", selected && selected[0] === i && selected[1] === j ? "sel" : "", c.cls || ""].join(" "),
      style: { background: c.bg || ramp(c.v), color: c.fg || (c.v > 0.55 ? "#fff" : "#1f1e1c") },
    }, c.text ?? "", c.sub ? h("span", { class: "s" }, c.sub) : null);
    if (c.tip) tip(td, c.tip);
    if (onCell) td.addEventListener("click", () => { hideTip(); onCell(i, j); });
    return td;
  })));
  return h("div", { class: "heat-wrap" }, h("table", { class: `heat ${cls}` }, h("thead", null, head), h("tbody", null, body)));
}

/** Olasılık çubukları (HTML). trueIdx: gerçek sınıf, labels: Türkçe adlar. */
export function probBars(labels, probs, { trueIdx = null, order = null } = {}) {
  const idx = order || labels.map((_, i) => i);
  const top = probs.indexOf(Math.max(...probs));
  return h("div", { class: "probs" }, idx.map((i) => [
    h("div", { class: `lab ${i === trueIdx ? "true" : ""}`, title: i === trueIdx ? "gerçek etiket" : null }, labels[i] + (i === trueIdx ? " ●" : "")),
    h("div", { class: "track" }, h("div", { class: `fill ${i === top ? "top" : ""} ${i === top && trueIdx != null && top !== trueIdx ? "wrong" : ""}`, style: { width: `${(100 * probs[i]).toFixed(1)}%` } })),
    h("div", { class: "pv" }, `%${fmt(100 * probs[i], probs[i] < 0.1 && probs[i] > 0 ? 1 : 0)}`),
  ]));
}
