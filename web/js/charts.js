/**
 * High-DPI synchronized Canvas 2D telemetry charts with click/drag seek.
 */

export class TelemetryChart {
  constructor(canvas, { onSeek } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onSeek = onSeek || null;
    this.tSeries = [];
    this.values = [];
    this.threshold = null;
    this.label = "";
    this.unit = "";
    this.color = "#38bdf8";
    this.currentT = 0;
    this.duration = 1;
    this.pad = { left: 42, right: 12, top: 18, bottom: 18 };

    this._bindScrub();
    this._ro = new ResizeObserver(() => this.render());
    this._ro.observe(canvas.parentElement || canvas);
  }

  _bindScrub() {
    let dragging = false;
    const seekAt = (clientX) => {
      if (!this.onSeek || this.duration <= 0) return;
      const rect = this.canvas.getBoundingClientRect();
      const plotW = Math.max(1, rect.width - this.pad.left - this.pad.right);
      const frac = Math.max(0, Math.min(1, (clientX - rect.left - this.pad.left) / plotW));
      const t0 = this.tSeries.length ? this.tSeries[0] : 0;
      this.onSeek(t0 + frac * this.duration);
    };
    this.canvas.addEventListener("pointerdown", (e) => {
      dragging = true;
      this.canvas.setPointerCapture(e.pointerId);
      seekAt(e.clientX);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (dragging) seekAt(e.clientX);
    });
    this.canvas.addEventListener("pointerup", () => {
      dragging = false;
    });
  }

  setSeries({ tSeries, values, threshold = null, label = "", unit = "", color = "#38bdf8" }) {
    this.tSeries = tSeries || [];
    this.values = values || [];
    this.threshold = threshold;
    this.label = label;
    this.unit = unit;
    this.color = color;
    this.duration = this.tSeries.length >= 2
      ? Math.max(1e-3, this.tSeries[this.tSeries.length - 1] - this.tSeries[0])
      : 1;
    this.render();
  }

  setPlayhead(t) {
    this.currentT = t;
    this.render();
  }

  render() {
    const parent = this.canvas.parentElement;
    const w = Math.max(160, parent ? parent.clientWidth : this.canvas.clientWidth);
    const h = Math.max(76, parent ? parent.clientHeight : this.canvas.clientHeight);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.canvas.style.width = `${w}px`;
      this.canvas.style.height = `${h}px`;
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    // Background
    ctx.fillStyle = "#0d1422";
    ctx.fillRect(0, 0, w, h);

    const { left, right, top, bottom } = this.pad;
    const plotW = Math.max(10, w - left - right);
    const plotH = Math.max(10, h - top - bottom);

    if (!this.tSeries.length || !this.values.length) {
      ctx.restore();
      return;
    }

    const t0 = this.tSeries[0];
    let maxVal = 0;
    for (let i = 0; i < this.values.length; i++) {
      const v = this.values[i];
      if (Number.isFinite(v) && v > maxVal) maxVal = v;
    }
    if (this.threshold != null && this.threshold > maxVal) maxVal = this.threshold;
    // Cap extreme jump spikes visually so baseline stays readable
    const yMax = Math.max(0.1, maxVal * 1.15);

    // Horizontal grid lines
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748b";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let step = 0; step <= 2; step++) {
      const frac = step / 2;
      const y = top + plotH * (1 - frac);
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(left + plotW, y);
      ctx.stroke();
      const valLabel = (yMax * frac).toFixed(yMax >= 10 ? 0 : 2);
      ctx.fillText(valLabel, 4, y + 3);
    }

    // Threshold line + danger band
    if (this.threshold != null && this.threshold <= yMax) {
      const ty = top + plotH * (1 - this.threshold / yMax);
      ctx.fillStyle = "rgba(239, 68, 68, 0.08)";
      ctx.fillRect(left, top, plotW, Math.max(0, ty - top));
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "rgba(239, 68, 68, 0.78)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(left, ty);
      ctx.lineTo(left + plotW, ty);
      ctx.stroke();
      ctx.restore();
    }

    // Data curve (adaptive downsampling for 200Hz multi-thousand-frame trajectories)
    const stride = Math.max(1, Math.floor(this.values.length / 1500));
    ctx.beginPath();
    let penDown = false;
    for (let i = 0; i < this.values.length; i += stride) {
      const rawV = this.values[i];
      if (!Number.isFinite(rawV)) {
        penDown = false;
        continue;
      }
      const x = left + ((this.tSeries[i] - t0) / this.duration) * plotW;
      const clamped = Math.max(0, Math.min(yMax, rawV));
      const y = top + plotH * (1 - clamped / yMax);
      if (!penDown) {
        ctx.moveTo(x, y);
        penDown = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.strokeStyle = this.color;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Highlight points above threshold in red
    if (this.threshold != null) {
      ctx.fillStyle = "#ef4444";
      for (let i = 0; i < this.values.length; i += stride) {
        const rawV = this.values[i];
        if (Number.isFinite(rawV) && rawV > this.threshold) {
          const x = left + ((this.tSeries[i] - t0) / this.duration) * plotW;
          const clamped = Math.max(0, Math.min(yMax, rawV));
          const y = top + plotH * (1 - clamped / yMax);
          ctx.fillRect(x - 1.2, y - 1.2, 2.4, 2.4);
        }
      }
    }

    // Playhead cursor
    const fracT = Math.max(0, Math.min(1, (this.currentT - t0) / this.duration));
    const px = left + fracT * plotW;
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(px, top - 2);
    ctx.lineTo(px, top + plotH + 2);
    ctx.stroke();

    // Title + live value
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
    ctx.fillText(this.label, left + 2, 12);

    // Binary search nearest timestamp index (matches findFrameIndexAt even across timestamp gaps)
    let lo = 0;
    let hi = Math.min(this.tSeries.length, this.values.length) - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.tSeries[mid] < this.currentT) lo = mid + 1;
      else hi = mid;
    }
    let curIdx = lo;
    if (curIdx > 0 && Math.abs(this.tSeries[curIdx - 1] - this.currentT) < Math.abs(this.tSeries[curIdx] - this.currentT)) {
      curIdx -= 1;
    }
    const rawCur = this.values[curIdx];
    const curVal = Number.isFinite(rawCur) ? rawCur : 0;
    const isOver = this.threshold != null && curVal > this.threshold;
    ctx.fillStyle = isOver ? "#f87171" : this.color;
    ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    const readout = Number.isFinite(rawCur) ? `${curVal.toFixed(yMax >= 10 ? 1 : 2)} ${this.unit}` : `-- ${this.unit}`;
    const tw = ctx.measureText(readout).width;
    ctx.fillText(readout, left + plotW - tw, 12);

    ctx.restore();
  }
}
