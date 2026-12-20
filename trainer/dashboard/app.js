/* Pawnstorm training dashboard - vanilla JS, no external dependencies. */
(() => {
  "use strict";

  const REFRESH_MS = 2000;
  const HISTORY_LIMIT = 600;

  const $ = (id) => document.getElementById(id);

  const state = {
    busy: false,
    latest: {},
    metrics: [],
    online: false,
    lastUpdate: null,
  };

  const nf = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
  const nf1 = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
  const nf3 = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });

  const isNum = (v) => typeof v === "number" && Number.isFinite(v);
  const isText = (v) => typeof v === "string" && v.length > 0;

  /* ------------------------------------------------------------ helpers */

  function setValue(id, raw, format) {
    const el = $(id);
    if (!el) return;
    const missing =
      raw === undefined ||
      raw === null ||
      raw === "" ||
      (typeof raw === "number" && !Number.isFinite(raw));
    if (missing) {
      el.textContent = "–";
      el.classList.add("is-missing");
      el.title = "No data yet";
      return;
    }
    el.classList.remove("is-missing");
    el.title = "";
    el.textContent = format ? format(raw) : String(raw);
  }

  function setText(id, text) {
    const el = $(id);
    if (!el) return;
    const missing = text === undefined || text === null || text === "";
    el.textContent = missing ? "–" : String(text);
    el.classList.toggle("is-missing", missing);
  }

  function formatInt(v) {
    return nf.format(v);
  }

  function formatRate(v) {
    return nf1.format(v);
  }

  function formatLoss(v) {
    return nf3.format(v);
  }

  function formatElo(v) {
    return nf1.format(v);
  }

  function formatUtil(v) {
    return isNum(v) ? `${nf1.format(v)}%` : "–";
  }

  function formatWinRate(v) {
    if (!isNum(v)) return "–";
    const pct = Math.abs(v) <= 1 ? v * 100 : v;
    return `${nf1.format(pct)}%`;
  }

  function formatMb(v) {
    if (!isNum(v)) return "–";
    if (Math.abs(v) >= 1024) return `${(v / 1024).toFixed(1)} GB`;
    return `${nf.format(v)} MB`;
  }

  function formatTime(ts) {
    if (!isNum(ts)) return "–";
    return new Date(ts * 1000).toLocaleTimeString([], { hour12: false });
  }

  function formatDuration(seconds) {
    if (!isNum(seconds) || seconds < 0) return "–";
    const s = Math.floor(seconds);
    const days = Math.floor(s / 86400);
    const hours = Math.floor((s % 86400) / 3600);
    const minutes = Math.floor((s % 3600) / 60);
    const secs = s % 60;
    if (days) return `${days}d ${hours}h ${minutes}m`;
    if (hours) return `${hours}h ${minutes}m ${String(secs).padStart(2, "0")}s`;
    if (minutes) return `${minutes}m ${String(secs).padStart(2, "0")}s`;
    return `${secs}s`;
  }

  function setMeter(id, value) {
    const el = $(id);
    if (!el) return;
    const pct = isNum(value) ? Math.max(0, Math.min(100, value)) : 0;
    el.style.width = `${pct}%`;
    el.classList.toggle("is-warn", isNum(value) && pct >= 85);
  }

  /* ------------------------------------------------------------- network */

  async function fetchJSON(url, options) {
    const res = await fetch(url, { cache: "no-store", ...options });
    let payload = null;
    try {
      payload = await res.json();
    } catch (err) {
      payload = null;
    }
    if (!res.ok) {
      const message =
        payload && payload.error ? payload.error : `${res.status} ${res.statusText}`;
      throw new Error(message);
    }
    if (payload === null) throw new Error(`invalid JSON from ${url}`);
    return payload;
  }

  async function refresh() {
    if (state.busy) return;
    state.busy = true;
    try {
      const [latest, history] = await Promise.all([
        fetchJSON("/api/state"),
        fetchJSON(`/api/metrics?limit=${HISTORY_LIMIT}`),
      ]);
      state.latest = latest && typeof latest === "object" ? latest : {};
      state.metrics = Array.isArray(history) ? history : [];
      state.online = true;
      state.lastUpdate = Date.now();
    } catch (err) {
      state.online = false;
      console.warn("dashboard refresh failed:", err);
    } finally {
      state.busy = false;
      render();
    }
  }

  let feedbackTimer = null;

  function setFeedback(message, kind) {
    const el = $("control-feedback");
    if (!el) return;
    el.textContent = message || "";
    el.classList.toggle("is-ok", kind === "ok");
    el.classList.toggle("is-error", kind === "error");
    clearTimeout(feedbackTimer);
    if (message) {
      feedbackTimer = setTimeout(() => {
        el.textContent = "";
        el.classList.remove("is-ok", "is-error");
      }, 8000);
    }
  }

  async function sendControl(action, button) {
    if (!action) return;
    button.disabled = true;
    setFeedback(`Sending “${action}”…`, "");
    try {
      const res = await fetchJSON("/api/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action }),
      });
      const when = isNum(res.requested_at)
        ? new Date(res.requested_at * 1000).toLocaleTimeString()
        : "now";
      if (res.demo) {
        setFeedback(`${action} acknowledged at ${when} · demo mode, nothing written`, "ok");
      } else {
        setFeedback(`${action} requested at ${when} · control.json updated`, "ok");
      }
    } catch (err) {
      setFeedback(`${action} failed: ${err.message}`, "error");
    } finally {
      button.disabled = false;
    }
  }

  /* ------------------------------------------------------------ rendering */

  function renderConnection() {
    const el = $("conn-badge");
    if (!el) return;
    el.classList.remove("is-connecting", "is-online", "is-offline");
    if (state.online) {
      el.classList.add("is-online");
      el.textContent = "live";
    } else if (state.lastUpdate) {
      el.classList.add("is-offline");
      el.textContent = "offline";
    } else {
      el.classList.add("is-connecting");
      el.textContent = "connecting…";
    }
  }

  const STATUSES = ["idle", "running", "paused", "saving", "stopped", "error"];

  function renderStatus(status) {
    const pill = $("status-pill");
    if (!pill) return;
    const value = isText(status) ? status.toLowerCase() : "unknown";
    const cls = STATUSES.includes(value) ? value : "idle";
    pill.className = `pill pill-${cls}`;
    pill.textContent = value;
  }

  function renderCards(d) {
    setValue("card-iteration", d.iteration, formatInt);
    const sub = [];
    if (isNum(d.gen)) sub.push(`gen ${d.gen}`);
    if (isText(d.model)) sub.push(d.model);
    setText("card-iteration-sub", sub.join(" · ") || null);

    setValue("card-games", d.games_total, formatInt);
    setValue("card-gps", d.games_per_sec, formatRate);
    setValue("card-pps", d.positions_per_sec, formatRate);
    setValue("card-sps", d.samples_per_sec, formatRate);
    setValue("card-winrate", d.win_rate, formatWinRate);
    setValue("card-elo", d.elo, formatElo);
    setValue("card-best-elo", d.best_elo, formatElo);
  }

  function renderLosses(d) {
    setValue("loss-total", d.loss, formatLoss);
    setValue("loss-value", d.value_loss, formatLoss);
    setValue("loss-policy", d.policy_loss, formatLoss);
  }

  function renderHardware(d) {
    setValue("hw-cpu", d.cpu_util, formatUtil);
    setValue("hw-gpu", d.gpu_util, formatUtil);
    setMeter("meter-cpu", d.cpu_util);
    setMeter("meter-gpu", d.gpu_util);
    setValue("hw-ram", d.ram_mb, formatMb);
    setValue("hw-vram", d.vram_mb, formatMb);
    setText("hw-device", isText(d.device) ? d.device.toUpperCase() : null);
    setText("hw-workers", d.selfplay_workers);
    setValue("hw-hash", d.hash_mb, (v) => `${nf.format(v)} MB`);
  }

  function renderModel(d) {
    const gen = isNum(d.gen) ? d.gen : null;
    const modelName = isText(d.model)
      ? d.model
      : gen !== null
        ? `gen${String(gen).padStart(3, "0")}`
        : null;

    setText("model-current-name", modelName);
    setValue("model-current-elo", d.elo, formatElo);
    const currentDetail = [];
    if (gen !== null) currentDetail.push(`gen ${gen}`);
    if (isNum(d.iteration)) currentDetail.push(`iteration ${d.iteration}`);
    setText("model-current-detail", currentDetail.join(" · ") || null);

    const bestGen = isNum(d.best_gen) ? d.best_gen : null;
    setText(
      "model-best-name",
      bestGen !== null ? `gen${String(bestGen).padStart(3, "0")}` : null,
    );
    setValue("model-best-elo", d.best_elo, formatElo);
    setText("model-best-detail", bestGen !== null ? `generation ${bestGen}` : null);

    const deltaEl = $("model-delta");
    if (deltaEl) {
      if (isNum(d.elo) && isNum(d.best_elo)) {
        const delta = d.elo - d.best_elo;
        deltaEl.textContent = `${delta >= 0 ? "+" : ""}${nf1.format(delta)}`;
        deltaEl.className = `delta ${delta >= 0 ? "pos" : "neg"}`;
      } else {
        deltaEl.textContent = "–";
        deltaEl.className = "delta";
      }
    }

    const evalBits = [];
    if (isNum(d.eval_games)) evalBits.push(`${nf.format(d.eval_games)} games`);
    if (isNum(d.eval_score)) evalBits.push(formatWinRate(d.eval_score));
    setText("model-eval", evalBits.join(" · ") || null);
  }

  function renderRun(d) {
    setText("run-status", d.status);
    setText("run-started", isNum(d.started_at) ? formatTime(d.started_at) : null);
    setText(
      "run-uptime",
      isNum(d.started_at) ? formatDuration(Date.now() / 1000 - d.started_at) : null,
    );
    const updated = isNum(d.updated_at) ? d.updated_at : d.ts;
    setText("run-updated", isNum(updated) ? formatTime(updated) : null);
    setText(
      "run-iter",
      isNum(d.iteration) || isNum(d.gen)
        ? `${isNum(d.iteration) ? d.iteration : "–"} / gen ${isNum(d.gen) ? d.gen : "–"}`
        : null,
    );
    setText("run-best-gen", d.best_gen);
  }

  function renderFooter() {
    const when = state.lastUpdate
      ? new Date(state.lastUpdate).toLocaleTimeString()
      : null;
    setText(
      "footer-updated",
      state.online
        ? `last refresh ${when} · ${state.metrics.length} history points`
        : when
          ? `offline · last data ${when}`
          : "waiting for data…",
    );
  }

  /* ---------------------------------------------------------------- chart */

  function cssVar(name, fallback) {
    const value = getComputedStyle(document.documentElement)
      .getPropertyValue(name)
      .trim();
    return value || fallback;
  }

  function chartData() {
    const rows = Array.isArray(state.metrics) ? state.metrics : [];
    const elo = [];
    const best = [];
    rows.forEach((row, index) => {
      if (!row || typeof row !== "object") return;
      const x = isNum(row.ts) ? row.ts : index;
      if (isNum(row.elo)) elo.push({ x, y: row.elo });
      if (isNum(row.best_elo)) best.push({ x, y: row.best_elo });
    });
    return { elo, best };
  }

  function formatAxisX(x) {
    if (x > 1e6) {
      return new Date(x * 1000).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      });
    }
    return nf.format(x);
  }

  function drawLine(ctx, points, sx, sy, color, width, dash) {
    if (!points.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash || []);
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    points.forEach((p, i) => {
      const x = sx(p.x);
      const y = sy(p.y);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  }

  function drawChart() {
    const canvas = $("strength-chart");
    if (!canvas || !canvas.getContext) return;
    const ctx = canvas.getContext("2d");
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(300, Math.floor(rect.width));
    const height = Math.max(160, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    if (
      canvas.width !== Math.floor(width * dpr) ||
      canvas.height !== Math.floor(height * dpr)
    ) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const colors = {
      accent: cssVar("--accent", "#4cc9a4"),
      muted: cssVar("--muted", "#8b98a9"),
      grid: cssVar("--border-soft", "rgba(139,152,169,0.14)"),
      text: cssVar("--text", "#e6edf3"),
    };
    const font = getComputedStyle(document.body).fontFamily || "sans-serif";

    const { elo, best } = chartData();
    const all = elo.concat(best);
    const meta = $("chart-meta");
    const pointCount = Math.max(elo.length, best.length);
    if (meta) meta.textContent = pointCount ? `${nf.format(pointCount)} pts` : "no history";

    if (!all.length) {
      ctx.fillStyle = colors.muted;
      ctx.font = `13px ${font}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("Waiting for strength data…", width / 2, height / 2);
      return;
    }

    const pad = { top: 16, right: 12, bottom: 26, left: 48 };
    const plotW = Math.max(10, width - pad.left - pad.right);
    const plotH = Math.max(10, height - pad.top - pad.bottom);

    let xMin = Math.min(...all.map((p) => p.x));
    let xMax = Math.max(...all.map((p) => p.x));
    if (xMin === xMax) {
      xMin -= 1;
      xMax += 1;
    }
    let yMin = Math.min(...all.map((p) => p.y));
    let yMax = Math.max(...all.map((p) => p.y));
    if (yMin === yMax) {
      yMin -= 10;
      yMax += 10;
    }
    const yPad = (yMax - yMin) * 0.12;
    yMin -= yPad;
    yMax += yPad;

    const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
    const sy = (y) => pad.top + (1 - (y - yMin) / (yMax - yMin)) * plotH;

    // horizontal grid + y labels
    const ticks = 4;
    ctx.font = `11px ${font}`;
    ctx.lineWidth = 1;
    for (let i = 0; i <= ticks; i++) {
      const y = pad.top + (plotH * i) / ticks;
      ctx.strokeStyle = colors.grid;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();

      const value = yMax - ((yMax - yMin) * i) / ticks;
      ctx.fillStyle = colors.muted;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(nf.format(value), pad.left - 8, y);
    }

    // x labels
    const labelCount = width < 520 ? 2 : 3;
    ctx.textBaseline = "top";
    for (let i = 0; i < labelCount; i++) {
      const frac = labelCount === 1 ? 0 : i / (labelCount - 1);
      const x = pad.left + frac * plotW;
      const value = xMin + frac * (xMax - xMin);
      ctx.textAlign = i === 0 ? "left" : i === labelCount - 1 ? "right" : "center";
      ctx.fillStyle = colors.muted;
      ctx.fillText(formatAxisX(value), x, height - pad.bottom + 8);
    }

    // area under the Elo line
    if (elo.length > 1) {
      const gradient = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
      gradient.addColorStop(0, "rgba(76, 201, 164, 0.22)");
      gradient.addColorStop(1, "rgba(76, 201, 164, 0)");
      ctx.beginPath();
      elo.forEach((p, i) => {
        const x = sx(p.x);
        const y = sy(p.y);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.lineTo(sx(elo[elo.length - 1].x), pad.top + plotH);
      ctx.lineTo(sx(elo[0].x), pad.top + plotH);
      ctx.closePath();
      ctx.fillStyle = gradient;
      ctx.fill();
    }

    drawLine(ctx, best, sx, sy, colors.muted, 1.5, [5, 4]);
    drawLine(ctx, elo, sx, sy, colors.accent, 2, []);

    // marker on the latest Elo point
    if (elo.length) {
      const last = elo[elo.length - 1];
      const x = sx(last.x);
      const y = sy(last.y);
      ctx.beginPath();
      ctx.arc(x, y, 6.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(76, 201, 164, 0.18)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x, y, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = colors.accent;
      ctx.fill();
    }
  }

  /* ---------------------------------------------------------------- render */

  function render() {
    const d = state.latest || {};
    renderConnection();
    const demoBadge = $("demo-badge");
    if (demoBadge) demoBadge.classList.toggle("hidden", !d.demo);
    renderStatus(d.status);
    renderCards(d);
    renderLosses(d);
    renderHardware(d);
    renderModel(d);
    renderRun(d);
    renderFooter();
    drawChart();
  }

  /* ------------------------------------------------------------------ init */

  function init() {
    document.querySelectorAll(".controls [data-action]").forEach((btn) => {
      btn.addEventListener("click", () => sendControl(btn.dataset.action, btn));
    });

    window.addEventListener("resize", drawChart);
    if ("ResizeObserver" in window) {
      const wrap = $("strength-chart") && $("strength-chart").parentElement;
      if (wrap) new ResizeObserver(drawChart).observe(wrap);
    }
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) refresh();
    });

    render();
    refresh();
    setInterval(() => {
      if (!document.hidden) refresh();
    }, REFRESH_MS);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
