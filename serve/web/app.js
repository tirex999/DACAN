// serve/web/app.js - the DACAN web app: Chat, Monitor, About. No framework, no network beyond this server.
// The Monitor tab rebuilds PR #22's dashboard idea (code-martin) on the server's own /metrics.
"use strict";

const $ = (id) => document.getElementById(id);
const SPRITE = "web/sprite.svg";
const icon = (name, cls = "st-icon") => `<svg class="${cls}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
// numbers in the page's language (web/i18n.js: 1,234.5 / 1 234,5)
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(locale(), {maximumFractionDigits: d, minimumFractionDigits: d}));
const kfmt = (n) => (n == null ? "–" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
// a context size: 32768 -> "32K" (powers of two), else like kfmt
const ctxfmt = (n) => (n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));   // memory: binary GB, as Windows shows it
const requestWallRate = (r) => r?.output_tok_s ?? ((r?.request_wall_s ?? r?.duration_s) > 0
  ? (r.output_tokens || 0) / (r.request_wall_s ?? r.duration_s) : null);
const requestRate = (r) => r?.generation_tok_s_mean ?? null;
const requestPrefillRate = (r) => {
  const fresh = r.prompt_tokens == null ? 0 : Math.max(0, r.prompt_tokens - (r.reused || 0));
  const elapsed = r.first_token_s > 0 ? r.first_token_s : !r.native_counters_partial && r.prompt_ms > 0 ? r.prompt_ms / 1000 : 0;
  return fresh >= 512 && elapsed > 0 ? fresh / elapsed : null;
};
const liveRate = (live) => live.generation_tok_s_mean ?? null;
const liveWallRate = (live) => live.output_tok_s_mean ?? ((live.slots || []).some((s) => s.state !== "idle")
  ? live.slots.reduce((sum, s) => sum + (s.state !== "idle" && s.elapsed_s > 0 ? (s.generated || 0) / s.elapsed_s : 0), 0)
  : live.tok_s_mean ?? null);
const generatedTotal = (live) => live.generated_total ?? ((live.slots || []).some((s) => s.state !== "idle")
  ? live.slots.reduce((sum, s) => sum + (s.state !== "idle" ? s.generated || 0 : 0), 0) : live.generated);

const store = {
  get(k, d) { try { const v = localStorage.getItem("dacan." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("dacan." + k, JSON.stringify(v)); } catch (e) { /* private mode: in memory only */ } },
};

// ------------------------------------------------------------------ toasts
function toast(kind, title, text = "", ms = 3500, action = null) {
  const names = {info: "info", success: "check", warn: "warning", error: "error"};
  const el = document.createElement("div");
  el.className = `st-toast st-toast--${kind}`;
  el.innerHTML = `${icon(names[kind] || "info")}<div><div class="st-toast__title"></div><div class="t-text"></div></div>`;
  el.querySelector(".st-toast__title").textContent = title;
  el.querySelector(".t-text").textContent = text;
  if (action) {
    const b = document.createElement("button");
    b.className = "st-btn st-btn--secondary";
    b.style.height = "32px";
    b.style.marginLeft = "auto";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.appendChild(b);
  }
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), ms);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  if (btn) {
    const use = btn.querySelector("use");
    use.setAttribute("href", `${SPRITE}#i-check`);
    setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
  }
  toast("success", t("Copied to clipboard"), "", 1800);
}

// ------------------------------------------------------------------ theme and tabs
// the system's theme until the user picks one (only a click is saved)
function setTheme(t, save) {
  document.documentElement.dataset.theme = t;
  if (save) try { localStorage.setItem("dacan.theme", t); } catch (e) { /* ignore */ }
  $("theme-icon").setAttribute("href", `${SPRITE}#i-${t === "dark" ? "sun" : "moon"}`);
  $("dark-toggle").setAttribute("aria-checked", String(t === "dark"));
}
const flipTheme = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true);
$("theme-btn").onclick = flipTheme;
$("dark-toggle").onclick = flipTheme;
setTheme(document.documentElement.dataset.theme || "light", false);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
  let saved = null;
  try { saved = localStorage.getItem("dacan.theme"); } catch (err) { /* ignore */ }
  if (!saved) setTheme(e.matches ? "dark" : "light", false);
});

let tab = "chat";
function showTab(name) {
  const settings = name === "settings";
  if (settings) name = "about";
  tab = ["chat", "monitor", "requests", "about"].includes(name) ? name : "chat";
  for (const b of document.querySelectorAll(".st-tab")) {
    const selected = b.dataset.tab === tab;
    b.setAttribute("aria-selected", String(selected));
    b.tabIndex = selected ? 0 : -1;
  }
  for (const v of ["chat", "monitor", "requests", "about"]) $(`view-${v}`).hidden = v !== tab;
  const targetHash = settings ? "settings" : tab;
  if (location.hash.slice(1) !== targetHash) history.replaceState(null, "", tab === "chat" ? location.pathname : `#${targetHash}`);
  if (settings) selectSystemPage("preferences");
  $("conversation-bar").hidden = tab !== "chat";
  if (tab === "chat") $("input").focus();
  if (tab === "monitor") loadMcp();
  if (tab === "about") loadConfig();
  if (lastMetrics) render(lastMetrics);
}
const tabs = Array.from(document.querySelectorAll(".st-tab"));
for (const [i, button] of tabs.entries()) {
  button.onclick = () => showTab(button.dataset.tab);
  button.onkeydown = (event) => {
    const next = {ArrowDown: i + 1, ArrowRight: i + 1, ArrowUp: i - 1, ArrowLeft: i - 1,
                  Home: 0, End: tabs.length - 1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    const target = tabs[(next + tabs.length) % tabs.length];
    showTab(target.dataset.tab);
    target.focus();
  };
}
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ------------------------------------------------------------------ server access
function headers(json = false) {
  const h = {};
  const key = store.get("apikey", "");
  if (key) h.Authorization = "Bearer " + key;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
$("api-key").value = store.get("apikey", "");
$("api-key").onchange = () => {
  store.set("apikey", $("api-key").value.trim());
  toast("success", t("API key saved"), t("Kept in this browser only."));
  if (tab === "about") loadConfig();
};

// ------------------------------------------------------------------ simultaneous users (the config's "slots", 06.11.2026)
// Same key as About -> Model settings, but in the header: the owner asked for the switch where he looks.  The
// value is the engine's --batch N; a change restarts the model, so the switch asks first.
let slotDisplayLimit = 0;
const slotMeanHistory = new Map();
async function loadSlotsQuick() {
  try {
    const r = await fetch("config", {headers: headers()});
    if (!r.ok) return;                                   // an older server, or no key yet
    const c = await r.json();
    const k = (c.keys || []).find((x) => x.key === "slots");
    if (!k) return;
    slotDisplayLimit = Number.isInteger(k.deployment_limit) ? k.deployment_limit : 0;
    const sel = $("slots-quick");
    sel.innerHTML = (k.choices || [1, 2, 3, 4]).map((n) => `<option value="${n}">${n}</option>`).join("");
    if (k.value != null) sel.value = String(k.value);
    $("slots-box").hidden = false;
    if (lastMetrics?.live) renderSlots(lastMetrics.live);
  } catch (e) { /* no switch, the card in Settings stays */ }
}
$("slots-quick").onchange = async () => {
  const n = Number($("slots-quick").value);
  if (!confirm(t("The model restarts with {n} simultaneous users (about 2 minutes). Continue?", {n}))) {
    loadSlotsQuick();
    return;
  }
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set: {slots: n}})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    toast("success", t("Saved"), b.engine === "restarting" ? t("The model restarts; requests wait meanwhile.") : "", 6000);
  } catch (e) {
    toast("error", t("Not saved"), String(e.message || e), 6000);
  }
};
loadSlotsQuick();

let health = {model: "dacan", images: false, max_context: 0}, healthLoaded = false;
// the texts that come from /health: the attach button's tip, the empty chat's line with the model's name
function healthTexts() {
  $("attach-btn").title = t(health.images ? "Attach a text file or a picture (or drop it here)" : "Attach a text file (or drop it here)");
  const model = healthLoaded && health.model ? health.model : "—";
  $("active-model").textContent = model;
  $("active-model").title = model;
}
async function loadHealth() {
  try {
    health = await (await fetch("health")).json();
    healthLoaded = true;
    healthTexts();
  } catch (e) {
    setTimeout(loadHealth, 2000);
  }
}

// ------------------------------------------------------------------ Monitor
const METRICS = [
  {key: "gpu", label: "GPU load", icon: "gpu", unit: "%", series: "gpu_util", max: 100},
  {key: "vram", label: "VRAM", icon: "layers", unit: "GB", series: "gpu_mem_used"},
  {key: "temp", label: "GPU temp", icon: "thermometer", unit: "°C", series: "gpu_temp", tone: "warn"},
  {key: "power", label: "Power", icon: "bolt", unit: "W", series: "gpu_power"},
  {key: "pcie", label: "PCIe", icon: "link", unit: "", series: "gpu_pcie_rx_mb", tone: "info"},
  {key: "cpu", label: "CPU", icon: "cpu", unit: "%", series: "cpu", max: 100},
  {key: "disk", label: "Disk read", icon: "disk", unit: "MB/s", series: "disk_read_mb", tone: "info"},
];
// the eight cards, in the page's language (built again on a language switch)
function buildMetricCards() {
  $("metrics").innerHTML = METRICS.map(m => `
    <div class="metric-card resource-row" data-metric="${m.key}">
      <span class="resource-name">${icon(m.icon, "st-icon st-icon--sm")}${esc(t(m.label))}</span>
      <strong class="resource-value" id="mv-${m.key}">–</strong>
      <div class="reading-scale" id="meter-${m.key}" hidden aria-hidden="true"><i></i></div>
      <span class="resource-note" id="ms-${m.key}"></span>
      <svg class="st-metric__spark" id="sp-${m.key}" viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
        <path class="area" fill="currentColor" opacity=".10"/><path class="line" fill="none" stroke="currentColor" stroke-width="1.5" vector-effect="non-scaling-stroke"/>
      </svg>
    </div>`).join("");
}
buildMetricCards();

// DACAN: a card per GPU (load, VRAM, temperature, power, PCIe) and per CPU socket (load, the RAM of its NUMA node)
const sparkSvg = (id, tone) => `<svg class="st-metric__spark" id="${id}" viewBox="0 0 100 32" preserveAspectRatio="none"${tone ? ` data-tone="${tone}"` : ""}>
      <path class="area" fill="currentColor" opacity=".12"/><path class="line" fill="none" stroke="currentColor"
      stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>`;
let devicesKey = "";
function buildDevices(st) {
  const gpus = st.gpus || [], sockets = st.sockets || [];
  const key = JSON.stringify([LANG, st.cpu_name, gpus.map(g => [g.index, g.bus, g.name, g.numa]), sockets.map(s => [s.node, s.threads])]);
  if (key === devicesKey) return;
  const box = $("devices");
  devicesKey = key;
  box.hidden = !gpus.length && !sockets.length;
  $("devices-empty").hidden = !box.hidden;
  const row = (id, label) => `<div><dt>${esc(t(label))}</dt><dd id="${id}">–</dd></div>`;
  function device(kind, i, identity, label, name, bus, data) {
    const id = `${kind}${i}`;
    return `<article class="device-line" data-kind="${kind}" data-device="${esc(identity)}">
      <header class="device-head"><span class="device-kind">${icon(kind, "st-icon st-icon--sm")}${esc(label)}</span>
        <span class="device-name"><strong>${esc(name)}</strong><small>${esc(bus)}</small></span>
        ${sparkSvg("sp-" + id, kind === "cpu" ? "info" : "")}
        <span class="device-load"><strong id="dv-${id}">–</strong><small>${esc(t("load"))}</small></span>
      </header><dl class="device-specs">${data.map(([field, title]) => row(`dv-${id}-${field}`, title)).join("")}</dl></article>`;
  }
  const gpuFields = [["mem","VRAM"], ["pcie","PCIe"], ["power","Power"], ["temp","Temperature"],
    ["smclock","SM clock"], ["memclock","VRAM clock"], ["hotspot","Hot spot"], ["vramtemp","VRAM temp"]];
  box.innerHTML = gpus.map((g, i) => device("gpu", i, "gpu-" + (g.bus || g.index), t("GPU {n}", {n:String(g.index)}),
    g.name || "GPU", [g.numa != null ? `NUMA ${g.numa}` : "", (g.bus || "").replace(/^0000:/,"")].filter(Boolean).join(" · "), gpuFields)).join("")
    + sockets.map((s, i) => device("cpu", i, "cpu-" + s.node, t("CPU socket {n}", {n:String(i)}), st.cpu_name || "CPU",
      `NUMA ${s.node} · ${t("{n} threads", {n:s.threads})}`, [["ram","RAM of this node"],["gpu","GPU on this node"]])).join("");
}
function setText(id, text) { const el = $(id); if (el) el.textContent = text == null || text === "" ? "–" : text; }

function spark(id, values, max) {
  const svg = $(id);
  if (!svg) return;
  const samples = (values || []).slice(-traceWindow);
  const top = Math.max(max || 0, ...samples.filter(Number.isFinite), 1);
  let line = "", area = "", segment = "", start = 0, end = 0;
  function close() {
    if (segment) { line += segment; area += segment + "L" + end + ",32L" + start + ",32Z"; segment = ""; }
  }
  samples.forEach((v, i) => {
    if (!Number.isFinite(v)) { close(); return; }
    end = (i * 100 / Math.max(1, samples.length - 1)).toFixed(2);
    if (!segment) start = end;
    segment += (segment ? "L" : "M") + end + "," + (30 - 26 * v / top).toFixed(2);
  });
  close();
  svg.querySelector(".line").setAttribute("d", line);
  svg.querySelector(".area").setAttribute("d", area);
}
let traceWindow = Number(store.get("traceWindow", 60));
if (![15, 30, 60].includes(traceWindow)) traceWindow = 60;
$("plot-window").value = String(traceWindow);
$("plot-window").onchange = () => {
  traceWindow = Number($("plot-window").value);
  store.set("traceWindow", traceWindow);
  if (lastMetrics) render(lastMetrics);
};

function rateTrace(key, series) {
  const values = Array.isArray(series) ? series.slice(-traceWindow) : [];
  const finite = values.filter(v => Number.isFinite(v) && v >= 0);
  const ceiling = Math.max(1, ...finite);
  $("axis-" + key).textContent = finite.length ? fmt(ceiling, ceiling < 10 ? 1 : 0) : "—";
  let path = "", connected = false;
  values.forEach((v, i) => {
    if (!Number.isFinite(v) || v < 0) { connected = false; return; }
    const x = values.length > 1 ? i / (values.length - 1) * 100 : 50;
    const y = 30 - 27 * v / ceiling;
    path += `${connected ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`;
    if (!connected) path += "l0.08,0";
    connected = true;
  });
  $("sp-" + key).querySelector(".line").setAttribute("d", path);
  $("empty-" + key).hidden = finite.length > 0;
  setText("samples-" + key, t("Samples · {n}", {n: finite.length}));
  $("peak-" + key).textContent = finite.length ? t("Peak · {rate} tok/s", {rate: fmt(Math.max(...finite), 1)}) : "";
}
function selectSystemPage(name) {
  for (const button of document.querySelectorAll("[data-system-tab]")) {
    button.setAttribute("aria-pressed", String(button.dataset.systemTab === name));
  }
  for (const page of document.querySelectorAll("[data-system-page]")) page.hidden = page.dataset.systemPage !== name;
  if (name === "preferences") renderChatParams();
}
for (const button of document.querySelectorAll("[data-system-tab]")) {
  button.onclick = () => {
    if (button.dataset.systemTab === "preferences") { showTab("settings"); return; }
    selectSystemPage(button.dataset.systemTab);
    if (location.hash === "#settings") history.replaceState(null, "", "#about");
  };
}
for (const button of document.querySelectorAll("[data-trace-tab]")) {
  button.onclick = () => {
    const section = $(button.getAttribute("aria-controls"));
    section.focus({preventScroll: true});
    section.scrollIntoView({block: "start"});
  };
}

function setMetric(key, value, unit, sub) {
  $(`mv-${key}`).innerHTML = value == null ? "–" : `${esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}`;
  $(`ms-${key}`).textContent = sub || "";
}

let lastMetrics = null, metricsFailures = 0, keyWarned = false, mcpTick = 0;
let reqShowAll = false;   // the Monitor's request table: the last 12, or every one the server keeps (issue #35)
function markSlotPoll(stale) {
  const notice = $("slot-stale");
  if (!notice) return;
  notice.hidden = !stale;
  if (stale) {
    $("slot-monitor").hidden = false;
    notice.textContent = lastMetrics?.time ? t("Slot data has not refreshed since {time}", {
      time: new Date(lastMetrics.time * 1000).toLocaleTimeString(locale())}) : t("Waiting for slot data");
  }
}

async function poll() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 8000);
  try {
    const r = await fetch(reqShowAll ? "metrics?requests=all" : "metrics", {headers: headers(), signal: controller.signal});
    if (r.status === 401) {
      ++metricsFailures;
      markSlotPoll(true);
      setPill("error", t("API key needed"));
      if (!keyWarned) { keyWarned = true; toast("warn", t("API key needed"), t("This server needs a key: add it under System > Settings."), 6000); }
    } else if (r.ok) {
      const metrics = await r.json();
      if (!metrics.live) throw new Error("Missing live metrics");
      metricsFailures = 0;
      render(metrics);
      lastMetrics = metrics;
      markSlotPoll(false);
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (e) {
    if (++metricsFailures >= 3) setPill("error", t("Server not reachable"));
    markSlotPoll(true);
  } finally {
    clearTimeout(timeout);
  }
  if (tab === "monitor" && ++mcpTick % 10 === 0) loadMcp();       // server states change rarely: every 10 s
  setTimeout(poll, 1000);
}

function setPill(state, text) {
  $("pill").dataset.state = state === "error" ? "queued" : state;
  $("pill-text").textContent = text;
}

function render(m) {
  const live = m.live || {}, hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  const last = (m.requests || [])[0];
  const outside = outsideSlotActivity(live, live.slots || []);
  const solo = outside.find((r) => r.state === "generating" || r.state === "decoding");
  const decoding = !!solo || (live.running > 0 && live.decoding_count > 0 && live.generated_total > 0);
  const state = decoding && ["idle", "queued"].includes(live.state) ? "generating" : live.state;
  // the header pill
  if (state === "reading") {
    const pct = live.prompt_total ? Math.round((100 * live.prompt_read) / live.prompt_total) : null;
    // 13.10.2026 (DACAN): the read speed in the pill too; before the first chunk is read, how long it has been reading
    const rate = live.prefill_tok_s_mean ? ` · ${fmt(live.prefill_tok_s_mean)} ${t("tok/s")}` : "";
    setPill("reading", pct != null ? t("Reading prompt · {pct}%", {pct}) + rate
                                   : t("Reading prompt") + (live.elapsed_s != null ? ` · ${fmt(live.elapsed_s)} ${t("s")}` : ""));
  } else if (state === "generating") {
    setPill("generating", t("Average · {x} tok/s", {x: fmt(liveRate(live), 1)}));
  } else if (state === "queued") {
    // the server says "queued" while its status still looks busy but no reader row exists; with an empty
    // queue there is nothing to admit, so say plain "waiting" (Vadim, 13.12.2026)
    setPill("queued", live.queued > 0 ? t("Waiting for a free slot") : t("Waiting"));
  } else {
    setPill("idle", t("Idle"));
  }
  if (live.queued > 0 && !["reading", "generating"].includes(state)) setPill("queued", t("{n} queued", {n: live.queued}));
  if (tab === "requests") DacanJournal.render(m, requestPrefillRate, requestRate);
  if (tab === "monitor") renderMonitor({...live, state}, hw, st, eng, h, last, m.requests || [], m.totals, m.requests_kept, solo);
  if (tab === "monitor") renderConvCache(m.conversation_cache, m.api_usage);
  if (tab === "about") renderAbout(eng, hw, st);
}

// #596: the conversation cache - the prompt's state the engine keeps between requests (always), and the whole
// conversations it parks in RAM when "--conversation-cache-mib N" is in the run config's args (opt-in)
function since(t) {
  if (!t) return "";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 60 ? tr("just now") : s < 3600 ? tr("{x} min ago", {x: fmt(s / 60)}) : tr("{x} h ago", {x: fmt(s / 3600, 1)});
}
function renderConvCache(c, usage) {
  renderApiPrices(usage);
  $("cc-card").hidden = !c;
  if (!c) return;                                  // an older server
  const pct = (a, b) => (b ? `${Math.min(100, (100 * a) / b)}%` : "0%");
  $("cc-bars").hidden = !c.enabled;
  if (c.enabled) {
    $("cc-slots-text").textContent = `${fmt(c.parked)} / ${fmt(c.slots)}`;
    $("cc-slots-bar").style.width = pct(c.parked, c.slots);
    const budget = c.budget_mib * 1048576;
    $("cc-mem-text").textContent = `${gb(c.bytes)} / ${gb(budget)} ${t("GB")}`;
    $("cc-mem-bar").style.width = pct(c.bytes, budget);
  }
  $("cc-sum").textContent = c.requests ? t("{a} of {b} requests reused part of their prompt", {a: c.requests_reused || 0, b: c.requests}) : "";
  const share = c.prompt_tokens ? t(" ({x}% of all prompt tokens)", {x: fmt((100 * c.reused_tokens) / c.prompt_tokens)}) : "";
  const event = c.last_event ? t(c.last_event === "parked" ? "Parked {n} tokens, {since}" : "Restored {n} tokens, {since}",
                                 {n: c.last_tokens || 0, since: since(c.last_at)}) : null;
  const missReasons = {empty: "No cached state", prefix_changed: "Prompt prefix changed", session: "Conversation identity changed",
    steering: "Model settings changed", images: "Images changed", checkpoint_gap: "No checkpoint at the matching prefix"};
  const miss = c.last_miss;
  facts($("cc-facts"), [
    [t("Parked cache lifetime"), c.enabled && c.expire_min != null ? (c.expire_min > 0 ? t("{n} minutes", {n: c.expire_min}) : t("No expiry")) : null],
    [t("Last request"), c.last_prompt != null ? t("{a} of {b} prompt tokens reused", {a: c.last_reused || 0, b: c.last_prompt}) : null],
    [t("Reused since start"), usage || c.requests ? t("{n} tokens", {n: usage?.cached_input_tokens ?? c.reused_tokens ?? 0}) + share : null],
    [t("Uncached input tokens since start"), usage ? fmt(usage.uncached_input_tokens) : null],
    [t("Output tokens since start"), usage ? fmt(usage.output_tokens) : null],
    [t("Estimated API cost since start"), usage ? formatApiCost(usage.estimated_usd) : null],
    [t("Parked / restored"), c.enabled ? `${fmt(c.parks)} / ${fmt(c.restores)}${c.evictions ? t(" · {n} evicted", {n: c.evictions}) : ""}` : null],
    [t("Last switch"), c.enabled ? event : null],
    [t("Expired"), c.enabled && c.expired != null ? fmt(c.expired) : null],
    [t("Last cache miss"), miss ? `${t(missReasons[miss.reason] || "Unknown reason")} · ${t("{n} prompt tokens", {n: miss.prompt_tokens})} · ${since(miss.observed_at)}` : null],
  ]);
  $("cc-note").textContent = c.enabled
    ? t("A request that continues a parked conversation gets its state back instead of reading it again; the oldest goes when the slots or the memory are full.")
    : t("The engine keeps the last conversation's state, so a follow-up reads only what is new. To keep several conversations (agents taking turns), add \"--conversation-cache-mib\", \"8192\" to the run config's args (docs/DETAILS.md).");
}

function formatApiCost(amount) {
  if (!Number.isFinite(amount)) return "—";
  const minimum = 0.00000001;
  const money = new Intl.NumberFormat(locale(), {style:"currency", currency:"USD", minimumFractionDigits:2, maximumFractionDigits:8});
  return amount > 0 && amount < minimum ? "< " + money.format(minimum) : money.format(amount);
}

const priceForm = $("api-price-form");
const priceFields = Array.from(priceForm.querySelectorAll("input[name]"));
function renderApiPrices(usage) {
  $("api-prices").hidden = !usage;
  if (!usage) return;
  for (const field of priceFields) {
    if (field !== document.activeElement && field.value === field.defaultValue) {
      const current = String(usage.rates[field.name]);
      field.defaultValue = current;
      field.value = current;
    }
    field.readOnly = !usage.editable;
  }
  $("api-price-save").hidden = !usage.editable;
}

priceForm.addEventListener("input", () => { $("api-price-status").textContent = ""; });
priceForm.addEventListener("submit", async event => {
  event.preventDefault();
  const button = $("api-price-save"), status = $("api-price-status");
  if (button.disabled || !lastMetrics?.api_usage?.editable || !priceForm.reportValidity()) return;
  const changes = {};
  for (const field of priceFields) {
    if (field.valueAsNumber !== Number(field.defaultValue)) changes[field.name] = field.valueAsNumber;
  }
  if (!Object.keys(changes).length) { status.textContent = t("Nothing changed."); return; }
  button.disabled = true;
  try {
    const response = await fetch("config", {method:"POST", headers:headers(true), body:JSON.stringify({set:changes})});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error?.message || `HTTP ${response.status}`);
    for (const field of priceFields) {
      if (Object.hasOwn(changes, field.name)) field.defaultValue = String(changes[field.name]);
    }
    status.textContent = t("Server rates saved.");
  } catch (error) {
    status.textContent = t("Not saved") + " · " + error.message;
  } finally { button.disabled = false; }
});

function renderTotals(t) {
  if (!t || !t.requests) return "";
  const since = new Date(t.since * 1000).toLocaleString(locale(), {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  const pSpeed = t.prompt_ms > 0 && read > 0 ? tr(" at {x} tok/s", {x: fmt(read / (t.prompt_ms / 1000))}) : "";
  const oSpeed = t.request_wall_s > 0 && t.output_tokens > 0 ? tr(" at {x} tok/s", {x: fmt(t.output_tokens / t.request_wall_s, 1)}) : "";
  return tr("Since {since}: {n} requests · {read} prompt tokens read{pSpeed} ({reused} reused) · {out} written{oSpeed}",
            {since, n: t.requests, read, pSpeed, reused: t.reused, out: t.output_tokens, oSpeed});
}
// the engine's phase while it writes (server.py: thinking, answering, "writing a tool call: X", "tool call complete")
const PHASES = {thinking: ["Thinking", "Думает"], answering: ["Answering", "Отвечает"],
                "tool call complete": ["Tool call complete", "Вызов инструмента готов"]};
function phaseLabel(p) {
  if (!p) return t("Generating");
  const w = /^writing a tool call: (.*)$/.exec(p);
  if (w) return t("Writing a tool call: {name}", {name: w[1]});
  if (PHASES[p]) return PHASES[p][LANG === "ru" ? 1 : 0];
  return p[0].toUpperCase() + p.slice(1);
}
function renderMonitor(live, hw, st, eng, h, last, requests, totals, kept, solo) {
  renderSlots(live);
  // model state
  const on = live.queued > 0 ? "queued" : live.state;
  for (const b of document.querySelectorAll("#state-badges .st-badge")) b.classList.toggle("on", b.dataset.s === on || b.dataset.s === live.state);
  const prog = $("state-progress");
  let label = t("Waiting for a request"), detail = "", pct = 0;
  const generated = solo?.generated ?? live.generated_total ?? live.generated;
  const maximum = solo ? solo.max_tokens : live.running === 1 ? live.max_tokens_total ?? live.max_tokens : null;
  const rate = solo?.generation_tok_s_mean ?? live.generation_tok_s_mean;
  const decodeDetail = [
    generated == null ? "" : maximum != null ? t("{a} / {b} tokens", {a: fmt(generated), b: fmt(maximum)}) : t("{n} tokens", {n: fmt(generated)}),
    rate == null ? "" : t("Average · {x} tok/s", {x: fmt(rate, 1)})
  ].filter(Boolean).join(" · ");
  prog.classList.toggle("is-decoding", live.state === "generating");
  if (live.state === "reading") {
    label = t("Reading prompt");
    prog.dataset.tone = "info";
    if (live.prompt_total) {
      pct = (100 * live.prompt_read) / live.prompt_total;
      detail = t("{a} / {b} tokens · {pct}%", {a: live.prompt_read, b: live.prompt_total, pct}) +
               (live.prefill_tok_s_mean ? ` · ${fmt(live.prefill_tok_s_mean)} ${t("tok/s")}` : "");
    } else {
      // the engine reports the read per chunk (8192 tokens): until the first one, the tokens and the time so far
      detail = t("{n} tokens", {n: live.prompt_tokens}) + (live.elapsed_s != null ? t(" · reading {x} s", {x: fmt(live.elapsed_s)}) : "");
    }
  } else if (live.state === "generating") {
    label = solo ? t("Generating outside batch slots") : phaseLabel(live.phase);
    delete prog.dataset.tone;
    detail = decodeDetail;
  } else if (live.state === "queued") {
    label = live.queued > 0 ? t("Waiting for a free slot") : t("Waiting");
    delete prog.dataset.tone;
  } else if (last) {
    delete prog.dataset.tone;
    detail = t("last: {n} tokens", {n: last.output_tokens}) + (requestRate(last) != null ? t(" · average {x} tok/s", {x: fmt(requestRate(last), 1)}) : "");
  }
  if (live.state === "reading" && (solo || live.decoding_count > 0)) {
    if (decodeDetail) detail += " · " + t("Generating") + " · " + decodeDetail;
  }
  $("state-label").textContent = label;
  if (live.parallel > 1) {
    const busy = (live.slots || []).filter((s) => s.state !== "idle").length;
    const concurrency = t("Requests: {n} · busy slots: {a}/{b}", {n: live.running || 0, a: busy, b: live.parallel});
    detail = detail ? `${detail} · ${concurrency}` : concurrency;
  }
  $("state-detail").textContent = detail;
  $("state-bar").style.width = `${pct}%`;

  // the eight cards
  // Stable generation clocks are primary; the full API wall mean stays separately labelled.
  const lastDec = (requests || []).find((r) => requestRate(r) != null || requestWallRate(r) != null);
  const active = (live.running || 0) > 0 || live.state === "generating";
  const speed = active ? liveRate(live) : lastDec ? requestRate(lastDec) : null;
  setMetric("speed", speed == null ? null : fmt(speed, 1), t("t/s"),
            active ? t("Active requests: {n} · sum of request averages", {n: live.running || 1})
            : lastDec ? t("Last completed request · {n} tokens", {n: lastDec.output_tokens}) : t("Generation average"));
  const apiMean = active ? liveWallRate(live) : lastDec ? requestWallRate(lastDec) : null;
  $("ms-speed").textContent = t("Generation average") + " | " + $("ms-speed").textContent +
    " | " + t("Whole request incl. wait/prefill") + ": " + fmt(apiMean, 1) + " " + t("tok/s");
  $("mv-speed").title = t("Generation tokens divided by time since the first real token");
  // the prompt read of the last request that read enough fresh tokens to measure it: a few tokens take the engine's
  // fixed start-up time, not reading time
  // 13.10.2026 (DACAN): 512 -> 4096 — a follow-up that reads ~1300 new tokens spends ~5 s mostly on that start-up time
  const MIN_PREFILL_TOKENS = 4096;
  const freshOf = (r) => Math.max(0, (r.prompt_tokens || 0) - (r.reused || 0));
  const lastRead = (requests || []).find((r) => requestPrefillRate(r) != null && freshOf(r) >= MIN_PREFILL_TOKENS);
  // 13.10.2026 (DACAN): the live figure only while reading; while generating it may be the previous read's
  const prefill = live.state === "reading" ? live.prefill_tok_s_mean
                : lastRead ? requestPrefillRate(lastRead) : null;
  setMetric("prefill", prefill == null ? null : fmt(prefill), t("t/s"),
            live.state === "reading" ? t("Prefill now")
            : lastRead ? t("Average read incl. waiting · {n} new tokens", {n: freshOf(lastRead)}) : t("Prefill"));
  rateTrace("speed", h.generation_tok_s_mean);
  rateTrace("prefill", h.prefill_tok_s_mean);
  setText("flow-queue", live.queued);
  setText("flow-read", live.reading_count ?? (live.state === "idle" ? 0 : null));
  setText("flow-write", live.decoding_count ?? (live.state === "idle" ? 0 : null));
  // a model split across several cards (issue #112): the cards show their total / mean / hottest, and each card's own
  const per = (f) => (hw.gpus || []).map((g) => `GPU ${g.index} ${f(g)}`).join(" · ");
  const multi = (hw.gpus || []).length > 1;
  setMetric("gpu", hw.gpu_util == null ? null : fmt(hw.gpu_util), "%",
            multi ? per((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) : st.gpu_name || (st.gpu_note ? t("not available") : ""));
  spark("sp-gpu", h.gpu_util, 100);
  setMetric("vram", hw.gpu_mem_used == null ? null : gb(hw.gpu_mem_used), hw.gpu_mem_total ? `/ ${gb(hw.gpu_mem_total, 0)} ${t("GB")}` : t("GB"),
            multi ? per((g) => (g.mem_used == null ? "–" : `${gb(g.mem_used)} ${t("GB")}`))
                  : eng.expert_slots ? t("{n} experts cached", {n: eng.expert_slots}) : (st.gpu_note ? t("not available on Windows AMD yet") : ""));
  spark("sp-vram", h.gpu_mem_used, hw.gpu_mem_total);
  setMetric("temp", hw.gpu_temp == null ? null : fmt(hw.gpu_temp), "°C",
            multi ? per((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)) : "");
  spark("sp-temp", h.gpu_temp, 90);
  setMetric("power", hw.gpu_power == null ? null : fmt(hw.gpu_power), t("W"),
            hw.gpu_power_limit ? t("of {x} W limit", {x: fmt(hw.gpu_power_limit)}) : "");
  spark("sp-power", h.gpu_power, hw.gpu_power_limit);
  // Show each current link: a healthy first GPU must not hide a narrow second one.
  const links = (hw.gpus || []).length ? hw.gpus : [{pcie_gen: hw.gpu_pcie_gen, pcie_width: hw.gpu_pcie_width}];
  const linkText = (g) => g.pcie_gen ? `Gen${g.pcie_gen} x${g.pcie_width || "?"}` : "–";
  setMetric("pcie", links.map((g) => `x${g.pcie_width || "?"}`).join(" / "), "",
            links.map((g) => `${g.index == null ? "" : `GPU ${g.index}: `}${linkText(g)}`).join(" · ") +
            (hw.gpu_pcie_rx_mb == null ? "" : " · " + t("to GPU {x} MB/s", {x: fmt(hw.gpu_pcie_rx_mb, hw.gpu_pcie_rx_mb < 10 ? 1 : 0)})));
  spark("sp-pcie", h.gpu_pcie_rx_mb);
  setMetric("cpu", hw.cpu == null ? null : fmt(hw.cpu), "%", [(st.sockets || []).length > 1 ? t("{n} sockets", {n: st.sockets.length}) : "",
            st.threads ? `${st.cores ? `${t("{n} cores", {n: st.cores})} · ` : ""}${t("{n} threads", {n: st.threads})}` : "",
            hw.ram_total ? t("RAM {a} / {b} GB", {a: gb(hw.ram_used), b: gb(hw.ram_total, 0)}) : ""].filter(Boolean).join(" · "));
  spark("sp-cpu", h.cpu, 100);
  if (hw.disk_read_mb == null) {
    setMetric("disk", null, "", st.psutil ? "" : t("needs psutil (setup installs it)"));
  } else {
    const big = hw.disk_read_mb >= 1000;
    setMetric("disk", big ? fmt(hw.disk_read_mb / 1024, 2) : fmt(hw.disk_read_mb, hw.disk_read_mb < 10 ? 1 : 0), t(big ? "GB/s" : "MB/s"),
              hw.disk_write_mb == null ? "" : t("write {x} MB/s", {x: fmt(hw.disk_write_mb, 1)}));
  }
  spark("sp-disk", h.disk_read_mb);

  const scales = {gpu: [hw.gpu_util, 100], cpu: [hw.cpu, 100], vram: [hw.gpu_mem_used, hw.gpu_mem_total],
                  temp: [hw.gpu_temp, 100], power: [hw.gpu_power, hw.gpu_power_limit]};
  for (const [key, [used, maximum]] of Object.entries(scales)) {
    const meter = $("meter-" + key);
    meter.hidden = !Number.isFinite(used) || !(maximum > 0);
    if (!meter.hidden) meter.style.setProperty("--fill", Math.min(100, Math.max(0, 100 * used / maximum)) + "%");
  }
  const done = requests[0];
  const nativeRate = done && !done.native_counters_partial && done.timing_source !== "observed_batch" ? done.decode_tok_s : null;
  setText("timing-ttft", done?.first_token_s == null ? null : fmt(done.first_token_s, 2) + " " + t("s"));
  setText("timing-native", nativeRate == null ? null : fmt(nativeRate, 1) + " " + t("t/s"));
  setText("timing-drafts", done?.drafts_accepted == null || done?.drafts_offered == null ? null :
          fmt(done.drafts_accepted) + " / " + fmt(done.drafts_offered));
  setText("timing-hit", done?.hit_rate == null ? null : fmt(100 * done.hit_rate, 1) + "%");

  // DACAN: a card per GPU and per socket
  buildDevices(st);
  const sg = st.gpus || [];
  (hw.gpus || []).forEach((g, i) => {
    setText(`dv-gpu${i}`, g.util == null ? null : `${fmt(g.util)}%`);
    if ($(`sp-gpu${i}`)) spark(`sp-gpu${i}`, h[`gpu${i}_util`], 100);
    setText(`dv-gpu${i}-mem`, g.mem_total ? `${gb(g.mem_used)} / ${gb(g.mem_total, 0)} ${t("GB")}` : null);
    setText(`dv-gpu${i}-temp`, g.temp == null ? null : `${fmt(g.temp)} °C`);
    const te = $(`dv-gpu${i}-temp`); if (te) te.dataset.hot = g.temp >= 80 ? "1" : "";
    // The clocks and the extra temperature sensors: a card that has no such sensor (no hot spot, no memory
    // temperature) says NA rather than a dash, so a missing reading is not mistaken for a zero.
    const na = (v) => v == null ? t("NA") : v;
    setText(`dv-gpu${i}-smclock`, na(g.sm_clock == null ? null : `${fmt(g.sm_clock)} MHz`));
    setText(`dv-gpu${i}-memclock`, na(g.mem_clock == null ? null : `${fmt(g.mem_clock)} MHz`));
    setText(`dv-gpu${i}-hotspot`, na(g.temp_hotspot == null ? null : `${fmt(g.temp_hotspot)} °C`));
    setText(`dv-gpu${i}-vramtemp`, na(g.temp_vram == null ? null : `${fmt(g.temp_vram)} °C`));
    setText(`dv-gpu${i}-power`, g.power == null ? null : `${fmt(g.power)} ${t("W")}${g.power_limit ? t(" of {x}", {x: fmt(g.power_limit)}) : ""}`);
    const gn = g.pcie_gen;
    setText(`dv-gpu${i}-pcie`, gn ? `Gen${gn} x${g.pcie_width || "?"}${g.pcie_rx_mb == null ? "" :
            ` · ↓${fmt(g.pcie_rx_mb, g.pcie_rx_mb < 10 ? 1 : 0)} ↑${fmt(g.pcie_tx_mb, g.pcie_tx_mb < 10 ? 1 : 0)} ${t("MB/s")}`}` : null);
  });
  (hw.sockets || []).forEach((s, i) => {
    setText(`dv-cpu${i}`, s.cpu == null ? null : `${fmt(s.cpu)}%`);
    if ($(`sp-cpu${i}`)) spark(`sp-cpu${i}`, h[`socket${i}_cpu`], 100);
    setText(`dv-cpu${i}-ram`, s.ram_total ? `${gb(s.ram_used || 0)} / ${gb(s.ram_total, 0)} ${t("GB")}` : null);
    const near = sg.filter((g) => g.numa === s.node).map((g) => `GPU ${g.index}`);
    setText(`dv-cpu${i}-gpu`, near.length ? near.join(", ") : t("none"));
  });

  // context fill: the running request, else the last one
  const ctx = eng.max_context || 0;
  let used = 0;
  if (live.state !== "idle") used = (live.prompt_tokens || 0) + (live.generated || 0);
  else if (last) used = (last.prompt_tokens || 0) + (last.output_tokens || 0);
  const frac = ctx ? Math.min(1, used / ctx) : 0;
  $("ctx-fill").style.width = `${100 * frac}%`;
  $("ctx-pct").textContent = `${Math.round(frac * 100)}%`;
  $("ctx-sub").textContent = ctx ? `${kfmt(used)} / ${ctxfmt(ctx)}` : "–";
  const cacheBytes = (eng.expert_cache_mib || 0) * 1048576;
  $("slots-text").textContent = eng.expert_slots ? `${fmt(eng.expert_slots)} · ${gb(cacheBytes)} ${t("GB")}` : "–";
  $("slots-bar").style.width = hw.gpu_mem_total ? `${Math.min(100, (100 * cacheBytes) / hw.gpu_mem_total)}%` : "0%";
  $("ram-text").textContent = hw.ram_total ? `${gb(hw.ram_used)} / ${gb(hw.ram_total, 0)} ${t("GB")}` : "–";
  const ramPct = hw.ram_total ? (100 * hw.ram_used) / hw.ram_total : 0;
  $("ram-bar").style.width = `${ramPct}%`;
  if (ramPct > 92) $("ram-progress").dataset.tone = "danger"; else delete $("ram-progress").dataset.tone;

  // recent requests
  const body = $("req-body");
  if (!requests.length) {
    body.innerHTML = `<tr><td colspan="9" class="muted">${esc(t("No requests yet"))}</td></tr>`;
  } else {
    const badge = {stop: ["", t("Done")], length: ["", t("Max tokens")], cancel: ["st-badge--queued", t("Stopped")],
                   disconnect: ["st-badge--queued", t("Closed")], error: ["st-badge--error", t("Error")]};
    const projTitle = {true: t("experimental speed projection on"), false: t("experimental speed projection off")};
    const pcieTitle = t("routed experts the GPU read over PCIe (--pcie-frac) or another GPU computed");
    body.innerHTML = requests.slice(0, reqShowAll ? requests.length : 12).map((r) => {
      const [cls, text] = badge[r.finish] || ["", r.finish || "–"];
      const when = new Date(r.time * 1000).toLocaleTimeString(locale(), {hour: "2-digit", minute: "2-digit", second: "2-digit"});
      const proj = r.projection == null ? "" : ` <span class="st-badge${r.projection ? " st-badge--reading" : ""}" title="${esc(projTitle[!!r.projection])}">${r.projection ? "ESP" : esc(t("stock"))}</span>`;
      // #588: the VRAM share; the PCIe share (--pcie-frac) beside it when there is one
      const hit = r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%` +
        (r.pcie_share ? ` <span class="muted" title="${esc(pcieTitle)}">+${(r.pcie_share * 100).toFixed(1)}% PCIe</span>` : "");
      // A solo-to-batch continuation can leave only its last admission's native prompt clock.
      const prefillRate = requestPrefillRate(r);
      return `<tr><td>${esc(when)}</td><td><span class="st-badge ${cls}">${esc(text)}</span>${proj}</td><td class="num">${fmt(r.prompt_tokens)}</td>
        <td class="num">${fmt(r.reused)}</td><td class="num">${fmt(r.output_tokens)}</td><td class="num" title="${esc(t('New prompt tokens / time to first token, including waiting'))}">${fmt(prefillRate)}</td><td class="num" title="${esc(t('Generation tokens divided by time since the first real token'))}">${fmt(requestRate(r), 1)}<small class="request-api-rate">${esc(t('Whole request incl. wait/prefill'))}: ${fmt(requestWallRate(r),1)}</small></td>
        <td class="num">${hit}</td><td class="num">${fmt(r.request_wall_s ?? r.duration_s, 1)} ${esc(t("s"))}</td></tr>`;
    }).join("");
  }
  const all = $("req-all");
  kept = kept == null ? requests.length : kept;
  all.hidden = kept <= 12;
  all.textContent = reqShowAll ? t("Show fewer") : t("Show all ({n})", {n: kept});
  $("req-wrap").classList.toggle("all", reqShowAll);
  $("req-totals").textContent = renderTotals(totals);
}

function outsideSlotActivity(live, slots) {
  const rows = [...(live.outside_reads || []), ...(live.outside_decoders || [])];
  const current = live.current_request;
  if (!rows.length && current && ["request", "control", "cpu"].includes(current.source)) rows.push(current);
  // Older engines expose solo GEN through HTTP token clocks. Only one decoder can own
  // the aggregate here. The total token budget also includes requests still waiting.
  if (!Array.isArray(live.outside_decoders) && !rows.length && live.outside_slots > 0 && live.decoding_count === 1 &&
      slots.length && slots.every((s) => s.state === "idle") && live.generated_total > 0) {
    rows.push({state: "generating", generated: live.generated_total, generation_tok_s_mean: live.generation_tok_s_mean,
      max_tokens: live.running === 1 ? live.max_tokens_total : null});
  }
  return rows;
}

function renderSlots(live) {
  const panel = $("slot-monitor"), cards = $("slot-cards");
  if (!panel || !cards) return;
  const supplied = live.slots || [];
  const count = live.parallel || supplied.length || slotDisplayLimit;
  const slots = Array.from({length: count}, (_, slot) =>
    supplied.find((s) => s.slot === slot) || {slot, state: "unknown"});
  const readers = outsideSlotActivity(live, slots);
  const waiting = [];
  if (live.queued > 0) waiting.push(t("HTTP queue: {n}", {n: live.queued}));
  if (live.waiting > 0) waiting.push(t("Waiting for control: {n}", {n: live.waiting}));
  if (live.admitting > 0) waiting.push(t("Waiting for a batch slot: {n}", {n: live.admitting}));
  if (!waiting.length && live.outside_slots > readers.length)
    waiting.push(t("Requests awaiting slot or phase details: {n}", {n: live.outside_slots - readers.length}));
  cards.dataset.count = String(slots.length);
  panel.hidden = false;
  $("slot-empty").hidden = !!(slots.length || readers.length || waiting.length || metricsFailures);
  const cpuNote = $("cpu-prefill-note");
  if (cpuNote) cpuNote.hidden = !live.cpu_prefill_enabled;
  $("slot-outside").textContent = live.outside_slots > 0 ? t("Outside slots: {n}", {n: live.outside_slots}) : "";
  const solo = $("slot-solo");
  if (solo) {
    solo.hidden = !readers.length && !waiting.length;
    solo.innerHTML = readers.map((reader) => {
      if (reader.backend === "cpu") {
        const phase = {probing: "Checking prompt cache", queued: "Waiting for CPU", reading_cpu: "CPU prefill",
          waiting_slot: "CPU prefix ready · waiting for GPU slot", cancelling: "Cancelling CPU work"};
        const read = reader.prompt_read || 0, total = reader.prompt_total || 0;
        const progress = total ? Math.min(100, 100 * read / total) : 0;
        const rate = reader.cpu_phase === "reading_cpu" && reader.prefill_tok_s_mean > 0
          ? `${fmt(reader.prefill_tok_s_mean)} ${t("tok/s")}` : "";
        return `<article class="slot-panel" data-backend="cpu" data-phase="${esc(reader.cpu_phase)}">
          <div class="slot-heading"><strong>${esc(t("CPU prompt · job {n}", {n: reader.cpu_job}))}</strong><span>${esc(t(phase[reader.cpu_phase] || reader.cpu_phase))}</span></div>
          <div class="slot-phase"><span>${esc(t("Prefill"))}</span><b>${esc(`${fmt(read)} / ${fmt(total)}`)}</b></div>
          <div class="st-progress"><div class="st-progress__bar" style="width:${progress}%"></div></div>
          <div class="slot-note">${esc(rate || t("No GPU slot used"))}</div>
          <div class="slot-cpu">${esc(t("CPU work: {n} expert rows · {p} projection rows · {x} ms", {n:fmt(reader.cpu_rows || 0),p:fmt(reader.cpu_projection_rows || 0),x:fmt(reader.cpu_ms || 0)}))}</div>
          </article>`;
      }
      const reading = reader.state === "reading", read = reader.prompt_read, total = reader.prompt_total ?? reader.prompt_tokens;
      const progress = reading ? total && read != null ? Math.min(100, 100 * read / total) : 0
        : reader.max_tokens ? Math.min(100, 100 * (reader.generated || 0) / reader.max_tokens) : 0;
      const detail = reading ? `${fmt(read)} / ${fmt(total)}` : reader.max_tokens != null
        ? `${fmt(reader.generated)} / ${fmt(reader.max_tokens)}` : t("{n} tokens", {n: reader.generated});
      const title = reading ? "Request admission · outside batch slots" : "Generating outside batch slots";
      const speed = reading ? reader.prefill_tok_s_mean : reader.generation_tok_s_mean;
      const rate = speed == null ? "" : `${fmt(speed,1)} ${t("tok/s")}`;
      return `<div class="slot-heading" data-phase="${reading ? "reading" : "decoding"}"><strong>${esc(t(title))}</strong><span>${esc(t(reading ? "Reading" : "Generating"))} · ${esc(detail)}</span></div>
        <div class="st-progress"><div class="st-progress__bar" style="width:${progress}%"></div></div>
        <div class="slot-note">${esc(rate)}</div>
        ${reader.cpu_rows != null ? `<div class="slot-cpu">${esc(t("CPU prefill: {n} expert rows · {x} ms", {n:fmt(reader.cpu_rows),x:fmt(reader.cpu_ms)}))}</div>` : ""}`;
    }).join("") + waiting.map((label) => `<div class="slot-note" data-phase="queued">${esc(label)}</div>`).join("");
  }
  const state = {unknown: "Slot status unavailable", idle: "Idle", reading: "Reading", waiting_read: "Prefill paused", decoding: "Generating", adopting: "Transferring CPU state", admitting: "Waiting for admission", releasing: "Releasing"};
  cards.innerHTML = slots.map((s) => {
    const active = s.state === "reading" || s.state === "waiting_read" || s.state === "decoding" || s.state === "adopting", decoding = s.state === "decoding";
    const quiet = s.since_last_token_s, stalled = decoding && quiet != null && quiet >= 3;
    const total = s.prompt_total ?? s.prompt_tokens, read = s.prompt_read;
    const prefill = decoding ? 100 : total && read != null ? Math.min(100, 100 * read / total) : 0;
    const count = active ? s.generated || 0 : null;
    const rate = active ? s.generation_tok_s_mean ?? null : null;
    const apiRate = active ? s.output_tok_s_mean ?? (s.elapsed_s > 0 ? count / s.elapsed_s : 0) : null;
    let history = slotMeanHistory.get(s.slot);
    if (!active || !history || s.request_started !== history.started || (s.elapsed_s || 0) < history.elapsed || (count || 0) < history.count)
      history = {values: [], elapsed: 0, count: 0, at: 0, started: s.request_started};
    if (active && performance.now() - history.at >= 750) {
      history.values.push(Number.isFinite(rate) ? rate : 0);
      if (history.values.length > 60) history.values.shift();
      history.at = performance.now();
    }
    history.elapsed = s.elapsed_s || 0; history.count = count || 0;
    slotMeanHistory.set(s.slot, history);
    const pct = s.max_tokens ? Math.min(100, 100 * (count || 0) / s.max_tokens) : 0;
    const readText = !active ? "–" : decoding ? t("Ready") : s.state === "adopting" ? t("CPU prefix ready") : `${fmt(read)} / ${fmt(total)}`;
    const decodeText = active ? `${fmt(count)}${s.max_tokens ? ` / ${fmt(s.max_tokens)}` : ""}` : "–";
    const silence = !decoding || quiet == null ? "" : t("Last token {x} s ago", {x: fmt(quiet, 1)});
    const cache = s.reused ?? s.held_tokens;
    const notes = [cache != null ? t("Cached: {n} tokens", {n: fmt(cache)}) : "", active ? t("Request: {x} s", {x: fmt(s.elapsed_s,1)}) : ""].filter(Boolean).join(" · ");
    return `<article class="st-card slot-panel" data-phase="${esc(s.state)}" data-stalled="${stalled}">
      <div class="slot-heading"><strong>${esc(t("Slot {n}", {n: s.slot + 1}))}</strong><span class="st-badge">${esc(t(state[s.state] || s.state))}</span></div>
      <div class="slot-phase"><span>${esc(t("Prefill"))}</span><b>${esc(readText)}</b></div>
      <div class="st-progress slot-prefill"><div class="st-progress__bar" style="width:${prefill}%"></div></div>
      <div class="slot-note">${esc(s.state === "waiting_read" ? t("Prefill paused") : s.prefill_tok_s_mean > 0 ? `${fmt(s.prefill_tok_s_mean)} ${t("tok/s")}` : active ? t("Prompt: {n} tokens", {n: fmt(total)}) : s.state === "idle" ? t("No request") : t(state[s.state] || s.state))}</div>
      <div class="slot-phase"><span>${esc(t("Decode"))}</span><b>${esc(decodeText)}</b></div>
      <div class="st-progress slot-decode"><div class="st-progress__bar" style="width:${pct}%"></div></div>
      <div class="slot-rate">${esc(rate == null ? "–" : `${fmt(rate,1)} ${t("tok/s")}`)}<small>${esc(t("Generation average"))}</small></div>
      <div class="slot-note">${esc(t("Whole request incl. wait/prefill"))}: ${esc(fmt(apiRate,1))} ${esc(t("tok/s"))}</div>
      <div class="slot-activity" aria-label="${esc(t("Generation average"))}">${sparkSvg(`sp-slot-${s.slot}`)}</div>
      <div class="slot-note slot-silence">${esc(silence || (active && !decoding ? t("Waiting for first token") : ""))}</div>
      <div class="slot-note">${esc(notes)}</div>
      ${s.cpu_rows != null ? `<div class="slot-cpu">${esc(t("CPU prefill: {n} expert rows · {x} ms", {n:fmt(s.cpu_rows),x:fmt(s.cpu_ms)}))}</div>` : ""}
    </article>`;
  }).join("");
  for (const s of slots) spark(`sp-slot-${s.slot}`, slotMeanHistory.get(s.slot)?.values || []);
}

function facts(el, rows) {
  el.innerHTML = rows.filter((r) => r[1] != null && r[1] !== "").map(([k, v, copy]) =>
    `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code><button class="st-btn st-btn--icon" data-copy="${esc(v)}" aria-label="${esc(t("Copy"))}">${icon("copy")}</button>` : esc(v)}</dd>`).join("");
}
// INFO cvec=project:4-44[:singleL] | add:A-B | 0
function projectionText(c) {
  if (!c || c === "0" || c === 0) return null;
  const [mode, range, single] = String(c).split(":");
  const [a, b] = (range || "").split("-");
  return t(mode === "project" ? "Projection control vector on layers {a}–{b}" : "Additive control vector on layers {a}–{b}",
           {a: a || "", b: b || ""}) +
         (single ? t(" (layer {n}'s direction)", {n: single.replace("single", "")}) : "") +
         t(". Per chat in Sampling. Its package describes the vector as a refusal-direction projection; measure the speed yourself");
}
function renderAbout(eng, hw, st) {
  // the K/V cache's format; the minimax_m3 path (INFO arch) keeps its 4-bit rows without the rotation
  const kv = {int8: t("8-bit"), q4_0: t(eng.arch === "minimax_m3" ? "4-bit" : "4-bit (Hadamard-rotated)"), fp16: t("16-bit"),
              k8v4: t("K 8-bit + V 4-bit"), f32: t("32-bit")}[eng.kv] || eng.kv;
  facts($("facts-engine"), [
    [t("Model"), eng.model],
    [t("Engine"), eng.version ? `v${eng.version}` : t("built from source")],
    [t("Release"), eng.release ? `v${eng.release}` : null],
    [t("Context"), eng.max_context ? t("{n} tokens", {n: eng.max_context}) : null],
    [t("KV cache"), kv ? `${kv}${eng.kv_resident ? t(", streamed: {n} positions per layer in VRAM, the rest in RAM", {n: eng.kv_resident}) : t(", all in VRAM")}` : null],
    [t("Experts in VRAM"), eng.expert_slots ? `${fmt(eng.expert_slots)} (${gb((eng.expert_cache_mib || 0) * 1048576)} ${t("GB")})` : null],
    [t("Speculation"), eng.spec ? t("MTP drafts up to {n} tokens", {n: Math.max(0, (eng.mtp_max || eng.spec) - 1)}) + (eng.lookup ? t(", prompt lookup on") : "") : null],
    [t("Images"), eng.images ? t("on") : t("off")],
    [t("Experimental speed projection"), projectionText(eng.cvec)],
  ]);
  facts($("facts-hw"), [
    [t("GPU"), st.gpu_name ? `${st.gpu_name}${hw.gpu_mem_total ? `, ${gb(hw.gpu_mem_total, 0)} ${t("GB")}` : ""}` : (st.gpu_note || t("not readable (NVML)"))],
    [t("CPU"), st.cpu_name ? `${st.cpu_name}${st.threads ? t(", {n} threads", {n: st.threads}) : ""}` : null],
    [t("RAM"), hw.ram_total ? `${gb(hw.ram_total, 0)} ${t("GB")}` : null],
  ]);
  const base = location.origin;
  facts($("facts-api"), [
    [t("OpenAI base URL"), `${base}/v1`, true],
    [t("Anthropic base URL"), base, true],
    [t("Model name"), eng.model, true],
  ]);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) copyText(b.dataset.copy, b);
});
$("req-all").addEventListener("click", () => { reqShowAll = !reqShowAll; if (lastMetrics) render(lastMetrics); });

// ------------------------------------------------------------------ MCP servers (GET /mcp)
// Tools from the MCP servers in the run config: the chat offers them to the model (opt-in per request,
// "dacan_mcp": true, which only this page sends); the Monitor lists the servers and what they offer.
let mcpInfo = {servers: [], tools: 0}, mcpRetry = null, mcpPending = null;
function loadMcp() {
  if (!mcpPending) mcpPending = fetchMcp().finally(() => { mcpPending = null; });
  return mcpPending;
}
async function fetchMcp() {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 5000);
  try {
    const r = await fetch("mcp?chat_access=1", {headers: headers(), cache:"no-store", signal:controller.signal});
    if (!r.ok) throw new Error(String(r.status));
    mcpInfo = await r.json();
    setChatAccess(mcpInfo.chat_access);
  } catch (_) {
    setChatAccess(null);
    return;
  } finally { clearTimeout(timeout); }
  renderMcp();
  clearTimeout(mcpRetry);                          // right after the start, servers may still be starting (npx downloads)
  if ((mcpInfo.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}
const MCP_STATE = {ready: ["st-badge--generating", "Connected"], starting: ["st-badge--reading", "Starting"],
                   failed: ["st-badge--error", "Failed"], stopped: ["st-badge--queued", "Stopped"], idle: ["", "Waiting"]};
function renderMcp() {
  const servers = mcpInfo.servers || [];
  $("mcp-card").hidden = false;
  $("mcp-card").querySelector(".mcp-note").hidden = !servers.length;
  $("mcp-row").hidden = !servers.length;
  const ready = servers.filter((s) => s.status === "ready");
  $("mcp-sum").textContent = servers.length ? t("{n} tools · {a} of {b} servers connected", {n: mcpInfo.tools || 0, a: ready.length, b: servers.length}) : t("No MCP servers connected");
  $("mcp-row-sub").textContent = mcpInfo.tools ? t("{n} tools from {names}; the model calls them when it decides to",
                                                   {n: mcpInfo.tools, names: ready.map((s) => s.name).join(", ")})
                                               : t("no server is connected yet (see the Monitor)");
  $("mcp-list").innerHTML = servers.map((s) => {
    const [cls, text] = MCP_STATE[s.status] ? [MCP_STATE[s.status][0], t(MCP_STATE[s.status][1])] : ["", s.status];
    const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
    return `<div class="mcp-server"><div class="mcp-server__head"><span class="st-badge ${cls}">${esc(text)}</span>` +
      `<strong>${esc(s.name)}</strong><span class="muted small">${esc(s.transport)} · ${esc(t("{n} tools", {n: s.tools.length}))}${esc(info)}</span></div>` +
      (s.error ? `<div class="msg-error">${esc(s.error)}</div>` : "") +
      (s.tools.length ? `<div class="mcp-server__tools">${s.tools.map((t) => `<span class="chip" title="${esc(t.description || "")}">${esc(t.tool)}</span>`).join("")}</div>` : "") +
      `</div>`;
  }).join("");
}

// ------------------------------------------------------------------ Model settings (GET / POST /config, #564)
// A few documented keys of the run config (dacan-<model>.json), for every client, from the next start on.  The
// server lists them, checks every value and keeps every other key of the file as it is.
let cfgKeys = [];
const parkingForm = $("parking-form");
const parkingInputs = [...parkingForm.querySelectorAll("input[name]")];
let configRequest = 0;
function renderParking(keys, reserve) {
  const supported = new Set();
  for (const input of parkingInputs) {
    const key = reserve === 20480 && keys.find((k) => k.key === input.name);
    input.closest("label").hidden = !key;
    if (!key) continue;
    supported.add(input.name);
    const pending = input.value !== input.defaultValue || input.validity.badInput;
    input.defaultValue = key.value == null ? "" : String(key.value);
    if (!pending) input.value = input.defaultValue;
    input.placeholder = key.default == null ? t("default") : String(key.default);
    input.max = String(Math.min(key.max ?? Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER));
  }
  parkingForm.hidden = supported.size === 0;
  return supported;
}
parkingForm.addEventListener("input", () => { $("parking-msg").textContent = ""; });
parkingForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const save = $("parking-save"), msg = $("parking-msg");
  if (parkingForm.hidden || save.disabled) return;
  const set = {};
  for (const input of parkingInputs) {
    if (input.closest("label").hidden) continue;
    if (!input.validity.valid || (input.value !== "" && !Number.isSafeInteger(input.valueAsNumber))) {
      msg.textContent = input.validity.rangeOverflow ? t("Maximum: {n}", {n: +input.max}) : t("Enter a nonnegative whole number.");
      input.focus();
      return;
    }
    if (input.value !== input.defaultValue) set[input.name] = input.value === "" ? null : input.valueAsNumber;
  }
  if (!Object.keys(set).length) { msg.textContent = t("Nothing changed."); return; }
  save.disabled = true;
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    ++configRequest;  // an earlier GET must not replace the values just accepted
    for (const input of parkingInputs) {
      if (Object.hasOwn(set, input.name)) input.defaultValue = String(set[input.name] ?? "");
    }
    msg.textContent = t("Parking limits saved for the next server start.");
  } catch (e) {
    msg.textContent = `${t("Not saved")}: ${e.message || e}`;
  } finally { save.disabled = false; }
});
const resourceKeys = ["max_context", "kv_cache", "kv_resident", "slots", "single_slot_pipeline", "cpu_threads", "prefill_chunk", "vram_reserve_mib"];
function showCacheLocation(storage) {
  const box = $("cache-location");
  box.hidden = !storage;
  if (!storage) return;
  const lines = [];
  if (storage.active_kv_resident === 0) lines.push(t("Active KV: the full context is in VRAM."));
  else if (storage.active_kv_resident > 0) lines.push(t("Active KV: {n} recent tokens per attention layer in VRAM; older KV in system RAM.", {n: storage.active_kv_resident}));
  lines.push(t("Parked conversations use system RAM."));
  lines.push(storage.slot_save_path ? t("Manual session snapshots: {path}", {path: storage.slot_save_path}) : t("No on-disk session directory is configured."));
  box.textContent = lines.join(" ");
}
// ------------------------------------------------------------------ GPUs (the config's "gpu", 12.12.2026)
// Checkboxes of the cards this machine has; the server lists them with their names. All checked = "gpu" unset.
let gpuConfig = null;
function renderGpus(k) {
  gpuConfig = k || null;
  const card = $("gpu-card");
  if (!k) { card.hidden = true; return; }
  const chosen = k.value == null ? null : new Set((k.value || []).map(String));
  $("gpu-boxes").innerHTML = (k.choices || []).map((c) => {
    const on = chosen == null || chosen.has(String(c.index));
    const mem = c.memory_mib ? ` — ${Math.round(c.memory_mib / 1024)} GiB` : "";
    return `<label class="st-field gpu-choice"><input type="checkbox" value="${esc(String(c.index))}"${on ? " checked" : ""}>` +
      ` <span>${esc(String(c.index))}: ${esc(String(c.name || ("GPU " + c.index)))}${mem}</span></label>`;
  }).join("");
  card.hidden = false;
}
$("gpu-boxes").addEventListener("change", () => { $("gpu-msg").textContent = ""; });
$("gpu-save").onclick = async () => {
  if (!gpuConfig) return;
  const boxes = [...$("gpu-boxes").querySelectorAll("input[type=checkbox]")];
  const picked = boxes.filter((b) => b.checked).map((b) => Number(b.value)).sort((a, b) => a - b);
  const msg = $("gpu-msg");
  if (!picked.length) { msg.textContent = t("Choose at least one card."); return; }
  const value = picked;   // always an explicit list: null would mean "all" and would drop the layer split
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set: {gpu: value}})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    msg.textContent = b.engine === "restarting" ? t("Saved; the model restarts with the chosen cards.") : t("Saved.");
    ++configRequest;
    loadConfig();
  } catch (e) {
    msg.textContent = "";
    toast("error", t("Not saved"), String(e.message || e), 6000);
  }
};

async function loadConfig() {
  const request = ++configRequest;
  let r;
  try { r = await fetch("config", {headers: headers()}); } catch (e) { r = null; }
  if (request !== configRequest) return;
  const status = $("config-status");
  const needsKey = r && (r.status === 401 || r.status === 403);
  $("cfg-auth").hidden = !needsKey;
  status.hidden = Boolean(r && (r.ok || needsKey));
  if (!r || !r.ok) {
    if (!status.hidden) status.textContent = t("Could not read the installation settings.") + (r ? ` (HTTP ${r.status})` : "");
    parkingForm.hidden = $("cfg-card").hidden = true;
    return;
  }
  const c = await r.json();
  if (request !== configRequest) return;
  const keys = c.keys || [];
  const parking = renderParking(keys, c.parking_min_free_mib);
  renderGpus(keys.find((k) => k.key === "gpu"));
  cfgKeys = keys.filter((k) => k.key !== "gpu" && !parking.has(k.key) && !priceFields.some((field) => field.name === k.key));
  cfgKeys = [...resourceKeys.map(key => cfgKeys.find(k => k.key === key)).filter(Boolean),
             ...cfgKeys.filter(k => !resourceKeys.includes(k.key))];
  showCacheLocation(c.cache_storage);
  $("cfg-file").textContent = c.file || "";
  $("cfg-form").innerHTML = cfgKeys.map((k, i) => {
    const id = `cfg-${i}`, v = k.value;
    let input;
    if (k.kind === "bool" || k.kind === "enum") {
      const opts = k.kind === "bool" ? [["true", t("on")], ["false", t("off")]] : k.choices.map((x) => [x, x]);
      const cur = v == null ? "" : String(v);
      input = `<select class="st-input" id="${id}"><option value=""${cur === "" ? " selected" : ""}>${esc(t("default"))}</option>` +
        opts.map(([val, text]) => `<option value="${esc(val)}"${cur === String(val) ? " selected" : ""}>${esc(text)}</option>`).join("") + `</select>`;
    } else {
      const text = v == null ? "" : Array.isArray(v) ? v.join(", ") : String(v);
      input = `<input class="st-input" id="${id}" ${k.kind === "number" ? 'type="number" step="any" min="0"' : 'type="text"'} ` +
        `value="${esc(text)}" placeholder="${esc(t("default"))}" autocomplete="off">`;
    }
    // the help text comes from the server (serve/runconfig.py EDITABLE) in English; the dictionary has each one
    const help = t(k.help || "");
    return `<label for="${id}" title="${esc(help)}">${esc(help)}<code>${esc(k.key)}</code></label>${input}`;
  }).join("");
  $("cfg-card").hidden = false;
  const kv = keys.find((k) => k.key === "kv_resident");
  if (kv && $("kv-location")) {
    const resident = Number(kv.value);
    $("kv-location").value = resident === 0 ? "vram" : "ram";
    $("kv-current").textContent = resident === 0
      ? t("the whole context in VRAM")
      : t("{n} tokens in VRAM, the rest from RAM", {n: fmt(resident)});
  }
}
function configValue(k, el) {
  const s = el.value.trim();
  if (s === "") return null;
  if (k.kind === "bool") return s === "true";
  if (k.kind === "number") return Number(s);
  if (k.kind === "enum") return k.choices.find(value => String(value) === s) ?? s;
  return s;                                         // enum, or names (the server splits them at commas)
}
$("cfg-save").addEventListener("click", async () => {
  const set = {};
  cfgKeys.forEach((k, i) => {
    const v = configValue(k, $(`cfg-${i}`));
    const old = Array.isArray(k.value) ? k.value.join(", ") : k.value;
    if (JSON.stringify(v) !== JSON.stringify(old ?? null)) set[k.key] = v;
  });
  if (!Object.keys(set).length) { $("cfg-msg").textContent = t("Nothing changed."); return; }
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    $("cfg-msg").textContent = b.changed.length
      ? t("Saved ({list}); the earlier file is {file}.bak. Start the model again to use it.", {list: b.changed.join(", "), file: b.file})
      : t("Nothing changed.");
    loadConfig();
  } catch (e) {
    $("cfg-msg").textContent = "";
    toast("error", t("Not saved"), String(e.message || e), 6000);
  }
});

// ------------------------------------------------------------------ Markdown (escaped first, then formatted)
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s)
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code class="inline">${esc(codes[+i])}</code>`);
}
function codeBlock(lang, code) {
  return `<div class="st-code"><div class="st-code__head"><span>${esc(lang || t("code"))}</span>` +
    `<button class="st-btn st-btn--icon" data-code-copy aria-label="${esc(t("Copy code"))}">${icon("copy")}</button></div>` +
    `<pre><code>${esc(code)}</code></pre></div>`;
}
function blocks(text) {
  const out = [], lines = text.split("\n");
  let para = [], list = null;
  const flushPara = () => { if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map((i) => `<li>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (!l.trim()) { flushPara(); flushList(); continue; }
    if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flushPara(); flushList(); out.push(`<${m[1].length <= 2 ? "h3" : "h4"}>${inline(m[2])}</${m[1].length <= 2 ? "h3" : "h4"}>`); continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(l)) { flushPara(); flushList(); out.push("<hr>"); continue; }
    if ((m = l.match(/^>\s?(.*)$/))) { flushPara(); flushList(); out.push(`<blockquote>${inline(m[1])}</blockquote>`); continue; }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      flushPara(); flushList();
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      let html = `<table><thead><tr>${cells(l).map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>`;
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) html += `<tr>${cells(lines[i++]).map((c) => `<td>${c}</td>`).join("")}</tr>`;
      i--;
      out.push(html + "</tbody></table>");
      continue;
    }
    if ((m = l.match(/^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$/))) {
      flushPara();
      const tag = m[1] ? "ol" : "ul";
      if (!list || list.tag !== tag) { flushList(); list = {tag, items: []}; }
      list.items.push(m[2]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(l)) { list.items[list.items.length - 1] += " " + l.trim(); continue; }
    flushList();
    para.push(l);
  }
  flushPara(); flushList();
  return out.join("");
}
function markdown(text) {
  let html = "", rest = text;
  for (;;) {
    const m = rest.match(/(^|\n)```([^\n`]*)\n/);
    if (!m) { html += blocks(rest); break; }
    html += blocks(rest.slice(0, m.index));
    rest = rest.slice(m.index + m[0].length);
    const end = rest.match(/(^|\n)```[ \t]*(\n|$)/);
    if (!end) { html += codeBlock(m[2].trim(), rest); break; }         // still streaming
    html += codeBlock(m[2].trim(), rest.slice(0, end.index));
    rest = rest.slice(end.index + end[0].length);
  }
  return html;
}

// ------------------------------------------------------------------ Chat
const DEFAULTS = {thinking: "high", temperature: 0.9, top_p: 0.95, top_k: 20, max: "", seed: "7", show: true, esp: true, mcp: true};
// DACAN 19.10.2026: temperature 0.9 and seed 7 by default. A browser that kept an earlier default untouched
// (temperature 0.6 / 0.55 / 0.2 with top_p 0.95, top_k 20 and no seed) takes the new one; a value the user set stays.
const OLD_DEFAULT_TEMPERATURES = [0.6, 0.55, 0.2];
let settings = (() => {
  const s = store.get("sampling", {});
  if (OLD_DEFAULT_TEMPERATURES.includes(+s.temperature) && +s.top_p === 0.95 && +s.top_k === 20 && !s.seed) {
    s.temperature = DEFAULTS.temperature;
    s.seed = DEFAULTS.seed;
  }
  return {...DEFAULTS, ...s};
})();
const CHAT_PREFIX = "dacan.conversation.";
const chatId = () => [...crypto.getRandomValues(new Uint8Array(16))].map(x => x.toString(16).padStart(2, "0")).join("");
function newConversation(saved = {}) {
  const history = Array.isArray(saved.messages) ? saved.messages : [];
  for (const msg of history) if (msg.inProgress) { delete msg.inProgress; msg.stopped = true; msg.metaInfo = {...msg.metaInfo, stopped:true}; }
  return {id: saved.id || chatId(), created: saved.created || Date.now(), messages:history, draft:saved.draft || "",
          attachments:[], busy:null, internet:saved.internet === true,
          reasoningVisible:typeof saved.reasoningVisible === "boolean" ? saved.reasoningVisible : null,
          sshEnabled:typeof saved.sshEnabled === "boolean" ? saved.sshEnabled : !!saved.ssh,
          ssh:typeof saved.ssh === "string" ? saved.ssh : ""};
}
function loadConversations() {
  const found = [];
  try {
    for (const key of Object.keys(localStorage)) {
      if (!key.startsWith(CHAT_PREFIX)) continue;
      try {
        const saved = JSON.parse(localStorage.getItem(key));
        if (saved && /^[a-f0-9]{32}$/.test(saved.id) && key === CHAT_PREFIX + saved.id) found.push(newConversation(saved));
      } catch (_) { /* A damaged record does not hide the rest of the workspace. */ }
    }
  } catch (_) { /* Private browsing can still run multiple chats in memory. */ }
  if (!found.length) found.push(newConversation({messages:store.get("chat", [])}));
  return found.sort((a, b) => a.created - b.created || a.id.localeCompare(b.id));
}
const conversations = loadConversations();
let activeChat = conversations.find(c => c.id === store.get("activeConversation", "")) || conversations[0];
let storageNotice = false;
function saveChat(chat = activeChat) {
  if (!conversations.includes(chat)) return;
  const messages = chat.messages.map(m => ({...m, images:(m.images || []).map(i => ({name:i.name})),
                                             files:(m.files || []).map(f => ({name:f.name}))}));
  try {
    localStorage.setItem(CHAT_PREFIX + chat.id, JSON.stringify({id:chat.id, created:chat.created, draft:chat.draft,
                         messages, reasoningVisible:chat.reasoningVisible, internet:chat.internet, sshEnabled:chat.sshEnabled, ssh:chat.ssh}));
  } catch (_) {
    if (!storageNotice) { storageNotice = true; toast("warn", t("Chat history could not be saved"), t("Export the chat to keep a copy.")); }
  }
}
function tabTitle(chat) {
  const first = chat.messages.find(m => m.role === "user");
  const title = first?.text || first?.files?.[0]?.name || first?.images?.[0]?.name;
  return title?.trim().replace(/\s+/g," ").slice(0,55) || t("Chat {n}", {n:conversations.indexOf(chat) + 1});
}
function drawConversationTabs() {
  const list = $("chat-tabs"), focused = document.activeElement?.dataset.conversation;
  list.replaceChildren();
  for (const chat of conversations) {
    const button = document.createElement("button");
    button.type = "button"; button.id = "thread-" + chat.id; button.dataset.conversation = chat.id;
    button.setAttribute("role","tab"); button.setAttribute("aria-controls","chat");
    button.setAttribute("aria-selected", String(chat === activeChat)); button.tabIndex = chat === activeChat ? 0 : -1;
    button.dataset.running = String(!!chat.busy);
    button.textContent = tabTitle(chat); button.title = button.textContent;
    if (chat.busy) button.setAttribute("aria-label", button.textContent + " · " + t("Request in progress"));
    button.onclick = () => selectChat(chat);
    button.onkeydown = (event) => {
      const i = conversations.indexOf(chat);
      const n = {ArrowLeft:i-1, ArrowRight:i+1, Home:0, End:conversations.length-1}[event.key];
      if (n == null) return;
      event.preventDefault(); selectChat(conversations[(n + conversations.length) % conversations.length], true);
    };
    list.append(button);
  }
  $("chat").setAttribute("aria-labelledby","thread-" + activeChat.id);
  if (focused && $("thread-" + focused)) $("thread-" + focused).focus({preventScroll:true});
}
function selectChat(next, tabFocus = false) {
  if (next !== activeChat) {
    activeChat.draft = $("input").value; saveChat();
    activeChat = next;
  }
  store.set("activeConversation", next.id);
  $("input").value = next.draft; autosize(); renderAttachments(); renderChat(); setBusy(!!next.busy);
  drawConversationTabs(); refreshAccess();
  const active = $("thread-" + next.id);
  active.scrollIntoView({block:"nearest", inline:"nearest"});
  if (tabFocus) active.focus(); else $("input").focus();
}
function createChat() {
  const next = newConversation(); conversations.push(next); saveChat(next); showTab("chat"); selectChat(next);
}
$("chat-close").onclick = () => {
  const removed = activeChat;
  if (!confirm(t("Close this chat and remove its saved history?"))) return;
  if (removed.busy) removed.busy.controller.abort();
  const i = conversations.indexOf(removed);
  conversations.splice(i,1);
  try { localStorage.removeItem(CHAT_PREFIX + removed.id); } catch (_) {}
  if (!conversations.length) conversations.push(newConversation());
  selectChat(conversations[Math.min(i,conversations.length-1)]); saveChat();
};
let accessInfo = {internet:false, ssh_profiles:[], supported:false};
function unavailableAccess(chat) {
  const issues = [];
  if (chat.internet && !accessInfo.internet) {
    issues.push(accessInfo.supported ? "Internet search is disabled on this server. Retry after it is enabled or turn off search to send offline." : "Could not verify Internet search. Retry or turn off search to send offline.");
  }
  if (chat.sshEnabled && !accessInfo.ssh_profiles.length) {
    issues.push("SSH is selected. The owner must add an OpenSSH profile to chat_access.ssh_profiles in the model configuration.");
  } else if (chat.sshEnabled && !accessInfo.ssh_profiles.includes(chat.ssh)) {
    issues.push("SSH is selected. Choose the host profile to connect.");
  }
  return issues;
}
function refreshAccess() {
  const internet = $("chat-internet"), ssh = $("chat-ssh"), profiles = $("chat-host");
  internet.checked = activeChat.internet;
  internet.indeterminate = activeChat.internet && !accessInfo.internet;
  internet.title = internet.indeterminate ? t(unavailableAccess(activeChat)[0]) : "DuckDuckGo · Exa";
  ssh.checked = activeChat.sshEnabled;
  const names = accessInfo.ssh_profiles;
  if (ssh.checked && !activeChat.ssh && names.length === 1) { activeChat.ssh = names[0]; saveChat(); }
  profiles.replaceChildren(new Option(t("Choose an SSH profile"),""), ...names.map(name => new Option(name,name)));
  profiles.value = names.includes(activeChat.ssh) ? activeChat.ssh : "";
  profiles.hidden = !ssh.checked || !names.length;
  const note = $("access-note");
  note.textContent = unavailableAccess(activeChat).map(key => t(key)).join(" ");
  note.hidden = !note.textContent;
}
$("chat-internet").onchange = e => {
  if (!e.target.checked && activeChat.busy) activeChat.busy.controller.abort();
  activeChat.internet = e.target.checked; saveChat(); refreshAccess();
  if (activeChat.internet) loadMcp();
};
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && activeChat.internet) loadMcp();
});
$("chat-ssh").onchange = e => {
  if (!e.target.checked && activeChat.busy) activeChat.busy.controller.abort();
  activeChat.sshEnabled = e.target.checked; refreshAccess(); saveChat();
};
$("chat-host").onchange = e => {
  if (activeChat.busy) activeChat.busy.controller.abort();
  activeChat.ssh = e.target.value; saveChat(); refreshAccess();
};
function setChatAccess(info) {
  accessInfo = {internet:info?.internet === true, ssh_profiles:Array.isArray(info?.ssh_profiles) ? info.ssh_profiles : [], supported:!!info};
  refreshAccess();
}
saveChat();

function timeStr(ms) { return new Date(ms).toLocaleTimeString(locale(), {hour: "2-digit", minute: "2-digit"}); }

function msgEl(m, i) {
  const el = document.createElement("div");
  el.className = `st-msg st-msg--${m.role}`;
  el.dataset.i = i;
  if (m.role === "user") {
    if (m.files && m.files.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const f of m.files) {
        const c = document.createElement("span");
        c.className = "chip";
        c.innerHTML = icon("attach", "st-icon st-icon--sm");
        c.append(f.name);
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.images && m.images.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const im of m.images) {
        if (im.url) { const img = document.createElement("img"); img.src = im.url; img.alt = im.name || t("image"); wrap.appendChild(img); }
        else { const c = document.createElement("span"); c.className = "chip"; c.innerHTML = icon("image", "st-icon st-icon--sm"); c.append(im.name || t("image")); wrap.appendChild(c); }
      }
      el.appendChild(wrap);
    }
    const b = document.createElement("div");
    b.className = "st-bubble";
    b.textContent = m.text;
    el.appendChild(b);
    const meta = document.createElement("div");
    meta.className = "st-msg__meta";
    meta.textContent = t("You · {time}", {time: timeStr(m.time)});
    el.appendChild(meta);
  } else {
    el.innerHTML = '<div class="answer-author"><img src="web/favicon.svg" width="18" height="18" alt="">DACAN</div>' +
      `<details class="st-collapse think" hidden><summary>${icon("thinking", "st-icon st-icon--sm")}<span class="think-title"></span>` +
      `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body thinking"></div></details>` +
      `<div class="st-bubble"></div><div class="st-msg__meta"><span class="meta-text"></span>` +
      `<button class="st-btn st-btn--icon" data-msg-copy aria-label="${esc(t("Copy the answer"))}" title="${esc(t("Copy"))}">${icon("copy")}</button></div>`;
    updateAssistant(el, m, activeChat.busy?.msg === m);
    if (m.setup && !m.inProgress && !m.stopped && !m.error) renderSetupProposal(el,m);
  }
  return el;
}
// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and
// the result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["st-badge--reading", "Writing"], running: ["st-badge--generating", "Running"], done: ["", "Done"],
                    error: ["st-badge--error", "Error"], skipped: ["st-badge--queued", "Not run"]};
function toolHtml(tc, k) {
  const [cls, label] = TOOL_STATE[tc.state] ? [TOOL_STATE[tc.state][0], t(TOOL_STATE[tc.state][1])] : ["", tc.state];
  const args = tc.arguments == null ? "" : JSON.stringify(tc.arguments, null, 2);
  const preview = tc.result != null ? tc.result : args.replace(/\s+/g, " ");
  let body = "";
  if (tc.open) {
    body = `<div class="tool-call__label">${esc(t("Arguments"))}</div><pre class="tool-call__pre">${esc(args || t("(being written)"))}</pre>`;
    if (tc.result != null) {
      body += `<div class="tool-call__label">${esc(t(tc.ok ? "Result" : "Error"))}${tc.chars ? esc(t(" · {n} characters", {n: tc.chars})) : ""}` +
              `${tc.truncated ? esc(t(", cut for the model")) : ""}</div><pre class="tool-call__pre">${esc(tc.result)}</pre>`;
    }
  }
  return `<details class="st-collapse tool-call" data-tool="${k}" data-state="${esc(tc.state)}"${tc.open ? " open" : ""}>` +
    `<summary>${icon("tool", "st-icon st-icon--sm")}<span class="tool-call__name" title="${esc(tc.name || "")}">${esc(tc.tool || tc.name || t("tool"))}</span>` +
    (tc.server ? `<span class="muted small">${esc(tc.server)}</span>` : "") +
    `<span class="tool-call__preview muted">${esc(preview.slice(0, 200))}</span>` +
    `<span class="st-badge ${cls}">${esc(label)}</span>${tc.ms != null && tc.state !== "skipped" ? `<span class="muted small">${fmt(tc.ms / 1000, 1)} ${esc(t("s"))}</span>` : ""}` +
    `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body">${body}</div></details>`;
}
// the answer's text with the tool blocks where the model called them
function answerHtml(m) {
  if (!m.tools || !m.tools.length) return markdown(m.text || "");
  let html = "", pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) html += markdown(m.text.slice(pos, at));
    pos = at;
    html += toolHtml(t, k);
  });
  return html + markdown(m.text.slice(pos));
}
// a tool event from the stream (the `dacan_mcp` field of a chunk)
function onTool(m, x) {
  if (x.event === "limit") { m.limit = x.max_rounds; return; }
  m.tools = m.tools || [];
  let t = m.tools.find((y) => y.id === x.id);
  if (!t) { t = {id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing"}; m.tools.push(t); }
  if (x.event === "call") {
    Object.assign(t, {name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running"});
  } else if (x.event === "result") {
    Object.assign(t, {result: x.text, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms,
                      state: x.skipped ? "skipped" : x.ok ? "done" : "error"});
  }
}
function updateReasoning(el, m, streaming) {
  const det = el.querySelector("details.think");
  det.hidden = !m.reasoning || activeChat.reasoningVisible === false;
  if (!det.hidden) {
    const thinkingNow = streaming && !m.text;
    el.querySelector(".think-title").textContent = thinkingNow ? t("Thinking…") :
      m.thinkSecs != null ? t("Thought for {x} s", {x: fmt(m.thinkSecs, 1)}) : t("Thoughts");
    const body = el.querySelector(".thinking");
    const expand = activeChat.reasoningVisible === true || (thinkingNow && settings.show);
    if (!det.dataset.touched && det.open !== expand) { det._auto = true; det.open = expand; }
    if (det.open) { body.textContent = m.reasoning; delete body.dataset.pending; }
    else body.dataset.pending = "1";
  }
}
function updateAssistant(el, m, streaming) {
  updateReasoning(el, m, streaming);
  const bubble = el.querySelector(".st-bubble");
  if (m.error) {
    bubble.innerHTML = `<div class="msg-error"></div>`;
    bubble.firstChild.textContent = m.error;
  } else if (!m.text && streaming && !(m.tools && m.tools.length)) {
    bubble.innerHTML = m.reasoning ? `<span class="muted cursor">${esc(t("Writing"))}</span>` : `<span class="cursor"></span>`;
  } else {
    bubble.innerHTML = answerHtml(m);
    if (streaming) bubble.classList.add("cursor"); else bubble.classList.remove("cursor");
  }
  el.querySelector(".meta-text").textContent = metaText(m) || (streaming ? "" : m.stopped ? t("Stopped") : "");
  el.querySelector("[data-msg-copy]").hidden = streaming || !m.text;
}
function syncReasoningButton() {
  const button = $("chat-reasoning"), shown = activeChat.reasoningVisible !== false;
  button.setAttribute("aria-pressed", String(shown));
  button.title = t(shown ? "Hide reasoning in this chat" : "Show reasoning in this chat");
}
$("chat-reasoning").onclick = () => {
  const follow = nearBottom();
  activeChat.reasoningVisible = activeChat.reasoningVisible === false;
  for (const el of $("chat").querySelectorAll(".st-msg--assistant")) {
    const m = activeChat.messages[Number(el.dataset.i)];
    delete el.querySelector("details.think").dataset.touched;
    updateReasoning(el, m, activeChat.busy?.msg === m);
  }
  syncReasoningButton(); saveChat();
  if (follow) scrollDown(true);
};
function renderChat() {
  syncReasoningButton();
  const chat = $("chat");
  chat.querySelectorAll(".st-msg").forEach((e) => e.remove());
  $("chat-empty").hidden = activeChat.messages.length > 0;
  activeChat.messages.forEach((m, i) => chat.appendChild(msgEl(m, i)));
  if (activeChat.messages.length) scrollDown(true);
  else $("chat-scroll").scrollTop = 0;
}
function nearBottom() { const s = $("chat-scroll"); return s.scrollHeight - s.scrollTop - s.clientHeight < 120; }
function scrollDown(force) { const s = $("chat-scroll"); if (force || nearBottom()) s.scrollTop = s.scrollHeight; }

$("chat").addEventListener("click", (e) => {
  const cc = e.target.closest("[data-code-copy]");
  if (cc) { copyText(cc.closest(".st-code").querySelector("pre").textContent, cc); return; }
  const mc = e.target.closest("[data-msg-copy]");
  if (mc) { const i = +mc.closest(".st-msg").dataset.i; copyText(activeChat.messages[i].text, mc); return; }
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const sum = e.target.closest(".tool-call > summary");
  if (sum) {
    e.preventDefault();
    const el = sum.closest(".st-msg"), m = activeChat.messages[+el.dataset.i], t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    updateAssistant(el, m, activeChat.busy?.msg === m);
  }
});
$("chat").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.tagName !== "DETAILS" || !d.classList.contains("think")) return;
  if (d._auto) { d._auto = false; return; }          // our own open/close, not the user's
  d.dataset.touched = "1";
  const body = d.querySelector(".thinking");
  if (d.open && body.dataset.pending) { body.textContent = activeChat.messages[+d.closest(".st-msg").dataset.i].reasoning; delete body.dataset.pending; }
}, true);

function apiMessages(chat) {
  const out = [];
  for (const m of chat.messages) {
    if (m.role === "user") {
      const imgs = (m.images || []).filter((i) => i.url);
      const text = userText(m);
      out.push({role: "user", content: imgs.length ? [{type: "text", text},
        ...imgs.map((i) => ({type: "image_url", image_url: {url: i.url}}))] : text});
    } else if (chat.busy?.msg !== m) {            // the answer being asked for now is not history yet
      out.push(...assistantMessages(m));
    }
  }
  return out;
}
// An answer that used MCP tools goes back as the model wrote it: per round the text before the calls, the calls and
// their results (as the model read them), then the rest - so the next question can build on what the tools found.
function assistantMessages(m) {
  const ran = (m.tools || []).filter((t) => t.round != null && t.result != null && t.state !== "skipped");
  // #1392: a turn with no answer text (only reasoning, a stop before the first content token, or an error) still goes
  // back as an assistant turn, so the history keeps alternating and a reasoning model sees that it already answered.
  // The server leaves such a turn out of the prompt itself (serve/frontend.py, #843); reasoning_content rides along.
  if (!ran.length) {
    const msg = {role: "assistant", content: m.text || ""};
    if (!m.text && m.reasoning) msg.reasoning_content = m.reasoning;
    return [msg];
  }
  const out = [];
  let pos = 0;
  for (const r of [...new Set(ran.map((t) => t.round))]) {
    const calls = ran.filter((t) => t.round === r);
    const at = Math.min(Math.max(pos, calls[0].at || 0), m.text.length);
    out.push({role: "assistant", content: m.text.slice(pos, at).trim(),
              tool_calls: calls.map((t) => ({id: t.id, type: "function", function: {name: t.name, arguments: JSON.stringify(t.arguments || {})}}))});
    for (const t of calls) out.push({role: "tool", tool_call_id: t.id, content: t.result});
    pos = at;
  }
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({role: "assistant", content: rest});
  return out;
}

function setBusy(on) {
  $("stop-btn").hidden = !on;
  $("send-btn").disabled = on;
  $("composer-hint").textContent = on ? "" : t("Shift+Enter: new line");
}
// the line under an answer, written in the page's language from its facts (metaInfo); a chat kept by an older page
// has the English line itself (meta)
function metaText(m) {
  const f = m.metaInfo;
  if (!f) return m.meta || "";
  let s = "";
  if (f.n) {
    s = t("{n} tokens", {n: f.n}) + (f.rate ? ` · ${fmt(f.rate, 1)} ${t("tok/s")}` : "") + (f.stopped ? t(" · stopped") : "") +
        (f.projection == null ? "" : t(f.projection ? " · projection on" : " · projection off"));
  } else if (f.stopped) {
    s = t("Stopped");
  }
  if (f.tools) s = (s ? `${s} · ` : "") + t("{n} tool calls", {n: f.tools});
  if (f.limit) s += t(" · stopped at the limit of {n} tool rounds (mcp.max_rounds)", {n: f.limit});
  return s;
}

const checkingSearch = new WeakSet();
async function send() {
  const owner = activeChat;
  const {messages, attachments} = owner;
  const text = $("input").value.trim();
  if ((!text && !attachments.length) || owner.busy || checkingSearch.has(owner)) return;
  if (owner.internet) {
    checkingSearch.add(owner);
    try { await loadMcp(); } finally { checkingSearch.delete(owner); }
    const draft = activeChat === owner ? $("input").value : owner.draft;
    if (!conversations.includes(owner) || !owner.internet || draft.trim() !== text) return;
    if (!accessInfo.internet) {
      if (activeChat === owner) toast("warn", t("Message not sent"), t(unavailableAccess(owner)[0]));
      return;
    }
  }
  const setup = owner.preparedSetup;
  delete owner.preparedSetup;
  messages.push({role: "user", text, images: attachments.filter((a) => a.kind !== "file"),
                 files: attachments.filter((a) => a.kind === "file"), time: Date.now()});
  owner.attachments = [];
  owner.draft = "";
  if (owner === activeChat) {
    renderAttachments();
    $("input").value = "";
    autosize();
  }
  const m = {role: "assistant", text: "", reasoning: "", time: Date.now()};
  if (setup) m.setup = setup;
  messages.push(m);
  if (owner === activeChat) renderChat();
  const index = messages.length - 1;
  const controller = new AbortController();
  owner.busy = {controller, msg: m}; m.inProgress = true;
  saveChat(owner); drawConversationTabs();
  if (owner === activeChat) setBusy(true);

  const body = {model: health.model, messages: apiMessages(owner), stream: true,
                reasoning_effort: settings.thinking};
  if (settings.temperature > 0) {
    Object.assign(body, {temperature: +settings.temperature, top_p: +settings.top_p, top_k: +settings.top_k});
  } else {
    body.temperature = 0;
  }
  // An omitted seed inherits the server default; zero asks the native sampler for a random seed.
  body.seed = Number(settings.seed || 0);
  if (settings.max) body.max_tokens = +settings.max;
  if (projectionLoaded()) body.experimental_speed_projection = !!settings.esp;
  if (setup) body.messages.unshift({role:"system", content:setupPrompt(setup)});
  body.dacan_chat_id = owner.id;
  body.dacan_access = {internet: owner.internet,
                       ssh: owner.sshEnabled && accessInfo.ssh_profiles.includes(owner.ssh) ? owner.ssh : ""};
  const missing = unavailableAccess(owner);
  if (missing.length) {
    const note = missing.join(" ") + " Inform the user if a task needs an unavailable tool.";
    if (body.messages[0]?.role === "system") body.messages[0].content += "\n" + note;
    else body.messages.unshift({role:"system", content:note});
  }
  if (settings.mcp !== false && accessInfo.supported && mcpInfo.tools > 0) body.dacan_mcp = true;

  let firstAt = null, thinkStart = null, usage = null, frame = 0;
  let savedAt = performance.now();
  const paint = () => {
    frame = 0;
    if (activeChat !== owner) return;
    const el = $("chat").querySelector(`.st-msg[data-i="${index}"]`);
    if (el) { updateAssistant(el, m, true); scrollDown(); }
  };
  try {
    const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body),
                                                   signal: controller.signal});
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
      if (r.status === 401) msg = t("This server needs an API key: add it under System > Settings.");
      throw new Error(msg);
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;              // ": keep-alive" comments while a long prompt is read
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        let j;
        try { j = JSON.parse(data); } catch (e) { continue; }
        if (j.error) throw new Error(j.error.message || t("the engine reported an error"));
        if (j.usage) usage = j.usage;
        if (j.dacan_mcp) onTool(m, j.dacan_mcp);
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;   // a new round after a tool
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (!thinkStart) thinkStart = performance.now();
          if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += "\n\n";
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
          if (lastTool && m.text && lastTool.at === m.text.length) m.text += "\n\n";
          m.text += d.content;
        }
        if (performance.now() - savedAt >= 2500) { saveChat(owner); savedAt = performance.now(); }
        if (activeChat === owner && !frame) frame = requestAnimationFrame(paint);
      }
    }
  } catch (e) {
    if (e.name === "AbortError") m.stopped = true;
    else { m.error = e.message || String(e); toast("error", t("The request failed"), m.error, 6000); }
  }
  if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
  // the line under the answer: its facts, written in the page's language when shown (metaText)
  const n = usage ? usage.completion_tokens : null;
  const info = {};
  if (n && firstAt) {
    const secs = (performance.now() - firstAt) / 1000;
    Object.assign(info, {n, rate: n >= 32 && secs > 0.25 ? n / secs : null, stopped: !!m.stopped,
                         projection: projectionLoaded() ? !!settings.esp : null});
  } else if (m.stopped) {
    info.stopped = true;
  }
  for (const tc of m.tools || []) if (tc.state === "writing" || tc.state === "running") { tc.state = "skipped"; tc.ms = null; }
  const ran = (m.tools || []).filter((tc) => tc.state === "done" || tc.state === "error").length;
  if (ran) info.tools = ran;
  if (m.limit) info.limit = m.limit;
  if (Object.keys(info).length) m.metaInfo = info;
  owner.busy = null; delete m.inProgress;
  if (frame) cancelAnimationFrame(frame);
  saveChat(owner); drawConversationTabs();
  if (activeChat === owner) { setBusy(false); renderChat(); }
}

$("composer").onsubmit = (e) => { e.preventDefault(); send(); };
$("stop-btn").onclick = () => { if (activeChat.busy) activeChat.busy.controller.abort(); };
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
function autosize() { const t = $("input"); t.style.height = "auto"; t.style.height = `${Math.min(t.scrollHeight, innerHeight * 0.4)}px`; }
$("input").addEventListener("input", () => { autosize(); activeChat.draft = $("input").value; });
window.addEventListener("pagehide", () => { activeChat.draft = $("input").value; saveChat(); for (const chat of conversations) if (chat !== activeChat && chat.busy) saveChat(chat); });

const setupKeys = new Set(["cpu_threads","max_context","kv_cache","slots"]);
async function setupConfig() {
  const response = await fetch("config", {headers:headers()});
  if (!response.ok) throw new Error(t("Could not read the installation settings."));
  const config = await response.json();
  return (config.keys || []).filter(k => setupKeys.has(k.key)).map(({key,value,choices,min,max}) => ({key,value,choices,min,max}));
}
function setupPrompt(setup) {
  return "Help the owner configure this local DACAN installation. The measurements and allowed settings follow. Explain your reasoning in the user's language. If a change is justified, end with one fenced dacan-config JSON object containing only the changed keys and values from these choices or ranges. The owner reviews the proposal. Never assume a benchmark or guaranteed speed. " + JSON.stringify(setup);
}
$("setup-help").onclick = async () => {
  const owner = activeChat;
  if (owner.busy) return;
  try {
    const keys = await setupConfig();
    if (owner !== activeChat || owner.busy) return;
    const m = lastMetrics || {}, hw = m.hardware || {}, st = m.hardware_static || {}, engine = m.engine || {};
    owner.preparedSetup = {keys, model:health.model, cpu:st.cpu_name, cores:st.cores, threads:st.threads,
      ram_bytes:hw.ram_total, gpus:(st.gpus || []).map((g,i) => ({name:g.name, vram_bytes:hw.gpus?.[i]?.mem_total})),
      context:engine.max_context, kv_resident:engine.kv_resident, slots:engine.batch_slots};
    const input = $("input"); input.value = (input.value.trim() ? input.value.trim() + "\n" : "") + t("Recommend DACAN settings for this hardware and explain the trade-offs.");
    send();
  } catch (e) { toast("error", t("The request failed"), e.message); }
};
function renderSetupProposal(el, message) {
  const match = /\x60{3}dacan-config\s*\n([\s\S]*?)\n\x60{3}/i.exec(message.text || "");
  if (!match) return;
  let proposed;
  try { proposed = JSON.parse(match[1]); } catch (_) { return; }
  if (!proposed || typeof proposed !== "object" || Array.isArray(proposed)) return;
  const changes = {}, was = {};
  for (const [key,value] of Object.entries(proposed)) {
    const option = message.setup.keys.find(k => k.key === key && setupKeys.has(key));
    if (!option || value === null || (option.choices?.length ? !option.choices.includes(value) :
        !Number.isInteger(value) || option.min == null || option.max == null || value < option.min || value > option.max)) return;
    if (value !== (option.value ?? null)) { changes[key] = value; was[key] = option.value ?? null; }
  }
  if (!Object.keys(changes).length) return;
  const box = document.createElement("section"); box.className = "setup-proposal";
  const title = document.createElement("h3"); title.textContent = t("Review proposed settings");
  const list = document.createElement("dl");
  for (const [key,value] of Object.entries(changes)) {
    const name = document.createElement("dt"), oldNew = document.createElement("dd");
    name.textContent = key; oldNew.textContent = String(was[key] ?? t("Automatic")) + " → " + String(value);
    list.append(name,oldNew);
  }
  const button = document.createElement("button");button.type="button";button.className="st-btn st-btn--secondary";
  button.textContent = t(message.setupSaved ? "Saved for the next model start." : "Save these settings");button.disabled = !!message.setupSaved;
  const owner=activeChat;
  button.onclick = async () => {
    button.disabled = true;
    try {
      const current = await setupConfig();
      if (Object.keys(was).some(key => !current.some(k => k.key === key && (k.value ?? null) === was[key]))) throw new Error(t("Configuration has changed. Request a fresh recommendation."));
      const response = await fetch("config", {method:"POST", headers:headers(true), body:JSON.stringify({set:changes})});
      if (!response.ok) throw new Error((await response.json()).error?.message || "HTTP " + response.status);
      message.setupSaved = true; saveChat(owner); button.textContent = t("Saved for the next model start.");
    } catch (e) { button.disabled=false; toast("error", t("The request failed"), e.message); }
  };
  box.append(title,list,button);el.append(box);
}


for (const button of document.querySelectorAll("[data-start]")) {
  button.onclick = () => {
    if (button.dataset.start === "file") {
      $("file").click();
      return;
    }
    const input = $("input");
    const prompt = button.dataset.start === "code"
      ? t("Review the following code and suggest improvements.")
      : t("Help me make a step-by-step plan for this task.");
    input.value += (input.value ? "\n\n" : "") + prompt + "\n\n";
    input.focus();
    input.setSelectionRange(input.value.length, input.value.length);
    autosize();
  };
}

$("new-btn").onclick = createChat;
$("export-btn").onclick = () => {
  const messages = activeChat.messages;
  if (!messages.length) { toast("info", t("Nothing to save yet")); return; }
  const tools = (m) => (m.tools || []).filter((tc) => tc.result != null).map((tc) =>
    `<details><summary>${t("Tool")} ${tc.server ? `${tc.server} / ` : ""}${tc.tool || tc.name}${tc.ok ? "" : t(" (error)")}</summary>\n\n` +
    `\`\`\`json\n${JSON.stringify(tc.arguments || {}, null, 2)}\n\`\`\`\n\n\`\`\`\n${tc.result}\n\`\`\`\n\n</details>\n\n`).join("");
  const md = messages.map((m) => m.role === "user" ? `## ${t("You")}\n\n${m.text}\n` :
    `## ${health.model}\n\n${m.reasoning ? `<details><summary>${t("Thinking")}</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}${tools(m)}${m.text || m.error || ""}\n`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], {type: "text/markdown"}));
  a.download = `dacan-chat-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// pictures and text files: the attach button, dropping them on the chat, or pasting a picture (issue #30)
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;
const MAX_TEXT_FILE = 512 * 1024;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
function addFiles(files) {
  const owner = activeChat, attachments = owner.attachments;
  for (const f of files) {
    if (f.type.startsWith("image/")) {
      if (!health.images) { toast("warn", t("Pictures are off"), t("This model was set up for text only.")); continue; }
      if (f.size > 20e6) { toast("warn", t("Picture too large"), t("{name} is over 20 MB.", {name: f.name})); continue; }
      const r = new FileReader();
      r.onload = () => { attachments.push({kind: "image", name: f.name || t("pasted image"), url: r.result}); if (owner === activeChat) renderAttachments(); };
      r.readAsDataURL(f);
      continue;
    }
    if (!isTextFile(f)) {
      toast("warn", t("Not a text file"), t(health.images ? "{name}: attach text files (code, notes, logs, data) or pictures."
                                                          : "{name}: attach text files (code, notes, logs, data).", {name: f.name}));
      continue;
    }
    if (f.size > MAX_TEXT_FILE) { toast("warn", t("File too large"), t("{name} is over 512 KB.", {name: f.name})); continue; }
    const r = new FileReader();
    r.onload = () => {
      const text = String(r.result);
      if (text.includes("\u0000")) { toast("warn", t("Not a text file"), t("{name} looks like a binary file.", {name: f.name})); return; }
      attachments.push({kind: "file", name: f.name, text});
      if (owner === activeChat) renderAttachments();
    };
    r.readAsText(f);
  }
}
// a file's text in the message, fenced with more backticks than it contains itself
function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
function renderAttachments() {
  const attachments = activeChat.attachments;
  const box = $("attachments");
  box.hidden = !attachments.length;
  box.innerHTML = "";
  attachments.forEach((a, i) => {
    const c = document.createElement("span");
    c.className = "chip";
    c.innerHTML = icon(a.kind === "file" ? "attach" : "image", "st-icon st-icon--sm");
    c.append(a.name);
    const x = document.createElement("button");
    x.type = "button"; x.className = "st-btn st-btn--icon"; x.setAttribute("aria-label", t("Remove"));
    x.innerHTML = icon("trash");
    x.onclick = () => { attachments.splice(i, 1); renderAttachments(); };
    c.appendChild(x);
    box.appendChild(c);
  });
}
$("attach-btn").onclick = () => $("file").click();
// drop files on the chat or the message box
for (const id of ["chat", "composer"]) {
  const el = $(id);
  el.addEventListener("dragover", (e) => {
    if (![...(e.dataTransfer || {}).types || []].includes("Files")) return;
    e.preventDefault();
    $("composer").classList.add("dragging");
  });
  el.addEventListener("dragleave", () => $("composer").classList.remove("dragging"));
  el.addEventListener("drop", (e) => {
    $("composer").classList.remove("dragging");
    if (!e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    addFiles(e.dataTransfer.files);
    $("input").focus();
  });
}
$("file").onchange = () => { addFiles($("file").files); $("file").value = ""; };
$("input").addEventListener("paste", (e) => {
  if (!health.images) return;
  const files = [...(e.clipboardData || {}).files || []].filter((f) => f.type.startsWith("image/"));
  if (files.length) { e.preventDefault(); addFiles(files); }
});

// ------------------------------------------------------------------ the sampling drawer
function openDrawer(open) {
  $("drawer").inert = !open;
  $("workspace-nav").inert = open;
  $("workspace-dock").inert = open;
  $("conversation-bar").inert = open;
  $("workspace").inert = open;
  $("sampling-btn").setAttribute("aria-expanded", String(open));
  if (!open && $("drawer").contains(document.activeElement)) $("sampling-btn").focus();
  $("drawer").dataset.open = String(open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
  if (open) { $("drawer-close").focus(); loadDrawer(); loadShared(); loadMcp(); loadThreads(); }
}
// 19.10.2026: the CPU threads slider - the run config's cpu_threads (GET / POST /config); the server starts the
// engine again with them.  21.10.2026 (Vadim: the context size and the KV cache's quant right in the web page): the
// run config's max_context and kv_cache the same way; Apply sends what changed at once, so the model restarts once.
// Each control is hidden when the server has no such key (an older server, or no run config).
let threadsKey = null, ctxKey = null, kvKey = null;
const KV_TEXT = {fp16: "fp16 - full precision", int8: "int8 - half the memory", q4_0: "q4_0 - a quarter, 4-bit",
                 k8v4: "k8v4 - int8 K + 4-bit V"};
function fmtCtx(n) { return n % 1024 === 0 ? t("{x}K tokens", {x: String(n / 1024)}) : t("{n} tokens", {n}); }
function engineOptions(now, list, text) {
  return (now == null ? `<option value="" selected>${esc(t("engine default"))}</option>` : "") +
    list.map((x) => `<option value="${esc(String(x))}"${x === now ? " selected" : ""}>${esc(text(x))}</option>`).join("");
}
async function loadThreads() {
  threadsKey = ctxKey = kvKey = null;
  try {
    const r = await fetch("config", {headers: headers()});
    if (r.ok) {
      const keys = (await r.json()).keys || [];
      threadsKey = keys.find((k) => k.key === "cpu_threads") || null;
      ctxKey = keys.find((k) => k.key === "max_context") || null;
      kvKey = keys.find((k) => k.key === "kv_cache") || null;
      if (kvKey && !(kvKey.choices || []).length) kvKey = null;   // an engine without --kv
    }
  } catch (e) { /* the controls stay hidden */ }
  $("ctx-field").hidden = !ctxKey;
  if (ctxKey) {
    const now = ctxKey.value ?? null;
    const list = [...new Set([...(ctxKey.choices || []), ...(now == null ? [] : [now])])].sort((a, b) => a - b);
    $("s-ctx").innerHTML = engineOptions(now, list, fmtCtx);
  }
  $("kv-field").hidden = !kvKey;
  if (kvKey) $("s-kv").innerHTML = engineOptions(kvKey.value ?? null, kvKey.choices, (x) => (KV_TEXT[x] ? t(KV_TEXT[x]) : x));
  $("threads-field").hidden = !threadsKey;
  if (!threadsKey) return;
  const el = $("s-threads");
  el.min = threadsKey.min || 2; el.max = threadsKey.max || 64;
  el.value = threadsKey.value ?? threadsKey.max;
  outputThreads();
}
function outputThreads() {
  if (!threadsKey) return;
  const v = +$("s-threads").value, max = +threadsKey.max, usable = +threadsKey.usable || max;
  $("o-threads").textContent = t("{v} of {max} threads", {v, max}) + (v === max ? t(" (all)") : "");
  $("threads-note").textContent = (usable < max ? t("this system lets the engine use {u} of the CPU's {max} threads (more than {u} runs on those {u}); ",
                                                    {u: usable, max}) : "") + t("a change restarts the model (about a minute)");
}
async function saveEngine() {
  const set = {};
  if (threadsKey) {
    const v = +$("s-threads").value, now = threadsKey.value ?? +threadsKey.max;
    if (v !== +now) set.cpu_threads = v;
  }
  if (ctxKey && $("s-ctx").value !== "" && +$("s-ctx").value !== (ctxKey.value ?? null)) set.max_context = +$("s-ctx").value;
  if (kvKey && $("s-kv").value !== "" && $("s-kv").value !== (kvKey.value ?? null)) set.kv_cache = $("s-kv").value;
  const names = Object.keys(set);
  if (!names.length) return;
  const what = names.map((k) => k === "cpu_threads" ? t("CPU threads: {v}", {v: String(set[k])}) :
                                k === "max_context" ? t("context: {x}", {x: fmtCtx(set[k])}) : t("KV cache: {x}", {x: set[k]})).join(", ");
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    toast("success", what, b.engine === "restarting" ? t("The model restarts with it (about a minute); requests wait meanwhile.")
                                 : t("Saved: the model uses it from its next start."), 6000);
  } catch (e) {
    toast("error", t("Not changed - {what}", {what}), e.message, 6000);
  }
}
function loadDrawer(s = settings) {
  for (const b of $("s-thinking").children) b.setAttribute("aria-checked", String(b.dataset.v === s.thinking));
  $("s-temp").value = s.temperature; $("s-topp").value = s.top_p; $("s-topk").value = s.top_k;
  $("s-max").value = s.max; $("s-seed").value = s.seed;
  $("s-show").setAttribute("aria-checked", String(!!s.show));
  $("s-esp").setAttribute("aria-checked", String(s.esp !== false));
  $("esp-row").hidden = !projectionLoaded();
  $("s-mcp").setAttribute("aria-checked", String(s.mcp !== false));
  $("s-share").setAttribute("aria-checked", String(sharedOn));
  outputs();
}
// "Use for other apps too": the server keeps these settings as every client's defaults (GET/POST /settings)
let sharedOn = false;
async function loadShared() {
  try {
    const r = await fetch("settings", {headers: headers()});
    if (r.ok) sharedOn = !!(await r.json()).shared;
  } catch (e) { /* an older server: the switch just stays off */ }
  $("s-share").setAttribute("aria-checked", String(sharedOn));
}
function sharedDefaults(s) {
  const d = {reasoning_effort: s.thinking, temperature: +s.temperature};
  if (+s.temperature > 0) Object.assign(d, {top_p: +s.top_p, top_k: +s.top_k});
  d.seed = Number(s.seed || 0);
  if (s.max) d.max_tokens = +s.max;
  if (projectionLoaded()) d.experimental_speed_projection = s.esp !== false;
  return d;
}
async function saveShared(on, s) {
  const r = await fetch("settings", {method: "POST", headers: headers(true),
                                      body: JSON.stringify({defaults: on ? sharedDefaults(s) : null})});
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  sharedOn = !!(await r.json()).shared;
}
// the engine was started with the experimental-speed-projection control vector (INFO cvec=...)
function projectionLoaded() {
  const c = lastMetrics && lastMetrics.engine ? lastMetrics.engine.cvec : 0;
  return !!c && c !== "0";
}
function outputs() {
  const temp = +$("s-temp").value;
  $("o-temp").textContent = temp === 0 ? t("0 · greedy") : temp.toFixed(2);
  $("o-topp").textContent = (+$("s-topp").value).toFixed(2);
  $("o-topk").textContent = $("s-topk").value;
  const sel = [...$("s-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  $("o-thinking").textContent = sel ? t({none: "answers right away", low: "short", medium: "medium", high: "thorough (default)"}[sel.dataset.v]) : "";
  for (const id of ["s-topp", "s-topk"]) $(id).disabled = temp === 0;
  const deterministic = temp === 0 || +$("s-topk").value === 1;
  $("s-seed").disabled = deterministic;
  $("o-seed").textContent = deterministic ? t("No random choice: temperature is 0 or top-k is 1") : t("empty = random");
}
for (const b of $("s-thinking").children) b.onclick = () => { for (const x of $("s-thinking").children) x.setAttribute("aria-checked", String(x === b)); outputs(); };
for (const id of ["s-temp", "s-topp", "s-topk"]) $(id).oninput = outputs;
$("s-threads").oninput = outputThreads;
$("s-show").onclick = () => $("s-show").setAttribute("aria-checked", String($("s-show").getAttribute("aria-checked") !== "true"));
$("s-esp").onclick = () => $("s-esp").setAttribute("aria-checked", String($("s-esp").getAttribute("aria-checked") !== "true"));
$("s-mcp").onclick = () => $("s-mcp").setAttribute("aria-checked", String($("s-mcp").getAttribute("aria-checked") !== "true"));
$("s-share").onclick = () => $("s-share").setAttribute("aria-checked", String($("s-share").getAttribute("aria-checked") !== "true"));
$("s-reset").onclick = () => loadDrawer(DEFAULTS);
$("s-apply").onclick = async () => {
  const sel = [...$("s-thinking").children].find((b) => b.getAttribute("aria-checked") === "true");
  settings = {thinking: sel ? sel.dataset.v : "high", temperature: +$("s-temp").value, top_p: +$("s-topp").value,
              top_k: +$("s-topk").value, max: $("s-max").value.trim(), seed: $("s-seed").value.trim(),
              show: $("s-show").getAttribute("aria-checked") === "true",
              esp: $("s-esp").getAttribute("aria-checked") === "true",
              mcp: $("s-mcp").getAttribute("aria-checked") === "true"};
  store.set("sampling", settings);
  renderChatParams();
  const share = $("s-share").getAttribute("aria-checked") === "true";
  saveEngine();
  openDrawer(false);
  if (share || sharedOn) {
    try {
      await saveShared(share, settings);
      toast("success", t("Sampling saved"), share ? t("Other apps (omp, API clients) use these settings from their next request.")
                                                  : t("Other apps use their own settings again."));
    } catch (e) {
      toast("error", t("Saved here, but not for other apps"), e.message, 6000);
    }
    return;
  }
  toast("success", t("Sampling saved"), settings.temperature === 0 ? t("Greedy: the same question gives the same answer.") : "");
};
$("sampling-btn").onclick = () => openDrawer(true);
// ---------------------------------------------------- chat parameters shown in the general scheme
// 11.12.2026 (Vadim: «выведи параметры из вкладки чат в общую схему»): the Sampling drawer stays the place
// where they are edited; System > Settings lists what the Chat tab will send.
function renderChatParams() {
  const el = $("facts-chat-params");
  if (!el) return;
  const s = settings;
  const thinking = {none: t("Off"), low: t("Low"), medium: t("Medium"), high: t("High")}[s.thinking] || String(s.thinking);
  facts(el, [
    [t("Thinking"), thinking],
    [t("Temperature"), String(s.temperature)],
    ["Top-p", String(s.top_p)],
    ["Top-k", String(s.top_k)],
    [t("Max tokens"), s.max ? String(s.max) : t("until done")],
    [t("Seed"), s.seed ? String(s.seed) : t("random")],
    [t("MCP servers"), s.mcp ? t("on") : t("off")],
  ]);
}
$("chat-params-open").onclick = () => { showTab("chat"); openDrawer(true); };
// ---------------------------------------------------- where the KV cache lives (VRAM or RAM)
// 11.12.2026 (Vadim: «сделай выбор кв кеша врам или озу»): 0 = the whole context in VRAM; 131072 = a
// 128K-token slice in VRAM and the rest streamed from RAM. The server restarts the model with it.
$("kv-location").onchange = async () => {
  const vram = $("kv-location").value === "vram";
  const ask = vram
    ? t("Keep the whole KV cache in VRAM? It needs the room; at a 1M context it does not fit.")
    : t("Stream the KV cache from RAM? A 128K-token slice stays in VRAM. The model restarts (about a minute).");
  if (!confirm(ask)) { loadConfig(); return; }
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true),
                                     body: JSON.stringify({set: {kv_resident: vram ? 0 : 131072}})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    toast("success", t("Saved"), b.engine === "restarting" ? t("The model restarts; requests wait meanwhile.") : "", 6000);
    loadConfig();
  } catch (e) {
    toast("error", t("Could not save"), String(e.message || e), 6000);
    loadConfig();
  }
};
$("drawer-close").onclick = () => openDrawer(false);
$("scrim").onclick = () => openDrawer(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("drawer").dataset.open === "true") openDrawer(false); });

// ------------------------------------------------------------------ the page's language (web/i18n.js)
// 26.10.2026 (Vadim: «сделай выбор языка в веб морде, на анг и рус, для совсем глупых»): EN | RU in the header and
// under System > Settings.  A switch rewrites the fixed texts (applyI18n) and draws again what the page wrote itself;
// an answer being written is drawn again once it ends (its element is the one the stream writes into).

function relocalize() {
  buildMetricCards();
  devicesKey = "";                                  // the GPU / socket cards are built again by the next render
  healthTexts();
  setBusy(!!activeChat.busy);
  outputs();
  if (threadsKey) outputThreads();
  if ($("drawer").dataset.open === "true") loadThreads();
  renderMcp();
  if (tab === "about") loadConfig();
  if (lastMetrics) render(lastMetrics);
  drawConversationTabs(); refreshAccess(); renderChat();
}
for (const b of document.querySelectorAll("[data-lang]")) {
  b.addEventListener("click", () => { if (b.dataset.lang !== LANG && setLangValue(b.dataset.lang)) relocalize(); });
}

// ------------------------------------------------------------------ start
$("input").value = activeChat.draft;
drawConversationTabs(); refreshAccess(); autosize();
setBusy(false);
healthTexts();
renderChat();
// /?lang=ru (or en): a link that opens the page in that language - kept, as a click on the switch is
const langParam = new URLSearchParams(location.search).get("lang");
if (langParam && langParam !== LANG && setLangValue(langParam)) relocalize();
const startQuestion = new URLSearchParams(location.search).get("q");   // /?q=... starts a chat (a shortcut)
if (startQuestion) history.replaceState(null, "", location.pathname + location.hash);
loadHealth().then(loadMcp).then(() => { if (startQuestion) { $("input").value = startQuestion; send(); } });
showTab(location.hash.slice(1) || "chat");
poll();
