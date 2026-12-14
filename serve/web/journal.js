"use strict";
// This journal uses only the timing and token counters already returned by /metrics.
const DacanJournal = (() => {
  const el = id => document.getElementById(id);
  const number = (v, digits = 0) => Number.isFinite(v) ? v.toLocaleString(locale(), {maximumFractionDigits: digits}) : "—";
  const seconds = v => Number.isFinite(v) ? `${number(v, 2)} ${t("s")}` : "—";
  const duration = r => r.request_wall_s ?? r.duration_s;
  const time = r => Number.isFinite(r.time) ? new Date(r.time * 1000).toLocaleTimeString(locale(), {hour:"2-digit", minute:"2-digit", second:"2-digit"}) : "—";
  const key = r => [r.time, r.prompt_tokens, r.output_tokens, r.finish].join("/");
  const group = r => ({stop:"done", length:"done", error:"error", cancel:"stopped", disconnect:"stopped"})[r.finish] || "unknown";
  const label = r => t(({stop:"Completed normally", length:"Reached token limit", cancel:"Stopped", disconnect:"Closed", error:"Error"})[r.finish] || "Unknown");
  let rows = [], selected = null, lastView = null, prefillRate, generationRate;

  function cell(tag, value) {
    const node = document.createElement(tag);
    node.textContent = value;
    return node;
  }
  function selectRecord(r) {
    selected = key(r);
    draw();
  }
  function draw() {
    const filter = el("jr-filter").value;
    const visible = rows.filter(r => filter === "all" || group(r) === filter);
    const current = visible.find(r => key(r) === selected) || visible[0];
    selected = current ? key(current) : null;
    const stamp = JSON.stringify([visible, selected, filter, LANG]);
    if (stamp === lastView) return;
    lastView = stamp;
    const focused = document.activeElement?.dataset.jrKey;
    const focusArea = document.activeElement?.parentElement?.id;
    const list = el("jr-list"), bars = el("jr-bars");
    const listItems = document.createDocumentFragment(), plot = document.createDocumentFragment();
    const timed = visible.filter(r => Number.isFinite(duration(r)) && duration(r) >= 0);
    const peak = timed.length ? Math.max(...timed.map(duration)) : 0;
    el("jr-scale").textContent = timed.length ? t("Upper scale · {time}", {time:seconds(peak)}) : "—";
    function button(r, className) {
      const b = document.createElement("button");
      b.type = "button"; b.className = className; b.dataset.jrKey = key(r); b.dataset.status = group(r);
      b.setAttribute("aria-label", t("Request at {time}", {time:time(r)}) + " · " + label(r) + " · " + seconds(duration(r)));
      b.setAttribute("aria-pressed", String(key(r) === selected));
      b.onclick = () => selectRecord(r);
      return b;
    }
    for (const r of timed.slice().reverse()) {
      const b = button(r, "jr-bar");
      b.style.setProperty("--height", `${peak ? duration(r) / peak * 100 : 0}%`);
      b.title = b.getAttribute("aria-label"); plot.append(b);
    }
    for (const r of visible) {
      const b = button(r, "jr-entry");
      b.append(cell("time", time(r)), cell("span", label(r)), cell("strong", seconds(duration(r))));
      listItems.append(b);
    }
    if (!visible.length) listItems.append(cell("p", t(rows.length ? "No matching measurements" : "No requests yet")));
    list.replaceChildren(listItems); bars.replaceChildren(plot);
    if (focused && (focusArea === list.id || focusArea === bars.id)) {
      [...el(focusArea).children].find(x => x.dataset.jrKey === focused)?.focus({preventScroll:true});
    }
    el("jr-data").hidden = !current; el("jr-empty").hidden = Boolean(current);
    el("jr-time").textContent = current ? time(current) : "";
    if (!current) { el("jr-empty").textContent = t(rows.length ? "No matching measurements" : "No requests yet"); return; }
    el("jr-result").textContent = label(current); el("jr-wall").textContent = seconds(duration(current));
    const fresh = Number.isFinite(current.prompt_tokens) && Number.isFinite(current.reused) ? Math.max(0, current.prompt_tokens-current.reused) : null;
    const facts = [["Prompt tokens", number(current.prompt_tokens)], ["Read from cache", number(current.reused)],
      ["New prompt tokens", number(fresh)], ["Decoded tokens", number(current.output_tokens)],
      ["First token latency", seconds(current.first_token_s)], ["Prefill t/s", number(prefillRate(current), 1)],
      ["Generation t/s", number(generationRate(current), 1)]];
    el("jr-facts").replaceChildren(...facts.flatMap(([k,v]) => [cell("dt",t(k)), cell("dd",v)]));
  }
  el("jr-filter").onchange = draw;
  return {render(metrics, prefill, generation) {
    prefillRate = prefill; generationRate = generation;
    const live = metrics.live || {};
    rows = Array.isArray(metrics.requests) ? metrics.requests : [];
    el("jr-count").textContent = number(rows.length);
    el("jr-queued").textContent = number(live.queued);
    el("jr-reading").textContent = number(live.reading_count ?? (live.state === "idle" ? 0 : null));
    el("jr-generating").textContent = number(live.decoding_count ?? (live.state === "idle" ? 0 : null));
    draw();
  }};
})();
