// ResQ Sense mission console. Plain ES module, no build step.
// Every value that comes from the server is inserted with textContent / text nodes, never as HTML.

const LEVELS = ["CRITICAL", "WARNING", "AMBULATORY"];
const RANK = { CRITICAL: 1, WARNING: 2, AMBULATORY: 3 };
const META = {
  CRITICAL: {
    label: "Critical",
    hex: "#dc3c3d",
    note: "Body keypoints show a horizontal torso. Verify on the imagery and prioritise for the ground team.",
  },
  WARNING: {
    label: "Warning",
    hex: "#fbb315",
    note: "Crouched, partly visible, or too small to judge posture. Verify on the imagery and keep this person under watch.",
  },
  AMBULATORY: {
    label: "Ambulatory",
    hex: "#0aac23",
    note: "Body keypoints show an upright person standing on their legs. Lower priority unless other signs say otherwise.",
  },
};
const SERIES_HEX = "#3b82f6";
const KEY_STORAGE = "resq.apiKey";
const POLL_MS = 3000;
const HEALTH_MS = 10000;
const QUEUE_RENDER_CAP = 300;

// ------------------------------------------------------------------ DOM helpers

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  setAttrs(node, attrs);
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  setAttrs(node, attrs);
  node.append(...children.filter(Boolean));
  return node;
}

function setAttrs(node, attrs) {
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
}

function levelIcon(level, size = 10) {
  const svg = svgEl("svg", { width: size, height: size, viewBox: "0 0 10 10", class: "level-icon", "aria-hidden": "true" });
  const fill = META[level]?.hex ?? "#808080";
  if (level === "CRITICAL") svg.append(svgEl("path", { d: "M5 0.6 9.6 9.2H0.4Z", fill }));
  else if (level === "WARNING") svg.append(svgEl("path", { d: "M5 0.4 9.6 5 5 9.6 0.4 5Z", fill }));
  else svg.append(svgEl("circle", { cx: 5, cy: 5, r: 4.4, fill }));
  return svg;
}

// replaceChildren() would print "null" for empty slots; drop them first.
function put(node, ...children) {
  node.replaceChildren(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
}

const levelTag = (level) => el("span", { class: "level-tag", "data-level": level }, levelIcon(level), META[level]?.label ?? level);

// ------------------------------------------------------------------ formatting

const incId = (id) => `INC-${String(id).padStart(4, "0")}`;
const pct = (v) => `${Math.round(v * 100)}%`;
const fmtNum = (n) => (n >= 10000 ? new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(n) : n.toLocaleString("en"));

function fmtAgo(iso) {
  const s = Math.max(0, (Date.now() - Date.parse(iso)) / 1000);
  if (s < 60) return `${Math.floor(s)} s ago`;
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}

const fmtDateTime = (iso) =>
  new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
const fmtClock = (ms) => new Date(ms).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
const fmtDay = (ms) => new Date(ms).toLocaleDateString("en-GB", { day: "numeric", month: "short" });

// ------------------------------------------------------------------ state

const state = {
  apiKey: localStorage.getItem(KEY_STORAGE) || "",
  health: null,
  filters: ["Normal"],
  incidents: [],
  summary: null,
  signature: "",
  seen: new Set(),
  firstLoad: true,
  queue: { level: "ALL", sector: "", sort: "priority" },
  selectedId: null,
  source: "image",
  imageFile: null,
  imageUrl: null,
  frame: null,
  busy: false,
  camera: { stream: null, running: false, timer: 0, interval: 500, fps: 0, errors: 0 },
  view: "ops",
  clearArmed: false,
  clearances: [],
  review: null,
  analytics: { range: "all", sector: "", rows: [], capped: false },
  field: { sector: "", mode: "heat", points: [], rect: null },
};

// ------------------------------------------------------------------ API

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path, { method = "GET", body, json, params, raw = false } = {}) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(params ?? {})) {
    if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, String(v));
  }
  const headers = state.apiKey ? { "X-API-Key": state.apiKey } : {};
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  }
  let res;
  try {
    res = await fetch(url, { method, body, headers });
  } catch {
    throw new ApiError(0, "Server unreachable");
  }
  if (res.status === 401) {
    authProblem();
    throw new ApiError(401, "API key required");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail || `HTTP ${res.status}`);
  }
  return raw ? res : res.json();
}

let lastAuthToast = 0;
function authProblem() {
  setStatus("offline", "Key required");
  if (Date.now() - lastAuthToast > 10000) {
    lastAuthToast = Date.now();
    toast("API key required. Add it under System.", true);
  }
}

const snapCache = new Map();
function snapshotSrc(incident) {
  if (!incident.snapshot_url) return Promise.resolve(null);
  const path = new URL(incident.snapshot_url, location.origin).pathname;
  if (!state.health?.auth_required) return Promise.resolve(path);
  if (!snapCache.has(incident.id)) {
    snapCache.set(
      incident.id,
      api(path, { raw: true })
        .then((r) => r.blob())
        .then((b) => URL.createObjectURL(b))
        .catch(() => null),
    );
  }
  return snapCache.get(incident.id);
}

function setImage(img, incident) {
  snapshotSrc(incident).then((src) => {
    if (src) img.src = src;
  });
}

async function downloadCsv() {
  try {
    const res = await api("/v1/incidents/export.csv", { raw: true });
    const url = URL.createObjectURL(await res.blob());
    const a = el("a", { href: url, download: `resq_incidents_${new Date().toISOString().slice(0, 10)}.csv` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  } catch (err) {
    toast(`Export failed: ${err.message}`, true);
  }
}

// ------------------------------------------------------------------ status, clock, toast

function setStatus(kind, text) {
  for (const dot of [$("#status-dot"), $("#fd-feed-dot")]) {
    dot.classList.toggle("is-online", kind === "online");
    dot.classList.toggle("is-offline", kind === "offline");
  }
  $("#status-text").textContent = text;
}

function tickClock() {
  const now = new Date();
  $("#clock").textContent = `${now.toISOString().slice(11, 19)} UTC`;
}

let toastTimer = 0;
function toast(message, isError = false) {
  const t = $("#toast");
  t.textContent = message;
  t.classList.toggle("is-error", isError);
  t.classList.add("is-shown");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("is-shown"), isError ? 5000 : 3000);
}

async function refreshHealth() {
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error();
    state.health = await res.json();
    setStatus("online", "Online");
    const { privacy } = state.health;
    $("#side-privacy").textContent =
      { blur_faces: "Detected faces are blurred", pixelate: "Snapshots are pixelated", off: "Off: faces are visible" }[privacy] ?? privacy;
    renderSystem();
  } catch {
    setStatus("offline", "Offline");
  }
}

// ------------------------------------------------------------------ tooltip

const tip = () => $("#tooltip");

function showTip(x, y, title, rows) {
  const t = tip();
  put(t);
  if (title) t.append(el("div", { class: "tt-title", text: title }));
  for (const row of rows) {
    const key = row.color ? el("span", { class: "tt-key" }) : null;
    if (key) key.style.background = row.color;
    t.append(el("div", { class: "tt-row" }, key, el("span", { class: "tt-value", text: row.value }), el("span", { class: "tt-label", text: row.label ?? "" })));
  }
  t.hidden = false;
  const { width, height } = t.getBoundingClientRect();
  const left = Math.min(x + 14, window.innerWidth - width - 8);
  const top = y + 14 + height > window.innerHeight ? y - height - 10 : y + 14;
  t.style.left = `${Math.max(8, left)}px`;
  t.style.top = `${Math.max(8, top)}px`;
}

function showTipFor(node, title, rows) {
  const r = node.getBoundingClientRect();
  showTip(r.left + r.width / 2, r.top, title, rows);
}

const hideTip = () => {
  tip().hidden = true;
};

// ------------------------------------------------------------------ incidents + KPIs

async function refreshIncidents({ force = false } = {}) {
  if (document.hidden && !force) return;
  let list, summary;
  try {
    [list, summary] = await Promise.all([api("/v1/incidents", { params: { limit: 500 } }), api("/v1/incidents/summary")]);
  } catch (err) {
    if (err.status !== 401) setStatus("offline", err.status === 0 ? "Offline" : "Error");
    return;
  }
  state.summary = summary;
  renderKpis();
  if (state.view === "system") renderLogCard();
  renderSectorOptions();

  const signature = `${summary.total}:${list[0]?.id ?? 0}`;
  if (!force && signature === state.signature) {
    updateAges();
    if (state.view === "field") updateFieldAges();
    return;
  }
  state.signature = signature;
  const fresh = state.firstLoad ? new Set() : new Set(list.filter((i) => !state.seen.has(i.id)).map((i) => i.id));
  list.forEach((i) => state.seen.add(i.id));
  state.firstLoad = false;
  state.incidents = list;
  renderQueue(fresh);
  if (state.selectedId && !list.some((i) => i.id === state.selectedId)) state.selectedId = null;
  renderDetail();
  if (state.view === "analytics") loadAnalytics();
  renderField(fresh);
}

function renderKpis() {
  const s = state.summary;
  $("#kpi-total").textContent = fmtNum(s.total);
  for (const level of LEVELS) $(`#kpi-${level}`).textContent = fmtNum(s.by_level[level] ?? 0);
}

function renderSectorOptions() {
  const names = Object.keys(state.summary?.by_sector ?? {}).sort((a, b) => a.localeCompare(b));
  for (const id of ["#queue-sector", "#an-sector"]) {
    const select = $(id);
    const current = select.value;
    const existing = [...select.options].slice(1).map((o) => o.value);
    if (existing.join("\n") === names.join("\n")) continue;
    put(select, el("option", { value: "", text: "All sectors" }), ...names.map((n) => el("option", { value: n, text: n })));
    select.value = names.includes(current) ? current : "";
  }
}

// ------------------------------------------------------------------ queue

function queueRows() {
  const { level, sector, sort } = state.queue;
  let rows = state.incidents.filter((i) => !sector || i.sector === sector);
  const counts = { ALL: rows.length, CRITICAL: 0, WARNING: 0, AMBULATORY: 0 };
  rows.forEach((i) => counts[i.triage_level]++);
  if (level !== "ALL") rows = rows.filter((i) => i.triage_level === level);
  rows = [...rows].sort(sort === "priority" ? (a, b) => RANK[a.triage_level] - RANK[b.triage_level] || b.id - a.id : (a, b) => b.id - a.id);
  return { rows, counts };
}

function renderChips(counts) {
  const host = $("#level-chips");
  put(
    host,
    ...["ALL", ...LEVELS].map((level) =>
      el(
        "button",
        { class: "chip", "data-level": level, "aria-pressed": String(state.queue.level === level) },
        level === "ALL" ? null : levelIcon(level),
        level === "ALL" ? "All" : META[level].label,
        el("span", { class: "chip-count", text: counts[level] }),
      ),
    ),
  );
}

function renderQueue(fresh = new Set()) {
  const { rows, counts } = queueRows();
  renderChips(counts);
  const total = state.summary?.total ?? rows.length;
  $("#queue-note").textContent =
    total > state.incidents.length ? `Latest ${state.incidents.length} of ${fmtNum(total)} · refreshes every 3 s` : "Refreshes every 3 s";

  const list = $("#queue-list");
  const scroll = list.scrollTop;
  if (!rows.length) {
    put(
      list,
      el(
        "div",
        { class: "empty" },
        el("strong", { text: state.incidents.length ? "No matches" : "Queue empty" }),
        state.incidents.length ? "No incidents match these filters." : "Analyse imagery with logging on and detected people appear here.",
      ),
    );
    return;
  }
  put(
    list,
    ...rows.slice(0, QUEUE_RENDER_CAP).map((inc) => {
      const img = el("img", { class: "thumb", alt: "", loading: "lazy", decoding: "async" });
      setImage(img, inc);
      return el(
        "button",
        {
          class: `incident${fresh.has(inc.id) ? " is-new" : ""}`,
          "data-id": inc.id,
          "aria-current": String(inc.id === state.selectedId),
        },
        img,
        el(
          "div",
          { class: "incident-body" },
          el("div", { class: "incident-top" }, el("span", { class: "incident-id", text: incId(inc.id) }), levelTag(inc.triage_level)),
          el("div", { class: "incident-posture", text: inc.posture }),
          el("div", { class: "incident-meta", "data-ts": inc.timestamp, text: metaLine(inc) }),
        ),
      );
    }),
  );
  list.scrollTop = scroll;
}

const metaLine = (inc) => `${inc.sector} · ${pct(inc.confidence)} · ${fmtAgo(inc.timestamp)}`;

function updateAges() {
  for (const node of $$(".incident-meta")) {
    const inc = state.incidents.find((i) => i.timestamp === node.dataset.ts && node.closest(".incident").dataset.id == i.id);
    if (inc) node.textContent = metaLine(inc);
  }
}

function selectIncident(id, { scroll = false } = {}) {
  state.selectedId = id;
  for (const node of $$(".incident")) {
    const on = Number(node.dataset.id) === id;
    node.setAttribute("aria-current", String(on));
    if (on && scroll) node.scrollIntoView({ block: "nearest" });
  }
  renderDetail();
}

// ------------------------------------------------------------------ detail pane

function renderDetail() {
  const host = $("#detail-body");
  const inc = state.incidents.find((i) => i.id === state.selectedId);
  $("#detail-close").hidden = !inc;
  $("#detail-title").textContent = inc ? "Incident" : state.frame ? "Current frame" : "Incident";
  if (!inc) {
    put(host, ...(state.frame ? frameBreakdown() : [emptyDetail()]));
    return;
  }

  const img = el("img", { alt: `Snapshot of ${incId(inc.id)}` });
  setImage(img, inc);
  const privacy = { blur_faces: "Faces blurred", pixelate: "Pixelated", off: "Unfiltered" }[state.health?.privacy] ?? "";
  const [x1, y1, x2, y2] = inc.box;

  const fill = el("div", { class: "meter-fill" });
  fill.style.width = pct(inc.confidence);

  put(
    host,
    el("div", { class: "snapshot" }, inc.snapshot_url ? img : el("span", { class: "foot-note", text: "No snapshot stored" }), el("span", { class: "snapshot-note", text: privacy })),
    el("div", { class: "detail-title" }, el("h3", { class: "detail-id", text: incId(inc.id) }), levelTag(inc.triage_level)),
    el("p", { class: "detail-posture", text: inc.posture }),
    el(
      "dl",
      { class: "facts" },
      fact("Confidence", el("span", { class: "meter" }, el("span", { class: "meter-track" }, fill), pct(inc.confidence))),
      fact("Sector", inc.sector),
      fact("Track ID", inc.tracker_id ?? "–", true),
      fact("Source", inc.source),
      fact("Logged", fmtDateTime(inc.timestamp)),
      fact("Body check", bodyCheckText(inc)),
      fact("Box", `${x1}, ${y1} → ${x2}, ${y2}`, true),
    ),
    el("div", { class: "note" }, el("p", { class: "eyebrow", text: "Operator note" }), el("p", { text: META[inc.triage_level]?.note ?? "" })),
    el("p", { class: "disclaimer", text: "Priority comes from body keypoints when the person is large enough to check. It is a visual cue, not a medical assessment." }),
  );
}

function bodyCheckText(d) {
  const kp = d.keypoints ? ` · ${d.keypoints} keypoints` : "";
  switch (d.verification) {
    case "verified":
      return `Human body confirmed${kp}`;
    case "partial":
      return `Partial body${kp}`;
    case "unchecked":
      return "Too small to check";
    case "off":
      return "Body check off";
    default:
      return "Not recorded";
  }
}

function fact(label, value, mono = false) {
  return [el("dt", { text: label }), el("dd", { class: mono ? "mono" : null }, value)];
}

function emptyDetail() {
  return el(
    "div",
    { class: "empty" },
    el("strong", { text: "No incident selected" }),
    "Select an incident in the queue, or analyse imagery to see the frame breakdown here.",
  );
}

function frameBreakdown() {
  const f = state.frame;
  const dets = f.detections.map((d, i) => ({ ...d, i })).sort((a, b) => a.priority_rank - b.priority_rank || b.confidence - a.confidence);
  const rows = dets.slice(0, 120).map((d) =>
    el(
      "tr",
      { "data-i": d.i },
      el("td", { class: "num", text: d.tracker_id ?? d.i + 1 }),
      el("td", {}, levelTag(d.triage_level)),
      el("td", { text: d.posture }),
      el("td", { class: "num", text: pct(d.confidence) }),
    ),
  );
  const table = el(
    "table",
    { class: "frame-table" },
    el("thead", {}, el("tr", {}, el("th", { class: "num", text: "ID" }), el("th", { text: "Priority" }), el("th", { text: "Posture" }), el("th", { class: "num", text: "Conf." }))),
    el("tbody", {}, rows),
  );
  table.addEventListener("pointerover", (e) => highlightBox(e.target.closest("tr")?.dataset.i));
  table.addEventListener("pointerleave", () => highlightBox(null));
  return [
    el("p", { class: "eyebrow", text: `${f.detections.length} people detected` }),
    segmentedBar(f.counts),
    levelLegend(),
    el("div", { class: "section-gap" }, f.detections.length ? table : el("p", { class: "foot-note", text: "No people found. Try tiled detection for aerial imagery, or lower the confidence." })),
    f.rejected?.length
      ? el("p", { class: "foot-note section-gap", text: `${f.rejected.length} detector box${f.rejected.length === 1 ? " was" : "es were"} rejected: the body check found no human body (shown dashed).` })
      : null,
  ];
}

function highlightBox(index) {
  for (const g of $$("#overlay .box")) g.classList.toggle("is-hl", g.dataset.i === index);
}

// ------------------------------------------------------------------ figures: segmented bar + legend

function segmentedBar(counts) {
  const total = LEVELS.reduce((s, l) => s + (counts[l] ?? 0), 0);
  if (!total) return el("div", { class: "segbar-empty", role: "img", "aria-label": "No incidents" });
  const label = LEVELS.map((l) => `${META[l].label} ${counts[l] ?? 0} (${Math.round(((counts[l] ?? 0) / total) * 100)}%)`).join(", ");
  const bar = el("div", { class: "segbar", role: "img", "aria-label": label });
  const parts = [];
  for (const level of LEVELS) {
    const n = counts[level] ?? 0;
    if (!n) continue;
    const share = `${Math.round((n / total) * 100)}%`;
    const seg = el("div", { class: "seg", "data-level": level, tabindex: "0", "aria-label": `${META[level].label}: ${n}, ${share}` });
    seg.style.flex = `${n} 1 0`;
    seg.dataset.share = share;
    const rows = [{ value: fmtNum(n), label: `${META[level].label} · ${share}`, color: META[level].hex }];
    seg.addEventListener("pointermove", (e) => showTip(e.clientX, e.clientY, null, rows));
    seg.addEventListener("pointerleave", hideTip);
    seg.addEventListener("focus", () => showTipFor(seg, null, rows));
    seg.addEventListener("blur", hideTip);
    bar.append(seg);
    parts.push(seg);
  }
  // Print the share inside a block only when it fits with padding on both sides.
  requestAnimationFrame(() => {
    for (const seg of parts) {
      const probe = el("span", { text: seg.dataset.share });
      seg.append(probe);
      if (probe.offsetWidth + 16 > seg.clientWidth) probe.remove();
    }
  });
  return bar;
}

function levelLegend() {
  return el(
    "div",
    { class: "legend" },
    LEVELS.map((l) => el("span", { class: "legend-item" }, levelIcon(l), META[l].label)),
  );
}

// ------------------------------------------------------------------ sensor: shared

function readControls() {
  return {
    conf: Number($("#ctl-conf").value),
    filter: $("#ctl-filter").value || "Normal",
    tiled: $("#ctl-tiled").checked,
    log: $("#ctl-log").checked,
    sector: $("#ctl-sector").value.trim() || "Unspecified",
  };
}

async function detect(blob, extra = {}) {
  const c = readControls();
  const body = new FormData();
  body.append("file", blob, "frame.jpg");
  return api("/v1/detect", {
    method: "POST",
    body,
    params: { conf: c.conf, filter: c.filter, tiled: c.tiled, sector: c.sector, log: c.log, ...extra },
  });
}

function applyResult(r, extra = {}) {
  state.frame = {
    detections: r.detections,
    counts: r.counts,
    width: r.image_width,
    height: r.image_height,
    latency: r.latency_ms,
    tiled: r.tiled,
    filter: r.filter,
    logged: r.incidents_logged,
    rejected: r.rejected ?? [],
    ...extra,
  };
  renderOverlay();
  renderHud();
  renderFrameLegend();
  if (!state.selectedId) renderDetail();
}

function renderOverlay() {
  const svg = $("#overlay");
  const f = state.frame;
  put(svg);
  if (!f) {
    svg.toggleAttribute("hidden", true); // SVG elements have no .hidden property
    return;
  }
  svg.setAttribute("viewBox", `0 0 ${f.width} ${f.height}`);
  // draw lowest priority first so critical boxes sit on top
  const order = f.detections.map((d, i) => [d, i]).sort((a, b) => b[0].priority_rank - a[0].priority_rank);
  for (const [d, i] of order) {
    const [x1, y1, x2, y2] = d.box;
    svg.append(svgEl("g", { class: "box", "data-level": d.triage_level, "data-i": i }, svgEl("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1 })));
  }
  // boxes the body check rejected: shown dashed so the operator can see what was cut
  for (const r of f.rejected ?? []) {
    const [x1, y1, x2, y2] = r.box;
    svg.append(svgEl("g", { class: "box box-rejected" }, svgEl("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1 })));
  }
  svg.toggleAttribute("hidden", false);
}

function renderHud() {
  const f = state.frame;
  const hud = $("#hud");
  if (!f) {
    put(hud);
    return;
  }
  const item = (value, label) => el("span", {}, el("b", { text: value }), ` ${label}`);
  put(
    hud,
    item(f.detections.length, f.detections.length === 1 ? "person" : "people"),
    item(Math.round(f.latency), "ms"),
    state.source === "camera" && state.camera.fps ? item(state.camera.fps.toFixed(1), "fps") : null,
    el("span", { text: f.tiled ? "Tiled" : "Full frame" }),
    el("span", { text: f.filter }),
  );
}

function renderFrameLegend() {
  const f = state.frame;
  const host = $("#frame-legend");
  if (!f) {
    put(host);
    return;
  }
  put(
    host,
    ...LEVELS.map((l) => el("span", { class: "legend-item" }, levelIcon(l), el("b", { text: f.counts[l] ?? 0 }), META[l].label)),
    f.rejected?.length ? el("span", { class: "legend-item" }, el("span", { class: "key-dashed", "aria-hidden": "true" }), el("b", { text: f.rejected.length }), "Rejected, no body") : null,
    f.logged ? el("span", { class: "legend-item foot-note", text: `${f.logged} new incident${f.logged === 1 ? "" : "s"} logged` }) : null,
  );
}

function setBusy(on) {
  state.busy = on;
  $("#stage-busy").hidden = !on;
  $("#btn-run").disabled = on || (state.source === "image" && !state.imageFile);
}

// ------------------------------------------------------------------ sensor: image

function loadFile(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png|bmp)$/.test(file.type)) {
    toast("Use a JPEG, PNG or BMP image", true);
    return;
  }
  const limit = (state.health?.max_upload_mb ?? 15) * 1024 * 1024;
  if (file.size > limit) {
    toast(`Image is larger than ${state.health?.max_upload_mb ?? 15} MB`, true);
    return;
  }
  if (state.source !== "image") setSource("image");
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageFile = file;
  state.imageUrl = URL.createObjectURL(file);
  const img = $("#stage-image");
  img.src = state.imageUrl;
  img.alt = file.name;
  img.hidden = false;
  $("#stage-empty").hidden = true;
  state.frame = null;
  renderOverlay();
  renderHud();
  renderFrameLegend();
  runImage();
}

async function runImage() {
  if (!state.imageFile || state.busy) return;
  setBusy(true);
  try {
    const r = await detect(state.imageFile);
    applyResult(r);
    if (r.incidents_logged) {
      toast(`${r.incidents_logged} incident${r.incidents_logged === 1 ? "" : "s"} logged`);
      refreshIncidents({ force: true });
    }
  } catch (err) {
    if (err.status !== 401) toast(`Analysis failed: ${err.message}`, true);
  } finally {
    setBusy(false);
  }
}

// ------------------------------------------------------------------ sensor: camera

const captureCanvas = document.createElement("canvas");

function captureFrame(video) {
  const scale = Math.min(1, 960 / video.videoWidth);
  captureCanvas.width = Math.round(video.videoWidth * scale);
  captureCanvas.height = Math.round(video.videoHeight * scale);
  captureCanvas.getContext("2d").drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  return new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.85));
}

async function startCamera() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    toast("The camera needs localhost or HTTPS", true);
    return;
  }
  const video = $("#stage-video");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    state.camera.stream = stream;
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    toast(err.name === "NotAllowedError" ? "Camera permission denied" : "No camera available", true);
    return;
  }
  try {
    await api("/v1/stream/reset", { method: "POST" });
  } catch {
    /* tracking still works; only the de-duplication memory is not cleared */
  }
  video.hidden = false;
  $("#stage-empty").hidden = true;
  state.camera.running = true;
  state.camera.errors = 0;
  state.frame = null;
  updateRunButton();
  cameraTick();
}

async function cameraTick() {
  const cam = state.camera;
  if (!cam.running) return;
  const video = $("#stage-video");
  const started = performance.now();
  try {
    const blob = await captureFrame(video);
    const r = await detect(blob, { track: true });
    if (!cam.running) return;
    const elapsed = performance.now() - started;
    cam.fps = 1000 / Math.max(elapsed, cam.interval);
    applyResult(r);
    cam.errors = 0;
    if (r.incidents_logged) refreshIncidents({ force: true });
  } catch (err) {
    cam.errors += 1;
    if (err.status === 401 || cam.errors >= 5) {
      toast(`Camera feed stopped: ${err.message}`, true);
      stopCamera();
      return;
    }
  }
  const wait = Math.max(0, cam.interval - (performance.now() - started));
  cam.timer = setTimeout(cameraTick, cam.errors ? 2000 : wait);
}

function stopCamera() {
  const cam = state.camera;
  cam.running = false;
  clearTimeout(cam.timer);
  cam.stream?.getTracks().forEach((t) => t.stop());
  cam.stream = null;
  cam.fps = 0;
  const video = $("#stage-video");
  video.srcObject = null;
  video.hidden = true;
  if (state.source === "camera") {
    state.frame = null;
    renderOverlay();
    renderHud();
    renderFrameLegend();
    $("#stage-empty").hidden = false;
  }
  updateRunButton();
}

// ------------------------------------------------------------------ sensor: source switching

let cameraButton;

function setSource(source) {
  if (source === state.source) return;
  if (state.camera.running) stopCamera();
  state.source = source;
  for (const b of $$("[data-source]")) b.setAttribute("aria-pressed", String(b.dataset.source === source));

  const img = $("#stage-image");
  const empty = $("#stage-empty");
  const fileLabel = empty.querySelector("label");
  state.frame = null;
  if (source === "image") {
    img.hidden = !state.imageFile;
    empty.hidden = Boolean(state.imageFile);
    setEmptyText("Image analysis", "Drop aerial or ground imagery", "JPEG, PNG or BMP. People are detected, ranked by posture and logged as incidents.");
    fileLabel.hidden = false;
    cameraButton.hidden = true;
    $("#btn-load").hidden = false;
  } else {
    img.hidden = true;
    empty.hidden = false;
    setEmptyText(
      "Live camera",
      "Stream a camera feed",
      window.isSecureContext
        ? "About two frames a second go to the detector. Each tracked person is logged once."
        : "The browser only allows camera access on localhost or HTTPS.",
    );
    fileLabel.hidden = true;
    cameraButton.hidden = false;
    $("#btn-load").hidden = true;
  }
  renderOverlay();
  renderHud();
  renderFrameLegend();
  updateRunButton();
  if (!state.selectedId) renderDetail();
}

function setEmptyText(eyebrow, headline, sub) {
  const empty = $("#stage-empty");
  empty.querySelector(".eyebrow").textContent = eyebrow;
  empty.querySelector(".stage-headline").textContent = headline;
  empty.querySelector(".stage-sub").textContent = sub;
}

function updateRunButton() {
  const btn = $("#btn-run");
  if (state.source === "image") {
    btn.textContent = "Analyse";
    btn.classList.remove("is-live");
    btn.disabled = state.busy || !state.imageFile;
  } else {
    btn.textContent = state.camera.running ? "Stop feed" : "Start feed";
    btn.classList.toggle("is-live", state.camera.running);
    btn.disabled = false;
  }
}

// ------------------------------------------------------------------ analytics

const RANGE_MS = { hour: 3600e3, day: 86400e3, week: 7 * 86400e3, all: null };
const RANGE_LABEL = { hour: "Last hour", day: "Last 24 hours", week: "Last 7 days", all: "All time" };

async function loadAnalytics() {
  const a = state.analytics;
  const body = $("#an-body");
  body.classList.add("is-loading");
  const since = RANGE_MS[a.range] ? new Date(Date.now() - RANGE_MS[a.range]).toISOString().slice(0, 19) : undefined;
  const rows = [];
  try {
    for (let offset = 0; offset < 5000; offset += 500) {
      const page = await api("/v1/incidents", { params: { limit: 500, offset, since, sector: a.sector } });
      rows.push(...page);
      if (page.length < 500) break;
    }
  } catch (err) {
    body.classList.remove("is-loading");
    if (err.status !== 401) toast(`Analytics failed: ${err.message}`, true);
    return;
  }
  a.rows = rows;
  a.capped = rows.length >= 5000;
  renderAnalytics();
  body.classList.remove("is-loading");
}

function statTile(label, value, { icon, hero, sub } = {}) {
  return el(
    "div",
    { class: `tile${hero ? " tile-hero" : ""}` },
    el("span", { class: "tile-label" }, icon ? levelIcon(icon) : null, label),
    el("span", { class: "tile-value", text: value }),
    sub ? el("span", { class: "tile-sub", text: sub }) : null,
  );
}

function renderAnalytics() {
  const { rows, range, capped } = state.analytics;
  const counts = { CRITICAL: 0, WARNING: 0, AMBULATORY: 0 };
  rows.forEach((r) => counts[r.triage_level]++);
  const sectors = new Set(rows.map((r) => r.sector));
  const confs = rows.map((r) => r.confidence).sort((x, y) => x - y);
  const median = confs.length ? confs[Math.floor(confs.length / 2)] : null;

  $("#an-note").textContent = capped ? "Showing the latest 5,000 incidents in range" : "";

  const tile = statTile;
  put(
    $("#an-tiles"),
    tile("Incidents", fmtNum(rows.length), { hero: true, sub: RANGE_LABEL[range] }),
    ...LEVELS.map((l) => tile(META[l].label, fmtNum(counts[l]), { icon: l, sub: rows.length ? `${Math.round((counts[l] / rows.length) * 100)}% of incidents` : "–" })),
    tile("Sectors", fmtNum(sectors.size), { sub: "with incidents" }),
    tile("Median confidence", median === null ? "–" : pct(median), { sub: "detector score" }),
  );

  put($("#an-mix"), segmentedBar(counts), levelLegend());
  renderTimeline(rows);
  renderSectorBars(rows);
  renderConfidence(rows);
  renderLogTable(rows);
}

// ---- chart helpers

function niceTicks(max, target = 4) {
  if (max <= 0) return [0, 1];
  const raw = max / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = Math.max(1, [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw));
  const ticks = [];
  for (let v = 0; v < max + step; v += step) ticks.push(v);
  return ticks;
}

// Column with a 4px rounded data-end and a square base.
function columnPath(x, y, w, h, radius) {
  const r = Math.max(0, Math.min(radius, w / 2, h));
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

function chartFrame(host, height) {
  const width = Math.max(280, host.clientWidth || 600);
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img" });
  return { svg, width, height };
}

function yAxis(svg, ticks, y, left, right) {
  for (const t of ticks) {
    svg.append(svgEl("line", { class: t === 0 ? "baseline" : "gridline", x1: left, x2: right, y1: y(t) + 0.5, y2: y(t) + 0.5 }));
    svg.append(svgEl("text", { x: left - 8, y: y(t) + 4, "text-anchor": "end", text: fmtNum(t) }));
  }
}

function bindColumnHover(chartHost, group, hit, title, rows) {
  const on = (x, yPos) => {
    chartHost.classList.add("is-hovering");
    group.classList.add("is-active");
    showTip(x, yPos, title, rows);
  };
  const off = () => {
    chartHost.classList.remove("is-hovering");
    group.classList.remove("is-active");
    hideTip();
  };
  hit.addEventListener("pointermove", (e) => on(e.clientX, e.clientY));
  hit.addEventListener("pointerleave", off);
  hit.addEventListener("focus", () => {
    const r = hit.getBoundingClientRect();
    on(r.left + r.width / 2, r.top + 20);
  });
  hit.addEventListener("blur", off);
}

const STEPS = [60e3, 5 * 60e3, 15 * 60e3, 30 * 60e3, 3600e3, 3 * 3600e3, 6 * 3600e3, 12 * 3600e3, 86400e3];
function pickStep(span) {
  for (const s of STEPS) if (span / s <= 40) return s;
  return 86400e3 * Math.ceil(span / 86400e3 / 40);
}

// ---- incidents over time: stacked columns by priority

function renderTimeline(rows) {
  const host = $("#an-timeline");
  const legend = $("#an-timeline-legend");
  put(host);
  put(legend);
  if (!rows.length) {
    host.append(el("div", { class: "chart-empty", text: "No incidents in this range" }));
    $("#an-timeline-sub").textContent = "";
    return;
  }
  legend.append(
    ...LEVELS.map((l) => {
      const key = el("span", { class: "key-rect" });
      key.style.background = META[l].hex;
      return el("span", { class: "legend-item" }, key, META[l].label);
    }),
  );

  const now = Date.now();
  const times = rows.map((r) => Date.parse(r.timestamp));
  const rangeMs = RANGE_MS[state.analytics.range];
  const minT = Math.min(...times);
  const span = rangeMs ?? Math.max(now - minT, 12 * 60e3);
  const step = pickStep(span);
  const first = Math.floor((now - span) / step) * step;
  const n = Math.floor((now - first) / step) + 1;
  const buckets = Array.from({ length: n }, (_, i) => ({ t: first + i * step, CRITICAL: 0, WARNING: 0, AMBULATORY: 0, total: 0 }));
  rows.forEach((r, k) => {
    const i = Math.floor((times[k] - first) / step);
    if (i >= 0 && i < n) {
      buckets[i][r.triage_level]++;
      buckets[i].total++;
    }
  });
  const stepLabel = step >= 86400e3 ? `${step / 86400e3} day` : step >= 3600e3 ? `${step / 3600e3} hour` : `${step / 60e3} minute`;
  $("#an-timeline-sub").textContent = `Incidents per ${stepLabel} interval, stacked by priority`;

  const { svg, width, height } = chartFrame(host, 240);
  const m = { t: 10, r: 6, b: 26, l: 40 };
  const ticks = niceTicks(Math.max(...buckets.map((b) => b.total)));
  const top = ticks.at(-1);
  const ih = height - m.t - m.b;
  const iw = width - m.l - m.r;
  const y = (v) => m.t + ih - (v / top) * ih;
  yAxis(svg, ticks, y, m.l, width - m.r);
  svg.setAttribute("aria-label", `Incidents over time, ${rows.length} total`);

  const slot = iw / n;
  const bw = Math.min(24, Math.max(2, slot * 0.64));
  const labelEvery = Math.ceil(n / Math.max(2, Math.floor(iw / 90)));
  const sameDay = span <= 36 * 3600e3;

  buckets.forEach((b, i) => {
    const cx = m.l + slot * (i + 0.5);
    const group = svgEl("g", { class: "col-group" });
    let base = y(0);
    const drawn = LEVELS.filter((l) => b[l] > 0);
    drawn.forEach((level, k) => {
      const h = (b[level] / top) * ih;
      const gap = k > 0 ? 2 : 0;
      const yTop = base - h;
      const isTop = k === drawn.length - 1;
      const segH = Math.max(0, h - gap);
      if (segH > 0) {
        group.append(
          isTop
            ? svgEl("path", { class: `mark-${level.toLowerCase()}`, d: columnPath(cx - bw / 2, yTop, bw, segH, 4) })
            : svgEl("rect", { class: `mark-${level.toLowerCase()}`, x: cx - bw / 2, y: yTop, width: bw, height: segH }),
        );
      }
      base = yTop;
    });
    svg.append(group);

    if (i % labelEvery === 0) {
      const label = sameDay ? fmtClock(b.t) : step >= 86400e3 ? fmtDay(b.t) : `${fmtDay(b.t)} ${fmtClock(b.t)}`;
      svg.append(svgEl("text", { x: cx, y: height - 6, "text-anchor": "middle", text: label }));
    }

    const end = b.t + step;
    const title = sameDay ? `${fmtClock(b.t)} – ${fmtClock(end)}` : `${fmtDay(b.t)} ${fmtClock(b.t)} – ${fmtClock(end)}`;
    const tipRows = [
      { value: fmtNum(b.total), label: "Total" },
      ...LEVELS.map((l) => ({ value: fmtNum(b[l]), label: META[l].label, color: META[l].hex })),
    ];
    const hit = svgEl("rect", {
      class: "hit",
      x: m.l + slot * i,
      y: m.t,
      width: slot,
      height: ih,
      tabindex: b.total ? "0" : null,
      "aria-label": `${title}: ${b.total} incidents`,
    });
    bindColumnHover(host, group, hit, title, tipRows);
    svg.append(hit);
  });
  host.append(svg);
}

// ---- incidents by sector: horizontal bars, single series

function renderSectorBars(rows) {
  const host = $("#an-sectors");
  put(host);
  if (!rows.length) {
    host.append(el("div", { class: "chart-empty", text: "No incidents in this range" }));
    return;
  }
  const counts = new Map();
  rows.forEach((r) => counts.set(r.sector, (counts.get(r.sector) ?? 0) + 1));
  let entries = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  if (entries.length > 8) {
    const rest = entries.slice(7).reduce((s, [, v]) => s + v, 0);
    entries = [...entries.slice(0, 7), ["Other sectors", rest]];
  }
  const max = Math.max(...entries.map(([, v]) => v));
  host.append(
    el(
      "div",
      { class: "hbars" },
      entries.map(([name, value]) => {
        const fill = el("span", { class: "hbar-fill" });
        fill.style.width = `calc((100% - 48px) * ${value / max})`;
        return el(
          "div",
          { class: "hbar", title: `${name}: ${value}` },
          el("span", { class: "hbar-label", text: name }),
          el("span", { class: "hbar-track" }, fill, el("span", { class: "hbar-value", text: fmtNum(value) })),
        );
      }),
    ),
  );
}

// ---- confidence histogram: single series columns

function renderConfidence(rows) {
  const host = $("#an-conf");
  put(host);
  if (!rows.length) {
    host.append(el("div", { class: "chart-empty", text: "No incidents in this range" }));
    return;
  }
  const bins = Array(10).fill(0);
  rows.forEach((r) => bins[Math.min(9, Math.floor(r.confidence * 10))]++);

  const { svg, width, height } = chartFrame(host, 220);
  const m = { t: 10, r: 10, b: 26, l: 36 };
  const ticks = niceTicks(Math.max(...bins));
  const top = ticks.at(-1);
  const ih = height - m.t - m.b;
  const iw = width - m.l - m.r;
  const y = (v) => m.t + ih - (v / top) * ih;
  yAxis(svg, ticks, y, m.l, width - m.r);
  svg.setAttribute("aria-label", "Incidents per confidence band");

  const slot = iw / 10;
  const bw = Math.min(24, slot - 2);
  bins.forEach((v, i) => {
    const group = svgEl("g", { class: "col-group" });
    if (v) {
      const h = (v / top) * ih;
      group.append(svgEl("path", { class: "mark-series", d: columnPath(m.l + slot * i + (slot - bw) / 2, y(v), bw, h, 4) }));
    }
    svg.append(group);
    const title = `${i * 10}–${(i + 1) * 10}% confidence`;
    const hit = svgEl("rect", { class: "hit", x: m.l + slot * i, y: m.t, width: slot, height: ih, tabindex: v ? "0" : null, "aria-label": `${title}: ${v}` });
    bindColumnHover(host, group, hit, title, [{ value: fmtNum(v), label: v === 1 ? "incident" : "incidents", color: SERIES_HEX }]);
    svg.append(hit);
  });
  for (let k = 0; k <= 10; k += 2) {
    svg.append(svgEl("text", { x: m.l + slot * k, y: height - 6, "text-anchor": "middle", text: `${k * 10}%` }));
  }
  host.append(svg);
}

// ---- table view

function renderLogTable(rows) {
  const host = $("#an-table");
  const shown = rows.slice(0, 300);
  $("#an-table-sub").textContent = rows.length > shown.length ? `Latest ${shown.length} of ${fmtNum(rows.length)} in range · select a row to open it` : `${rows.length} in range · select a row to open it`;
  if (!rows.length) {
    put(host, el("div", { class: "chart-empty", text: "No incidents in this range" }));
    return;
  }
  const th = (text, cls) => el("th", { class: cls, text });
  put(
    host,
    el(
      "table",
      { class: "log-table" },
      el("thead", {}, el("tr", {}, th("ID"), th("Logged"), th("Priority"), th("Posture"), th("Sector"), th("Confidence", "num"), th("Track", "num"), th("Source"))),
      el(
        "tbody",
        {},
        shown.map((r) =>
          el(
            "tr",
            { "data-id": r.id, tabindex: "0" },
            el("td", { class: "mono", text: incId(r.id) }),
            el("td", { text: fmtDateTime(r.timestamp) }),
            el("td", {}, levelTag(r.triage_level)),
            el("td", { text: r.posture }),
            el("td", { text: r.sector }),
            el("td", { class: "num", text: pct(r.confidence) }),
            el("td", { class: "num mono", text: r.tracker_id ?? "–" }),
            el("td", { text: r.source }),
          ),
        ),
      ),
    ),
  );
}

async function openIncident(id) {
  if (!state.incidents.some((i) => i.id === id)) {
    try {
      // Keep newest first: the field view reads the first row as the latest incident
      state.incidents = [await api(`/v1/incidents/${id}`), ...state.incidents].sort((a, b) => b.id - a.id);
      renderQueue();
    } catch {
      return;
    }
  }
  setView("ops");
  selectIncident(id, { scroll: true });
}

// ------------------------------------------------------------------ field view
// Sector board + frame map + live feed, built from the latest incidents the queue already holds.

const FEED_CAP = 80;
const ZONES = 3; // the frame map is split into 3 x 3 zones
const HEAT_COLS = 120; // density grid resolution across the frame
const POINT_HIT_PX = 10;

const hasFrame = (i) => i.frame_width > 0 && i.frame_height > 0;
const fmtTime = (iso) => new Date(iso).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit", timeZone: "UTC" });
const levelCounts = (rows) => {
  const counts = { CRITICAL: 0, WARNING: 0, AMBULATORY: 0 };
  rows.forEach((r) => counts[r.triage_level]++);
  return counts;
};

function fieldRows() {
  const s = state.field.sector;
  return s ? state.incidents.filter((i) => i.sector === s) : state.incidents;
}

function renderField(fresh = new Set()) {
  if (state.view !== "field") return;
  if (state.field.sector && !state.incidents.some((i) => i.sector === state.field.sector)) state.field.sector = "";
  const rows = fieldRows();
  renderFieldTiles(rows);
  renderSectorBoard(fresh);
  renderFrameMap(rows);
  renderFeed(rows, fresh);
}

// Donut of the priority mix, like the status rings in the reference dashboards.
function priorityRing(counts, total) {
  const size = 92;
  const r = 38;
  const c = 2 * Math.PI * r;
  const svg = svgEl("svg", { class: "ring", viewBox: `0 0 ${size} ${size}`, role: "img", "aria-label": LEVELS.map((l) => `${META[l].label} ${counts[l]}`).join(", ") });
  svg.append(svgEl("circle", { cx: size / 2, cy: size / 2, r, fill: "none", stroke: "#1f3050", "stroke-width": 9 }));
  let offset = 0;
  const gap = total > 1 ? 2 : 0;
  for (const level of LEVELS) {
    const n = counts[level];
    if (!n || !total) continue;
    const len = (n / total) * c;
    svg.append(
      svgEl("circle", {
        cx: size / 2,
        cy: size / 2,
        r,
        fill: "none",
        stroke: META[level].hex,
        "stroke-width": 9,
        "stroke-linecap": "butt",
        "stroke-dasharray": `${Math.max(0.5, len - gap)} ${c}`,
        "stroke-dashoffset": -offset,
        transform: `rotate(-90 ${size / 2} ${size / 2})`,
      }),
    );
    offset += len;
  }
  const label = svgEl("text", { x: size / 2, y: size / 2 + 1, "text-anchor": "middle", "dominant-baseline": "middle", "font-size": 20, "font-weight": 600 });
  label.textContent = fmtNum(total);
  const sub = svgEl("text", { x: size / 2, y: size / 2 + 17, "text-anchor": "middle", "font-size": 9, fill: "#9aabc6" });
  sub.textContent = "PEOPLE";
  svg.append(label, sub);
  return svg;
}

function renderFieldTiles(rows) {
  const now = Date.now();
  const bySector = new Map();
  state.incidents.forEach((i) => bySector.set(i.sector, [...(bySector.get(i.sector) ?? []), i]));
  const critSectors = [...bySector.values()].filter((list) => list.some((i) => i.triage_level === "CRITICAL")).length;
  const recent = rows.filter((i) => now - Date.parse(i.timestamp) <= 10 * 60e3).length;
  const located = rows.filter(hasFrame).length;
  const newest = rows[0];
  const total = state.summary?.total ?? state.incidents.length;
  const scope = state.field.sector || (total > state.incidents.length ? `Latest ${state.incidents.length} of ${fmtNum(total)}` : "All incidents");
  put(
    $("#fd-tiles"),
    el(
      "div",
      { class: "tile tile-hero" },
      priorityRing(levelCounts(rows), rows.length),
      el(
        "div",
        { class: "tile-stack" },
        el("span", { class: "tile-label", text: "In view" }),
        el("span", { class: "tile-sub", text: scope }),
        el("div", { class: "legend" }, LEVELS.map((l) => el("span", { class: "legend-item" }, levelIcon(l), META[l].label))),
      ),
    ),
    statTile("Active sectors", fmtNum(bySector.size), { sub: "with incidents" }),
    statTile("Sectors with critical", fmtNum(critSectors), { icon: "CRITICAL", sub: critSectors ? "need ground check first" : "none" }),
    statTile("Last 10 min", fmtNum(recent), { sub: "new incidents" }),
    statTile("Last incident", newest ? fmtAgo(newest.timestamp) : "–", { sub: newest ? `${incId(newest.id)} · ${newest.sector}` : "nothing logged yet" }),
    statTile("On the frame map", rows.length ? pct(located / rows.length) : "–", { sub: `${fmtNum(located)} with frame size` }),
  );
}

// Up to four privacy-filtered snapshots per sector, most urgent first.
function sectorFaces(list) {
  const withSnap = list.filter((i) => i.snapshot_url).sort((a, b) => RANK[a.triage_level] - RANK[b.triage_level] || b.id - a.id);
  if (!withSnap.length) return null;
  const shown = withSnap.slice(0, 4).map((inc) => {
    const img = el("img", { alt: "", loading: "lazy", decoding: "async" });
    setImage(img, inc);
    return img;
  });
  const more = withSnap.length - shown.length;
  return el("span", { class: "sector-faces", "aria-hidden": "true" }, shown, more > 0 ? el("span", { class: "more", text: `+${more}` }) : null);
}

function renderSectorBoard(fresh) {
  const host = $("#fd-board");
  const bySector = new Map();
  for (const i of state.incidents) bySector.set(i.sector, [...(bySector.get(i.sector) ?? []), i]);
  const names = [...bySector.keys()].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  const max = Math.max(1, ...[...bySector.values()].map((l) => l.length));
  $("#fd-board-sub").textContent = names.length ? `${names.length} sector${names.length === 1 ? "" : "s"}` : "";
  $("#fd-sector-clear").hidden = !state.field.sector;
  if (!names.length) {
    put(host, el("div", { class: "empty" }, el("strong", { text: "No sectors yet" }), "Set a sector name in Operations and analyse imagery with logging on."));
    return;
  }
  put(
    host,
    ...names.map((name) => {
      const list = bySector.get(name);
      const counts = levelCounts(list);
      const node = el(
        "button",
        {
          class: `sector${list.some((i) => fresh.has(i.id)) ? " is-new" : ""}`,
          "data-sector": name,
          "data-critical": String(counts.CRITICAL > 0),
          "aria-pressed": String(state.field.sector === name),
          "aria-label": `${name}: ${list.length} incidents, ${LEVELS.map((l) => `${counts[l]} ${META[l].label.toLowerCase()}`).join(", ")}`,
        },
        el("span", { class: "sector-top" }, el("span", { class: "sector-name", text: name }), el("span", { class: "sector-age", "data-ts": list[0].timestamp, text: fmtAgo(list[0].timestamp) })),
        el("span", { class: "sector-row" }, el("span", { class: "sector-count", text: fmtNum(list.length) }), sectorFaces(list)),
        segmentedBar(counts),
        el("span", { class: "sector-levels" }, LEVELS.map((l) => el("span", {}, levelIcon(l, 8), String(counts[l])))),
      );
      node.style.setProperty("--heat", (list.length / max).toFixed(3));
      return node;
    }),
  );
}

// ---- frame map: where in the camera frame people were found (box centres, normalised 0..1)

function framePoints(rows) {
  return rows.filter(hasFrame).map((i) => ({
    id: i.id,
    level: i.triage_level,
    x: Math.min(1, Math.max(0, (i.box[0] + i.box[2]) / 2 / i.frame_width)),
    y: Math.min(1, Math.max(0, (i.box[1] + i.box[3]) / 2 / i.frame_height)),
    aspect: i.frame_width / i.frame_height,
  }));
}

function frameRect(canvas, aspect) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const fw = Math.min(w, h * aspect);
  const fh = fw / aspect;
  return { x: (w - fw) / 2, y: (h - fh) / 2, w: fw, h: fh };
}

function renderFrameMap(rows) {
  const canvas = $("#fd-heat");
  const empty = $("#fd-heat-empty");
  const points = framePoints(rows);
  state.field.points = points;
  const missing = rows.length - points.length;
  $("#fd-heat-scope").textContent = state.field.sector || "All sectors";
  $("#fd-heat-note").textContent = missing
    ? `${fmtNum(points.length)} placed · ${fmtNum(missing)} logged before frame size was kept`
    : `${fmtNum(points.length)} placed · box centres`;
  put(
    $("#fd-heat-legend"),
    state.field.mode === "points"
      ? LEVELS.map((l) => el("span", { class: "legend-item" }, levelIcon(l), META[l].label))
      : el("span", { class: "legend-item" }, "Low", el("span", { class: "heat-ramp", "aria-hidden": "true" }), "High"),
  );

  const dpr = window.devicePixelRatio || 1;
  const cw = canvas.clientWidth;
  const ch = canvas.clientHeight;
  if (!cw || !ch) return;
  canvas.width = Math.round(cw * dpr);
  canvas.height = Math.round(ch * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cw, ch);

  empty.hidden = points.length > 0;
  canvas.classList.toggle("is-clickable", state.field.mode === "points" && points.length > 0);
  if (!points.length) {
    empty.textContent = rows.length
      ? "These incidents were logged before frame size was kept. New detections will appear here."
      : "No incidents yet. Detected people are placed where they appeared in the camera frame.";
    return;
  }

  // Most frames share one shape; use the median aspect so the map matches the camera.
  const aspects = points.map((p) => p.aspect).sort((a, b) => a - b);
  const rect = frameRect(canvas, aspects[Math.floor(aspects.length / 2)]);
  state.field.rect = rect;

  drawMapGrid(ctx, rect);
  if (state.field.mode === "heat") drawHeat(ctx, rect, points);
  else drawPoints(ctx, rect, points);
  drawZones(ctx, rect, points);
}

// Map-style backdrop: navy field with a fine survey grid, like the live maps in the references.
function drawMapGrid(ctx, rect) {
  const g = ctx.createLinearGradient(rect.x, rect.y, rect.x, rect.y + rect.h);
  g.addColorStop(0, "#0b1528");
  g.addColorStop(1, "#070e1c");
  ctx.fillStyle = g;
  ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
  ctx.save();
  ctx.strokeStyle = "rgba(122, 156, 220, 0.07)";
  ctx.lineWidth = 1;
  const step = Math.max(18, Math.min(rect.w, rect.h) / 16);
  ctx.beginPath();
  for (let x = rect.x + step; x < rect.x + rect.w; x += step) {
    ctx.moveTo(Math.round(x) + 0.5, rect.y);
    ctx.lineTo(Math.round(x) + 0.5, rect.y + rect.h);
  }
  for (let y = rect.y + step; y < rect.y + rect.h; y += step) {
    ctx.moveTo(rect.x, Math.round(y) + 0.5);
    ctx.lineTo(rect.x + rect.w, Math.round(y) + 0.5);
  }
  ctx.stroke();
  ctx.restore();
}

function drawHeat(ctx, rect, points) {
  const cols = HEAT_COLS;
  const rows = Math.max(1, Math.round((cols * rect.h) / rect.w));
  const grid = new Float32Array(cols * rows);
  const sigma = Math.max(2, cols / 26);
  const reach = Math.ceil(sigma * 3);
  for (const p of points) {
    const cx = p.x * (cols - 1);
    const cy = p.y * (rows - 1);
    for (let gy = Math.max(0, Math.floor(cy - reach)); gy <= Math.min(rows - 1, Math.ceil(cy + reach)); gy++) {
      for (let gx = Math.max(0, Math.floor(cx - reach)); gx <= Math.min(cols - 1, Math.ceil(cx + reach)); gx++) {
        const d2 = (gx - cx) ** 2 + (gy - cy) ** 2;
        grid[gy * cols + gx] += Math.exp(-d2 / (2 * sigma * sigma));
      }
    }
  }
  const peak = Math.max(...grid);
  const img = new ImageData(cols, rows);
  for (let k = 0; k < grid.length; k++) {
    const v = peak ? grid[k] / peak : 0;
    // ramp: transparent -> blue -> cyan -> white at the peak
    const a = Math.min(1, v * 1.7);
    const cyan = Math.min(1, Math.max(0, (v - 0.25) / 0.45));
    const white = Math.max(0, (v - 0.7) / 0.3);
    const r0 = 59 + (56 - 59) * cyan;
    const g0 = 130 + (189 - 130) * cyan;
    const b0 = 246 + (248 - 246) * cyan;
    img.data[k * 4] = Math.round(r0 + (255 - r0) * white);
    img.data[k * 4 + 1] = Math.round(g0 + (255 - g0) * white);
    img.data[k * 4 + 2] = Math.round(b0 + (255 - b0) * white);
    img.data[k * 4 + 3] = Math.round(255 * a * 0.92);
  }
  const off = document.createElement("canvas");
  off.width = cols;
  off.height = rows;
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.globalCompositeOperation = "lighter";
  ctx.drawImage(off, rect.x, rect.y, rect.w, rect.h);
  ctx.restore();
}

function drawPoints(ctx, rect, points) {
  const order = [...points].sort((a, b) => RANK[b.level] - RANK[a.level]); // critical drawn last, on top
  const newest = points.reduce((m, p) => (p.id > (m?.id ?? -1) ? p : m), null);
  if (newest) {
    const x = rect.x + newest.x * rect.w;
    const y = rect.y + newest.y * rect.h;
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    ctx.lineWidth = 1.5;
    for (const rr of [11, 18]) {
      ctx.beginPath();
      ctx.arc(x, y, rr, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    }
    ctx.restore();
  }
  for (const p of order) {
    const x = rect.x + p.x * rect.w;
    const y = rect.y + p.y * rect.h;
    const hex = META[p.level]?.hex ?? "#808080";
    ctx.fillStyle = hex;
    ctx.strokeStyle = "rgba(5, 9, 18, 0.9)";
    ctx.lineWidth = 1;
    ctx.shadowColor = hex;
    ctx.shadowBlur = 12;
    ctx.beginPath();
    if (p.level === "CRITICAL") {
      ctx.moveTo(x, y - 6);
      ctx.lineTo(x + 6, y + 4.5);
      ctx.lineTo(x - 6, y + 4.5);
    } else if (p.level === "WARNING") {
      ctx.moveTo(x, y - 5.5);
      ctx.lineTo(x + 5.5, y);
      ctx.lineTo(x, y + 5.5);
      ctx.lineTo(x - 5.5, y);
    } else {
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
    }
    ctx.closePath();
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.stroke();
  }
}

function drawZones(ctx, rect, points) {
  const counts = Array.from({ length: ZONES * ZONES }, () => 0);
  for (const p of points) counts[Math.min(ZONES - 1, Math.floor(p.y * ZONES)) * ZONES + Math.min(ZONES - 1, Math.floor(p.x * ZONES))]++;
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 6]);
  for (let k = 1; k < ZONES; k++) {
    const x = Math.round(rect.x + (rect.w * k) / ZONES) + 0.5;
    const y = Math.round(rect.y + (rect.h * k) / ZONES) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, rect.y);
    ctx.lineTo(x, rect.y + rect.h);
    ctx.moveTo(rect.x, y);
    ctx.lineTo(rect.x + rect.w, y);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = "rgba(122, 156, 220, 0.28)";
  ctx.strokeRect(rect.x + 0.5, rect.y + 0.5, rect.w - 1, rect.h - 1);
  ctx.font = '500 11px "JetBrains Mono", Consolas, monospace';
  ctx.textBaseline = "top";
  const rowsName = ["TOP", "MID", "LOW"];
  const colsName = ["L", "C", "R"];
  for (let r = 0; r < ZONES; r++) {
    for (let c = 0; c < ZONES; c++) {
      const n = counts[r * ZONES + c];
      const x = rect.x + (rect.w * c) / ZONES + 8;
      const y = rect.y + (rect.h * r) / ZONES + 8;
      const label = `${rowsName[r]}-${colsName[c]}  ${n}`;
      const w = ctx.measureText(label).width + 10;
      ctx.fillStyle = n ? "rgba(59, 130, 246, 0.28)" : "rgba(5, 9, 18, 0.7)";
      ctx.beginPath();
      ctx.roundRect(x - 5, y - 3, w, 18, 5);
      ctx.fill();
      ctx.fillStyle = n ? "#e8eef8" : "#66779a";
      ctx.fillText(label, x, y);
    }
  }
  ctx.restore();
}

function pointAt(event) {
  const { rect, points, mode } = state.field;
  if (mode !== "points" || !rect || !points?.length) return null;
  const box = event.currentTarget.getBoundingClientRect();
  const mx = event.clientX - box.left;
  const my = event.clientY - box.top;
  let best = null;
  let bestD = POINT_HIT_PX ** 2;
  for (const p of points) {
    const d = (rect.x + p.x * rect.w - mx) ** 2 + (rect.y + p.y * rect.h - my) ** 2;
    if (d <= bestD) {
      best = p;
      bestD = d;
    }
  }
  return best;
}

// ---- live feed

const feedTime = (iso) => `${fmtTime(iso)} UTC · ${fmtAgo(iso)}`;

function renderFeed(rows, fresh) {
  const host = $("#fd-feed");
  const shown = rows.slice(0, FEED_CAP);
  $("#fd-feed-note").textContent = rows.length > FEED_CAP ? `Newest ${FEED_CAP} of ${fmtNum(rows.length)} in view` : `${fmtNum(rows.length)} in view`;
  if (!shown.length) {
    put(host, el("div", { class: "empty" }, el("strong", { text: "Quiet" }), "New incidents stream in here as they are logged."));
    return;
  }
  const scroll = host.scrollTop;
  put(
    host,
    ...shown.map((inc) => {
      const img = el("img", { class: "feed-thumb", alt: "", loading: "lazy", decoding: "async" });
      setImage(img, inc);
      return el(
        "button",
        { class: `feed-item${fresh.has(inc.id) ? " is-new" : ""}`, "data-id": inc.id, "data-level": inc.triage_level },
        img,
        el(
          "span",
          { class: "feed-body" },
          el("span", { class: "feed-top" }, el("span", { class: "feed-text", text: `${incId(inc.id)} · ${inc.sector}` }), levelTag(inc.triage_level)),
          el("span", { class: "feed-meta", text: `${inc.posture} · ${pct(inc.confidence)}` }),
          el("span", { class: "feed-time", title: fmtDateTime(inc.timestamp), "data-ts": inc.timestamp, text: feedTime(inc.timestamp) }),
        ),
      );
    }),
  );
  host.scrollTop = scroll;
}

function setFieldSector(name) {
  state.field.sector = state.field.sector === name ? "" : name;
  renderField();
}

function updateFieldAges() {
  renderFieldTiles(fieldRows());
  for (const node of $$(".sector-age")) node.textContent = fmtAgo(node.dataset.ts);
  for (const node of $$(".feed-time")) node.textContent = feedTime(node.dataset.ts);
}

// ------------------------------------------------------------------ system view

function renderSystem() {
  const h = state.health;
  if (!h) return;
  const privacy = { blur_faces: "Face blur", pixelate: "Pixelate whole crop", off: "Off" }[h.privacy] ?? h.privacy;
  const rows = [
    ["Status", "Online"],
    ["Version", h.version],
    ["Model", h.model],
    ["Device", h.device ?? "Auto"],
    ["Tracker", h.tracker],
    ["Tiled by default", h.tiled ? "Yes" : "No"],
    ["Snapshot privacy", privacy],
    ["Webhook alerts", h.alerts_enabled ? "On" : "Off"],
    ["Retention", h.retention_days ? `${h.retention_days} days` : "Keep forever"],
    ["Upload limit", `${h.max_upload_mb} MB`],
    ["Body check", h.verify_people ? `On · ${h.pose_model ?? "pose model"}` : "Off: posture unknown"],
    ["Video logging", `After ${h.min_track_frames} steady frame${h.min_track_frames === 1 ? "" : "s"}`],
    ["API key", h.auth_required ? "Required" : "Not required"],
  ];
  put($("#sys-facts"), ...rows.flatMap(([k, v]) => fact(k, v)));
  $("#sys-auth-sub").textContent = h.auth_required
    ? state.apiKey
      ? "This server requires a key. One is saved in this browser."
      : "This server requires a key. Enter it to use the console."
    : "This server is open. No key is needed.";
  renderLogCard();
}

// ------------------------------------------------------------------ system: incident log clearing

function renderLogCard() {
  const total = state.summary?.total ?? 0;
  const last = state.clearances[0];
  put(
    $("#sys-log-facts"),
    ...fact("Incidents stored", fmtNum(total)),
    ...fact("Last cleared", last ? `${fmtDateTime(last.timestamp)} · ${last.cleared}` : "Never"),
  );
  $("#sys-log-sub").textContent = "Start a mission or exercise with an empty log.";
  const go = $("#clear-go");
  const confirmText = $("#clear-confirm");
  go.disabled = total === 0 && !state.clearArmed;
  if (state.clearArmed) {
    confirmText.textContent = `This deletes all ${fmtNum(total)} incident${total === 1 ? "" : "s"} and their snapshots from the console. Continue?`;
    go.textContent = `Clear ${fmtNum(total)} incident${total === 1 ? "" : "s"}`;
    go.classList.add("btn-danger");
  } else {
    go.textContent = "Clear log";
    go.classList.remove("btn-danger");
  }
  confirmText.hidden = !state.clearArmed;
  $("#clear-cancel").hidden = !state.clearArmed;
  renderClearances();
}

function renderClearances() {
  const host = $("#sys-clearances");
  if (!state.clearances.length) {
    put(host);
    return;
  }
  const th = (text, cls) => el("th", { class: cls, text });
  put(
    host,
    el(
      "table",
      { class: "log-table" },
      el("thead", {}, el("tr", {}, th("Cleared at"), th("Incidents", "num"), th("Reason"))),
      el(
        "tbody",
        {},
        state.clearances.slice(0, 8).map((c) =>
          el("tr", { class: "static-row" }, el("td", { text: fmtDateTime(c.timestamp) }), el("td", { class: "num", text: c.cleared }), el("td", { class: "wrap", text: c.reason || "–" })),
        ),
      ),
    ),
  );
}

async function loadClearances() {
  try {
    state.clearances = await api("/v1/incidents/clearances");
  } catch {
    state.clearances = [];
  }
  renderLogCard();
}

async function clearLog() {
  if (!state.clearArmed) {
    state.clearArmed = true;
    renderLogCard();
    $("#clear-go").focus();
    return;
  }
  const go = $("#clear-go");
  go.disabled = true;
  try {
    const r = await api("/v1/incidents/clear", { method: "POST", json: { reason: $("#clear-reason").value.trim() } });
    toast(r.cleared ? `Cleared ${r.cleared} incident${r.cleared === 1 ? "" : "s"}. Archived on the server.` : "The log was already empty");
    $("#clear-reason").value = "";
    state.selectedId = null;
  } catch (err) {
    toast(`Could not clear the log: ${err.message}`, true);
  }
  state.clearArmed = false;
  await refreshIncidents({ force: true });
  await loadClearances();
}

// ------------------------------------------------------------------ system: detection review

const safeHref = (href) => (typeof href === "string" && href.startsWith("https://") ? href : null);

function reviewCell(cell) {
  if (cell && typeof cell === "object") {
    const href = safeHref(cell.href);
    return href ? el("a", { href, target: "_blank", rel: "noopener noreferrer", text: cell.text }) : String(cell.text ?? "");
  }
  return String(cell ?? "");
}

function reviewTable(table) {
  const head = el("tr", {}, table.columns.map((c) => el("th", { text: c })));
  const body = table.rows.map((row) => el("tr", { class: "static-row" }, row.map((cell) => el("td", { class: "wrap" }, reviewCell(cell)))));
  return el("div", { class: "table-wrap review-table" }, el("table", { class: "log-table" }, el("thead", {}, head), el("tbody", {}, body)));
}

function renderReview() {
  const data = state.review;
  if (!data) return;
  $("#review-sub").textContent = `Why the console logged wires as people, how other systems find people, and what changed. Updated ${data.updated}.`;
  const parts = [el("div", { class: "prose" }, data.summary.map((t) => el("p", { text: t })))];
  for (const sec of data.sections) {
    const block = [el("h4", { class: "review-title", text: sec.title })];
    if (sec.intro) block.push(el("p", { class: "foot-note", text: sec.intro }));
    if (sec.table) block.push(sec.table.rows.length ? reviewTable(sec.table) : el("p", { class: "foot-note", text: "Measurement still running." }));
    if (sec.bullets) block.push(el("ul", { class: "review-list" }, sec.bullets.map((b) => el("li", { text: b }))));
    if (sec.sources)
      block.push(
        el(
          "ol",
          { class: "review-list review-sources" },
          sec.sources.map((src) => {
            const href = safeHref(src.href);
            return el("li", { value: src.n }, href ? el("a", { href, target: "_blank", rel: "noopener noreferrer", text: src.text }) : src.text);
          }),
        ),
      );
    parts.push(el("section", { class: "review-section", id: `review-${sec.id}` }, block));
  }
  put($("#review-body"), ...parts);
}

async function loadReview() {
  try {
    const res = await fetch("/console/review.json", { cache: "no-cache" });
    if (!res.ok) throw new Error(String(res.status));
    state.review = await res.json();
    renderReview();
  } catch {
    $("#review-sub").textContent = "The review could not be loaded.";
  }
}

// ------------------------------------------------------------------ views

const VIEW_TITLES = {
  ops: ["Operations", "Live detection and incident queue"],
  field: ["Field", "Sectors, where people were found, and the live feed"],
  analytics: ["Analytics", "Trends across the incident log"],
  system: ["System", "Service, access and detection review"],
};

function setView(view) {
  state.view = view;
  const [title, sub] = VIEW_TITLES[view] ?? VIEW_TITLES.ops;
  $("#page-title").textContent = title;
  $("#page-sub").textContent = sub;
  for (const b of $$(".view-tab")) {
    if (b.dataset.view === view) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  $("#view-ops").hidden = view !== "ops";
  $("#view-field").hidden = view !== "field";
  $("#view-analytics").hidden = view !== "analytics";
  $("#view-system").hidden = view !== "system";
  history.replaceState(null, "", view === "ops" ? location.pathname : `#${view}`);
  hideTip();
  if (view === "analytics") loadAnalytics();
  if (view === "field") renderField();
  if (view === "system") {
    renderSystem();
    loadClearances();
    loadReview();
  }
}

// ------------------------------------------------------------------ wiring

async function loadFilters() {
  try {
    const models = await api("/v1/models");
    state.filters = models.filters;
  } catch {
    /* keep the default list */
  }
  put($("#ctl-filter"), ...state.filters.map((f) => el("option", { value: f, text: f })));
}

function wire() {
  for (const b of $$(".view-tab")) b.addEventListener("click", () => setView(b.dataset.view));

  // queue
  $("#level-chips").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (!chip) return;
    state.queue.level = chip.dataset.level;
    renderQueue();
  });
  for (const b of $$("[data-sort]")) {
    b.addEventListener("click", () => {
      state.queue.sort = b.dataset.sort;
      for (const x of $$("[data-sort]")) x.setAttribute("aria-pressed", String(x === b));
      renderQueue();
    });
  }
  $("#queue-sector").addEventListener("change", (e) => {
    state.queue.sector = e.target.value;
    renderQueue();
  });
  const list = $("#queue-list");
  list.addEventListener("click", (e) => {
    const item = e.target.closest(".incident");
    if (item) selectIncident(Number(item.dataset.id));
  });
  list.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const items = $$(".incident");
    const i = items.indexOf(document.activeElement);
    const next = items[Math.max(0, Math.min(items.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)))];
    if (next) {
      e.preventDefault();
      next.focus();
      selectIncident(Number(next.dataset.id));
    }
  });
  $("#detail-close").addEventListener("click", () => selectIncident(null));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.selectedId) selectIncident(null);
  });
  $("#export-csv").addEventListener("click", downloadCsv);
  $("#an-export").addEventListener("click", downloadCsv);

  // sensor
  for (const b of $$("[data-source]")) b.addEventListener("click", () => setSource(b.dataset.source));
  for (const input of [$("#file-input"), $("#file-input-2")]) {
    input.addEventListener("change", () => {
      loadFile(input.files[0]);
      input.value = "";
    });
  }
  const stage = $("#stage");
  stage.addEventListener("dragover", (e) => {
    e.preventDefault();
    stage.classList.add("is-dragover");
  });
  stage.addEventListener("dragleave", () => stage.classList.remove("is-dragover"));
  stage.addEventListener("drop", (e) => {
    e.preventDefault();
    stage.classList.remove("is-dragover");
    loadFile(e.dataTransfer.files[0]);
  });
  $("#btn-run").addEventListener("click", () => {
    if (state.source === "image") runImage();
    else if (state.camera.running) stopCamera();
    else startCamera();
  });
  $("#ctl-conf").addEventListener("input", (e) => {
    $("#ctl-conf-out").textContent = Number(e.target.value).toFixed(2);
  });

  cameraButton = el("button", { class: "btn btn-primary", type: "button", hidden: true, text: "Start camera" });
  cameraButton.addEventListener("click", startCamera);
  $("#stage-empty").append(cameraButton);

  const overlay = $("#overlay");
  overlay.addEventListener("pointermove", (e) => {
    const g = e.target.closest(".box");
    if (!g || !state.frame) return hideTip();
    const d = state.frame.detections[Number(g.dataset.i)];
    showTip(e.clientX, e.clientY, d.tracker_id ? `Track ${d.tracker_id}` : "Detection", [
      { value: META[d.triage_level].label, label: d.posture, color: META[d.triage_level].hex },
      { value: pct(d.confidence), label: "confidence" },
    ]);
  });
  overlay.addEventListener("pointerleave", hideTip);

  // analytics
  $("#range-control").addEventListener("click", (e) => {
    const b = e.target.closest("[data-range]");
    if (!b) return;
    state.analytics.range = b.dataset.range;
    for (const x of $$("[data-range]")) x.setAttribute("aria-pressed", String(x === b));
    loadAnalytics();
  });
  $("#an-sector").addEventListener("change", (e) => {
    state.analytics.sector = e.target.value;
    loadAnalytics();
  });
  $("#an-table").addEventListener("click", (e) => {
    const row = e.target.closest("tr[data-id]");
    if (row) openIncident(Number(row.dataset.id));
  });
  $("#an-table").addEventListener("keydown", (e) => {
    const row = e.target.closest("tr[data-id]");
    if (row && e.key === "Enter") openIncident(Number(row.dataset.id));
  });
  let resizeTimer = 0;
  new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => state.view === "analytics" && renderAnalytics(), 120);
  }).observe($("#an-body"));

  // system
  $("#api-key").value = state.apiKey;
  $("#key-form").addEventListener("submit", (e) => {
    e.preventDefault();
    state.apiKey = $("#api-key").value.trim();
    localStorage.setItem(KEY_STORAGE, state.apiKey);
    snapCache.clear();
    toast("API key saved");
    renderSystem();
    loadFilters();
    refreshHealth();
    refreshIncidents({ force: true });
  });
  $("#clear-form").addEventListener("submit", (e) => {
    e.preventDefault();
    clearLog();
  });
  $("#clear-cancel").addEventListener("click", () => {
    state.clearArmed = false;
    renderLogCard();
  });
  $("#api-key-clear").addEventListener("click", () => {
    state.apiKey = "";
    $("#api-key").value = "";
    localStorage.removeItem(KEY_STORAGE);
    toast("API key removed");
    renderSystem();
  });

  // header icons
  for (const label of $$("[data-icon]")) label.prepend(levelIcon(label.dataset.icon));

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshIncidents({ force: true });
  });
  // field
  $("#fd-board").addEventListener("click", (e) => {
    const tile = e.target.closest(".sector");
    if (tile) setFieldSector(tile.dataset.sector);
  });
  $("#fd-sector-clear").addEventListener("click", () => setFieldSector(state.field.sector));
  for (const b of $$("[data-heat]")) {
    b.addEventListener("click", () => {
      state.field.mode = b.dataset.heat;
      for (const x of $$("[data-heat]")) x.setAttribute("aria-pressed", String(x === b));
      renderFrameMap(fieldRows());
    });
  }
  const heat = $("#fd-heat");
  heat.addEventListener("click", (e) => {
    const p = pointAt(e);
    if (p) openIncident(p.id);
  });
  heat.addEventListener("pointermove", (e) => {
    const p = pointAt(e);
    if (!p) return hideTip();
    const inc = state.incidents.find((i) => i.id === p.id);
    if (inc) {
      const meta = META[inc.triage_level];
      showTip(e.clientX, e.clientY, incId(inc.id), [{ value: meta.label, label: `${inc.sector} · ${pct(inc.confidence)}`, color: meta.hex }]);
    }
  });
  heat.addEventListener("pointerleave", hideTip);
  new ResizeObserver(() => state.view === "field" && renderFrameMap(fieldRows())).observe($("#fd-heat-stage"));
  $("#fd-feed").addEventListener("click", (e) => {
    const item = e.target.closest(".feed-item");
    if (item) openIncident(Number(item.dataset.id));
  });

  window.addEventListener("beforeunload", () => state.camera.running && stopCamera());
}

async function init() {
  wire();
  tickClock();
  setInterval(tickClock, 1000);
  await refreshHealth();
  if (state.health) $("#ctl-tiled").checked = state.health.tiled;
  await loadFilters();
  renderDetail();
  await refreshIncidents({ force: true });
  setInterval(refreshIncidents, POLL_MS);
  setInterval(refreshHealth, HEALTH_MS);
  const hash = location.hash.slice(1);
  if (["field", "analytics", "system"].includes(hash)) setView(hash);
}

init();
