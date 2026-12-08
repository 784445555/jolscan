// JolScan frontend
const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);
const COLORS = { pothole: "#e4572e", crack: "#f2b705", manhole: "#3d4a54", steam: "#2a9d8f" };
const SEV = { low: "Төмен", medium: "Орташа", high: "Жоғары" };
const ST = { new: "Жаңа", sent: "Жіберілді", fixed: "Жөнделді" };
const SEV_RANK = { high: 3, medium: 2, low: 1 };
let LABELS = {}, STATUS = {}, defects = [], mode = "photo", picked = null, route = [];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (iso) => (iso ? iso.replace("T", " ").slice(0, 16) : "—");

// ---------- map ----------
const map = L.map("map").setView([43.238, 76.9], 12);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19, attribution: "© OpenStreetMap",
}).addTo(map);
const defectLayer = L.layerGroup().addTo(map);
const pickLayer = L.layerGroup().addTo(map);
const markers = {};

const legend = L.control({ position: "bottomright" });
legend.onAdd = () => {
  const d = L.DomUtil.create("div", "legend");
  d.innerHTML = Object.entries(COLORS).map(([k, c]) => `<div><i style="background:${c}"></i><span data-l="${k}"></span></div>`).join("")
    + `<div><i style="background:#3a9d5d"></i>Жөнделді</div>`;
  return d;
};
legend.addTo(map);

map.on("click", (e) => {
  const p = [e.latlng.lat, e.latlng.lng];
  if (mode === "video") route.push(p); else picked = p;
  drawPick();
});

function drawPick() {
  pickLayer.clearLayers();
  if (mode === "video") {
    if (route.length) {
      L.polyline(route, { color: "#1f2428", weight: 4, dashArray: "8 6" }).addTo(pickLayer);
      route.forEach((p, i) => L.circleMarker(p, { radius: 5, color: "#1f2428", fillColor: i === 0 ? "#3a9d5d" : "#fff", fillOpacity: 1 }).addTo(pickLayer));
    }
    $("#loc").textContent = route.length ? `Маршрут: ${route.length} нүкте` : "Маршрут: картадан нүктелерді басыңыз";
  } else {
    if (picked) L.marker(picked).addTo(pickLayer);
    $("#loc").textContent = picked ? `Орын: ${picked[0].toFixed(5)}, ${picked[1].toFixed(5)}` : "Орын: картадан таңдалмаған";
  }
}

// ---------- api ----------
async function api(url, opts = {}) {
  const r = await fetch(url, opts);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `Қате ${r.status}`);
  return data;
}

async function loadStatus() {
  const s = await api("/api/status");
  LABELS = s.labels; STATUS = s;
  $("#source").innerHTML = s.sources.map((x) => `<option>${esc(x)}</option>`).join("");
  const clsOpts = Object.entries(LABELS).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
  $("#m-cls").innerHTML = clsOpts;
  $("#f-cls").innerHTML = `<option value="">Барлық түр</option>` + clsOpts;
  $$(".legend [data-l]").forEach((el) => (el.textContent = LABELS[el.dataset.l]));
  const pill = $("#model-status");
  if (s.ready) {
    const known = s.classes.map((c) => LABELS[c]).join(", ") || "сәйкес класс жоқ";
    pill.textContent = `ЖИ моделі: ${s.model} · ${known}`;
    pill.className = "pill ok";
  } else {
    pill.textContent = "ЖИ моделі жоқ — тек қолмен белгілеу";
    pill.title = s.error || "";
    pill.className = "pill warn";
  }
}

async function loadDefects() {
  defects = await api("/api/defects");
  $("#count-badge").textContent = defects.filter((d) => d.status !== "fixed").length;
  renderMarkers(); renderList();
  if ($("#tab-stats").classList.contains("active")) renderStats();
}

// ---------- markers ----------
function renderMarkers() {
  defectLayer.clearLayers();
  defects.forEach((d) => {
    const fixed = d.status === "fixed";
    const m = L.circleMarker([d.lat, d.lon], {
      radius: 7 + SEV_RANK[d.severity] * 2, color: "#fff", weight: 2,
      fillColor: fixed ? "#3a9d5d" : COLORS[d.cls], fillOpacity: 0.9,
    }).addTo(defectLayer);
    m.bindPopup(`<div class="popup"><b>#${d.id} ${esc(LABELS[d.cls])}</b><br>
      Қауіп: ${SEV[d.severity]} · ${ST[d.status]}<br>Тіркелді: ${d.hits} рет · ${esc(d.source || "")}
      ${d.image ? `<img src="${d.image}">` : ""}</div>`);
    markers[d.id] = m;
  });
}

// ---------- list ----------
function renderList() {
  const fs = $("#f-status").value, fc = $("#f-cls").value;
  const rows = defects
    .filter((d) => (!fs || d.status === fs) && (!fc || d.cls === fc))
    .sort((a, b) => (a.status === "fixed") - (b.status === "fixed") || SEV_RANK[b.severity] - SEV_RANK[a.severity] || b.hits - a.hits);
  if (!rows.length) { $("#list").innerHTML = `<div class="empty">Ақау әлі жоқ. «Талдау» бөлімінде фото не бейне жүктеңіз.</div>`; return; }
  $("#list").innerHTML = rows.map((d) => `
    <div class="card ${d.status === "fixed" ? "fixed" : ""}" data-id="${d.id}">
      <div class="card-top">
        ${d.image ? `<img src="${d.image}" alt="">` : `<div class="noimg"></div>`}
        <div>
          <h4>#${d.id} ${esc(LABELS[d.cls])}</h4>
          <div class="chips"><span class="chip sev-${d.severity}">${SEV[d.severity]}</span><span class="chip st-${d.status}">${ST[d.status]}</span><span class="chip">${d.hits}× тіркелді</span></div>
          <div class="meta">${esc(d.source || "")} · ${fmt(d.last_seen)}${d.note ? " · " + esc(d.note) : ""}</div>
        </div>
      </div>
      <div class="actions">
        <button class="small" data-act="appeal">Өтінім</button>
        ${d.status === "new" ? `<button class="small" data-act="sent">Жіберілді</button>` : ""}
        ${d.status !== "fixed" ? `<button class="small" data-act="verify">Жөндеуді тексеру (фото)</button><button class="small" data-act="fixed">Жөнделді</button>` : `<button class="small" data-act="new">Қайта ашу</button>`}
        <button class="small" data-act="delete">Жою</button>
      </div>
    </div>`).join("");
}

$("#list").addEventListener("click", async (e) => {
  const card = e.target.closest(".card"); if (!card) return;
  const id = +card.dataset.id, act = e.target.dataset.act;
  try {
    if (!act) { const d = defects.find((x) => x.id === id); map.setView([d.lat, d.lon], 17); markers[id]?.openPopup(); return; }
    if (act === "appeal") return openAppeal(id);
    if (act === "verify") { verifyId = id; $("#verify-file").value = ""; return $("#verify-file").click(); }
    if (act === "delete") { if (!confirm(`#${id} ақауды жою керек пе?`)) return; await api(`/api/defects/${id}`, { method: "DELETE" }); }
    else await api(`/api/defects/${id}/status`, { method: "POST", body: form({ status: act }) });
    await loadDefects();
  } catch (err) { alert(err.message); }
});
$("#f-status").onchange = renderList;
$("#f-cls").onchange = renderList;

let verifyId = null;
$("#verify-file").onchange = async (e) => {
  const f = e.target.files[0]; if (!f || !verifyId) return;
  try {
    const r = await api(`/api/defects/${verifyId}/verify`, { method: "POST", body: form({ photo: f }) });
    alert(r.message);
    await loadDefects();
  } catch (err) { alert(err.message); }
};

// ---------- appeal ----------
let appealId = null;
async function openAppeal(id) {
  const a = await api(`/api/defects/${id}/appeal`);
  appealId = id;
  $("#appeal-text").textContent = a.text;
  $("#appeal-img").src = a.image || "";
  $("#appeal-img").classList.toggle("hidden", !a.image);
  $("#appeal").showModal();
}
$("#appeal-close").onclick = () => $("#appeal").close();
$("#appeal-print").onclick = () => window.print();
$("#appeal-copy").onclick = async () => { await navigator.clipboard.writeText($("#appeal-text").textContent); $("#appeal-copy").textContent = "Көшірілді ✓"; setTimeout(() => ($("#appeal-copy").textContent = "Көшіру"), 1500); };
$("#appeal-sent").onclick = async () => { await api(`/api/defects/${appealId}/status`, { method: "POST", body: form({ status: "sent" }) }); $("#appeal").close(); loadDefects(); };

// ---------- stats ----------
async function renderStats() {
  const s = await api("/api/stats");
  const open = (s.by_status.new || 0) + (s.by_status.sent || 0);
  const bars = (title, obj, names) => {
    const max = Math.max(1, ...Object.values(obj));
    return `<h5>${title}</h5>` + (Object.keys(obj).length ? Object.entries(obj).map(([k, n]) =>
      `<div class="bar"><span class="lbl">${esc(names ? names[k] : k)}</span><span class="track"><span class="fill" style="display:block;width:${(n / max) * 100}%"></span></span><span class="n">${n}</span></div>`).join("") : `<div class="meta">Дерек жоқ</div>`);
  };
  $("#stats").innerHTML = `
    <div class="stat-big">
      <div><b>${s.total}</b><span>барлық ақау</span></div>
      <div><b>${open}</b><span>ашық өтінім</span></div>
      <div><b>${s.sightings}</b><span>барлық тіркелу</span></div>
      <div><b>${s.avg_fix_hours == null ? "—" : s.avg_fix_hours < 1 ? "&lt;1" : s.avg_fix_hours}</b><span>жөндеудің орташа уақыты, сағат</span></div>
    </div>
    <div class="bars">
      ${bars("Ақау түрі бойынша", s.by_class, LABELS)}
      ${bars("Қауіп деңгейі бойынша", s.by_severity, SEV)}
      ${bars("Мәртебесі бойынша", s.by_status, ST)}
      ${bars("Дерек көзі бойынша", s.by_source)}
    </div>`;
}

// ---------- tabs & modes ----------
$$(".tabs button").forEach((b) => (b.onclick = () => {
  $$(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "stats") renderStats();
}));
$$("#mode button").forEach((b) => (b.onclick = () => {
  mode = b.dataset.mode;
  $$("#mode button").forEach((x) => x.classList.toggle("active", x === b));
  $$(".mode-panel").forEach((p) => p.classList.toggle("hidden", p.dataset.panel !== mode));
  $("#run").textContent = mode === "manual" ? "Ақауды қосу" : "Талдау";
  if (mode === "manual") $("#source").value = "Тұрғын";
  drawPick();
}));
$("#clear-route").onclick = () => { route = []; drawPick(); };

function form(obj) {
  const f = new FormData();
  Object.entries(obj).forEach(([k, v]) => {
    if (v === undefined || v === null) return;
    if (Array.isArray(v)) v.forEach((x) => f.append(k, x)); else f.append(k, v);
  });
  return f;
}

// ---------- run ----------
$("#run").onclick = async () => {
  const btn = $("#run"), out = $("#result");
  const source = $("#source").value;
  btn.disabled = true;
  out.innerHTML = `<span class="spinner"></span>Өңделуде…`;
  try {
    if (mode === "photo") {
      const files = [...$("#photo-files").files];
      if (!files.length) throw new Error("Фото таңдаңыз");
      const r = await api("/api/analyze/photo", { method: "POST", body: form({ files, source, lat: picked?.[0], lon: picked?.[1] }) });
      out.innerHTML = r.results.map((x) => x.error
        ? `<div class="res err"><b>${esc(x.file)}</b><br>${esc(x.error)}</div>`
        : `<div class="res"><b>${esc(x.file)}</b> — ${x.detections.length ? x.detections.map((d) => `${esc(d.label)} (${Math.round(d.conf * 100)}%, ${SEV[d.severity]})${d.merged ? " · бұрын тіркелген" : " · жаңа"}`).join("; ") : "ақау табылмады"}
           <div class="meta">${x.gps_from_photo ? "GPS фотодан алынды" : "Орын картадан алынды"}</div>
           ${x.annotated ? `<img src="${x.annotated}">` : ""}</div>`).join("");
    } else if (mode === "video") {
      const file = $("#video-file").files[0];
      if (!file) throw new Error("Бейне таңдаңыз");
      if (!route.length) throw new Error("Картада маршрут нүктелерін белгілеңіз");
      out.innerHTML = `<span class="spinner"></span>Бейне талдануда, бұл біраз уақыт алуы мүмкін…`;
      const r = await api("/api/analyze/video", { method: "POST", body: form({ file, source, route: JSON.stringify(route), every_sec: $("#every").value }) });
      const imgs = [...new Set(r.items.map((i) => i.image))].slice(0, 6);
      out.innerHTML = `<div class="summary"><div><b>${r.frames_analyzed}</b>кадр</div><div><b>${r.defects}</b>ақау</div><div><b>${r.new_defects}</b>жаңа</div></div>
        <div class="meta">Бейне ұзақтығы ${r.duration_s} с · барлығы ${r.detections} анықтау. Бір ақау бірнеше кадрда көрінсе, бір өтінім болып қалады.</div>
        ${imgs.map((u) => `<div class="res"><img src="${u}"></div>`).join("")}`;
    } else {
      if (!picked) throw new Error("Картадан нүкте таңдаңыз");
      const photo = $("#m-photo").files[0];
      const r = await api("/api/defects/manual", { method: "POST", body: form({ lat: picked[0], lon: picked[1], cls: $("#m-cls").value, severity: $("#m-sev").value, note: $("#m-note").value, source, photo }) });
      out.innerHTML = `<div class="res">${r.merged ? `Бұл жерде ақау бұрын тіркелген (#${r.defect_id}), тіркелу саны артты.` : `Жаңа ақау қосылды: #${r.defect_id}`}</div>`;
    }
    await loadDefects();
  } catch (err) {
    out.innerHTML = `<div class="res err">${esc(err.message)}</div>`;
  } finally { btn.disabled = false; }
};

loadStatus().then(loadDefects).catch((e) => ($("#model-status").textContent = "Серверге қосылу мүмкін болмады: " + e.message));
drawPick();
