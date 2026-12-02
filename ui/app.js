// DKPRP UI (preparation for the DECK001). Plain JavaScript, no build step: edit and reload.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else if (v !== false && v != null) el.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null) el.append(k.nodeType ? k : document.createTextNode(k));
  return el;
};
// Like el.replaceChildren(), but skips null/false (the DOM call would print them as text).
const fill = (el, ...kids) => el.replaceChildren(...kids.flat().filter((k) => k != null && k !== false));
// An icon from the <symbol> sprite in index.html.
const icon = (name, cls = "ic") => {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("class", cls); s.setAttribute("aria-hidden", "true");
  const u = document.createElementNS("http://www.w3.org/2000/svg", "use");
  u.setAttribute("href", `#i-${name}`); s.append(u);
  return s;
};

async function api(path, opts = {}) {
  const init = { method: opts.method || (opts.body !== undefined ? "POST" : "GET"), headers: {} };
  if (opts.body instanceof FormData) init.body = opts.body;
  else if (opts.body !== undefined) { init.body = JSON.stringify(opts.body); init.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
}

const fmtTime = (s) => { if (s == null) return ""; s = Math.max(0, s); return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; };
const fmtMs = (ms) => (ms == null ? "–" : fmtTime(ms / 1000));
const fmtBytes = (b) => b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : `${Math.round(b / 1e6)} MB`;
const fmtDur = (s) => { const m = Math.round(s / 60); return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`; };
const fmtBpm = (b) => (b ? b.toFixed(b % 1 ? 2 : 0) : "");
const plural = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const COLORS = ["", "#e85d9c", "#e5484d", "#f08c3c", "#e6c84a", "#46a758", "#3fb8c4", "#3e7bd6", "#8e4ec6"];
const COLOR_NAMES = ["None", "Pink", "Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple"];
const PAD = "ABCDEFGH";
// Hot cue colours A-H, the DECK001 firmware's slot colours (cues_storage.h). The card itself stores none.
const CUE_COLORS = ["#ff4545", "#ff9f1c", "#ffdf40", "#20d879", "#00c8e8", "#318cff", "#b79bff", "#ff66af"];
// Moods (src/mood.rs), in the server's order, which is also the group order. Colours are the
// deck's slot colours, calm to hard: blue, purple, cyan, orange, red; then green, pink, yellow.
let MOODS = [], MOOD_FEATURES = [];
api("/api/moods").then((r) => { MOODS = r.moods; MOOD_FEATURES = r.features; if (state.loaded) renderTracks(); }).catch(() => {});
const MOOD_COLOR = { deep: CUE_COLORS[5], melodic: CUE_COLORS[6], tech_house: CUE_COLORS[4], peaktime: CUE_COLORS[1],
                     hard_techno: CUE_COLORS[0], dnb: CUE_COLORS[3], pop: CUE_COLORS[7], downtempo: CUE_COLORS[2] };
const moodOf = (id) => MOODS.find((m) => m.id === id);
const moodRank = (id) => { const i = MOODS.findIndex((m) => m.id === id); return i < 0 ? null : i; };
const PLAYHEAD = "#e9b954"; // DECK001 playhead (settings.h kPlayhead)
// How the DJ will use a track (tracks.intent): decides what gets prepared and what "ready" means.
const INTENTS = [["mix", "Mix", "Beat grid, key, cues. No stems."], ["vocal", "Vocal layer", "Stems: the vocal to lay over another track."],
                 ["remix", "Remix", "All four stems for live remixing."], ["section", "Section", "A chosen passage; stems for it first in the queue."],
                 ["backup", "Backup", "Analysed and on the card; nothing more is made."]];
const intentOf = (t) => INTENTS.find((i) => i[0] === (t.intent || "mix")) || INTENTS[0];
const wantsStems = (t) => ["vocal", "remix", "section"].includes(t.intent);

const state = { tracks: [], view: [], selected: new Set(), anchor: null, playlist: 0, playlists: [], open: new Set(),
                current: null, wave: null, jobs: [], importing: new Set(), lastUndo: null, settings: {}, system: {},
                filter: "all", sort: null, loaded: false, deck: null, zoom: 100 };

// ── Toasts and undo ──────────────────────────────────────────────────────────
function toast(text, undoId = null, alert = false) {
  const t = h("div", { class: "toast" + (alert ? " alert" : ""), role: alert ? "alert" : "status" }, text);
  if (undoId) {
    state.lastUndo = undoId;
    t.append(h("button", { onclick: async () => { await doUndo(undoId); t.remove(); } }, "Undo"));
  }
  $("#toasts").append(t);
  setTimeout(() => t.remove(), undoId ? 9000 : 4500);
  return t;
}
async function doUndo(id) {
  try { await api(`/api/undo/${id}`, { body: {} }); toast("Undone"); state.lastUndo = null; await refreshAll(); }
  catch (e) { toast(e.message, null, true); }
}
const fail = (e) => toast(e.message || String(e), null, true);

// ── Modal (simple prompt) ────────────────────────────────────────────────────
function ask(title, value = "", okLabel = "OK") {
  return new Promise((resolve) => {
    const box = $("#modal .modal-box");
    const back = document.activeElement;
    const input = h("input", { value, "aria-label": title });
    const close = (v) => { $("#modal").hidden = true; back?.focus?.(); resolve(v); };
    box.replaceChildren(h("h3", {}, title), input,
      h("div", { class: "buttons" }, h("button", { class: "ghost", onclick: () => close(null) }, "Cancel"),
        h("button", { class: "primary", onclick: () => close(input.value.trim()) }, okLabel)));
    // preventDefault: the Enter must not also press the button that gets the focus back (it would ask again).
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); close(input.value.trim()); } if (e.key === "Escape") { e.stopPropagation(); close(null); } });
    $("#modal").hidden = false;
    input.focus(); input.select();
  });
}

// A read-only modal: a title, some content, Close.
function notice(title, content) {
  const box = $("#modal .modal-box"), back = document.activeElement;
  const close = () => { $("#modal").hidden = true; back?.focus?.(); };
  const btn = h("button", { class: "primary", onclick: close }, "Close");
  box.replaceChildren(h("h3", {}, title), content, h("div", { class: "buttons" }, btn));
  btn.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } });
  $("#modal").hidden = false;
  btn.focus();
}

// ── Views (rail) and theme ───────────────────────────────────────────────────
const tabs = () => $$("[data-view]");
tabs().forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
$$(".tabs").forEach((t) => t.addEventListener("keydown", (e) => {   // arrow keys move between views (roving tabindex)
  if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
  e.preventDefault();
  const list = tabs(), i = list.indexOf(document.activeElement);
  const n = e.key === "Home" ? 0 : e.key === "End" ? list.length - 1 : (i + (e.key === "ArrowDown" ? 1 : -1) + list.length) % list.length;
  list[n].focus(); showView(list[n].dataset.view);
}));
// Playlists open in a popover under their button; a click outside or Escape closes it.
function setPlaylistsOpen(open) {
  $("#playlistsToggle").setAttribute("aria-expanded", String(open));
  $("#playlistsBox").hidden = !open;
  if (open) ($("#playlistsBox .nav-item.active") || $("#playlistsBox .nav-item"))?.focus();
}
$("#playlistsToggle").addEventListener("click", () => setPlaylistsOpen($("#playlistsBox").hidden));
// Dragging tracks over the Playlists button opens the popover, so they can be dropped on a playlist (see trackDragArm).
addEventListener("mousedown", (e) => { if (!$("#playlistsBox").hidden && !e.target.closest(".pl-wrap, #modal")) setPlaylistsOpen(false); });
function showView(v) {
  if (v === "export") { showView("library"); setCardOpen(true); $("#doExport").focus({ preventScroll: true }); return; }   // the card column is part of the library
  $$("[role=tab][data-view]").forEach((b) => { const on = b.dataset.view === v; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; });
  $$(".view").forEach((s) => s.classList.toggle("active", s.id === `view-${v}`));
  if (v === "deck") loadDeck();
  if (v === "settings") { loadSettings(); requestAnimationFrame(drawWavePreview); }   // sized once it is visible
  if (v === "sampler") samplerShow().catch(fail);                                       // ui/sampler.js
}
let cssCache = {};   // colours read from CSS variables; reading them every animation frame is slow
function applyTheme(t) {
  cssCache = {};
  if (t) document.documentElement.dataset.theme = t; else delete document.documentElement.dataset.theme;
  const dark = isDark();   // the switch shows both icons; CSS highlights the current one
  $("#themeBtn").setAttribute("aria-label", dark ? "Dark theme on: switch to light" : "Light theme on: switch to dark");
  $("#themeBtn").title = $("#themeBtn").getAttribute("aria-label");
}
const isDark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { applyTheme(document.documentElement.dataset.theme); if (state.wave) buildWaves(); });
try { applyTheme(localStorage.getItem("theme")); } catch { applyTheme(null); }
$("#themeBtn").addEventListener("click", () => {
  const next = isDark() ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem("theme", next); } catch {}
  if (state.wave) buildWaves();
});

// ── Library: playlists sidebar ───────────────────────────────────────────────
async function loadPlaylists() {
  state.playlists = await api("/api/playlists");
  const kids = (pid) => state.playlists.filter((p) => p.parent_id === pid);
  const build = (pid) => kids(pid).map((p) => {
    const open = state.open.has(p.id);
    const btn = h("button", { class: "nav-item" + (state.playlist === p.id ? " active" : ""), "data-playlist": p.id,
                              "aria-expanded": p.is_folder ? String(open) : null, title: "Right-click to rename or delete" },
      p.is_folder ? h("span", { class: "chev", "aria-hidden": "true" }, open ? "▾" : "▸") : null,
      icon(p.is_folder ? "folder" : p.rule ? "funnel" : "list", "ic sm"),
      h("span", { class: "nm" }, p.name), p.is_folder ? null : h("span", { class: "count" }, String(p.count)));
    btn.addEventListener("click", () => {
      if (p.is_folder) { if (open) { state.open.delete(p.id); state.openFolderTarget = null; } else { state.open.add(p.id); state.openFolderTarget = p.id; } loadPlaylists(); }
      else selectPlaylist(p.id);
    });
    btn.addEventListener("contextmenu", (e) => { e.preventDefault(); playlistMenu(p, e); });
    btn.addEventListener("keydown", (e) => { if (e.key === "F2" || (e.shiftKey && e.key === "F10")) { e.preventDefault(); playlistMenu(p, btn); } });
    if (!p.is_folder && !p.rule) dropTarget(btn, (ids) => addToPlaylist(p.id, ids));
    if (p.rule) btn.title = `Smart playlist: ${ruleText(p.rule)}. Right-click to edit the rule`;
    if (!p.is_folder) return btn;
    return h("div", { class: "folder" + (open ? " open" : "") }, btn, h("div", { class: "children" }, build(p.id)));
  });
  const tree = build(0);
  $("#tree").replaceChildren(...(tree.length ? tree : []));
  $("#allTracks").classList.toggle("active", state.playlist === 0);
  $("#plCurrent").textContent = state.playlists.find((p) => p.id === state.playlist)?.name || "";   // the button names the open playlist
}
function playlistMenu(p, at) {
  const kind = p.is_folder ? "folder" : "playlist";
  openMenu(at, [
    !p.is_folder ? { icon: "library", label: "Open", run: () => selectPlaylist(p.id) } : null,
    p.rule ? { icon: "funnel", label: "Edit rule…", hint: ruleText(p.rule), run: () => editRule(p).catch(fail) } : null,
    !p.is_folder && !p.rule && state.selected.size ? { icon: "plus", label: `Add the ${plural(state.selected.size, "selected track")}`, run: () => addToPlaylist(p.id, [...state.selected]).catch(fail) } : null,
    !p.is_folder ? { icon: "card", label: "Export only this playlist", title: "Sets the card's scope to this playlist", run: () => {
      setCardOpen(true); $('input[name=scope][value="playlists"]').checked = true; $("#exportPlaylists").hidden = false;
      $$("#exportPlaylists input").forEach((i) => { i.checked = +i.value === p.id; }); updatePlan(); } } : null,
    p.is_folder ? { icon: "plus", label: "New playlist in this folder", run: () => { state.openFolderTarget = p.id; state.open.add(p.id); newPlaylist(false).catch(fail); } } : null,
    "-",
    { icon: "pencil", label: "Rename…", hint: "F2", run: async () => { const name = await ask(`Rename "${p.name}"`, p.name, "Save"); if (name) { await api(`/api/playlists/${p.id}`, { method: "PATCH", body: { name } }); loadPlaylists(); } } },
    { icon: "x", label: `Delete ${kind}`, danger: true, title: "Tracks stay in the library", run: async () => {
      await api(`/api/playlists/${p.id}`, { method: "DELETE" });
      toast(`Deleted ${kind} “${p.name}”`);
      if (state.playlist === p.id) selectPlaylist(0); else loadPlaylists(); } },
  ]);
}
// `ids`: the tracks to put in the new playlist (default: the selection; a drop passes the dragged tracks).
async function newPlaylist(isFolder, ids = [...state.selected]) {
  const inFolder = state.playlists.find((p) => p.id === state.openFolderTarget);
  const name = await ask((isFolder ? "New folder" : "New playlist") + (inFolder ? ` in "${inFolder.name}"` : ""), "", "Create");
  if (!name) return;
  const parent = inFolder ? state.openFolderTarget : 0;
  const p = await api("/api/playlists", { body: { name, parent_id: parent, is_folder: isFolder } });
  if (!isFolder && ids.length) await addToPlaylist(p.id, ids, p.name || name);
  loadPlaylists();
}
$("#newPlaylist").addEventListener("click", () => newPlaylist(false).catch(fail));
$("#newFolder").addEventListener("click", () => newPlaylist(true).catch(fail));
$("#newSmart").addEventListener("click", () => editRule(null).catch(fail));
// Dropping tracks on "Playlist" makes a playlist of them; on "Smart" it opens the rule dialog (a smart playlist is a rule, not a list).
dropTarget($("#newPlaylist"), (ids) => newPlaylist(false, ids).catch(fail));
dropTarget($("#newSmart"), () => editRule(null).catch(fail));

// ── Smart playlists: a rule instead of a track list ──────────────────────────
// The rule is JSON the server evaluates (library::smart_track_ids): text, bpm_min/max, energy_min/max, keys,
// moods, intents, stems, genre. The editor is one form; the playlist shows what matches right now.
function ruleText(r) {
  if (!r) return "";
  const parts = [];
  if (r.bpm_min != null || r.bpm_max != null) parts.push(`${r.bpm_min ?? "…"}–${r.bpm_max ?? "…"} BPM`);
  if (r.keys?.length) parts.push(r.keys.join(" "));
  if (r.energy_min != null || r.energy_max != null) parts.push(`energy ${r.energy_min ?? 1}–${r.energy_max ?? 10}`);
  if (r.moods?.length) parts.push(r.moods.map((m) => MOODS.find((x) => x.id === m)?.label || m).join(", "));
  if (r.intents?.length) parts.push(r.intents.map((i) => INTENTS.find((x) => x[0] === i)?.[1] || i).join(", "));
  if (r.stems) parts.push("with stems");
  if (r.genre) parts.push(`genre ${r.genre}`);
  if (r.text) parts.push(`“${r.text}”`);
  if (r.query) parts.push(r.query);
  return parts.join(" · ") || "everything";
}
async function editRule(p, seed = null) {
  const r = p?.rule || seed || {};
  const inFolder = !p && state.playlists.find((x) => x.id === state.openFolderTarget);
  const field = (label, el) => h("label", { class: "rf" }, h("span", {}, label), el);
  const num = (k, ph) => h("input", { type: "number", step: "any", value: r[k] ?? "", placeholder: ph, "aria-label": k });
  const name = h("input", { value: p?.name || "", placeholder: "Name", "aria-label": "Name" });
  const text = h("input", { value: r.text || "", placeholder: "Words in title, artist, album, genre, comment" });
  const genre = h("input", { value: r.genre || "", placeholder: "Genre contains…" });
  const keys = h("input", { value: (r.keys || []).join(" "), placeholder: "Camelot codes, e.g. 8A 9A 8B (after the key shift)" });
  const [bmin, bmax, emin, emax] = [num("bpm_min", "min"), num("bpm_max", "max"), num("energy_min", "1"), num("energy_max", "10")];
  const multi = (opts, chosen, label) => h("select", { multiple: true, size: String(Math.min(6, opts.length)), "aria-label": label },
    opts.map(([v, l]) => h("option", { value: v, selected: chosen.includes(v) ? true : null }, l)));
  const moods = multi(MOODS.map((m) => [m.id, m.label]), r.moods || [], "Moods");
  const intents = multi(INTENTS.map((i) => [i[0], i[1]]), r.intents || [], "Intents");
  const stems = h("input", { type: "checkbox", checked: r.stems ? true : null });
  const query = h("input", { value: r.query || "", placeholder: "As in the search box: rating:4+ added:30d has:cues source:serato",
                             title: SEARCH_HELP });
  const form = h("div", { class: "rule-form" },
    p ? null : field("Name", name),
    field("Words", text), field("Genre", genre),
    field("Tempo", h("div", { class: "pair" }, bmin, h("span", { class: "muted" }, "to"), bmax)),
    field("Energy", h("div", { class: "pair" }, emin, h("span", { class: "muted" }, "to"), emax)),
    field("Keys", keys),
    field("Moods", moods), field("Intent", intents),
    field("Stems", h("label", { class: "chk" }, stems, " only tracks with stems")),
    field("Filters", query));
  const box = $("#modal .modal-box"), back = document.activeElement;
  const close = () => { $("#modal").hidden = true; back?.focus?.(); };
  const rule = () => {
    const n = (el) => (el.value === "" ? undefined : +el.value);
    const sel = (el) => [...el.selectedOptions].map((o) => o.value);
    const out = { text: text.value.trim() || undefined, genre: genre.value.trim() || undefined, bpm_min: n(bmin), bpm_max: n(bmax), energy_min: n(emin), energy_max: n(emax),
                  keys: keys.value.toUpperCase().split(/[\s,]+/).filter(Boolean), moods: sel(moods), intents: sel(intents), stems: stems.checked || undefined,
                  query: query.value.trim() || undefined };
    for (const k of Object.keys(out)) if (out[k] === undefined || (Array.isArray(out[k]) && !out[k].length)) delete out[k];
    return out;
  };
  const save = async () => {
    try {
      if (p) { await api(`/api/playlists/${p.id}`, { method: "PATCH", body: { rule: rule() } }); toast(`Rule saved for “${p.name}”`); }
      else {
        const nm = name.value.trim() || "Smart playlist";
        const made = await api("/api/playlists", { body: { name: nm, parent_id: inFolder ? state.openFolderTarget : 0, is_folder: false, rule: rule() } });
        toast(`Smart playlist “${nm}” made`); close(); selectPlaylist(made.id); return;
      }
      close(); loadPlaylists(); if (state.playlist === p?.id) loadTracks();
    } catch (e) { fail(e); }
  };
  box.replaceChildren(h("h3", {}, p ? `Rule for “${p.name}”` : "New smart playlist" + (inFolder ? ` in “${inFolder.name}”` : "")), form,
    h("div", { class: "buttons" }, p ? h("button", { class: "ghost", title: "Keeps the playlist, with the tracks it has now, without a rule", onclick: async () => {
        try { await api(`/api/playlists/${p.id}`, { method: "PATCH", body: { rule: null } }); toast("Now an ordinary playlist"); close(); loadPlaylists(); } catch (e) { fail(e); } } }, "Make ordinary") : null,
      h("button", { class: "ghost", onclick: close }, "Cancel"), h("button", { class: "primary", onclick: save }, p ? "Save" : "Create")));
  form.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } });
  $("#modal").hidden = false;
  (p ? text : name).focus();
}
// The search box filters as well as searches (library::Filter on the server); the same text can be a smart
// playlist's rule.
const SEARCH_HELP = "Words search title, artist, album, genre, comment and key; -word leaves it out; \"two words\" stay together.\n" +
  "bpm:120-128  bpm:126  bpm:>140   key:8A  key:8A~ (and the keys that mix with it)  key:Am\n" +
  "energy:6+  rating:4+  year:1990-1999  genre:house  artist:…  title:…  added:7d / 2w / 3m\n" +
  "has:cues · hotcues · memory · loops · imported · stems · artwork · analysed · grid · mixpoints · vocals · rated · missing   (no:… for the opposite)\n" +
  "source:serato / source:rekordbox (cues imported from)  mood:…  intent:…";
$("#search").title = SEARCH_HELP;
const syncSaveSearch = () => { $("#saveSearch").hidden = !$("#search").value.trim(); };
$("#search").addEventListener("input", syncSaveSearch);
$("#saveSearch").addEventListener("click", () => editRule(null, { query: $("#search").value.trim() }).catch(fail));
$("#allTracks").addEventListener("click", () => selectPlaylist(0));

function selectPlaylist(id) { state.playlist = id; state.selected.clear(); state.anchor = null; setPlaylistsOpen(false); loadPlaylists(); loadTracks(); }
async function addToPlaylist(pid, ids, name = null) {
  const r = await api(`/api/playlists/${pid}/add`, { body: { track_ids: ids } });
  const p = state.playlists.find((x) => x.id === pid);
  toast(`Added ${ids.length} to "${name || p?.name || "playlist"}"`, r.undo);
  loadPlaylists();
}

// ── Library: track table ─────────────────────────────────────────────────────
async function loadTracks() {
  const q = encodeURIComponent($("#search").value.trim());
  state.tracks = await api(`/api/tracks?q=${q}&playlist=${state.playlist}`);
  state.loaded = true;
  findDuplicates();
  renderTracks();
  if (!state.playlist && !q) $("#allCount").textContent = state.tracks.length || "";
}

// Filters and sorting only change what is shown; playlist order (the # column) stays the data.
const FILTERS = {
  all: () => true,
  analysed: (t) => !!t.analysed_at,
  unanalysed: (t) => !t.analysed_at,
  stems: (t) => t.stems === "done",
  attention: (t) => issues(t).length > 0,
  mixes: (t) => mixesWith(t),
};
// What follows the track picked for "Mixes with": the server scores every analysed track as the next one (tempo,
// key with the deck's shift, energy, level after gain, phrase lines, vocal / bass clashes in the transition window)
// and the list keeps the ones that work, best first, with the reasons on the match pill.
function mixesWith(t) {
  const m = state.trans?.from === state.mixBase ? state.trans.map.get(t.id) : null;
  return !!m && m.verdict !== "no";
}
async function loadTransitions(from) {
  if (state.trans?.from === from && Date.now() - state.trans.at < 30000) return;
  try {
    const r = await api("/api/transitions", { body: { from } });
    state.trans = { from, at: Date.now(), map: new Map(r.results.map((x) => [x.id, x])) };
    if (state.filter === "mixes") renderTracks();
  } catch (e) { fail(e); }
}
function matchCell(t) {
  const m = state.trans?.map.get(t.id);
  if (!m) return "";
  const base = state.tracks.find((x) => x.id === state.mixBase);
  const show = (at) => openMenu(at, [{ head: `After ${base?.title || "the track"} · ${m.beats / 4}-bar window` },
    ...m.reasons.map((r) => ({ icon: r.ok ? "check" : "alert", label: r.text, run: () => {} }))]);
  return h("button", { class: `match ${m.verdict}`, title: m.reasons.map((r) => (r.ok ? "✓ " : "! ") + r.text).join("\n"),
    "aria-label": `Match ${m.score} of 100: ${m.reasons.map((r) => r.text).join(". ")}`, onclick: (e) => { e.stopPropagation(); show(e.currentTarget); } }, String(m.score));
}
// Tracks that look like the same song twice (same artist and title, ignoring case, spaces and "(Original Mix)").
function findDuplicates() {
  const norm = (s) => (s || "").toLowerCase().replace(/\(original mix\)|\(extended mix\)/g, "").replace(/[^a-z0-9]+/g, " ").trim();
  const groups = new Map();
  for (const t of state.tracks) { if (!t.title) continue; const k = `${norm(t.artist)}|${norm(t.title)}`; groups.set(k, [...(groups.get(k) || []), t.id]); }
  state.dups = new Map();
  for (const ids of groups.values()) if (ids.length > 1) ids.forEach((id) => state.dups.set(id, ids.filter((x) => x !== id)));
}
// What would go wrong at the booth: the server's check of the file (deck_problem: a 24-bit WAV, an M4A...) and what the
// track list already knows. "Convert for the deck" makes a copy the deck can play and clears the first one.
// A lossy file under 192 kbps (the export's dry run says the same).
const lowBitrate = (t) => /\.(mp3|m4a|aac|ogg|opus)$/i.test(t.path || "") && t.bitrate > 0 && t.bitrate < 192;
// PULSE001's tempo confidence (analysis: pulse.tempo_doubt, a chance 0-1). At 0.35 the tempo flag marks about 1 track
// in 25 (a quarter of the wrong tempos; half of the flagged ones are wrong). Its bar-line number (bar_doubt) is still
// stored but not shown or used: PULSE001 found it no better than chance outside the music it was fitted on (23 Nov),
// until it is refitted.
const GRID_DOUBT = { tempo: 0.35 };
// What may be wrong with the analysed grid, short (for the ready ring) and long (for the needs-attention list).
// Nothing once the DJ confirmed the grid by ear or nudged it. The doubts describe PULSE001's grid, so they count only
// when PULSE001's grid is the one used.
function gridDoubts(t) {
  if (!t.analysed_at || t.grid_ok_at || t.grid_offset_ms || t.downbeat_shift) return [];
  const out = [], pct = (x) => Math.round(x * 100);
  if (t.grid_source === "pulse" && t.tempo_doubt >= GRID_DOUBT.tempo)
    out.push({ short: "tempo may be double or half", long: `Tempo may be double or half (PULSE001: ${pct(t.tempo_doubt)} % chance): check the BPM by ear` });
  let d = null;
  try { d = t.grid_disagreement ? (typeof t.grid_disagreement === "string" ? JSON.parse(t.grid_disagreement) : t.grid_disagreement) : null; } catch {}
  if (d) out.push({ short: "PULSE001 and ClubCraft disagree on the tempo",
    long: `PULSE001 and ClubCraft disagree on the tempo (${fmtBpm(d.pulse_bpm)} vs ${fmtBpm(d.clubcraft_bpm)} BPM): ClubCraft's grid is used` });
  return out;
}
function issues(t) {
  const out = gridDoubts(t).map((x) => x.long);
  if (t.lead_s > 2) out.push(`Starts with ${Math.round(t.lead_s)} s of near silence`);
  if (t.tail_s > 6) out.push(`Ends with ${Math.round(t.tail_s)} s of near silence (an autopilot mix would wait for it)`);
  if (t.file_missing) out.push("File not found: it was moved, renamed or its drive is not connected");
  if (t.deck_problem) out.push(t.deck_problem);
  if (t.clip_pct >= 0.1) out.push(`Clips: ${t.clip_pct.toFixed(1)} % of samples at full scale`);
  if (lowBitrate(t)) out.push(`Low bitrate (${t.bitrate} kbps): thin on a club system`);
  if (state.dups?.has(t.id)) out.push(`Same artist and title as ${state.dups.get(t.id).map((id) => `#${id}`).join(", ")}`);
  if (!t.artist) out.push("No artist");
  if (!t.analysed_at && jobFor(t.id, "analyse")?.status === "failed") out.push("Analysis failed");
  if (t.stems === "failed") out.push("Stems failed");
  return out;
}
function visibleTracks() {
  const list = state.tracks.map((t, i) => ({ t, i })).filter(({ t }) => FILTERS[state.filter](t));
  if (state.filter === "mixes" && !state.sort && state.trans) list.sort((a, b) => (state.trans.map.get(b.t.id)?.score || 0) - (state.trans.map.get(a.t.id)?.score || 0));
  if (state.sort) {
    const { key, dir } = state.sort;
    const val = (x) => key === "index" ? x.i : key === "mood" ? moodRank(x.t.mood) : x.t[key];
    list.sort((a, b) => {
      const va = val(a), vb = val(b);
      if (va == null || va === "") return vb == null || vb === "" ? 0 : 1;      // empty values last
      if (vb == null || vb === "") return -1;
      return (typeof va === "number" ? va - vb : String(va).localeCompare(String(vb), undefined, { numeric: true, sensitivity: "base" })) * dir;
    });
  }
  return list;
}
const isSmart = (pid) => !!state.playlists.find((p) => p.id === pid)?.rule;
const canReorder = () => state.playlist && !isSmart(state.playlist) && !state.sort && state.filter === "all";

// Latest job of a kind for a track (the jobs list is newest first).
const jobFor = (id, kind) => state.jobs.find((j) => j.track_id === id && j.kind === kind);
// Energy 1-10 as five bars; the number is in the tooltip.
function energyBars(n) {
  if (n == null) return "";
  const k = Math.round(n / 2);
  return h("span", { class: "ebars", role: "img", "aria-label": `Energy ${n} of 10`, title: `Energy ${n} of 10` },
    Array.from({ length: 5 }, (_, i) => h("i", { class: i < k ? "" : "off", style: `height:${5 + i * 2}px` })));
}
// Readiness: one ring per track, a segment per check, judged against the track's intent. Diagnostic, not a
// score: a Mix track without stems is ready; a Remix track without them isn't. Hover lists what's missing.
// Stem quality as the separation measured it (quality.rs): { grade, notes[] } or null.
function stemQuality(t) {
  if (!t.stem_quality) return null;
  try { return typeof t.stem_quality === "string" ? JSON.parse(t.stem_quality) : t.stem_quality; } catch { return null; }
}
function readiness(t) {
  const aj = jobFor(t.id, "analyse"), sj = jobFor(t.id, "stems"), d = exp.root && exp.plan?.details?.find((x) => x.id === t.id);
  const seg = (key, state, text) => ({ key, state, text });
  const out = [];
  out.push(t.file_missing ? seg("file", "bad", "File missing") : t.deck_problem && !t.deck_copy ? seg("file", "bad", "Won't play on the deck: convert it") : seg("file", "ok", "Plays on the deck"));
  out.push(aj?.status === "running" ? seg("analysed", "busy", `Analysing ${Math.round(aj.progress * 100)}%`) : aj?.status === "queued" ? seg("analysed", "busy", "Queued for analysis")
    : t.analysed_at ? seg("analysed", "ok", "Analysed") : seg("analysed", "todo", "Not analysed"));
  const gridChecked = t.grid_ok_at || t.grid_offset_ms || t.downbeat_shift;
  out.push(!t.analysed_at ? seg("grid", "na", "Beat grid: after analysis") : gridChecked ? seg("grid", "ok", "Beat grid confirmed") : seg("grid", "todo", gridDoubts(t).length
    ? `Beat grid not confirmed by ear (${gridDoubts(t).map((x) => x.short).join("; ")})` : "Beat grid not confirmed by ear (open the track: ✓ or nudge)"));
  out.push(t.hot_cues ? seg("cues", "ok", `${plural(t.hot_cues, "hot cue")}`) : t.analysed_at ? seg("cues", "todo", "No hot cues") : seg("cues", "na", "Cues: after analysis"));
  const q = stemQuality(t);
  const stemsDone = q?.grade === "poor" ? seg("stems", "bad", `Stems are poor: ${q.notes[0] || "don't rely on them live"}`) : q?.grade === "usable" ? seg("stems", "ok", `Stems usable (${q.notes[0] || "see the track"})`) : seg("stems", "ok", "Stems ready");
  if (t.stems_model) stemsDone.text += ` (made with ${t.stems_model})`;
  if (wantsStems(t)) out.push(t.stems === "done" ? stemsDone : sj?.status === "running" ? seg("stems", "busy", `Making stems ${Math.round(sj.progress * 100)}%`)
    : t.stems === "queued" || sj?.status === "queued" ? seg("stems", "busy", "Stems queued") : t.stems === "failed" ? seg("stems", "bad", "Stems failed") : seg("stems", "todo", `No stems yet (${intentOf(t)[1]} needs them)`));
  else out.push(seg("stems", "na", t.stems === "done" ? "Stems ready (not needed for this intent)" : "Stems not needed for this intent"));
  out.push(t.lufs != null ? seg("loud", "ok", `${t.lufs.toFixed(1)} LUFS`) : t.analysed_at ? seg("loud", "todo", "Loudness not measured yet") : seg("loud", "na", "Loudness: after analysis"));
  out.push(!exp.root || !exp.plan ? seg("card", "na", "On the card: choose a drive to know") : !d ? seg("card", "todo", "Not in this export") : d.skipped ? seg("card", "bad", `Skipped by the export: ${d.notes.join(" · ")}`) : seg("card", "ok", "Goes with the next export"));
  return out;
}
const RING_COLOR = { ok: "var(--ok)", todo: "var(--line-strong)", bad: "var(--alert)", busy: "var(--accent)", na: "var(--line)" };
function readinessCell(t) {
  const segs = readiness(t), n = segs.length, R = 9, C = 2 * Math.PI * R, gap = 2.2;
  const bad = segs.some((s) => s.state === "bad"), busy = segs.some((s) => s.state === "busy");
  const live = segs.filter((s) => s.state !== "na"), ready = live.length && live.every((s) => s.state === "ok");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24"); svg.setAttribute("class", "ready" + (busy ? " busy" : ""));
  segs.forEach((s, i) => {
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    const len = C / n - gap;
    c.setAttribute("cx", "12"); c.setAttribute("cy", "12"); c.setAttribute("r", String(R));
    c.setAttribute("fill", "none"); c.setAttribute("stroke", RING_COLOR[s.state]); c.setAttribute("stroke-width", s.state === "na" ? "1.5" : "3");
    c.setAttribute("stroke-dasharray", `${len.toFixed(2)} ${(C - len).toFixed(2)}`); c.setAttribute("stroke-dashoffset", String((-i * C / n).toFixed(2)));
    c.setAttribute("transform", "rotate(-90 12 12)");
    svg.append(c);
  });
  if (ready || bad) {
    const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
    p.setAttribute("d", ready ? "M8.5 12.2 11 14.7l4.5-5" : "M12 8.5v4M12 15.5h.01");
    p.setAttribute("fill", "none"); p.setAttribute("stroke", ready ? "var(--ok)" : "var(--alert)"); p.setAttribute("stroke-width", "2.2"); p.setAttribute("stroke-linecap", "round"); p.setAttribute("stroke-linejoin", "round");
    svg.append(p);
  }
  const label = ready ? `Ready (${intentOf(t)[1]})` : segs.filter((s) => s.state !== "ok" && s.state !== "na").map((s) => s.text).join(" · ") || "Ready";
  // A popover listing every stage with its state, shown on hover or focus (the ring is also a keyboard stop).
  const tip = h("ul", { class: "ready-tip", role: "list", "aria-hidden": "true" }, h("li", { class: "rt-head" }, `${intentOf(t)[1]}: ${ready ? "ready" : "not ready yet"}`),
    segs.filter((s) => s.state !== "na").map((s) => h("li", { class: "rt-" + s.state }, s.text)));
  return h("span", { class: "st", tabindex: "0", role: "img", "aria-label": label }, svg, tip);
}
function moodPill(t) {
  const m = moodOf(t.mood);
  if (!m) return h("span", { class: "muted" }, t.analysed_at ? "–" : "");
  const sure = Math.round((t.mood_conf ?? 0) * 100), unsure = !t.mood_manual && sure < 50;
  return h("span", { class: "mood" + (unsure ? " unsure" : ""), style: `--mood:${MOOD_COLOR[m.id] || "#8a8a90"}`,
                     title: `${m.about}. ${t.mood_manual ? "Set by you." : `Automatic, ${sure} % sure.`}` },
    h("i"), m.label, unsure ? h("span", { class: "q", "aria-label": "unsure" }, "?") : null);
}
// Sorted by mood, each mood gets a header row with its track count and length.
function withMoodGroups(vis, rows) {
  const out = [];
  vis.forEach(({ t }, k) => {
    if (k === 0 || vis[k - 1].t.mood !== t.mood) {
      const group = vis.filter((x) => x.t.mood === t.mood).map((x) => x.t), m = moodOf(t.mood);
      out.push(h("tr", { class: "group", "aria-hidden": "true" }, h("td", { colspan: "11" },
        h("span", { class: "mood", style: `--mood:${m ? MOOD_COLOR[m.id] : "#8a8a90"}` }, h("i"), m ? m.label : "No mood yet"),
        h("span", { class: "muted" }, `${plural(group.length, "track")} · ${fmtDur(group.reduce((a, x) => a + (x.duration || 0), 0))}`))));
    }
    out.push(rows[k]);
  });
  return out;
}
// Key in the track colours by Camelot number, so neighbouring keys look related.
// Loudness gain the export writes: what brings the track to the target in Settings, within -12..+6 dB (the server decides).
const fmtGain = (t) => { const g = Math.max(-12, Math.min(6, (state.settings?.target_lufs ?? -9) - t.lufs)); return `${g >= 0 ? "+" : "−"}${Math.abs(g).toFixed(1)} dB`; };
const keyColor = (camelot) => COLORS[1 + ((parseInt(camelot, 10) || 1) - 1) % 8];
function artCell(t) {
  if (t.has_artwork) return h("img", { class: "art", src: `/api/tracks/${t.id}/artwork`, alt: "", loading: "lazy" });
  const c = t.camelot ? keyColor(t.camelot) : "#46464c";
  return h("span", { class: "art", style: `background:linear-gradient(150deg, ${c} 0%, var(--surface-2) 85%)` });
}
function renderTracks() {
  if (state.editing) { state.renderLater = true; return; }      // an inline editor is open; it renders when it closes
  const body = $("#tracks tbody");
  const focusedId = body.contains(document.activeElement) ? document.activeElement.dataset?.id : null;   // keep keyboard focus across re-renders
  const vis = visibleTracks();
  state.view = vis.map((x) => x.t);
  const reorderOk = canReorder();
  const rows = vis.map(({ t, i }, vi) => {
    const tr = h("tr", { "data-id": t.id, tabindex: "-1", "aria-selected": String(state.selected.has(t.id)),
                         class: (state.selected.has(t.id) ? "sel" : "") + (state.current?.id === t.id ? " playing" : "") },
      h("td", { class: "c-idx num" }, String(i + 1)),
      h("td", { class: "c-art" }, artCell(t)),
      h("td", { class: "c-title", "data-edit": "title", title: t.path }, t.locked ? h("span", { class: "row-lock", title: "Locked: checked, and protected from changes" }, icon("lock", "ic sm")) : null, t.color ? h("span", { class: "swatch", style: `background:${COLORS[t.color]}`, title: COLOR_NAMES[t.color] }) : null, t.title || "",
        // In the Needs-attention view each row says what is wrong, so nobody has to open the track to find out.
        state.filter === "attention" && issues(t).length ? h("div", { class: "attn-list" }, issues(t).map((s) => h("div", {}, s))) : null),
      h("td", { class: "c-artist", "data-edit": "artist" }, t.artist || h("span", { class: "muted" }, "Unknown")),
      h("td", { class: "num" + (wasEdited(t, "bpm") ? " edited" : ""), "data-edit": "bpm" }, t.bpm ? fmtBpm(t.bpm) : h("span", { class: "muted" }, t.analysed_at ? "?" : "…")),
      h("td", { class: wasEdited(t, "key") ? "edited" : "", "data-edit": "key" }, t.camelot ? h("span", { class: "key", style: `color:${keyColor(t.shifted_camelot || t.camelot)}`,
          title: t.key_shift ? `${t.camelot} ${t.musical_key || ""} as analysed, shifted ${fmtShift(t.key_shift)} on the deck` : null },
        h("b", {}, t.shifted_camelot || t.camelot), h("span", {}, t.shifted_key || t.musical_key || ""),
        t.key_shift ? h("span", { class: "shift-tag" }, fmtShift(t.key_shift)) : null) : ""),
      h("td", { class: "c-mood" + (t.mood_manual ? " edited" : ""), "data-edit": "mood" }, moodPill(t)),
      h("td", { class: "c-energy" + (wasEdited(t, "energy") ? " edited" : ""), "data-edit": "energy" }, energyBars(t.energy)),
      h("td", { class: "num lufs c-lufs", title: t.lufs != null ? `${t.lufs.toFixed(1)} LUFS. The export writes ${fmtGain(t)} for the deck (target ${state.settings?.target_lufs ?? -9} LUFS).` : null },
        t.lufs != null ? t.lufs.toFixed(1) : ""),
      h("td", { class: "c-an" }, state.filter === "mixes" ? matchCell(t) : readinessCell(t)),
      h("td", { class: "c-menu" }, h("button", { class: "row-menu", "aria-label": `Actions for ${t.title || "track"}`, title: "Actions",
        onclick: (e) => { e.stopPropagation(); rowMenu(e.currentTarget, t); } }, icon("more", "ic sm"))));
    tr.addEventListener("click", (e) => {
      // A click on a cell of the row that is already the selected one edits it (see "Quick edits" below).
      const cell = e.target.closest("td[data-edit]");
      const alone = state.selected.size === 1 && state.selected.has(t.id) && !e.shiftKey && !e.ctrlKey && !e.metaKey;
      clickRow(e, t.id, vi);
      // The edit waits a moment so a double-click (open the track) can cancel it.
      if (cell && alone) { clearTimeout(state.editT); state.editT = setTimeout(() => beginEdit(t.id, cell.dataset.edit), 260); }
    });
    tr.addEventListener("dblclick", (e) => { clearTimeout(state.editT); if (!e.target.closest("input")) openFocus(t.id); });
    tr.addEventListener("contextmenu", (e) => { if (e.target.closest("input")) return; e.preventDefault(); clearTimeout(state.editT); rowMenu(e, t); });
    tr.addEventListener("pointerdown", (e) => trackDragArm(e, t.id, reorderOk));   // drag onto a playlist, or to reorder
    return tr;
  });
  body.replaceChildren(...(state.sort?.key === "mood" ? withMoodGroups(vis, rows) : rows));
  // Keyboard focus lands on the anchor row (or the first), arrow keys move from there.
  (body.querySelector(`tr[data-id="${state.anchor}"]`) || body.firstElementChild)?.setAttribute("tabindex", "0");
  if (focusedId) body.querySelector(`tr[data-id="${focusedId}"]`)?.focus({ preventScroll: true });
  const libEmpty = state.tracks.length === 0 && !$("#search").value && state.playlist === 0;
  $("#empty").hidden = !state.loaded || !libEmpty;
  const note = $("#tableNote");
  note.hidden = state.loaded && (rows.length > 0 || libEmpty);
  note.textContent = !state.loaded ? "Loading library…"
    : state.tracks.length === 0 && state.playlist && !$("#search").value ? "Empty playlist"
    : state.tracks.length === 0 ? "No tracks match the search." : "No tracks match this filter.";
  $$("#tracks thead th[data-sort]").forEach((th) => th.setAttribute("aria-sort", state.sort?.key === th.dataset.sort ? (state.sort.dir > 0 ? "ascending" : "descending") : "none"));
  renderContext();
  renderLibStatus();
  $("#sortSel").value = state.sort ? (state.sort.dir < 0 ? `${state.sort.key}:-1` : state.sort.key) : "index";
  if (!$("#sortSel").value) $("#sortSel").value = "index";
}
// Status cells refresh in place on each jobs poll, so dragging and hovering aren't disturbed.
function updateStatusCells() {
  for (const tr of $$("#tracks tbody tr")) {
    const t = state.tracks.find((x) => x.id === +tr.dataset.id);
    if (!t) continue;
    tr.querySelector(".c-an")?.replaceChildren(readinessCell(t));
  }
}
function renderLibStatus() {
  const n = state.tracks.length, secs = state.tracks.reduce((a, t) => a + (t.duration || 0), 0);
  const pl = state.playlists.find((p) => p.id === state.playlist);
  $("#statusLib").textContent = !state.loaded ? "Loading library…"
    : `${pl ? pl.name + " · " : ""}${plural(n, "track")} · ${fmtDur(secs)}` + (state.view.length !== n ? ` · ${state.view.length} shown` : "")
      + (state.filter === "mixes" && state.mixBase != null ? ` · what follows ${state.tracks.find((t) => t.id === state.mixBase)?.title || "the track"}` : "");
  const attn = state.tracks.filter((t) => issues(t).length).length;
  $("#attnCount").textContent = attn ? String(attn) : "";
}
$("#sortSel").addEventListener("change", () => {
  const [key, d] = $("#sortSel").value.split(":");
  state.sort = key === "index" ? null : { key, dir: d === "-1" ? -1 : 1 };
  renderTracks();
});

// ── Small menus (row and panel "⋮") ─────────────────────────────────────────
// Items: { label, run, icon?, hint? (right-hand text, e.g. a key), checked? (a tick, for a choice), danger? },
// "-" for a line, { head } for a group title. `at` is a button (the menu hangs under it) or a pointer event
// (the menu opens at the pointer, as a right-click menu does).
function openMenu(at, items) {
  const m = $("#menu");
  fill(m, items.filter(Boolean).map((it) => it === "-" ? h("hr") : it.head ? h("div", { class: "menu-head" }, it.head) :
    h("button", { role: it.checked != null ? "menuitemradio" : "menuitem", "aria-checked": it.checked != null ? String(!!it.checked) : null,
                  class: (it.danger ? "danger-item" : "") + (it.checked ? " checked" : ""), disabled: it.disabled ? true : null, title: it.title || null,
                  onclick: () => { closeMenu(); it.run(); } },
      h("span", { class: "mi-ic" }, it.icon ? icon(it.icon, "ic sm") : null), h("span", { class: "mi-label" }, it.label),
      it.hint ? h("kbd", {}, it.hint) : null, it.checked ? icon("check", "ic sm mi-check") : null)));
  m.hidden = false;
  const mw = m.offsetWidth, mh = m.offsetHeight;
  if (at instanceof Event || at?.clientX != null) {
    m.style.left = `${Math.max(8, Math.min(innerWidth - mw - 8, at.clientX))}px`;
    m.style.top = `${Math.max(8, Math.min(innerHeight - mh - 8, at.clientY))}px`;
    state.menuFrom = at.target?.closest?.("tr, button, .wstack") || null;
  } else {
    const r = at.getBoundingClientRect();
    m.style.left = `${Math.max(8, Math.min(innerWidth - mw - 8, r.right - mw))}px`;
    m.style.top = `${r.bottom + mh + 8 > innerHeight ? r.top - mh - 4 : r.bottom + 4}px`;
    state.menuFrom = at;
  }
  m.querySelector("button:not([disabled])")?.focus();
}
function closeMenu() { const m = $("#menu"); if (!m.hidden) { m.hidden = true; state.menuFrom?.focus?.(); } }
addEventListener("mousedown", (e) => { if (!$("#menu").hidden && !$("#menu").contains(e.target)) closeMenu(); });
$("#menu").addEventListener("keydown", (e) => {
  const b = $$("#menu button"), i = b.indexOf(document.activeElement);
  if (e.key === "Escape") { e.stopPropagation(); closeMenu(); }
  if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); b[(i + (e.key === "ArrowDown" ? 1 : -1) + b.length) % b.length]?.focus(); }
});
async function bulkEdit(ids, key, label) {
  const raw = await ask(`${label} for ${plural(ids.length, "track")}`, "", "Apply");
  if (raw == null) return;
  const num = key === "year" || key === "key_shift";
  const value = num ? (raw.trim() === "" ? null : +raw) : raw.trim();
  if (num && value != null && !Number.isFinite(value)) return toast("That isn't a number", null, true);
  try {
    const r = await api("/api/tracks", { method: "PATCH", body: { ids, fields: { [key]: value } } });
    toast(`${label} set on ${plural(ids.length, "track")}`, r.undo);
    await loadTracks();
    if (state.current && ids.includes(state.current.id)) openTrack(state.current.id);
  } catch (e) { fail(e); }
}
async function convertForDeck(ids) {
  try {
    const r = await api("/api/convert", { body: { ids } });
    toast(r.jobs.length ? `Converting ${plural(r.jobs.length, "track")} for the deck` : "Already converting");
    pollJobs();
  } catch (e) { fail(e); }
}
async function removeDeckCopy(ids) {
  try {
    await api("/api/convert", { body: { ids, remove: true } });
    toast(`${plural(ids.length, "track")} will be exported as the original`);
    await loadTracks();
    if (state.current && ids.includes(state.current.id)) openTrack(state.current.id);
  } catch (e) { fail(e); }
}
// The track menu (right-click, the row's ⋮, the open track's ⋮). On a selected row it acts on the whole selection.
function trackMenuItems(t, ids = [t.id]) {
  const many = ids.length > 1, sel = ids.map((id) => state.tracks.find((x) => x.id === id) || t);
  const n = (s) => (many ? ` ${ids.length} ${s}` : "");
  const unplayable = sel.filter((x) => x.deck_problem).map((x) => x.id), copies = sel.filter((x) => x.deck_copy).map((x) => x.id);
  const noStems = sel.filter((x) => !["done", "running", "queued"].includes(x.stems)).map((x) => x.id);
  const intents = new Set(sel.map((x) => x.intent || "mix"));
  const lists = state.playlists.filter((p) => !p.is_folder && !p.rule);        // smart playlists fill themselves
  const inList = state.playlist ? lists.find((p) => p.id === state.playlist) : null;
  return [
    !many ? { icon: "play", label: state.current?.id === t.id && state.focus ? "Playing" : "Open", hint: "↵", run: () => openFocus(t.id) } : null,
    !many && t.analysed_at ? { icon: "shuffle", label: "Mixes with this", title: "Rank the library as the next track after this one, with the reasons", run: () => { state.mixBase = t.id; state.selected.clear(); $('#filters [data-filter="mixes"]').click(); } } : null,
    (() => { const all = sel.every((x) => x.locked); return { icon: all ? "unlock" : "lock", label: (all ? "Unlock" : "Lock") + n("tracks"),
      title: all ? "Let the grid, cues and mix points change again" : "Protect the grid, cues and mix points from changes", run: () => setLock(ids, !all) }; })(),
    { head: many ? `Prepare ${ids.length} as` : "Prepare as" },
    ...INTENTS.map(([id, label, about]) => ({ label, title: about, checked: intents.size === 1 && intents.has(id), run: () => setIntent(ids, id) })),
    "-",
    { icon: "refresh", label: (sel.every((x) => x.analysed_at) ? "Re-analyse" : "Analyse") + n("tracks"), run: () => api("/api/analyse", { body: { ids } }).then(() => { toast(`Analysing${n("tracks") || ""}`); pollJobs(); }).catch(fail) },
    noStems.length ? { icon: "deck", label: "Make stems" + n(""), run: () => api("/api/stems", { body: { ids: noStems } }).then(() => { toast("Making stems"); loadTracks(); pollJobs(); }).catch(fail) } : null,
    unplayable.length ? { icon: "card", label: `Convert${many ? " " + unplayable.length : ""} for the deck`, title: "A 16-bit FLAC copy the deck can play; the original stays", run: () => convertForDeck(unplayable) } : null,
    copies.length ? { icon: "card", label: "Use the original for the deck", run: () => removeDeckCopy(copies) } : null,
    !many && t.analysed_at ? { icon: "check", label: t.grid_ok_at ? "Beat grid confirmed" : "Confirm the beat grid", checked: !!t.grid_ok_at, title: "You listened and the grid is right",
      run: () => api(`/api/tracks/${t.id}`, { method: "PATCH", body: { grid_ok_at: t.grid_ok_at ? null : Date.now() / 1000 } }).then((r) => { toast(t.grid_ok_at ? "Beat grid unconfirmed" : "Beat grid confirmed", r.undo); loadTracks(); if (state.current?.id === t.id) openTrack(t.id); }).catch(fail) } : null,
    lists.length ? { head: "Add to playlist" } : null,
    ...lists.slice(0, 8).map((p) => ({ icon: "list", label: p.name, hint: String(p.count), run: () => addToPlaylist(p.id, ids).catch(fail) })),
    { icon: "plus", label: "New playlist with " + (many ? `these ${ids.length}` : "this track"), run: () => { state.selected = new Set(ids); newPlaylist(false).catch(fail); } },
    inList ? { icon: "x", label: `Remove from “${inList.name}”`, run: async () => {
      const keep = state.tracks.map((x) => x.id).filter((x) => !ids.includes(x));
      const r = await api(`/api/playlists/${state.playlist}/tracks`, { method: "PUT", body: { track_ids: keep } });
      toast(`Removed ${ids.length} from ${inList.name}`, r.undo); state.selected.clear(); loadTracks(); loadPlaylists(); } } : null,
    "-",
    { icon: "x", label: "Remove from library" + n(""), hint: "Del", danger: true, title: "The files stay on disk", run: () => { state.selected = new Set(ids); removeSelected().catch(fail); } },
  ];
}
// The row's ⋮ or a right-click: a selected row acts for the whole selection, any other row for itself.
function rowMenu(at, t) {
  if (!state.selected.has(t.id)) { state.selected = new Set([t.id]); state.anchor = t.id; renderTracks(); }
  openMenu(at, trackMenuItems(t, state.selected.has(t.id) && state.selected.size > 1 ? [...state.selected] : [t.id]));
}
function clickRow(e, id, vi) {
  const view = state.view;
  if (e.shiftKey && state.anchor != null) {
    const a = view.findIndex((t) => t.id === state.anchor);
    const [lo, hi] = [Math.min(a < 0 ? vi : a, vi), Math.max(a < 0 ? vi : a, vi)];
    state.selected = new Set(view.slice(lo, hi + 1).map((t) => t.id));
  } else if (e.ctrlKey || e.metaKey) {
    state.selected.has(id) ? state.selected.delete(id) : state.selected.add(id);
    state.anchor = id;
  } else {
    state.selected = new Set([id]); state.anchor = id;
    openTrack(id, false);
  }
  renderTracks();
  $(`#tracks tbody tr[data-id="${id}"]`)?.focus({ preventScroll: true });
}
// Arrow keys move the selection (Shift extends it), Enter plays, in the focused table.
$("#tracks tbody").addEventListener("keydown", (e) => {
  if (e.target.closest("input, select")) return;
  if (e.key === "F2") { const id = +document.activeElement?.dataset?.id; if (id) { e.preventDefault(); beginEdit(id, "title"); } return; }
  if (e.key === "ContextMenu" || (e.shiftKey && e.key === "F10")) { const id = +document.activeElement?.dataset?.id, t = state.tracks.find((x) => x.id === id); if (t) { e.preventDefault(); rowMenu(document.activeElement, t); } return; }
  if (!["ArrowDown", "ArrowUp", "Enter", "Home", "End"].includes(e.key) || !state.view.length) return;
  e.preventDefault();
  const view = state.view, cur = view.findIndex((t) => t.id === +document.activeElement?.dataset?.id);
  if (e.key === "Enter") { if (cur >= 0) openFocus(view[cur].id); return; }
  const n = e.key === "Home" ? 0 : e.key === "End" ? view.length - 1 : Math.max(0, Math.min(view.length - 1, cur + (e.key === "ArrowDown" ? 1 : -1)));
  clickRow({ shiftKey: e.shiftKey, ctrlKey: false, metaKey: false }, view[n].id, n);
  $(`#tracks tbody tr[data-id="${view[n].id}"]`)?.scrollIntoView({ block: "nearest" });
});
// ── Quick edits in the list ─────────────────────────────────────────────────
// Click a cell of the selected row (or press F2 for the title): text and tempo become a box (Enter saves, Esc cancels,
// Tab moves to the next cell); key, mood and energy open a small picker. Edits are saved at once and can be undone.
// A tempo, key or energy you set is kept when the track is analysed again; "Analysed value" puts it back.
const EDIT_ORDER = ["title", "artist", "bpm", "key", "mood", "energy"];
const NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
const wasEdited = (t, what) => { try { return JSON.parse(t.edited || "[]").includes(what); } catch { return false; } };
function camelotName(n, letter) {                       // 8B = C major, 5A = C minor; one step round the wheel = a fifth
  const major = (((n - 8) * 7) % 12 + 12) % 12;
  return NOTE_NAMES[letter === "B" ? major : (major + 9) % 12] + (letter === "A" ? "m" : "");
}
function endEdit() {
  state.editing = null; $("#picker")?.remove(); document.removeEventListener("mousedown", pickerOutside, true);
  if (state.renderLater) { state.renderLater = false; renderTracks(); }
}
function pickerOutside(e) { if (!e.target.closest("#picker")) endEdit(); }
async function saveTrackEdit(id, fields, label) {
  try {
    const r = await api(`/api/tracks/${id}`, { method: "PATCH", body: fields });
    const i = state.tracks.findIndex((x) => x.id === id);
    if (i >= 0) state.tracks[i] = { ...state.tracks[i], ...r.track };
    toast(label, r.undo);
    if ("mood" in fields || "mood_manual" in fields) await loadTracks();        // a hand-picked mood teaches the others
    if (state.current?.id === id) { state.editing = null; await openTrack(id); }
  } catch (e) { fail(e); } finally { endEdit(); renderTracks(); }
}
function beginEdit(id, kind) {
  if (state.editing) endEdit();
  const t = state.tracks.find((x) => x.id === id);
  const td = $(`#tracks tbody tr[data-id="${id}"] td[data-edit="${kind}"]`);
  if (!t || !td) return;
  state.editing = { id, kind };
  if (kind === "title" || kind === "artist" || kind === "bpm") return editText(t, td, kind);
  const picker = h("div", { id: "picker", class: "picker", role: "dialog", "aria-label": `Edit ${kind}` });
  const pick = (fields, label) => { picker.remove(); state.editing = null; saveTrackEdit(id, fields, label); };
  const analysed = (field, label) => wasEdited(t, label === "key" ? "key" : field)
    ? h("button", { class: "ghost small pick-auto", onclick: () => pick({ [field]: null }, `${label[0].toUpperCase() + label.slice(1)}: analysed value`) }, "Analysed value") : null;
  if (kind === "key") {
    picker.append(h("div", { class: "pick-keys" }, [["A", "Minor"], ["B", "Major"]].map(([letter, name]) =>
      h("div", {}, h("small", {}, name), Array.from({ length: 12 }, (_, i) => {
        const code = `${i + 1}${letter}`;
        return h("button", { class: "pick-key" + (t.camelot === code ? " on" : ""), style: `--k:${keyColor(code)}`,
                             onclick: () => pick({ camelot: code }, `Key: ${code} ${camelotName(i + 1, letter)}`) },
                 h("b", {}, code), h("span", {}, camelotName(i + 1, letter)));
      })))), analysed("camelot", "key"));
  } else if (kind === "energy") {
    picker.append(h("div", { class: "pick-energy" }, Array.from({ length: 10 }, (_, i) =>
      h("button", { class: "pick-num" + (t.energy === i + 1 ? " on" : ""), onclick: () => pick({ energy: i + 1 }, `Energy: ${i + 1}`) }, String(i + 1)))),
      analysed("energy", "energy"));
  } else if (kind === "mood") {
    picker.append(h("div", { class: "pick-moods" }, MOODS.map((m) =>
      h("button", { class: "pick-mood" + (t.mood_manual && t.mood === m.id ? " on" : ""), title: m.about,
                    onclick: () => pick({ mood: m.id, mood_manual: 1 }, `Mood: ${m.label}`) },
        h("span", { class: "mood", style: `--mood:${MOOD_COLOR[m.id]}` }, h("i"), m.label)))),
      t.mood_manual ? h("button", { class: "ghost small pick-auto", onclick: () => pick({ mood_manual: 0 }, "Mood: automatic") }, "Automatic") : null);
  }
  document.body.append(picker);
  const r = td.getBoundingClientRect(), w = picker.offsetWidth, ph = picker.offsetHeight;
  picker.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, r.left))}px`;
  picker.style.top = `${r.bottom + ph + 8 > innerHeight ? Math.max(8, r.top - ph - 4) : r.bottom + 4}px`;
  picker.querySelector("button")?.focus();
  picker.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); endEdit(); renderTracks(); } });
  document.addEventListener("mousedown", pickerOutside, true);
}
function editText(t, td, kind) {
  const num = kind === "bpm";
  const input = h("input", { class: "cell-edit", type: num ? "number" : "text", step: num ? "0.01" : null, min: num ? "1" : null,
                             value: num ? (t.bpm ?? "") : (t[kind] ?? ""), "aria-label": `Edit ${kind}`, placeholder: num ? "analysed" : "" });
  td.replaceChildren(input);
  input.focus(); input.select();
  let done = false;
  const finish = (save, next = 0) => {
    if (done) return;
    done = true;
    const v = num ? (input.value === "" ? null : +input.value) : input.value.trim();
    const was = num ? (t.bpm ?? null) : (t[kind] ?? "");
    state.editing = null;
    if (save && v !== was && !(num && v === was)) {
      saveTrackEdit(t.id, { [kind]: v }, num ? (v == null ? "Tempo: analysed value" : `Tempo: ${v} BPM`) : `${kind === "title" ? "Title" : "Artist"} saved`)
        .then(() => { if (next) beginEdit(t.id, EDIT_ORDER[(EDIT_ORDER.indexOf(kind) + next + EDIT_ORDER.length) % EDIT_ORDER.length]); });
    } else {
      renderTracks();
      if (next) beginEdit(t.id, EDIT_ORDER[(EDIT_ORDER.indexOf(kind) + next + EDIT_ORDER.length) % EDIT_ORDER.length]);
    }
  };
  input.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Enter") { e.preventDefault(); finish(true); $(`#tracks tbody tr[data-id="${t.id}"]`)?.focus({ preventScroll: true }); }
    else if (e.key === "Escape") { e.preventDefault(); finish(false); $(`#tracks tbody tr[data-id="${t.id}"]`)?.focus({ preventScroll: true }); }
    else if (e.key === "Tab") { e.preventDefault(); finish(true, e.shiftKey ? -1 : 1); }
  });
  input.addEventListener("blur", () => finish(true));
  for (const ev of ["click", "dblclick", "mousedown"]) input.addEventListener(ev, (e) => e.stopPropagation());
}
// Column widths: drag the right edge of a header; double-click the edge to go back to the automatic width.
const colW = (() => { try { return JSON.parse(localStorage.getItem("colW") || "{}"); } catch { return {}; } })();
function applyColW() {
  let st = $("#colWStyle");
  if (!st) { st = h("style", { id: "colWStyle" }); document.head.append(st); }
  st.textContent = Object.entries(colW).map(([n, w]) => `#tracks th:nth-child(${n}), #tracks tbody tr:not(.group) td:nth-child(${n}) { width: ${w}px; min-width: ${w}px; max-width: ${w}px; }`).join("\n");
  try { localStorage.setItem("colW", JSON.stringify(colW)); } catch {}
}
$$("#tracks thead th[data-sort]").forEach((th) => {
  const n = [...th.parentElement.children].indexOf(th) + 1;
  const grip = h("span", { class: "col-grip", title: "Drag to resize; double-click for the automatic width", "aria-hidden": "true" });
  th.append(grip);
  grip.addEventListener("click", (e) => e.stopPropagation());
  grip.addEventListener("dblclick", (e) => { e.stopPropagation(); delete colW[n]; applyColW(); });
  grip.addEventListener("pointerdown", (e) => {
    e.preventDefault(); e.stopPropagation();
    grip.setPointerCapture(e.pointerId);
    const x0 = e.clientX, w0 = th.getBoundingClientRect().width;
    const move = (ev) => { colW[n] = Math.max(44, Math.round(w0 + ev.clientX - x0)); applyColW(); };
    const up = () => { grip.removeEventListener("pointermove", move); grip.removeEventListener("pointerup", up); grip.removeEventListener("pointercancel", up); };
    grip.addEventListener("pointermove", move); grip.addEventListener("pointerup", up); grip.addEventListener("pointercancel", up);
  });
});
applyColW();
// Sort by clicking a column header: ascending, descending, then back to playlist order.
$$("#tracks thead th[data-sort]").forEach((th) => {
  th.tabIndex = 0;
  const go = () => {
    const key = th.dataset.sort, s = state.sort;
    state.sort = !s || s.key !== key ? { key, dir: 1 } : s.dir > 0 ? { key, dir: -1 } : null;
    renderTracks();
  };
  th.addEventListener("click", go);
  th.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
});
$$("#filters button").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.filter === "mixes") {
    const one = state.selected.size === 1 ? state.tracks.find((t) => state.selected.has(t.id)) : null;
    if (!one && state.mixBase == null) return toast("Select one track first, then show what mixes with it");
    if (one) state.mixBase = one.id;
    loadTransitions(state.mixBase);
    const base = state.tracks.find((t) => t.id === state.mixBase);
    const label = base ? `What follows ${base.title || "this track"}` : "Mixes with the selected track";
    b.title = label; b.setAttribute("aria-label", label);
  }
  state.filter = b.dataset.filter;
  $$("#filters button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  renderTracks();
}));

async function reorder(ids, beforeId) {
  const order = state.tracks.map((t) => t.id).filter((x) => !ids.includes(x));
  const at = order.indexOf(beforeId);
  order.splice(at < 0 ? order.length : at, 0, ...ids);
  const r = await api(`/api/playlists/${state.playlist}/tracks`, { method: "PUT", body: { track_ids: order } });
  toast("Order changed", r.undo);
  loadTracks();
}

// Actions shown only when tracks are selected (context-aware toolbar)
function renderContext() {
  const box = $("#contextActions");
  const ids = [...state.selected];
  if (!ids.length) { box.replaceChildren(); return; }
  const sel = state.tracks.filter((t) => state.selected.has(t.id));
  const parts = [h("span", { class: "sel-count" }, `${ids.length} selected`)];
  parts.push(h("button", { class: "ghost small", onclick: () => api("/api/analyse", { body: { ids } }).then(() => { toast(`Analysing ${ids.length}`); pollJobs(); }).catch(fail) },
    sel.every((t) => t.analysed_at) ? "Re-analyse" : "Analyse"));
  if (ids.length > 1) parts.push(h("button", { class: "ghost small", onclick: (e) => openMenu(e.currentTarget, [
    ...[["artist", "Artist"], ["album", "Album"], ["genre", "Genre"], ["year", "Year"], ["comment", "Comment"]].map(([k, label]) => ({ label: `Set ${label.toLowerCase()} for ${ids.length}…`, run: () => bulkEdit(ids, k, label) })),
    "-", { label: `Set key shift for ${ids.length}…`, run: () => bulkEdit(ids, "key_shift", "Key shift (semitones, -12 to 12)") },
  ]), title: "Change one field on all selected tracks (each can be undone)" }, "Edit selected…"));
  parts.push(h("button", { class: "ghost small", title: "How you'll use these tracks: decides what gets prepared", onclick: (e) => openMenu(e.currentTarget, [
    ...INTENTS.map(([id, label, about]) => ({ label: `${label}: ${about}`, run: () => setIntent(ids, id) })),
    "-", { label: `Prepare ${ids.length} as set`, run: () => api("/api/prepare", { body: { ids } }).then((r) => { toast(`Analysing ${r.analyse}, stems for ${r.stems}, converting ${r.convert}`); loadTracks(); pollJobs(); }).catch(fail) },
  ]) }, "Prepare…"));
  const unplayable = sel.filter((t) => t.deck_problem).map((t) => t.id);
  if (unplayable.length) parts.push(h("button", { class: "ghost small", onclick: () => convertForDeck(unplayable),
    title: "16-bit FLAC copies the deck can play; the originals stay as they are" }, `Convert ${unplayable.length} for the deck`));
  const noStems = sel.filter((t) => t.stems !== "done" && t.stems !== "running" && t.stems !== "queued").map((t) => t.id);
  if (noStems.length) parts.push(h("button", { class: "ghost small", onclick: () => api("/api/stems", { body: { ids: noStems } }).then(() => { toast(`Making stems for ${noStems.length}`); loadTracks(); pollJobs(); }).catch(fail) }, "Make stems"));
  const lists = state.playlists.filter((p) => !p.is_folder && !p.rule);
  if (lists.length) {
    const s = h("select", { class: "small", "aria-label": "Add to playlist" }, h("option", { value: "" }, "Add to playlist…"), lists.map((p) => h("option", { value: p.id }, p.name)));
    s.addEventListener("change", () => { if (s.value) addToPlaylist(+s.value, ids).catch(fail); s.value = ""; });
    parts.push(s);
  }
  if (state.playlist && !isSmart(state.playlist)) parts.push(h("button", { class: "ghost small", onclick: async () => {
    const keep = state.tracks.map((t) => t.id).filter((x) => !state.selected.has(x));
    const r = await api(`/api/playlists/${state.playlist}/tracks`, { method: "PUT", body: { track_ids: keep } });
    toast(`Removed ${ids.length} from playlist`, r.undo); state.selected.clear(); loadTracks(); loadPlaylists();
  } }, "Remove from playlist"));
  parts.push(h("button", { class: "danger small", onclick: () => removeSelected().catch(fail), title: "Files on disk are kept (Delete)" }, "Remove from library"));
  parts.push(h("button", { class: "ghost small icon-btn", "aria-label": "Clear selection", title: "Clear selection",
                           onclick: () => { state.selected.clear(); renderTracks(); } }, icon("x", "ic sm")));
  box.replaceChildren(...parts);
}
// Intent for one or many tracks, then prepare what it asks for.
async function setIntent(ids, intent) {
  try {
    for (const id of ids) await api(`/api/tracks/${id}`, { method: "PATCH", body: { intent } });
    const r = await api("/api/prepare", { body: { ids } });
    const made = [r.analyse ? `analysing ${r.analyse}` : null, r.stems ? `stems for ${r.stems}` : null, r.convert ? `converting ${r.convert}` : null].filter(Boolean).join(", ");
    toast(`${INTENTS.find((i) => i[0] === intent)[1]} for ${plural(ids.length, "track")}${made ? ": " + made : ""}`);
    await loadTracks(); pollJobs();
    if (state.current && ids.includes(state.current.id)) openTrack(state.current.id);
  } catch (e) { fail(e); }
}
async function removeSelected() {
  const ids = [...state.selected];
  if (!ids.length) return;
  const r = await api("/api/tracks/remove", { body: { ids } });
  toast(`Removed ${ids.length} from the library`, r.undo);
  state.selected.clear();
  if (state.current && ids.includes(state.current.id)) closeDetail();
  loadTracks();
}
$("#search").addEventListener("input", () => { clearTimeout(state.searchT); state.searchT = setTimeout(loadTracks, 150); });

// Dragging tracks: onto a playlist, or up and down inside one. Done with the pointer, not HTML drag and drop: the
// desktop window hands HTML drag and drop to the OS so that files and folders can be dropped in (see dkprpDrop).
// (A function with its own map, not a const up here: playlists register themselves before this line has run.)
function dropTarget(el, onIds) { (dropTarget.map ||= new WeakMap()).set(el, onIds); }
const DROPS = { has: (el) => !!dropTarget.map?.has(el), get: (el) => dropTarget.map.get(el) };
let tdrag = null, tdragEnded = 0;
function trackDragArm(e, id, reorderOk) {
  if (e.button !== 0 || e.target.closest("input, select, button, a")) return;
  tdrag = { id, x: e.clientX, y: e.clientY, on: false, reorderOk, over: null, ghost: null, opened: false };
}
function trackDragEnd(run) {
  const d = tdrag; tdrag = null;
  if (!d) return;
  d.over?.classList.remove("drop");
  d.ghost?.remove();
  document.body.classList.remove("dragging-tracks");
  if (!d.on) return;
  tdragEnded = performance.now();
  if (run && d.over) {
    if (DROPS.has(d.over)) DROPS.get(d.over)(d.ids);
    else if (d.over.dataset.id) reorder(d.ids, +d.over.dataset.id);
  }
  if (d.opened && !(run && d.over)) setPlaylistsOpen(false);
}
addEventListener("pointermove", (e) => {
  const d = tdrag;
  if (!d) return;
  if (!d.on) {
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) < 6) return;
    d.on = true;
    clearTimeout(state.editT);
    if (!state.selected.has(d.id)) { state.selected = new Set([d.id]); renderTracks(); }
    d.ids = [...state.selected];
    d.ghost = h("div", { class: "drag-ghost" }, d.ids.length === 1 ? "1 track" : `${d.ids.length} tracks`);
    document.body.append(d.ghost);
    document.body.classList.add("dragging-tracks");
  }
  d.ghost.style.transform = `translate(${e.clientX + 14}px, ${e.clientY + 16}px)`;
  const el = document.elementFromPoint(e.clientX, e.clientY);
  // Over the Playlists button: open the list so a playlist can be dropped on; away from it again: close it.
  if (el?.closest("#playlistsToggle") && $("#playlistsBox").hidden) { setPlaylistsOpen(true); d.opened = true; }
  else if (d.opened && !el?.closest(".pl-wrap") && !$("#playlistsBox").hidden) { setPlaylistsOpen(false); d.opened = false; }
  let over = null;
  for (let n = el; n; n = n.parentElement) if (DROPS.has(n)) { over = n; break; }
  if (!over && d.reorderOk) { const tr = el?.closest?.("#tracks tbody tr[data-id]"); if (tr && !d.ids.includes(+tr.dataset.id)) over = tr; }
  if (over !== d.over) { d.over?.classList.remove("drop"); over?.classList.add("drop"); d.over = over; }
});
addEventListener("pointerup", () => trackDragEnd(true));
addEventListener("pointercancel", () => trackDragEnd(false));
addEventListener("keydown", (e) => { if (tdrag?.on && e.key === "Escape") { e.stopPropagation(); e.preventDefault(); trackDragEnd(false); } }, true);
// The click that ends a drag is not a click on whatever was under the pointer.
addEventListener("click", (e) => { if (performance.now() - tdragEnded < 80) { e.stopPropagation(); e.preventDefault(); } }, true);

// ── Importing ────────────────────────────────────────────────────────────────
async function importKind(kind) {
  let paths = [];
  const r = await api("/api/pick", { body: { kind } });
  if (r.unavailable) {
    const p = await ask("Folder or file path to add", "", "Add");
    if (!p) return;
    paths = [p];
  } else paths = r.paths;
  if (!paths.length) return;
  await importPaths(paths);
}
// Adding music is a job (src/server.rs import_files): it shows in Jobs as queued, running, then done or failed.
// watchImports (below pollJobs) tells the result when it ends.
async function importPaths(paths) {
  const { job } = await api("/api/import", { body: { paths } });
  state.importing.add(job);
  toast(paths.length === 1 ? "Adding music…" : `Adding ${plural(paths.length, "item")}…`);
  pollJobs();
}
async function retryJob(id) {
  const { job } = await api(`/api/jobs/${id}/retry`, { body: {} });
  state.importing.add(job);
  pollJobs();
}
// Files or folders dropped on the desktop window: the app (src/main.rs) passes their paths here. "enter" and "leave"
// show and hide the drop hint.
window.dkprpDrop = (kind, paths) => {
  document.body.classList.toggle("file-over", kind === "enter");
  if (kind !== "drop" || !paths?.length) return;
  // DECK001 firmware ZIPs go to the Deck view, everything else to the library.
  const fw = paths.filter((p) => /(^|[\\/])DECK001_[^\\/]*\.zip$/i.test(p)), rest = paths.filter((p) => !fw.includes(p));
  if (fw.length) { showView("deck"); fw.reduce((q, p) => q.then(() => addFirmware({ path: p })), Promise.resolve()); }
  if (!rest.length) return;
  showView("library");
  importPaths(rest).catch(fail);
};
// One way in: the + in the top bar asks "a folder or files?" right under itself.
$("#importBtn").addEventListener("click", (e) => openMenu(e.currentTarget, [
  { icon: "folder", label: "A folder…", run: () => importKind("folder").catch(fail) },
  { icon: "file-plus", label: "Files…", run: () => importKind("files").catch(fail) },
  { icon: "download", label: "From rekordbox…", hint: "XML", title: "Cues, loops and playlists from a rekordbox collection XML (rekordbox: File > Export Collection in xml format)",
    run: () => importLibrary("rekordbox").catch(fail) },
  { icon: "download", label: "From Serato…", title: "Cues, loops and crates from a _Serato_ folder", run: () => importLibrary("serato").catch(fail) }]));

// ── Import from rekordbox / Serato (import.rs) ───────────────────────────────
// Choose the library, see what would happen (nothing is written), then import as one change with Undo.
async function importLibrary(kind) {
  const label = kind === "serato" ? "Serato" : "rekordbox";
  const found = kind === "serato" ? (await api("/api/import/libraries").catch(() => ({ serato: [] }))).serato : [];
  const box = $("#modal .modal-box"), back = document.activeElement;
  const close = () => { $("#modal").hidden = true; back?.focus?.(); };
  const field = (lbl, el) => h("label", { class: "rf" }, h("span", {}, lbl), el);
  const path = h("input", { value: found[0] || "", placeholder: kind === "serato" ? "The _Serato_ folder (in Music, or at the root of a drive)" : "The collection .xml rekordbox exported",
                            "aria-label": kind === "serato" ? "_Serato_ folder" : "rekordbox XML file" });
  const pick = (input, what) => h("button", { class: "ghost small", type: "button", onclick: async () => {
    const r = await api("/api/pick", { body: { kind: what } }).catch(() => ({ unavailable: true }));
    if (r.paths?.length) { input.value = r.paths[0]; stale(); }
  } }, "Choose…");
  const search = h("input", { placeholder: "Optional: where the music is now, if it moved", "aria-label": "Search folder" });
  const opt = (v, l, on) => h("option", { value: v, selected: on ? true : null }, l);
  const add = h("select", { "aria-label": "Tracks DKPRP doesn't have" },
    opt("playlists", kind === "serato" ? "Add the ones in crates" : "Add the ones in playlists", true), opt("all", "Add all of them"), opt("none", "Don't add tracks"));
  const cueMode = h("select", { "aria-label": "Cue slots already used in DKPRP" },
    opt("merge", "Keep my cues; fill empty slots", true), opt("replace", "Replace my cues with the imported ones"));
  const cuesOn = h("input", { type: "checkbox", checked: true }), plOn = h("input", { type: "checkbox", checked: true });
  const out = h("div", { class: "import-plan", "aria-live": "polite" });
  const go = h("button", { class: "primary", disabled: true }, "Import");
  const body = () => ({ kind, path: path.value.trim(), search: search.value.trim() ? [search.value.trim()] : [], add: add.value,
                        cue_mode: cueMode.value, cues: cuesOn.checked, playlists: plOn.checked });
  function stale() { go.disabled = true; out.replaceChildren(); }
  [path, search].forEach((el) => el.addEventListener("input", stale));
  [add, cueMode, cuesOn, plOn].forEach((el) => el.addEventListener("change", stale));
  const n = (x) => Number(x || 0).toLocaleString();
  const details = (summary, items) => items.length ? h("details", {}, h("summary", {}, summary), h("ul", {}, items.map((i) => h("li", {}, i)))) : null;
  const preview = async () => {
    out.replaceChildren(h("p", { class: "muted" }, `Reading the ${label} library…`));
    try {
      const p = await api("/api/import/preview", { body: body() });
      const c = p.cues;
      out.replaceChildren(...[
        h("p", {}, h("b", {}, `${n(p.tracks)} tracks in ${label}: `),
          `${n(p.in_library)} already in DKPRP, ${n(p.to_add)} to add` + (p.not_added ? `, ${n(p.not_added)} not added` : "") +
          (p.missing ? `, ${n(p.missing)} not found` : "") + "."),
        h("p", {}, h("b", {}, "Cues and loops: "), !body().cues ? "not imported." :
          `${n(c.added)} new` + (c.same ? `, ${n(c.same)} already there` : "") + (c.replaced_auto ? `, ${n(c.replaced_auto)} replace automatic cues` : "") +
          (c.removed ? `, ${n(c.removed)} of yours removed` : "") + (c.past_end ? `, ${n(c.past_end)} past the end of the track skipped` : "") + "."),
        c.conflicts ? h("p", { class: "warn" }, `${n(c.conflicts)} hot cue${c.conflicts === 1 ? "" : "s"} not imported: you already use that slot in DKPRP. Your cue stays.`) : null,
        h("p", {}, h("b", {}, "Playlists: "), p.playlists ? `${n(p.playlists)} into the folder “${p.into_folder}”` + (p.folders ? ` (${plural(p.folders, "folder")})` : "") + "." : "none."),
        details(`Not found (${n(p.missing)})`, (p.missing_list || []).map((m) => `${m.title} — ${m.path}`)),
        details(`Slots already used (${n(c.conflicts)})`, (c.conflict_list || []).map((x) => `${x.title}: hot cue ${String.fromCharCode(64 + x.slot)} is ${fmtMs(x.ours_ms)} in DKPRP, ${fmtMs(x.theirs_ms)} in ${label}`)),
        details(`Notes (${p.notes.length})`, p.notes)].filter(Boolean));
      go.disabled = !(p.in_library || p.to_add);
    } catch (e) { out.replaceChildren(h("p", { class: "warn" }, e.message)); }
  };
  go.addEventListener("click", async () => {
    go.disabled = true;
    try {
      const { job } = await api("/api/import/apply", { body: body() });
      out.replaceChildren(h("p", { class: "muted" }, "Importing…"));
      pollJobs();
      for (;;) {
        await new Promise((r) => setTimeout(r, 700));
        const j = (await api("/api/jobs")).find((x) => x.id === job);
        if (!j || j.status === "running" || j.status === "queued") { if (j) out.replaceChildren(h("p", { class: "muted" }, j.message || "Importing…")); continue; }
        if (j.status !== "done") throw new Error(j.message || "The import didn't finish");
        const r = j.result;
        close();
        toast(`Imported from ${label}: ${n(r.cues.added)} cues, ${n(r.to_add)} tracks added, ${n(r.playlists)} playlists`, r.undo);
        loadPlaylists(); loadTracks();
        return;
      }
    } catch (e) { out.replaceChildren(h("p", { class: "warn" }, e.message)); go.disabled = false; }
  });
  const form = h("div", { class: "rule-form" },
    field(kind === "serato" ? "Folder" : "File", h("div", { class: "pick" }, path, pick(path, kind === "serato" ? "folder" : "xml"))),
    found.length > 1 ? field("Found", h("select", { "aria-label": "Serato libraries found", onchange: (e) => { path.value = e.target.value; stale(); } },
      found.map((f) => opt(f, f)))) : null,
    field("Music", h("div", { class: "pick" }, search, pick(search, "folder"))),
    field("Import", h("div", { class: "chk-row" }, h("label", { class: "chk" }, cuesOn, " cues and loops"),
      h("label", { class: "chk" }, plOn, kind === "serato" ? " crates" : " playlists"))),
    field("New tracks", add), field("Cue slots", cueMode));
  box.replaceChildren(h("h3", {}, `Import from ${label}`),
    h("p", { class: "muted" }, kind === "serato"
      ? "Serato keeps cues in the music files and crates in the _Serato_ folder. Nothing changes until you press Import, and Import can be undone."
      : "In rekordbox: File > Export Collection in xml format. Nothing changes until you press Import, and Import can be undone."),
    form, out,
    h("div", { class: "buttons" }, h("button", { class: "ghost", onclick: close }, "Cancel"),
      h("button", { class: "ghost", onclick: preview }, "Preview"), go));
  form.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } });
  $("#modal").hidden = false;
  path.focus();
  if (path.value) preview();
}
$("#emptyImport").addEventListener("click", () => importKind("folder").catch(fail));
// In a browser (--browser) dropped files don't reveal their paths, so point to the + button. The desktop window
// takes drops itself (dkprpDrop above).
const dz = $("#dropZone");
dz.addEventListener("dragover", (e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); dz.classList.add("drop"); } });
dz.addEventListener("dragleave", () => dz.classList.remove("drop"));
dz.addEventListener("drop", (e) => {
  if (!e.dataTransfer.files.length) return;
  e.preventDefault(); dz.classList.remove("drop");
  toast("Use + (Add music) in the top bar to bring in music", null, true);
});

// ── Track preparation: player, waveform, cues, tags, stems ───────────────────
// The practice engine in the server when an output device opens, else the page's own <audio> (player.js).
const player = new PracticePlayer($("#player"));
async function openTrack(id, play) {
  if (state.gridPending && state.gridPending.id !== id) await saveGrid().catch(fail);
  const t = await api(`/api/tracks/${id}`);
  const same = state.current?.id === id;
  state.current = t;
  if (same && typeof syncDeckShift === "function") syncDeckShift(t);   // e.g. after an undo of a key shift
  if (!same) {
    state.stemSolo = null; state.sel = null; state.loop = false;
    state.stemPeaks = null;
    player.open(id);
    state.wave = null;
    osc.trackId = null; osc.lanes = []; osc.sel = { lane: null, item: null };   // the lanes load below
    if (state.focus) buildWaves(); else destroyWaves();      // the waveforms are built when the track is opened full screen
    api(`/api/tracks/${id}/waveform`).then((w) => { if (state.current?.id === id) { state.wave = decodeWave(w); if (state.focus) buildWaves(); } }).catch(() => {});
    if (t.stem_files.length) loadStemPeaks(id);
  } else if (t.stem_files.length && !state.stemPeaks) loadStemPeaks(id);
  if (state.focus) renderDetail();
  loadOsc(id);
  updatePreviewBar();
  if (play) player.play().catch(() => {});
  renderTracks();
}
function loadStemPeaks(id) {
  api(`/api/tracks/${id}/stems/peaks`).then((p) => {
    if (state.current?.id !== id) return;
    const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
    state.stemPeaks = Object.fromEntries(Object.entries(p.peaks).map(([k, v]) => [k, Float32Array.from(b64(v), (x) => x / 255)]));
    if (state.wave && state.focus) { buildWaves(); renderDetail(); }   // the chips can now use the stems
  }).catch(() => {});
}
// The open track covers the list and the card; Esc, the back glyph or the preview bar's chevron brings the list back.
function setFocus(on) {
  on = on && !!state.current;
  state.focus = on;
  $(".app").classList.toggle("focus", on);
  $("#detail").hidden = !on;
  $("#focusBtn").setAttribute("aria-expanded", String(on));
  if (on) { renderDetail(); if (state.wave) buildWaves(); requestAnimationFrame(() => waveStack.focus({ preventScroll: true })); }
  else { destroyWaves(); $(`#tracks tbody tr[data-id="${state.current?.id}"]`)?.focus({ preventScroll: true }); }
}
const openFocus = (id) => openTrack(id, true).then(() => setFocus(true)).catch(fail);
$("#focusBtn").addEventListener("click", () => setFocus(!state.focus));
function closeDetail() {
  player.pause(); destroyWaves();
  state.current = null; state.wave = null; state.stemPeaks = null; state.focus = false;
  $(".app").classList.remove("focus"); $("#detail").hidden = true; $("#focusBtn").setAttribute("aria-expanded", "false");
  renderTracks(); updatePreviewBar();
}

function decodeWave(w) {
  const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  return { detail: b64(w.detail), duration: w.duration_ms / 1000 };
}

// "Artist - Title" in the title or filename (spaced dash), or "Artist-Title" when the part
// before the dash has no spaces (e.g. "FISHER-Atmosphere"). Only offered when the artist is empty.
function splitGuess(t) {
  if (t.artist || state.noSplit?.has(t.id)) return null;
  const file = (t.path || "").split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
  for (const s of [t.title, file]) {
    const m = s && (s.match(/^(.+?)\s+[-–—]\s+(.+)$/) || s.match(/^([^\s\-–—]+)[-–—](\S.*)$/));
    if (m) return { artist: m[1].trim(), title: m[2].trim() };
  }
  return null;
}
function splitSuggestion(t) {
  const g = splitGuess(t);
  if (!g) return null;
  const apply = async () => {
    try {
      const r = await api(`/api/tracks/${t.id}`, { method: "PATCH", body: g });
      Object.assign(state.current, r.track);
      toast("Artist and title split", r.undo);
      loadTracks(); renderDetail();
    } catch (e) { fail(e); }
  };
  const no = () => { (state.noSplit ??= new Set()).add(t.id); renderDetail(); };
  return h("div", { class: "suggest" },
    h("span", {}, "No artist. Split into ", h("b", {}, g.artist), " – ", h("b", {}, g.title), "?"),
    h("button", { class: "ghost small", onclick: apply }, "Split"),
    h("button", { class: "ghost small", onclick: no }, "No thanks"));
}

// ── Track panel ──────────────────────────────────────────────────────────────
// Phrase colours: drops in the accent, builds in the cue orange, breaks in the cue blue.
function phraseColor(kind) {
  const k = String(kind || "").toLowerCase();
  if (k.includes("drop") || k.includes("chorus")) return "var(--accent)";
  if (k.includes("build") || k === "up") return withAlpha(CUE_COLORS[1], 0.7);
  if (k.includes("break") || k.includes("bridge")) return withAlpha(CUE_COLORS[5], 0.7);
  return "var(--line-strong)";
}
const secH = (title, ...rest) => h("div", { class: "sec-h" }, title, ...rest);
function renderDetail() {
  const t = state.current;
  const d = $("#detail");
  if (!t) { fill(d); return; }
  waveOverlays();
  const field = (label, key, type = "text") => {
    const inp = h("input", { type, value: t[key] ?? "", step: key === "bpm" ? "0.01" : null });
    inp.addEventListener("change", () => saveField(key, type === "number" ? (inp.value === "" ? null : +inp.value) : inp.value));
    return h("label", {}, label, inp);
  };
  const color = h("select", {}, COLOR_NAMES.map((n, i) => h("option", { value: i, selected: (t.color || 0) === i }, n)));
  color.addEventListener("change", () => saveField("color", +color.value));
  const rating = h("select", {}, [0, 1, 2, 3, 4, 5].map((r) => h("option", { value: r, selected: (t.rating || 0) === r }, r ? "★".repeat(r) : "No rating")));
  rating.addEventListener("change", () => saveField("rating", +rating.value));

  // Hot cues A-H in the DECK001 slot colours: click jumps (or sets at the playhead when empty);
  // right-click, or × in Edit, clears. While a section is selected on the waveform the pads are "armed":
  // a click (or key 1-8) puts the selection on that pad as a loop (padPress).
  const pads = h("div", { class: "pads" + (state.sel ? " armed" : ""), role: "group", "aria-label": "Hot cues (keys 1 to 8)" }, [...PAD].map((letter, i) => {
    const cue = t.cues.find((c) => c.slot === i + 1), loop = cue && cue.end_ms != null;
    const pad = h("button", { class: "pad" + (cue ? " set" : "") + (loop ? " loop" : ""), style: `--cue:${CUE_COLORS[i]}`,
                              title: state.sel ? `Put the selected ${state.sel.bars} bars on ${letter} as a loop (key ${i + 1})${cue ? `; replaces what ${letter} holds (undo brings it back)` : ""}`
                                   : cue ? `Jump to ${letter}${loop ? " and select its loop" : ""} (key ${i + 1}). Right-click: name, loop length, clear` : `Set ${letter} at the playhead (key ${i + 1})`,
                              "aria-label": state.sel ? `Put the selection on ${letter} as a loop` : cue ? `Hot ${loop ? "loop" : "cue"} ${letter} at ${fmtMs(cue.start_ms)}` : `Set hot cue ${letter}` }, letter);
    pad.addEventListener("click", () => padPress(i + 1));
    pad.addEventListener("contextmenu", (e) => { e.preventDefault(); if (cue) cueMenu(e, cue); });
    return h("div", { class: "pad-w" }, pad, h("span", { class: "pad-t" }, cue ? (cue.label || (loop ? `${loopBars(cue)} bars` : fmtMs(cue.start_ms))) : ""),
      cue && state.cueEdit ? h("button", { class: "pad-x", "aria-label": `Clear hot cue ${letter}`, title: "Clear", onclick: () => setCue(i + 1, null).catch(fail) }, "×") : null,
      cue && state.cueEdit ? h("button", { class: "pad-n", "aria-label": `Name hot cue ${letter}`, title: "Name this cue", onclick: () => renameCue(cue) }, "✎") : null);
  }));
  const mems = t.cues.filter((c) => !c.slot).sort((a, b) => a.start_ms - b.start_ms);
  const memList = h("div", { class: "mem" },
    secH("Memory cues", h("span", { class: "spacer" }),
      h("button", { class: "ghost small", onclick: () => addMemory(player.currentTime * 1000).catch(fail), title: "Add at the playhead (M)" }, "+ At playhead")),
    mems.length ? mems.map((c) => h("div", { class: "mem-row" },
      h("span", { class: "m" }, "M"),
      h("span", { class: "t" }, fmtMs(c.start_ms), c.label ? h("span", { class: "muted" }, ` · ${c.label}`) : null),
      h("button", { class: "ghost small", onclick: () => { player.currentTime = c.start_ms / 1000; } }, "Jump"),
      h("button", { class: "ghost small", title: "Name this cue", onclick: () => renameCue(c) }, "Name"),
      h("button", { class: "ghost small icon-btn", "aria-label": `Delete memory cue at ${fmtMs(c.start_ms)}`, title: "Delete",
                    onclick: () => removeMemory(c).catch(fail) }, icon("x", "ic sm"))))
    : h("div", { class: "muted", style: "font-size:12px" }, "None"),
    suggestionList(t));

  // Stems: listen to one at a time through the same player (a dot per stem), or make them.
  const sj = jobFor(t.id, "stems");
  let stemsCtl;
  if (t.stem_files.length) {
    const solo = (name, label, c) => h("button", { class: "solo", style: `--c:${c}`, "aria-pressed": String((state.stemSolo || null) === name), "aria-label": `Listen to ${label}`, title: label, onclick: () => soloStem(name) }, h("i"));
    stemsCtl = h("div", { class: "solos", role: "group", "aria-label": "Listen to" }, solo(null, "Full mix", "var(--ink)"),
      STEM_ORDER.filter((s) => t.stem_files.includes(s)).map((s) => solo(s, STEM_LABEL[s][0] + STEM_LABEL[s].slice(1).toLowerCase(), STEM_COLORS[s])));
  } else if (sj?.status === "running") {
    stemsCtl = h("span", { class: "tp-stems" }, h("span", { class: "muted stem-state" }, `Stems ${Math.round(sj.progress * 100)}%`), h("span", { class: "progress" }, h("i", { style: `width:${sj.progress * 100}%` })));
  } else {
    const label = { queued: "Stems queued", failed: "Stems failed. Make them again" }[t.stems] || "Make stems";
    stemsCtl = h("span", { class: "tp-stems" }, h("button", { class: "tb", "aria-label": label, title: label, disabled: t.stems === "queued",
      onclick: () => api("/api/stems", { body: { ids: [t.id] } }).then(() => { pollJobs(); loadTracks(); openTrack(t.id); }).catch(fail) }, icon("deck")),
      t.stems === "failed" ? h("span", { class: "alert-text stem-state" }, "Stems failed") : null);
  }
  const ph = t.phrases, why = issues(t);
  // The key is also the key-shift control: click it for a semitone up or down. The deck plays the track shifted and
  // so does the player here (practice.js: setDeckShift); the file stays as it is.
  const keyEl = t.camelot ? h("button", { class: "key key-btn", style: `color:${keyColor(t.shifted_camelot || t.camelot)}`, "aria-haspopup": "menu",
      "aria-label": `Key ${t.shifted_camelot || t.camelot}${t.key_shift ? `, shifted ${fmtShift(t.key_shift)} on the deck` : ""}. Change the key shift`,
      title: `Key ${t.camelot} ${t.musical_key || ""}${t.key_shift ? `, shifted ${fmtShift(t.key_shift)} on the deck` : ""}. Click to shift it on the deck`,
      onclick: (e) => openMenu(e.currentTarget, [
        { head: player.engine ? "Key shift: heard here, played by the deck" : "Key shift for the deck (the browser player can't play it)" },
        { label: "One semitone up", run: () => keyShiftBy(1), disabled: keyShiftNow(t) >= 12 },
        { label: "One semitone down", run: () => keyShiftBy(-1), disabled: keyShiftNow(t) <= -12 },
        keyShiftNow(t) ? { icon: "refresh", label: `As analysed (${t.camelot})`, run: () => keyShiftBy(-keyShiftNow(t)) } : null]) },
    h("b", {}, t.shifted_camelot || t.camelot), h("span", {}, t.shifted_key || t.musical_key || ""), t.key_shift ? h("span", { class: "shift-tag" }, fmtShift(t.key_shift)) : null) : null;
  // The grid tools. The group's name carries the rule for which tool to use (hover), from Syndicate's guide.
  const clickOn = !!player.snap?.click?.on;
  const gridPill = t.grid ? h("div", { class: "pill-ctl", role: "group", "aria-label": "Beat grid" },
      h("span", { class: "pill-name", title: "Which tool? Every beat early or late by the same amount: nudge (‹ ›). Right at the start but drifting later: the tempo is wrong (÷2, ×2, or analyse again). Beats right but the bar count wrong: Bar +1. Check with the click near the start and near the end of the track, then Confirm." }, "Grid"),
      h("button", { class: "tb small", "aria-pressed": String(clickOn), "aria-label": "Metronome on the grid", disabled: player.engine ? null : true,
        title: player.engine ? "A click on every beat of the grid while the track plays: hear whether the grid sits on the kicks" : "The click needs the practice engine (Settings > System > Player)",
        onclick: () => { player.set({ click: { on: !clickOn } }); setTimeout(renderDetail, 150); } }, icon("metronome", "ic sm")),
      h("button", { "aria-label": "Earlier by 1 ms ([, Shift for 10 ms)", title: "Earlier by 1 ms ([, Shift+[ for 10 ms)", onclick: (e) => gridNudge(e.shiftKey ? -10 : -1) }, "‹"),
      h("span", { id: "gridReadout", "aria-live": "polite" }, fmtNudge(gridNow(t))),
      h("button", { "aria-label": "Later by 1 ms (], Shift for 10 ms)", title: "Later by 1 ms (], Shift+] for 10 ms)", onclick: (e) => gridNudge(e.shiftKey ? 10 : 1) }, "›"),
      h("button", { class: "tb small word", "aria-label": "Move the bar start one beat later", title: "Bar line +1 beat (one undo step)", onclick: () => gridFix("bar") }, "Bar +1"),
      h("button", { class: "tb small", "aria-label": "Half tempo: keep every second beat", title: `Half tempo (${(t.grid.bpm / 2).toFixed(1)} BPM): every second beat, the others stay where they are`, onclick: () => gridFix("halve") }, "÷2"),
      h("button", { class: "tb small", "aria-label": "Double tempo: a beat between every two", title: `Double tempo (${(t.grid.bpm * 2).toFixed(1)} BPM): a beat between every two, the others stay where they are`, onclick: () => gridFix("double") }, "×2"),
      t.grid_fix?.other_bar ? h("button", { class: "tb small word", "aria-label": "The other bar line the analysis found", title: `The analysis' second choice for beat 1${t.grid_fix.other_bar.gap < 0 ? " (it has more downbeat evidence than the one chosen)" : ""}. Press again to go back.`, onclick: () => gridFix("other_bar") }, "Other bar") : null,
      t.grid_fix?.other_bpm ? h("span", { class: "muted", title: `PULSE001 is not sure of the tempo (${Math.round(t.grid_fix.doubt * 100)} % doubt): it may be ${t.grid_fix.other_bpm} BPM. Listen, then ×2 or ÷2 if it is.` }, `${t.grid.bpm.toFixed(1)} or ${t.grid_fix.other_bpm}?`) : null,
      h("button", { class: "tb small grid-ok", "aria-pressed": String(!!t.grid_ok_at), "aria-label": t.grid_ok_at ? "Beat grid confirmed: click to unconfirm" : "Confirm the beat grid by ear",
        title: t.grid_ok_at ? "Beat grid confirmed by you. Click to take that back" : "I listened: the grid is right", onclick: () => saveField("grid_ok_at", t.grid_ok_at ? null : Date.now() / 1000) }, icon("check", "ic sm")),
      h("button", { class: "tb small", "aria-label": "Back to the analysis grid", title: "Back to the analysis grid: drops your nudges and fixes", onclick: gridReset }, icon("refresh", "ic sm")))
    : h("span", { class: "muted", title: "The beat grid appears after analysis" }, icon("nudge", "ic sm"));
  // Mix in / out have no control here: they are the IN and OUT flags on the waveform (syncMarkers). Drag a flag, or
  // press I / O at the playhead; right-click a flag for the analysed point. The card gets them for the deck's autopilot.
  const lines = [splitSuggestion(t),
    why.length ? h("div", { class: "warn-line" }, icon("alert", "ic sm"), h("span", {}, why.join(" · "), t.deck_problem ? ". The original is still exported (CDJs play it)." : ""),
      t.deck_problem ? h("button", { class: "small", onclick: () => convertForDeck([t.id]), title: "Makes a 16-bit FLAC copy for the deck. The original stays as it is." }, "Convert for the deck") : null) : null,
    stemQuality(t) && stemQuality(t).grade !== "good" && t.stems === "done" ? h("div", { class: stemQuality(t).grade === "poor" ? "warn-line" : "ok-line" }, icon(stemQuality(t).grade === "poor" ? "alert" : "info", "ic sm"),
      h("span", {}, `${stemQuality(t).grade === "poor" ? "Poor stems" : "Usable stems"}: ${stemQuality(t).notes.join(" · ")}.`),
      h("button", { class: "ghost small", title: "Separate again (a new run can come out differently)", onclick: () => api("/api/stems", { body: { ids: [t.id], force: true } }).then(() => { toast("Making stems again"); pollJobs(); }).catch(fail) }, "Redo")) : null,
    t.stems_range ? h("div", { class: "ok-line" }, icon("deck", "ic sm"),
      h("span", {}, `The stems cover ${fmtMs(JSON.parse(t.stems_range)[0])}–${fmtMs(JSON.parse(t.stems_range)[1])} only (silence elsewhere).`),
      h("button", { class: "ghost small", onclick: () => api("/api/stems", { body: { ids: [t.id] } }).then(() => { toast("Making stems for the whole track"); pollJobs(); }).catch(fail) }, "Whole track")) : null,
    t.deck_copy ? h("div", { class: "ok-line" }, icon("check", "ic sm"),
      h("span", {}, `The deck gets a 16-bit FLAC copy${t.deck_copy_bytes ? ` (${fmtBytes(t.deck_copy_bytes)})` : ""} instead of the original.`),
      h("button", { class: "ghost small", onclick: () => removeDeckCopy([t.id]) }, "Use the original")) : null].filter(Boolean);
  fill(d,
    h("div", { class: "tp-head" },
      h("button", { class: "tb", "aria-label": "Back to the library (Esc)", title: "Back (Esc)", onclick: () => setFocus(false) }, icon("arrow-left")),
      t.has_artwork ? h("img", { class: "tp-art", src: `/api/tracks/${t.id}/artwork`, alt: "" }) : h("div", { class: "tp-art", "aria-hidden": "true" }, icon("library")),
      h("div", { class: "tp-id" },
        h("div", { class: "tp-title", title: t.path }, t.title || ""),
        h("div", { class: "tp-artist" }, t.artist || "Unknown artist")),
      h("div", { class: "tp-meta" },
        t.bpm ? h("b", { title: "BPM" }, fmtBpm(t.bpm)) : null, keyEl,
        h("span", { class: "muted", title: "Length" }, fmtTime(t.duration))),
      // Checked a track? Lock it: its grid, cues and mix points then refuse changes (the server refuses, not only the page).
      h("button", { class: "tb word lock-btn", "aria-pressed": String(!!t.locked),
        title: t.locked ? "Locked: the grid, cues and mix points can't change. Click to unlock"
                        : "Lock this track once you have checked it. Its grid, cues and mix points then can't change by accident",
        onclick: () => setLock([t.id], !t.locked) }, icon(t.locked ? "lock" : "unlock", "ic sm"), t.locked ? "Locked" : "Lock"),
      h("button", { class: "tb", "aria-label": "Track actions", title: "Actions",
        onclick: (e) => openMenu(e.currentTarget, [...trackMenuItems(t), { icon: "arrow-left", label: "Close track", hint: "Esc", run: closeDetail }]) }, icon("more"))),
    lines.length ? h("div", { class: "tp-lines" }, lines) : null,
    h("section", { "aria-label": "Waveforms", class: "tp-waves" }, waveStack),
    state.oscOpen ? oscSec : null,                         // show automation lanes, on the waveform's time axis
    sectionChips(t),
    t.sections?.length ? h("div", { class: "phrases", role: "group", "aria-label": "Sections and phrases" }, t.sections.map((s) => h("button", { class: "phrase", style: `flex:${Math.max(1, s.end_ms - s.start_ms)} 1 0`,
        title: `${s.kind} at ${fmtMs(s.start_ms)}${s.bars ? ` · ${s.bars} bars` : ""}. Click to go there and select it`,
        onclick: () => { player.currentTime = s.start_ms / 1000; const sel = snapSel(s.start_ms, s.end_ms); if (sel && sel.bars >= 4) setSel({ ...sel, kind: s.kind }); } },
      h("i", { style: `background:${phraseColor(s.kind)}` }), h("b", {}, s.kind)))) : null,
    h("div", { class: "tp-tools" },
      pads,
      h("button", { class: "tb", "aria-pressed": String(!!state.cueEdit), "aria-label": "Edit cues: clear or name them, memory cues", title: "Edit cues",
        onclick: () => { state.cueEdit = !state.cueEdit; renderDetail(); } }, icon("pencil")),
      state.sel ? h("div", { class: "pill-ctl sel", role: "group", "aria-label": "Selected section" },
        h("span", { class: "sel-text", title: "Click a pad or press 1–8 to put it there as a loop. Drag on the waveform to change it" }, h("b", {}, `${state.sel.bars || "—"} bars`), ` ${fmtMs(state.sel.start_ms)}–${fmtMs(state.sel.end_ms)}`),
        h("button", { class: "tb small", "aria-label": "Move the selection one bar earlier", title: "One bar earlier", onclick: () => nudgeSel(-1) }, "‹"),
        h("button", { class: "tb small", "aria-label": "Move the selection one bar later", title: "One bar later", onclick: () => nudgeSel(1) }, "›"),
        h("button", { class: "tb small", "aria-pressed": String(!!state.loop), "aria-label": "Hear it loop", title: "Hear it loop (L)", onclick: toggleLoop }, icon("repeat", "ic sm")),
        h("button", { class: "tb small word", title: "Save as a loop without a pad (Enter): a memory cue with an end, which the card carries as a loop", onclick: saveLoop }, "Save loop"),
        h("button", { class: "tb small word", title: `Make stems for this section only (${fmtMs(state.sel.start_ms)}–${fmtMs(state.sel.end_ms)}, with context; silence elsewhere)`, onclick: stemsForSel }, "Stems"),
        h("button", { class: "tb small", "aria-label": "Clear the selection", title: "Clear (Esc)", onclick: () => setSel(null) }, icon("x", "ic sm"))) : null,
      // While a section is selected the row is about that section: the mix points and grid tools step aside.
      state.sel ? null : gridPill, stemsCtl,
      h("span", { class: "spacer" }),
      practiceButton(), oscButton(),
      h("button", { class: "tb word", "aria-pressed": String(!!state.detailsOpen), title: "Tags, rating, mood, how you'll use the track, loudness, phrases",
        onclick: () => { state.detailsOpen = !state.detailsOpen; renderDetail(); } }, icon("info", "ic sm"), "Details")),
    state.cueEdit ? memList : null,
    state.detailsOpen ? h("div", { class: "details" },
      h("div", { class: "fields" },
        field("Title", "title"), field("Artist", "artist"), field("Album", "album"),
        field("Genre", "genre"), field("BPM", "bpm", "number"), field("Year", "year", "number"),
        h("label", {}, "Colour", color), h("label", {}, "Rating", rating), field("Comment", "comment"),
        h("label", {}, "Mood", moodPicker(t) || h("span", { class: "muted" }, "After analysis")), h("label", {}, "Prepared as", intentPicker(t)),
        h("label", {}, "Energy and loudness", h("span", { class: "meta-read" }, energyBars(t.energy),
          t.lufs != null ? h("span", { title: `The export writes ${fmtGain(t)} for the deck (target ${state.settings?.target_lufs ?? -9} LUFS).` }, `${t.lufs.toFixed(1)} LUFS`) : null))),
      moodWhy(t),
      ph ? h("dl", { class: "kv", style: "margin-top:10px" },
        h("dt", {}, "First downbeat"), h("dd", {}, fmtMs(ph.first_downbeat_ms)),
        h("dt", {}, "Intro ends"), h("dd", {}, fmtMs(ph.intro_end_ms)),
        h("dt", {}, "Outro starts"), h("dd", {}, fmtMs(ph.outro_start_ms)),
        h("dt", {}, plural(ph.drops.length, "drop")), h("dd", {}, ph.drops.map(fmtMs).join(", ") || "–")) : null) : null);
  syncMarkers();
  renderOsc();
}

// Intent: how the track will be used, with what that prepares in the tooltip.
function intentPicker(t) {
  const sel = h("select", { class: "intent-sel", "aria-label": "How you'll use this track", title: INTENTS.map(([, l, a]) => `${l}: ${a}`).join("\n") },
    INTENTS.map(([id, label]) => h("option", { value: id, selected: (t.intent || "mix") === id }, label)));
  sel.addEventListener("change", () => setIntent([t.id], sel.value));
  return sel;
}
// Mood in the track panel: the label and a menu to set it. Picking one teaches the automatic
// moods (mood.rs); "Automatic" hands the track back to the analysis.
function moodPicker(t) {
  if (!t.analysed_at || !MOODS.length) return null;
  const sel = h("select", { "aria-label": "Mood", class: "mood-sel" },
    h("option", { value: "", selected: !t.mood_manual }, "Auto"),
    MOODS.map((m) => h("option", { value: m.id, selected: !!t.mood_manual && t.mood === m.id }, m.label)));
  sel.addEventListener("change", () => saveMood(sel.value || null));
  return h("div", { class: "tp-mood" }, moodPill(t), sel);
}
async function saveMood(id) {
  try {
    const body = id ? { mood: id, mood_manual: 1 } : { mood_manual: 0 };
    const r = await api(`/api/tracks/${state.current.id}`, { method: "PATCH", body });
    const m = moodOf(r.track.mood);
    toast(id ? `Mood: ${m?.label}` : `Mood: automatic (${m?.label || "none"})`, r.undo);
    await openTrack(state.current.id);
    loadTracks();
  } catch (e) { fail(e); }
}
// Why: the three nearest moods and the measured numbers they were compared on.
const FEATURE_LABEL = { bpm: "Tempo", lufs: "Loudness", bass: "Bass", bright: "Treble", drums: "Drums", melody: "Melody",
                        vocals: "Vocals", breaks: "Breakdowns", minor: "Key" };
const FEATURE_FMT = {
  bpm: (v) => `${fmtBpm(v)} BPM`, lufs: (v) => `${v.toFixed(1)} LUFS`, minor: (v) => (v >= 0.5 ? "minor" : "major"),
};
function moodWhy(t) {
  const w = t.mood_why;
  if (!w?.ranking) return null;
  const pct = (v) => `${Math.round(v * 100)} %`;
  return h("div", { class: "mood-why" },
    h("div", { class: "sec-h" }, "Why this mood"),
    h("div", { class: "why-rank" }, w.ranking.map((r) => {
      const m = moodOf(r.id);
      return h("span", { class: "mood", style: `--mood:${MOOD_COLOR[r.id]}`, title: r.distance == null ? "Chance from the Needle Tags model (an embedding of the sound)" : `Distance ${r.distance} (0 = exactly typical)` },
        h("i"), m?.label || r.id, h("span", { class: "muted" }, ` ${pct(r.confidence)}`));
    })),
    h("dl", { class: "kv" }, MOOD_FEATURES.map((f) => {
      const v = w.features?.[f.id];
      return [h("dt", { title: f.about[0].toUpperCase() + f.about.slice(1) }, FEATURE_LABEL[f.id] || f.id),
              h("dd", {}, v == null ? (f.id === "vocals" ? "needs stems" : "–") : (FEATURE_FMT[f.id] || pct)(v))];
    }).flat()),
  );
}

// ── Preview bar: listen to check a track; it never changes anything ─────────
try { state.volume = Math.max(0, Math.min(1, +(localStorage.getItem("volume") ?? 1))); } catch { state.volume = 1; }
if (!Number.isFinite(state.volume)) state.volume = 1;
function applyRate() { player.playbackRate = player.defaultPlaybackRate = 1; player.volume = state.volume; }
player.addEventListener("loadedmetadata", applyRate);
applyRate();
$("#vol").value = state.volume;
$("#vol").addEventListener("input", () => { state.volume = +$("#vol").value; player.volume = state.volume; try { localStorage.setItem("volume", String(state.volume)); } catch {} });
$("#seek").addEventListener("input", () => { state.seeking = true; if (state.current) player.currentTime = +$("#seek").value; });
$("#seek").addEventListener("change", () => { state.seeking = false; });
$("#playBtn").addEventListener("click", () => { if (state.current) togglePlay(); });
$("#pvPrev").addEventListener("click", () => stepTrack(-1));
$("#pvNext").addEventListener("click", () => stepTrack(1));
function updatePreviewBar() {
  const t = state.current;
  $(".preview-bar").classList.toggle("idle", !t);
  $("#pvTitle").textContent = t ? (t.title || "Untitled") : "No track selected";
  $("#pvArtist").textContent = t ? (t.artist || "Unknown artist") : "";
  $("#pvArt").style.backgroundImage = t?.has_artwork ? `url(/api/tracks/${t.id}/artwork)` : "";
  $("#durLabel").textContent = fmtTime(t?.duration || 0);
  $("#seek").max = t?.duration || 0;
  if (!t) { $("#seek").value = 0; $("#timeLabel").textContent = "0:00"; }
}
// Previous goes back to the start first (after 3 s), like a deck; both follow the table's order.
function stepTrack(dir) {
  if (dir < 0 && player.currentTime > 3) { player.currentTime = 0; return; }
  const v = state.view, i = v.findIndex((x) => x.id === state.current?.id), n = v[i + dir];
  if (!n) return;
  state.selected = new Set([n.id]); state.anchor = n.id;
  openTrack(n.id, !player.paused).catch(fail);
}
async function saveField(key, value) {
  try {
    const r = await api(`/api/tracks/${state.current.id}`, { method: "PATCH", body: { [key]: value } });
    Object.assign(state.current, r.track);
    toast(key === "grid_ok_at" ? (value ? "Beat grid confirmed" : "Beat grid unconfirmed") : "Saved", r.undo);
    loadTracks();
    if (state.focus && key === "grid_ok_at") renderDetail();
    if (key === "beats_per_bar") { state.gridPending = null; await openTrack(state.current.id); }   // the grid itself changed: new bars, new lines
  } catch (e) { fail(e); }
}
// ── Suggested cues ───────────────────────────────────────────────────────────
// The server proposes cues by rule (phrase starts from the phrase model, vocals starting after a gap when the track
// has stems, mix in / out). They are listed apart from the track's cues, each with its rule; nothing is a cue
// until it is confirmed. A hot-cue suggestion takes the lowest free pad, or is a memory cue when all eight are used.
const RULE_NAMES = { "section:start": "Start", kick_in: "Kick comes in", "section:drop": "First drop", "section:breakdown": "Breakdown after it", "section:outro": "Outro start",
  mix_in: "Mix in", mix_out: "Mix out", vocal_in: "Vocals start after a gap", vocal_out: "Vocals stop before a gap",
  "phrase:intro": "Intro", "phrase:build": "Build", "phrase:drop": "Drop", "phrase:breakdown": "Breakdown", "phrase:bridge": "Bridge",
  "phrase:cooldown": "Cooldown", "phrase:outro": "Outro", "phrase:other": "Other phrase" };
async function loadSuggestions(body) {
  const t = state.current;
  if (!t) return;
  try {
    state.suggestBusy = t.id; renderDetail();
    const r = await api(`/api/tracks/${t.id}/suggestions`, body ? { body } : {});
    state.suggest = { id: t.id, ...r };
    if (r.cues) state.current.cues = r.cues;
    if (body?.confirm) toast(r.as_memory ? `${r.added} cue${r.added === 1 ? "" : "s"} added; ${r.as_memory} as memory cue${r.as_memory === 1 ? "" : "s"}: all eight hot cues are used`
                                         : `${r.added} cue${r.added === 1 ? "" : "s"} added`, r.undo);
  } catch (e) { fail(e); } finally { state.suggestBusy = null; renderDetail(); }
}
async function saveCueRule(key, value) {
  const rules = { ...(state.suggest?.rules || {}), [key]: value };
  try { await api("/api/settings", { method: "PUT", body: { cue_rules: rules } }); await loadSuggestions(); } catch (e) { fail(e); }
}
function suggestionList(t) {
  const s = state.suggest?.id === t.id ? state.suggest : null, busy = state.suggestBusy === t.id;
  const pick = (x) => ({ rule: x.rule, start_ms: x.start_ms });
  const head = secH("Suggested cues", h("span", { class: "spacer" }),
    h("button", { class: "ghost small", disabled: busy || !t.analysed_at, title: t.analysed_at ? "Look for cue points by the rules below. Nothing is added until you confirm it" : "Analyse the track first",
                  onclick: () => loadSuggestions() }, busy ? "Looking…" : s ? "Look again" : "Suggest cues"));
  if (!s) return h("div", { class: "mem" }, head, h("div", { class: "muted", style: "font-size:12px" }, "A start cue, accurate drops and breakdowns and the outro are placed as hot cues by themselves, and a memory cue where the kick comes in when that is clear. Other phrase starts and vocals starting after a gap (with stems) are offered here; you confirm each one."));
  const rows = s.suggestions.map((x) => h("div", { class: "mem-row" },
    h("span", { class: "m", title: x.hot ? (s.free_hot_slots ? "Becomes a hot cue" : "All eight hot cues are used: becomes a memory cue") : "Becomes a memory cue" }, x.hot && s.free_hot_slots ? "H" : "M"),
    h("span", { class: "t" }, fmtMs(x.start_ms), h("span", { class: "muted" }, ` · ${RULE_NAMES[x.rule] || x.rule}${x.confidence != null ? ` · ${Math.round(x.confidence * 100)} %` : ""}`)),
    h("button", { class: "ghost small", onclick: () => { player.currentTime = x.start_ms / 1000; } }, "Jump"),
    h("button", { class: "ghost small", title: "Make this a cue", onclick: () => loadSuggestions({ confirm: [pick(x)] }) }, "Confirm"),
    h("button", { class: "ghost small icon-btn", "aria-label": `Reject the suggestion at ${fmtMs(x.start_ms)}`, title: "Reject: don't offer this one again", onclick: () => loadSuggestions({ reject: [pick(x)] }) }, icon("x", "ic sm"))));
  const rules = h("div", { class: "muted", style: "font-size:12px; display:flex; flex-wrap:wrap; gap:4px 12px; margin-top:6px" },
    h("label", { title: "A start cue, the drops and breakdowns that both analyses put in the same place, and the outro become hot cues by themselves, once per track, on tracks you haven't set cues on. Everything else waits here for you." },
      h("input", { type: "checkbox", checked: s.rules.auto_place !== false, onchange: (e) => saveCueRule("auto_place", e.target.checked) }), " Place accurate cues by themselves"),
    ...Object.keys(RULE_NAMES).map((k) => h("label", {}, h("input", { type: "checkbox", checked: !!s.rules[k], onchange: (e) => saveCueRule(k, e.target.checked) }), ` ${RULE_NAMES[k]}`)),
    h("label", { title: "How long the vocals must have been silent before a start counts" }, "Gap ",
      h("input", { type: "number", min: 1, max: 16, step: 1, value: s.rules.vocal_gap_bars, style: "width:3.5em", onchange: (e) => saveCueRule("vocal_gap_bars", +e.target.value || 2) }), " bars"),
    h("button", { class: "ghost small", title: "Offer the rejected suggestions again", onclick: () => loadSuggestions({ reset: true }) }, "Offer rejected again"));
  return h("div", { class: "mem" }, head,
    rows.length ? rows : h("div", { class: "muted", style: "font-size:12px" }, t.stem_files?.length ? "Nothing to suggest by the rules that are on" : "Nothing to suggest by the rules that are on (vocal cues need stems)"),
    rules);
}
// All cue edits go through one PUT of the whole list. A user edit makes every remaining
// cue a "user" cue, so re-analysis keeps them.
async function putCues(cues, message) {
  cues.forEach((c) => (c.auto = 0));
  const r = await api(`/api/tracks/${state.current.id}/cues`, { method: "PUT", body: cues });
  state.current.cues = r.cues;
  toast(message, r.undo);
  renderDetail();
}
// ── Sections ──────────────────────────────────────────────────────────────
// A section is a run of bars on the phrase grid (8 bars from the first downbeat, where ClubCraft's sections start).
// Drag on the full mix, or click a chip, to select one; then loop it (L), save it as a loop (a memory cue with an
// end, which the card carries as a rekordbox loop) or make stems for just that range.
const SECTION_BARS = [4, 8, 16, 32, 64];
const bpb = (g) => (g && g.beats_per_bar >= 2 ? g.beats_per_bar : 4);                 // beats per bar (time signature)
const barStartMs = (g, n) => g.first_beat_ms + (g.downbeat_index + bpb(g) * n) * g.period_ms;
function snapSel(aMs, bMs) {
  const t = state.current, g = effectiveGrid(t);
  if (!t || !g || !g.period_ms) return null;
  const bar = bpb(g) * g.period_ms, dur = (t.duration || 0) * 1000;
  const barOf = (ms) => (ms - barStartMs(g, 0)) / bar;
  const start = Math.max(0, Math.round(barOf(aMs) / 8) * 8);
  const want = Math.max(1, barOf(bMs) - start);
  const bars = SECTION_BARS.reduce((best, n) => (Math.abs(n - want) < Math.abs(best - want) ? n : best), SECTION_BARS[0]);
  const a = barStartMs(g, start), b = Math.min(dur, barStartMs(g, start + bars));
  return b - a < bar ? null : { start_ms: Math.round(a), end_ms: Math.round(b), bars, start_bar: start };
}
// A drag selects what was dragged over: both ends go to the nearest bar line, any length (chips keep phrase lengths).
function dragSel(aMs, bMs) {
  const t = state.current, g = effectiveGrid(t);
  if (!t || !g || !g.period_ms) return null;
  const bar = bpb(g) * g.period_ms, dur = (t.duration || 0) * 1000;
  const barAt = (ms) => Math.round((ms - barStartMs(g, 0)) / bar);
  const start = barAt(Math.min(aMs, bMs)), bars = Math.max(1, barAt(Math.max(aMs, bMs)) - start);
  const a = Math.max(0, barStartMs(g, start)), b = Math.min(dur, barStartMs(g, start + bars));
  return b - a < bar / 2 ? null : { start_ms: Math.round(a), end_ms: Math.round(b), bars, start_bar: start };
}
// Move the selection one bar earlier or later, keeping its length.
function nudgeSel(d) {
  const t = state.current, g = effectiveGrid(t), sel = state.sel;
  if (!sel || !g?.period_ms) return;
  const bar = bpb(g) * g.period_ms * d, dur = (t.duration || 0) * 1000;
  if (sel.start_ms + bar < 0 || sel.end_ms + bar > dur) return;
  setSel({ ...sel, start_ms: Math.round(sel.start_ms + bar), end_ms: Math.round(sel.end_ms + bar), start_bar: sel.start_bar != null ? sel.start_bar + d : sel.start_bar });
}
function setSel(sel) {
  state.sel = sel;
  if (!sel) state.loop = false;
  syncLoop();
  renderDetail();
}
// The engine loops the selection itself (seamless, at any tempo); the page's player loops it from timeupdate.
function syncLoop() { if (player.engine) player.setLoop(state.loop && state.sel ? state.sel : null); }
function toggleLoop() {
  if (!state.sel) return toast("Select a section first: drag on the waveform or click a chip");
  state.loop = !state.loop;
  if (state.loop && (player.currentTime * 1000 < state.sel.start_ms || player.currentTime * 1000 >= state.sel.end_ms)) player.currentTime = state.sel.start_ms / 1000;
  if (state.loop && player.paused) player.play().catch(() => {});
  syncLoop();
  renderDetail();
}
// Suggested sections: the analysed sections, plus runs of phrases with no singing (instrumental) or with the
// vocal up front (vocal), from the stem peaks when the track has stems.
function candidates(t) {
  const g = effectiveGrid(t), out = [];
  if (!g?.period_ms) return out;
  const snapTo = (a, b) => snapSel(a, b);
  for (const s of t.sections || []) {
    const sel = snapTo(s.start_ms, s.end_ms);
    if (sel && sel.bars >= 4) out.push({ ...sel, kind: s.kind, label: `${s.kind} ${sel.bars}` });
  }
  const pk = state.stemPeaks;
  if (pk?.vocals && pk?.drums) {
    const bar = bpb(g) * g.period_ms, cols = 150, n = pk.vocals.length;
    const mean = (arr, a, b) => { let s = 0, k = 0; for (let i = Math.max(0, Math.floor(a)); i < Math.min(n, Math.floor(b)); i++) { s += arr[i]; k++; } return k ? s / k : 0; };
    const phrases = [];
    for (let p = 0; barStartMs(g, p * 8) < (t.duration || 0) * 1000 - bar; p++) {
      const a = barStartMs(g, p * 8) / 1000 * cols, b = barStartMs(g, p * 8 + 8) / 1000 * cols;
      const v = mean(pk.vocals, a, b), d = mean(pk.drums, a, b), o = mean(pk.other, a, b) + mean(pk.bass, a, b);
      phrases.push({ p, v, d, o, instrumental: v < 0.08 && d + o > 0.15, vocal: v > 0.25 });
    }
    const runs = (key, name) => {
      const found = [];
      for (let i = 0; i < phrases.length;) {
        if (!phrases[i][key]) { i++; continue; }
        let j = i; while (j < phrases.length && phrases[j][key]) j++;
        const bars = Math.min(64, (j - i) * 8), sel = { start_ms: Math.round(barStartMs(g, i * 8)), end_ms: Math.round(Math.min((t.duration || 0) * 1000, barStartMs(g, i * 8 + bars))), bars, start_bar: i * 8 };
        if (bars >= 8) found.push({ ...sel, kind: name, label: `${name} ${bars}` });
        i = j;
      }
      return found.sort((x, y) => y.bars - x.bars).slice(0, 3);
    };
    out.push(...runs("instrumental", "Instrumental"));
    // The sung phrases ClubCraft found in the vocal stem (vocals.rs) beat the rough vocal runs from the peaks.
    const units = t.vocals?.units || [];
    if (units.length) out.push(...units.map((u) => ({ start_ms: u.start_ms, end_ms: u.end_ms, bars: u.bars, start_bar: u.bar, kind: u.role, label: `${u.role} ${u.bars}`, quality: u.quality })));
    else out.push(...runs("vocal", "Vocal"));
  }
  return out;
}
function sectionChips(t) {
  const saved = t.cues.filter((c) => !c.slot && c.end_ms > c.start_ms).sort((a, b) => a.start_ms - b.start_ms);
  const sections = new Set((t.sections || []).map((s) => s.kind));
  const cands = candidates(t).filter((c) => !sections.has(c.kind) && !saved.some((s) => Math.abs(s.start_ms - c.start_ms) < 500 && Math.abs(s.end_ms - c.end_ms) < 500))
    .sort((a, b) => a.start_ms - b.start_ms);
  if (!saved.length && !cands.length) return null;
  const isSel = (a, b) => state.sel && Math.abs(state.sel.start_ms - a) < 50 && Math.abs(state.sel.end_ms - b) < 50;
  return h("div", { class: "chips-row", role: "group", "aria-label": "Sections" },
    saved.map((c) => h("span", { class: "chip saved" + (isSel(c.start_ms, c.end_ms) ? " on" : "") },
      h("button", { class: "chip-main", title: `Saved loop ${fmtMs(c.start_ms)}–${fmtMs(c.end_ms)}. Click to select it`, onclick: () => setSel(snapSel(c.start_ms, c.end_ms) || { start_ms: c.start_ms, end_ms: c.end_ms, bars: 0 }) },
        icon("repeat", "ic sm"), c.label || "Loop"),
      h("button", { class: "chip-x", "aria-label": `Delete loop ${c.label || ""}`, title: "Delete this loop", onclick: () => removeMemory(c).catch(fail) }, icon("x", "ic sm")))),
    cands.length ? h("button", { class: "chip", "aria-haspopup": "menu", title: "Sung and instrumental parts found in the stems. Pick one to select it, then put it on a pad",
      onclick: (e) => openMenu(e.currentTarget, [{ head: "Found in the stems" },
        ...cands.map((c) => ({ label: `${c.kind} · ${c.bars} bars`, hint: fmtMs(c.start_ms), checked: isSel(c.start_ms, c.end_ms),
          title: c.quality != null ? `Sung phrase, quality ${Math.round(c.quality * 100)} %` : null, run: () => { player.currentTime = c.start_ms / 1000; setSel(c); } }))]) },
      icon("deck", "ic sm"), `Vocal and instrumental parts (${cands.length})`) : null);
}
// Saved at once, without a name dialog: the toast has Undo, and Edit cues names it.
async function saveLoop() {
  const s = state.sel;
  if (!s) return;
  const cues = state.current.cues.map((c) => ({ ...c }));
  cues.push({ slot: 0, start_ms: s.start_ms, end_ms: s.end_ms, label: null, auto: 0 });
  state.sel = null; state.loop = false; syncLoop();
  putCues(cues, `${s.bars}-bar loop saved`).catch(fail);
}
// What belongs to the waveform sits on it: the time signature in its top left corner (a click offers the others) and
// the zoom in its bottom right. Both are rebuilt with the open track, and again when the waveform itself is rebuilt.
function waveOverlays() {
  const t = state.current;
  waveStack.querySelectorAll(".wave-ov").forEach((e) => e.remove());
  if (!t) return;
  if (t.grid) {
    const own = wasEdited(t, "beats_per_bar"), n = bpb(t.grid);
    waveStack.append(h("button", { class: "wave-ov wave-sig" + (own ? " edited" : ""), "aria-label": `Time signature ${n}/4`,
      title: own ? `${n}/4, set by you. Click to change it or go back to the analysis` : `${n}/4 from the analysis. Click to change it if the bars are counted wrong`,
      onclick: (e) => openMenu(e.currentTarget, [{ head: "Beats in a bar" },
        { label: "As analysed", checked: !own, run: () => saveField("beats_per_bar", null) },
        ...[3, 4, 6].map((k) => ({ label: `${k}/4`, checked: own && n === k, run: () => saveField("beats_per_bar", k) }))]) }, `${n}/4`));
  }
  waveStack.append(h("span", { class: "wave-ov wave-time", id: "waveTime", "aria-hidden": "true" }, waveTimeText()));
  waveStack.append(h("span", { class: "wave-ov wave-zoom", role: "group", "aria-label": "Waveform zoom" },
    h("button", { "aria-label": "Zoom out", title: "Zoom out", onclick: () => zoomWave(0.5) }, "−"),
    h("button", { "aria-label": "Zoom in", title: "Zoom in", onclick: () => zoomWave(2) }, "+")));
}
// Right-click on a pad: what can be done with that cue. A cue is a point or a loop; the menu turns one into the other.
function cueMenu(at, cue) {
  const g = effectiveGrid(state.current), bar = g?.period_ms ? bpb(g) * g.period_ms : 0, loop = cue.end_ms != null;
  const change = (patch, message) => putCues(state.current.cues.map((c) => (c === cue ? { ...c, ...patch } : { ...c })), message).catch(fail);
  const len = loop ? cue.end_ms - cue.start_ms : 0, dur = (state.current.duration || 0) * 1000;
  openMenu(at, [
    { head: `${loop ? "Loop" : "Hot cue"} ${PAD[cue.slot - 1]} · ${fmtMs(cue.start_ms)}${loop ? ` · ${loopBars(cue)} bars` : ""}` },
    { icon: "pencil", label: cue.label ? `Rename “${cue.label}”` : "Name it", run: () => renameCue(cue) },
    ...(loop ? [
      { icon: "repeat", label: "Half as long", disabled: !bar || len < bar / 2, run: () => change({ end_ms: Math.round(cue.start_ms + len / 2) }, "Loop halved") },
      { icon: "repeat", label: "Twice as long", disabled: cue.start_ms + len * 2 > dur, run: () => change({ end_ms: Math.round(cue.start_ms + len * 2) }, "Loop doubled") },
      { label: "Keep the start only", title: "A hot cue at the loop's start, without the loop", run: () => change({ end_ms: null }, "Loop removed, cue kept") },
    ] : bar ? [4, 8, 16].map((n) => ({ icon: "repeat", label: `Loop ${n} bars from here`, disabled: cue.start_ms + n * bar > dur,
                                       run: () => change({ end_ms: Math.round(cue.start_ms + n * bar) }, `${n}-bar loop on ${PAD[cue.slot - 1]}`) })) : []),
    "-",
    { icon: "x", label: "Clear", danger: true, run: () => setCue(cue.slot, null).catch(fail) }]);
}
// Lock or unlock tracks (the server refuses changes to a locked track's grid, cues and mix points).
async function setLock(ids, on) {
  try {
    for (const id of ids) await api(`/api/tracks/${id}`, { method: "PATCH", body: { locked: on ? 1 : 0 } });
    toast(ids.length > 1 ? `${ids.length} tracks ${on ? "locked" : "unlocked"}` : on ? "Locked" : "Unlocked");
    await loadTracks();
    if (state.current && ids.includes(state.current.id)) await openTrack(state.current.id);
  } catch (e) { fail(e); }
}
// The previous or next track of the list, in the open view (keys , and .): prepare one track after the other.
function stepTrack(by) {
  const i = state.view.findIndex((x) => x.id === state.current?.id), next = state.view[i + by];
  if (i < 0 || !next) return toast(by < 0 ? "This is the first track of the list" : "This is the last track of the list");
  openFocus(next.id);
}
// How many bars a saved loop spans on the track's grid.
function loopBars(cue) {
  const g = effectiveGrid(state.current);
  return g?.period_ms ? Math.max(1, Math.round((cue.end_ms - cue.start_ms) / (bpb(g) * g.period_ms))) : "—";
}
// A pad, clicked or pressed (1-8). With a section selected: the selection goes on the pad as a loop. Otherwise a set
// pad jumps there (a loop is also selected, to hear or change it) and an empty one takes a cue at the playhead.
function padPress(slot) {
  const cue = state.current.cues.find((c) => c.slot === slot), s = state.sel;
  if (s) {
    state.sel = null; state.loop = false; syncLoop();
    return setCue(slot, s.start_ms, s.end_ms).catch(fail);
  }
  if (!cue) return setCue(slot, player.currentTime * 1000).catch(fail);
  player.currentTime = cue.start_ms / 1000;
  if (cue.end_ms != null) setSel({ start_ms: cue.start_ms, end_ms: cue.end_ms, bars: loopBars(cue) });
}
function stemsForSel() {
  const s = state.sel, t = state.current;
  if (!s || !t) return;
  api("/api/stems", { body: { ids: [t.id], range_ms: [s.start_ms, s.end_ms] } })
    .then(() => { toast(`Making stems for ${fmtMs(s.start_ms)}–${fmtMs(s.end_ms)}`); pollJobs(); loadTracks(); openTrack(t.id); }).catch(fail);
}
// Mix points: saved per track (NULL = the analysed point), beat-snapped like a cue, one undo.
const MIX = [["mix_in_ms", "IN"], ["mix_out_ms", "OUT"]];
async function setMixPoints(fields) {
  const t = state.current;
  if (!t) return;
  try {
    const r = await api(`/api/tracks/${t.id}`, { method: "PATCH", body: fields });
    const what = Object.entries(fields).map(([k, v]) => `${k === "mix_in_ms" ? "Mix in" : "Mix out"} ${v == null ? "analysed" : "at " + fmtMs(v)}`).join(", ");
    toast(what, r.undo);
    await openTrack(t.id);
  } catch (e) { fail(e); syncMarkers(); }   // a refused move (locked track): the flag goes back
}
// Cue names live in DKPRP (the pads, the waveform) and go to the deck as hints in POCKETDECK/analysis; the rekordbox files
// have no field for them.
async function renameCue(cue) {
  const name = await ask(cue.slot ? `Name for hot cue ${PAD[cue.slot - 1]}` : "Name for this memory cue", cue.label || "", "Save");
  if (name == null) return;
  const cues = state.current.cues.map((c) => ({ ...c, label: c.slot === cue.slot && c.start_ms === cue.start_ms ? (name || null) : c.label }));
  putCues(cues, name ? `Cue named “${name}”` : "Cue name cleared").catch(fail);
}
// `endMs`: the pad holds a loop (a selection, already on bar lines, so it is not snapped again).
function setCue(slot, ms, endMs) {
  const cues = state.current.cues.filter((c) => c.slot !== slot).map((c) => ({ ...c }));
  if (ms != null && endMs != null) cues.push({ slot, start_ms: Math.round(ms), end_ms: Math.round(endMs), label: null, auto: 0 });
  else if (ms != null) cues.push({ slot, start_ms: Math.round(snapToBeat(ms)), label: null, auto: 0 });
  return putCues(cues, ms == null ? `Cleared ${PAD[slot - 1]}` : endMs != null ? `Loop on ${PAD[slot - 1]}` : `Hot cue ${PAD[slot - 1]} set`);
}
function addMemory(ms) {
  const cues = state.current.cues.map((c) => ({ ...c }));
  cues.push({ slot: 0, start_ms: Math.round(snapToBeat(ms)), label: null, auto: 0 });
  return putCues(cues, `Memory cue added at ${fmtMs(snapToBeat(ms))}`);
}
function removeMemory(cue) {
  return putCues(state.current.cues.filter((c) => c !== cue).map((c) => ({ ...c })), "Memory cue deleted");
}
function snapToBeat(ms) {
  const g = effectiveGrid(state.current);
  if (!g) return ms;
  const n = Math.round((ms - g.first_beat_ms) / g.period_ms);
  const snapped = g.first_beat_ms + n * g.period_ms;
  return Math.abs(snapped - ms) < g.period_ms / 4 ? snapped : ms;
}
// ── Beat grid nudge ──────────────────────────────────────────────────────────
// The saved nudge (grid_offset_ms, downbeat_shift) is already in t.grid from the server. While
// the user is nudging, the change shows at once and is saved 0.6 s after the last step, as one
// edit with one undo. The export writes the same grid to the card.
function shiftGrid(g, dOff, dShift) {
  if (!g || !g.period_ms || (!dOff && !dShift)) return g;
  const moved = g.first_beat_ms + dOff, k = Math.floor(moved / g.period_ms);
  const n = bpb(g);
  return { ...g, first_beat_ms: moved - k * g.period_ms, downbeat_index: (((g.downbeat_index + k + dShift) % n) + n) % n };
}
function effectiveGrid(t) {
  const p = state.gridPending;
  if (!t?.grid || !p || p.id !== t.id) return t?.grid;
  return shiftGrid(t.grid, p.off - (t.grid_offset_ms || 0), p.shift - (t.downbeat_shift || 0));
}
const gridNow = (t) => (state.gridPending?.id === t.id ? state.gridPending : { off: t.grid_offset_ms || 0, shift: t.downbeat_shift || 0 });
const fmtNudge = (n) => `${n.off > 0 ? "+" : n.off < 0 ? "−" : "±"}${Math.abs(n.off).toFixed(1)} ms` + (n.shift ? ` · downbeat +${n.shift}` : "");
function gridNudge(dMs, dBeat = 0) {
  const t = state.current;
  if (!t?.grid) return toast("Analyse the track first: there's no beat grid to nudge", null, true);
  const p = state.gridPending?.id === t.id ? state.gridPending : (state.gridPending = { id: t.id, ...gridNow(t) });
  p.off = Math.max(-1000, Math.min(1000, Math.round((p.off + dMs) * 10) / 10));
  const n = bpb(t.grid);
  p.shift = (((p.shift + dBeat) % n) + n) % n;
  syncMarkers();
  const r = $("#gridReadout"); if (r) r.textContent = fmtNudge(p);
  clearTimeout(state.gridT); state.gridT = setTimeout(() => saveGrid().catch(fail), 600);
}
// Half / double tempo and bar line +1 (the server's grid.rs): one press, one undo step in the grid's own history.
async function gridFix(fix) {
  const t = state.current;
  if (!t?.grid) return toast("Analyse the track first: there's no beat grid to fix", null, true);
  try {
    if (state.gridPending) await saveGrid();
    const r = await api(`/api/tracks/${t.id}/grid`, { body: { fix } });
    toast(fix === "bar" ? "Bar line one beat later" : fix === "other_bar" ? "The other bar line" : fix === "double" ? "Tempo doubled" : "Tempo halved", r.undo);
    await openTrack(t.id);
    loadTracks();
  } catch (e) { fail(e); }
}
function gridReset() {
  const t = state.current;
  if (!t) return;
  const n = gridNow(t);
  gridNudge(-n.off, -n.shift);
}
async function saveGrid() {
  clearTimeout(state.gridT);
  const p = state.gridPending;
  if (!p) return;
  state.gridPending = null;
  const r = await api(`/api/tracks/${p.id}`, { method: "PATCH", body: { grid_offset_ms: p.off, downbeat_shift: p.shift } });
  toast(`Beat grid ${fmtNudge(p)}`, r.undo);
  if (state.current?.id === p.id) await openTrack(p.id);   // fetch the grid as saved (and exported)
}
// Key shift: semitones (−12..+12) the deck shifts the track by while it plays it. Saved per track, written to the
// drive in POCKETDECK/analysis (docs/DECK_KEY_SHIFT.md); the audio file is not changed. The player here plays the
// track shifted the same way, so the shift can be judged by ear before exporting.
const fmtShift = (n) => `${n > 0 ? "+" : n < 0 ? "−" : "±"}${Math.abs(n)}`;
const keyShiftNow = (t) => (state.keyPending?.id === t.id ? state.keyPending.n : t.key_shift || 0);
function keyShiftBy(d) {
  const t = state.current;
  if (!t) return;
  const n = Math.max(-12, Math.min(12, keyShiftNow(t) + d));
  state.keyPending = { id: t.id, n };
  if (typeof setDeckShift === "function") setDeckShift(n);   // hear it at once
  clearTimeout(state.keyT); state.keyT = setTimeout(() => saveKeyShift().catch(fail), 600);   // one saved edit per burst of clicks
}
async function saveKeyShift() {
  clearTimeout(state.keyT);
  const p = state.keyPending;
  if (!p) return;
  const r = await api(`/api/tracks/${p.id}`, { method: "PATCH", body: { key_shift: p.n } });
  state.keyPending = null;
  toast(`Key shift ${fmtShift(p.n)}`, r.undo);
  loadTracks();
  if (state.current?.id === p.id) await openTrack(p.id);   // the shifted key as the server worked it out
}
function togglePlay() { player.paused ? player.play().catch(() => {}) : player.pause(); }
function soloStem(name) {
  const t = state.current;
  state.stemSolo = name;
  player.solo(t.id, name);
  const focused = document.activeElement === waveStack;
  renderDetail();
  markActiveLane();
  if (focused) waveStack.focus({ preventScroll: true });
}
function setPlayIcon() {
  const b = $("#playBtn");
  b.querySelector("use").setAttribute("href", player.paused ? "#i-play" : "#i-pause");
  b.setAttribute("aria-label", player.paused ? "Play (Space)" : "Pause (Space)");
}
player.addEventListener("play", setPlayIcon);
player.addEventListener("pause", setPlayIcon);
player.addEventListener("timeupdate", () => {
  if (!state.current) return;
  if (!player.engine && state.loop && state.sel && player.currentTime * 1000 >= state.sel.end_ms - 30) player.currentTime = state.sel.start_ms / 1000;
  $("#timeLabel").textContent = fmtTime(player.currentTime);
  const wt = $("#waveTime"); if (wt) wt.textContent = waveTimeText();
  if (!state.seeking) $("#seek").value = player.currentTime;
});

// ── Waveforms ────────────────────────────────────────────────────────────────
// wavesurfer.js (ui/vendor/wavesurfer, BSD-3-Clause) scrolls the detail view and the overview
// (Minimap plugin) and follows the shared <audio> player; beat grid and cues are Regions markers.
// The look follows the DECK001 waveform settings: a colour theme and a style, the same names
// and colours as the deck ("DECK001 Waveform Themes"), so a track looks the same on both.
const WAVE_THEMES = {
  coral_teal: { name: "Coral / Teal", solid: "#f0574c", frequency: ["#19b5bd", "#f0574c", "#fff4ef"], rainbow: ["#f0574c", "#19b5bd", "#ffffff"] },
  graphite:   { name: "Graphite",     solid: "#c9c6c0", frequency: ["#4a4845", "#8f8b85", "#f4f1ea"], rainbow: ["#6b6864", "#b4b0a9", "#ffffff"] },
  valve:      { name: "Valve",        solid: "#e8a33d", frequency: ["#a8452a", "#d9762b", "#f6d58e"], rainbow: ["#b4432a", "#f0a03a", "#fbeac0"] },
};
// Contour styles draw separate bars, the others one column per pixel. Band palettes are
// [bass, mids, highs]; "Contour · frequency" uses the rainbow colours, as on the deck.
const WAVE_STYLES = {
  contour_solid:     { name: "Contour · solid",     bars: true,  palette: "solid" },
  contour_frequency: { name: "Contour · frequency", bars: true,  palette: "rainbow" },
  frequency:         { name: "Frequency",           bars: false, palette: "frequency" },
  rainbow:           { name: "Rainbow",             bars: false, palette: "rainbow" },
  // App-only looks (not on the deck): popular waveform designs, drawn from the same column data.
  // Their colour is the chosen theme's solid colour, so they follow the waveform theme like the others.
  soundcloud:        { name: "SoundCloud · tall rounded bars", bars: false, mode: "soundcloud" },
  rekordbox:         { name: "Rekordbox · thin bars",          bars: false, mode: "rekordbox" },
  alternating:       { name: "Alternating · round-capped lines", bars: false, mode: "alternating" },
  squiggle:          { name: "Squiggle · zigzag with round caps", bars: false, mode: "squiggle" },
};
let waveTheme = "coral_teal", waveStyle = "contour_frequency";
try {
  if (WAVE_THEMES[localStorage.getItem("waveTheme")]) waveTheme = localStorage.getItem("waveTheme");
  if (WAVE_STYLES[localStorage.getItem("waveStyle")]) waveStyle = localStorage.getItem("waveStyle");
} catch {}
function wavePalette() {
  const th = WAVE_THEMES[waveTheme], st = WAVE_STYLES[waveStyle];
  if (st.mode) return { bars: false, mode: st.mode, colour: th.solid, solid: th.solid, bands: th.rainbow };   // app-only looks: one theme colour
  return { bars: st.bars, mode: null, solid: st.palette === "solid" ? th.solid : null, bands: st.palette === "solid" ? null : th[st.palette] };
}
// Stem rows: each stem in its own colour (the DECK001 cue colours), in the chosen style.
const STEM_ORDER = ["drums", "bass", "other", "vocals"];
const STEM_LABEL = { drums: "DRUMS", bass: "BASS", other: "MELODY", vocals: "VOCALS" };
const STEM_COLORS = { drums: CUE_COLORS[1], bass: CUE_COLORS[2], other: CUE_COLORS[5], vocals: CUE_COLORS[6] };

function cssVar(n) { return cssCache[n] ??= getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
const waveStack = h("div", { class: "wstack", tabindex: "0", role: "group",
  "aria-label": "Waveforms. Up and Down choose the full mix or a stem to listen to, Left and Right move the playhead (Shift: 10 s, Alt: a beat, Ctrl: a bar), Page Up and Page Down jump between cues, I and O set the mix in and out points, double-click sets the next hot cue." });
const fmtClock = (s) => { s = Math.max(0, s || 0); return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`; };
function waveTimeText() { const t = state.current; return t ? `${fmtClock(player.currentTime)} / ${fmtClock(t.duration)}` : ""; }
const waveBox = h("div", { class: "waves", id: "waves" });
const overviewBox = h("div", { class: "waves overview" });
const withAlpha = (hex, a) => { const m = hex.match(/^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i); return m ? `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${a})` : hex; };

// PWV5 (150 columns per second: height plus a 3-bit bass/mid/high mix) as three bands.
function wavePeaks(w) {
  const n = w.detail.length / 2, lo = new Float32Array(n), md = new Float32Array(n), hi = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = (w.detail[i * 2] << 8) | w.detail[i * 2 + 1];
    // Bits: bass 13-15, mids 10-12, highs 7-9 (each 0-7, the loudest band is 7), height 2-6.
    const r = (v >> 13) & 7, g = (v >> 10) & 7, b = (v >> 7) & 7, ht = ((v >> 2) & 31) / 31;
    lo[i] = (ht * r) / 7; md[i] = (ht * g) / 7; hi[i] = (ht * b) / 7;
  }
  return [lo, md, hi];
}

// Draw `bands` (one array per band, 0-1) into a canvas. In each column or bar the tallest band
// is drawn first and the smallest last, so all bands stay visible (the deck draws the same way).
// WaveSurfer passes a custom renderer at most two channels, so it gets one channel of column
// positions (index / (N-1); WaveSurfer keeps peaks in 0-1) and the bands are looked up by index.
// That keeps WaveSurfer's slicing for scrolling, zoom and the minimap.
function drawWave(idx, ctx, bands, pal) {
  const W = ctx.canvas.width, H = ctx.canvas.height, c = H / 2, n = idx?.length || 0;
  if (!n || !W || !bands?.[0]?.length) return;
  if (pal.mode) return drawVariant(idx, ctx, bands, pal);
  const last = bands[0].length - 1, dpr = Math.max(1, Math.round(devicePixelRatio || 1));
  const pitch = pal.bars ? 5 * dpr : 1, bw = pal.bars ? 3 * dpr : 1, scale = pal.bars ? 0.9 : 1;
  const k = bands.length, colors = pal.solid ? [pal.solid] : pal.bands;
  const paths = Array.from({ length: k }, () => Array.from({ length: k }, () => new Path2D()));
  const v = new Float32Array(k);
  for (let x = 0; x < W; x += pitch) {
    const a = Math.floor((x * n) / W), b = Math.max(a + 1, Math.floor((Math.min(W, x + pitch) * n) / W));
    v.fill(0);
    for (let j = a; j < b && j < n; j++) { const i = Math.round(idx[j] * last); for (let q = 0; q < k; q++) if (bands[q][i] > v[q]) v[q] = bands[q][i]; }
    if (pal.solid) {
      const hh = Math.max(...v) * c * scale;
      if (hh > 0.5) paths[0][0].rect(x, c - hh, bw, hh * 2);
      continue;
    }
    const order = [...Array(k).keys()].sort((p, q) => v[q] - v[p]);
    order.forEach((band, rank) => { const hh = v[band] * c * scale; if (hh > 0.5) paths[rank][band].rect(x, c - hh, bw, hh * 2); });
  }
  if (pal.solid) { ctx.fillStyle = pal.solid; ctx.fill(paths[0][0]); return; }
  for (let rank = 0; rank < k; rank++) for (let band = 0; band < k; band++) { ctx.fillStyle = colors[band]; ctx.fill(paths[rank][band]); }
}

// The app-only looks ("soundcloud", "rekordbox", "alternating", "squiggle"). Same input as drawWave: `bands` is [bass, mids, highs],
// each 0-1 per waveform column. Each canvas column takes the loudest value of every band in its span; the
// level is the loudest of the three, and each look draws bars from that level in its own shape and colour.
function roundedBar(p, x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  p.moveTo(x + r, y); p.lineTo(x + w - r, y); p.arcTo(x + w, y, x + w, y + r, r);
  p.lineTo(x + w, y + h - r); p.arcTo(x + w, y + h, x + w - r, y + h, r);
  p.lineTo(x + r, y + h); p.arcTo(x, y + h, x, y + h - r, r);
  p.lineTo(x, y + r); p.arcTo(x, y, x + r, y, r); p.closePath();
}
function drawVariant(idx, ctx, bands, pal) {
  const W = ctx.canvas.width, H = ctx.canvas.height, c = H / 2, n = idx.length;
  const dpr = Math.max(1, Math.round(devicePixelRatio || 1));
  const last = bands[0].length - 1, k = bands.length, mode = pal.mode;
  // Bar width and pitch in CSS pixels: SoundCloud 2 + 1 gap, Uniform 4 + 2, Rekordbox 1 + 1 gap.
  const barW = (mode === "soundcloud" ? 2 : mode === "alternating" ? 2 : 1) * dpr;
  const pitch = (mode === "soundcloud" ? 3 : mode === "alternating" ? 4 : mode === "squiggle" ? 1 : 2) * dpr;
  const cols = [];
  for (let x = 0; x < W; x += pitch) {
    const a = Math.floor((x * n) / W), b = Math.max(a + 1, Math.floor((Math.min(W, x + pitch) * n) / W));
    let lv = 0;
    for (let j = a; j < b && j < n; j++) {
      const i = Math.round(idx[j] * last);
      for (let q = 0; q < k; q++) if (bands[q][i] > lv) lv = bands[q][i];
    }
    cols.push({ x, lv });
  }
  const sm = cols.map((col, i) => {
    const l = cols[Math.max(0, i - 1)].lv, r = cols[Math.min(cols.length - 1, i + 1)].lv;
    return (l + 2 * col.lv + r) / 4;
  });
  cols.forEach((col, i) => { col.lv = sm[i]; });
  const p = new Path2D();
  if (mode === "soundcloud") {
    // Rounded bars, mirrored about the centre line, height from the level.
    const reach = H * 0.46;
    for (const { x, lv } of cols) {
      const h = Math.max(lv * reach, 1.5 * dpr);
      roundedBar(p, x, c - h, barW, h * 2, barW / 2);   // fully rounded caps
    }
  } else if (mode === "rekordbox") {
    // Thin flat bars, full height, rising from the bottom edge.
    for (const { x, lv } of cols) {
      const h = Math.max(lv * H * 0.92, 1 * dpr);
      p.rect(x, H - h, barW, h);
    }
  }
  if (mode === "squiggle") {
    // The wavesurfer.js "custom render" example: pairs of bars 10 px apart, one down and one up, each ending in a
    // semicircular cap, so the stroke reads as a squiggle. Each bar's length is the column level at that x.
    const st = 10 * dpr, r = st / 2, reach = H * 0.46, p = new Path2D();
    const at = (x) => cols[Math.min(cols.length - 1, Math.floor(x / dpr))].lv;
    for (let x = 0; x + 2 * st <= W; x += 2 * st) {
      for (const [xx, dir] of [[x, 1], [x + st, -1]]) {
        const y = dir * Math.max(at(xx) * reach, 0.5 * dpr);
        p.moveTo(xx, c); p.lineTo(xx, c + y);
        p.arc(xx + r, c + y, r, Math.PI, 0, dir > 0);
        p.lineTo(xx + st, c);
      }
    }
    ctx.strokeStyle = pal.colour; ctx.lineWidth = 1.5 * dpr;
    ctx.stroke(p);
    return;
  }
  if (mode === "alternating") {
    // Lines from the centre line, alternating up and down, each with a round cap (the article's style).
    const q = new Path2D(), reach = H * 0.46;
    cols.forEach(({ x, lv }, i) => {
      const dir = i % 2 ? 1 : -1, len = Math.max(lv * reach, 1 * dpr);
      q.moveTo(x, c); q.lineTo(x, c + dir * len);
    });
    ctx.strokeStyle = pal.colour; ctx.lineWidth = barW; ctx.lineCap = "round";
    ctx.stroke(q);
    return;
  }
  ctx.fillStyle = pal.colour;
  ctx.fill(p);
}

function destroyWaves() {
  state.ws?.destroy(); (state.stemWs || []).forEach((w) => w.destroy());
  state.ws = null; state.stemWs = []; state.regions = null; state.stemRegions = [];
}
// Which lane is the one you listen to: the full mix, or a stem (the same as the "Listen to" buttons).
const waveLanes = () => [null, ...STEM_ORDER.filter((s) => state.stemPeaks?.[s])];
function markActiveLane() {
  const act = state.stemSolo || "full";
  $$(".wlabel", waveStack).forEach((l) => { const on = (l.dataset.lane || "") === act; l.classList.toggle("active", on); l.setAttribute("aria-current", String(on)); l.nextElementSibling?.classList.toggle("active", on); });
}
// Double-click a waveform: the next free hot cue goes there (snapped to the beat grid like every cue).
function nextHotCueAt(seconds) {
  const t = state.current;
  const slot = [1, 2, 3, 4, 5, 6, 7, 8].find((s) => !t.cues.some((c) => c.slot === s));
  if (!slot) return toast("All eight hot cues are in use. Clear one first.", null, true);
  setCue(slot, seconds * 1000).catch(fail);
}
// Keys in the waveforms: Up/Down choose the lane you listen to; Left/Right move the playhead (1 s, Shift 10 s, Alt one beat,
// Ctrl one bar); Page Up / Page Down jump to the previous / next cue.
waveStack.addEventListener("keydown", (e) => {
  const t = state.current;
  if (!t || e.target !== waveStack || ["Tab"].includes(e.key)) return;
  const lanes = waveLanes(), i = Math.max(0, lanes.indexOf(state.stemSolo ?? null));
  const go = (ms) => { player.currentTime = Math.max(0, Math.min(t.duration || 0, ms / 1000)); };
  const beat = effectiveGrid(t)?.period_ms || 500, now = player.currentTime * 1000;
  if (e.key === "ArrowUp" || e.key === "ArrowDown") {
    e.preventDefault();
    const n = Math.max(0, Math.min(lanes.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)));
    if (n !== i) soloStem(lanes[n]);
  } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    const step = e.ctrlKey || e.metaKey ? beat * 4 : e.altKey ? beat : e.shiftKey ? 10000 : 1000;
    go(now + (e.key === "ArrowRight" ? step : -step));
  } else if (e.key === "PageUp" || e.key === "PageDown") {
    e.preventDefault();
    const at = t.cues.map((c) => c.start_ms).sort((a, b) => a - b);
    const target = e.key === "PageDown" ? at.find((ms) => ms > now + 50) : [...at].reverse().find((ms) => ms < now - 500);
    if (target != null) go(target); else toast(e.key === "PageDown" ? "No later cue" : "No earlier cue");
  }
});
const hoverPlugin = () => WaveSurfer.Hover.create({ lineColor: "rgba(242,242,242,.7)", lineWidth: 1, labelBackground: "rgba(0,0,0,.78)", labelColor: "#fff", labelSize: 11,
  formatTimeCallback: fmtClock });
function buildWaves() {
  destroyWaves();
  const t = state.current, w = state.wave, pal = wavePalette();
  fill(waveStack, h("span", { class: "wlabel", "data-lane": "full", style: `color:${pal.solid || pal.bands[0]}`, title: "Full mix (click to listen to it)", onclick: () => soloStem(null) }, h("i")), waveBox);
  if (!w) { waveBox.replaceChildren(h("div", { class: "wave-empty" }, t?.analysed_at ? "Loading waveform…" : "Waveform appears after analysis")); return; }
  waveBox.replaceChildren(); overviewBox.replaceChildren();
  state.bands = wavePeaks(w);
  const positions = (n) => Float32Array.from({ length: n }, (_, i) => i / Math.max(1, n - 1));
  // The played part is dimmed, like the deck (the progress layer is the drawing filled in 50 % black).
  const base = (renderFunction, height) => ({ media: player, duration: w.duration, renderFunction, waveColor: "#888888", progressColor: "rgba(0,0,0,0.5)",
    height, minPxPerSec: state.zoom, autoScroll: true, autoCenter: true, hideScrollbar: true, dragToSeek: true, normalize: false,
    cursorColor: PLAYHEAD, cursorWidth: 2 });
  const full = (ch, ctx) => drawWave(ch[0], ctx, state.bands, pal);
  state.regions = WaveSurfer.Regions.create();
  state.stemRegions = [];
  const clockLabel = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  // The full mix takes the height the stack has left after the stem lanes and the overview (120-320 px).
  const stemLanes = STEM_ORDER.filter((n) => state.stemPeaks?.[n]).length;
  const fullH = Math.max(120, Math.min(320, (waveStack.clientHeight || 0) - 20 - stemLanes * 47 - 29 - 18 - 4));
  state.ws = WaveSurfer.create({ container: waveBox, peaks: [positions(state.bands[0].length)], ...base(full, fullH), dragToSeek: false,
    plugins: [state.regions, hoverPlugin(), WaveSurfer.Timeline.create({ height: 18, formatTimeCallback: clockLabel, secondaryLabelOpacity: 0.35,
      style: { fontSize: "10px", color: "#b6b6bb", fontFamily: "inherit" } }), WaveSurfer.Minimap.create({ container: overviewBox, height: 26, renderFunction: full, waveColor: "#888888", progressColor: "rgba(0,0,0,0.5)",
      dragToSeek: true, cursorColor: PLAYHEAD, overlayColor: "rgba(255,255,255,.12)" })] });
  state.ws.on("ready", syncMarkers);
  // The OSC lanes follow the waveform's scroll and zoom.
  for (const ev of ["ready", "scroll", "zoom", "redraw"]) state.ws.on(ev, () => drawOsc());
  state.ws.on("dblclick", (rx) => nextHotCueAt(rx * w.duration));
  // Drag on the full mix selects that section, its ends on bar lines (a click still seeks).
  state.ws.once("ready", () => state.regions.enableDragSelection({ color: withAlpha(cssVar("--accent") || "#f0574c", 0.22), drag: false, resize: false }));
  state.regions.on("region-created", (r) => { if (r.id.startsWith("x-")) return; const sel = dragSel(r.start * 1000, r.end * 1000); r.remove(); if (sel) setSel(sel); });
  waveBox.append(h("span", { class: "lane-tip" }, "FULL MIX"));
  waveOverlays();
  const overviewRow = () => { waveStack.append(h("span", { class: "wlabel", style: "color:#8a8a90", title: "Overview" }, h("i")), overviewBox); overviewBox.append(h("span", { class: "lane-tip" }, "OVERVIEW")); markActiveLane(); };
  if (!state.stemPeaks) return overviewRow();
  for (const name of STEM_ORDER) {
    const peaks = state.stemPeaks[name];
    if (!peaks) continue;
    const box = h("div", { class: "waves" });
    const label = h("span", { class: "wlabel", "data-lane": name, style: `color:${STEM_COLORS[name]}`, title: `${STEM_LABEL[name][0]}${STEM_LABEL[name].slice(1).toLowerCase()} (click to listen to it alone)`, onclick: () => soloStem(name) }, h("i"));
    waveStack.append(label, box);
    // Stem lanes take the look too: the stem's own colour (the cue colours) in the chosen shape.
    const sp = { bars: pal.bars, solid: STEM_COLORS[name], mode: pal.mode, colour: STEM_COLORS[name] };
    const reg = WaveSurfer.Regions.create();
    state.stemRegions.push(reg);
    const sws = WaveSurfer.create({ container: box, peaks: [positions(peaks.length)], ...base((ch, ctx) => drawWave(ch[0], ctx, [peaks], sp), 44), plugins: [reg, hoverPlugin()] });
    sws.on("dblclick", (rx) => nextHotCueAt(rx * w.duration));
    sws.on("ready", syncMarkers);
    box.append(h("span", { class: "lane-tip" }, STEM_LABEL[name]));
    state.stemWs.push(sws);
  }
  overviewRow();
}
function zoomWave(f) {
  state.zoom = Math.max(25, Math.min(800, state.zoom * f));
  for (const w of [state.ws, ...(state.stemWs || [])]) { try { w?.zoom(state.zoom); } catch {} }
}

// Beat grid (faint beats, solid downbeats, bar numbers every 8 bars), then hot cues (A-H) and
// memory cues (M). The waveform panel is always dark, so the lines are light.
let markSeq = 0;
// Markers and spans never take the pointer: a drag that starts on a cue line still selects a section.
const mark = (reg, opts) => { const r = reg.addRegion({ id: `x-${++markSeq}`, ...opts }); if (r.element) r.element.style.pointerEvents = "none"; return r; };
function syncMarkers() {
  const t = state.current, g = effectiveGrid(t), reg = state.regions;
  if (!reg || !state.wave) return;
  reg.clearRegions();
  // The stem lanes carry the hot and memory cues and the downbeats, so a cue can be placed by what you see in a stem.
  for (const sr of state.stemRegions || []) {
    sr.clearRegions();
    if (g && g.period_ms > 0 && (g.duration_ms - g.first_beat_ms) / g.period_ms < 3000) {
      const beats = Math.floor((g.duration_ms - g.first_beat_ms) / g.period_ms) + 1;
      for (let k = 0; k < beats; k++) if (((k - g.downbeat_index) % bpb(g) + bpb(g)) % bpb(g) === 0) mark(sr, { start: (g.first_beat_ms + k * g.period_ms) / 1000, color: "rgba(242,242,242,0.28)", drag: false, resize: false });
    }
    for (const c of t.cues) mark(sr, { start: c.start_ms / 1000, color: c.slot ? CUE_COLORS[c.slot - 1] : "#f2f2f2", drag: false, resize: false });
    for (const [k] of MIX) if (t[k] != null) mark(sr, { start: t[k] / 1000, color: "rgba(242,242,242,0.6)", drag: false, resize: false });
  }
  // The selected section and the saved loops: translucent spans on every lane.
  const spans = [...t.cues.filter((c) => c.end_ms > c.start_ms).map((c) => ({ a: c.start_ms, b: c.end_ms,
                    color: c.slot ? withAlpha(CUE_COLORS[c.slot - 1], 0.16) : "rgba(242,242,242,0.10)", label: c.slot ? "" : c.label || "Loop" })),
                 ...(state.sel ? [{ a: state.sel.start_ms, b: state.sel.end_ms, color: withAlpha(cssVar("--accent") || "#f0574c", 0.22), label: `${state.sel.bars} bars` }] : [])];
  const spanLabel = (s) => h("span", { style: `display:inline-block;font:600 10px var(--f-text);letter-spacing:.04em;padding:1px 5px;border-radius:2px;background:rgba(0,0,0,.55);color:#f2f2f2;margin:2px` }, s.label);
  for (const s of spans) for (const r of [reg, ...(state.stemRegions || [])]) mark(r, { start: s.a / 1000, end: s.b / 1000, color: s.color, drag: false, resize: false, content: r === reg && s.label ? spanLabel(s) : undefined });
  if (g && g.period_ms > 0) {
    const down = "rgba(242,242,242,0.55)", beat = "rgba(242,242,242,0.16)";
    const beats = Math.floor((g.duration_ms - g.first_beat_ms) / g.period_ms) + 1;
    const everyBeat = beats < 3000;           // very long files (mixes): downbeats only
    let bar = 0;
    for (let k = 0; k < beats; k++) {
      const isDown = ((k - g.downbeat_index) % bpb(g) + bpb(g)) % bpb(g) === 0;
      if (isDown) bar++;
      if (!isDown && !everyBeat) continue;
      const label = isDown && bar % 8 === 1 ? h("span", { style: "font:600 10px var(--f-text);color:#b6b6bb;padding:0 3px" }, String(bar)) : undefined;
      mark(reg, { start: (g.first_beat_ms + k * g.period_ms) / 1000, color: isDown ? down : beat, content: label, drag: false, resize: false });
    }
  }
  for (const c of t.cues) {
    // The waveform lives in a shadow root, so the label is styled inline.
    const col = c.slot ? CUE_COLORS[c.slot - 1] : "#f2f2f2";
    const label = h("span", { style: `display:inline-block;font:600 11px var(--f-text);padding:0 4px;border-radius:0 2px 2px 0;background:${col};color:#111112` },
      c.slot ? PAD[c.slot - 1] : "M");
    mark(reg, { start: c.start_ms / 1000, color: col, content: label, drag: false, resize: false });
  }
  // Mix in / out: white flags, solid when they are yours, hollow when analysed.
  for (const [k, name] of MIX) {
    if (t[k] == null) continue;
    const own = !t[`${k}_auto`];
    const label = h("span", { style: `display:inline-block;font:600 10px var(--f-text);letter-spacing:.04em;padding:0 4px;border-radius:0 2px 2px 0;${own ? "background:#f2f2f2;color:#111112" : "border:1px solid #f2f2f2;color:#f2f2f2;background:rgba(0,0,0,.5)"}` }, name);
    label.title = `Mix ${name.toLowerCase()} at ${fmtMs(t[k])} (${own ? "yours" : "analysed"}). Drag to move it${own ? "; right-click for the analysed point" : ""}`;
    label.style.cursor = "ew-resize";
    const r = reg.addRegion({ id: `x-${++markSeq}`, start: t[k] / 1000, color: own ? "#f2f2f2" : "rgba(242,242,242,0.6)", content: label, drag: !t.locked, resize: false });
    r.on("update-end", () => setMixPoints({ [k]: Math.round(snapToBeat(r.start * 1000)) }));
    label.addEventListener("contextmenu", (e) => { e.preventDefault(); e.stopPropagation();
      openMenu(e, [{ head: `Mix ${name.toLowerCase()} · ${fmtMs(t[k])}` }, { icon: "refresh", label: "Back to the analysed point", disabled: !own, run: () => setMixPoints({ [k]: null }) }]); });
  }
}

// ── Show automation: OSC lanes (src/osc.rs, docs/OSC.md) ────────────────────
// A track can carry OSC lanes that drive lights or visuals: envelopes (a value that moves with the music, drawn as a line)
// and message lanes (one-off messages such as a scene change on the drop, drawn as markers). They sit under the waveforms
// in a box with the same grid, so they share the waveform's time axis, zoom and scroll. Double-click a lane to add, drag
// to move (snapped to the beat grid; hold Shift to place freely), right-click to delete; every finished edit is saved
// with an Undo. The export writes the lanes to the card and DECK001 sends them while the track plays; "Send while
// previewing" sends them from here, by the same rules (the server does it, following the practice player).
const OSC_TARGETS = ["A", "B", "C", "D", "E"];
const osc = { trackId: null, lanes: [], sel: { lane: null, item: null }, rows: [], drag: null, saveT: null, saving: 0, lastReport: 0, ticking: false };
try { state.oscOpen = localStorage.getItem("oscOpen") === "1"; } catch {}
const oscSec = h("section", { class: "tp-osc", "aria-label": "Show automation (OSC lanes)" });
const oscStack = h("div", { class: "ostack" });
const oscProps = h("div", { class: "osc-props" });
const isEnv = (l) => l.kind === "envelope";
const laneItems = (l) => (isEnv(l) ? l.points : l.messages);
// An envelope value as sent: min + v × (max − min), a whole number for "int" lanes.
const envValue = (l, v) => { const x = l.min + v * (l.max - l.min); return l.type === "int" ? Math.round(x) : Math.round(x * 1000) / 1000; };
// Message values as typed: numbers, or text ("quotes" keep spaces). A whole number goes out as an int, others as a float.
function parseArgs(text) {
  return [...text.matchAll(/"([^"]*)"|(\S+)/g)].map((m) => (m[1] != null ? m[1] : /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(m[2]) ? Number(m[2]) : m[2]));
}
const fmtArgs = (args) => args.map((a) => (typeof a === "string" ? (/\s|^$|^[-+.\d]/.test(a) ? `"${a}"` : a) : String(a))).join(" ");
const msgLabel = (m) => { const s = `${m.address.split("/").filter(Boolean).pop() || m.address}${m.args.length ? " " + fmtArgs(m.args) : ""}`; return s.length > 24 ? s.slice(0, 23) + "…" : s; };
// The normalised value of an envelope at `t` ms, the same rules as the deck (osc.rs Envelope::level_at).
function levelAt(l, t) {
  const p = l.points;
  if (!p.length) return 0.5;
  const i = p.findIndex((x) => x.t_ms > t);
  if (i === 0) return p[0].v;
  if (i < 0) return p[p.length - 1].v;
  const a = p[i - 1], b = p[i];
  return a.curve === "step" ? a.v : a.v + ((b.v - a.v) * (t - a.t_ms)) / (b.t_ms - a.t_ms);
}
// Snap a time to the nearest beat of the (nudged) grid, unless `free` (Shift held). Whole ms, within the track.
function snapMs(ms, free) {
  const g = effectiveGrid(state.current), dur = (state.current?.duration || 0) * 1000;
  const t = !free && g?.period_ms > 0 ? g.first_beat_ms + Math.round((ms - g.first_beat_ms) / g.period_ms) * g.period_ms : ms;
  return Math.round(Math.max(0, dur ? Math.min(dur, t) : t));
}
// Sort a lane's points or messages by time (as the server stores them); returns the new index of `keep`.
function sortLane(l, keep) {
  const items = laneItems(l);
  items.sort((a, b) => a.t_ms - b.t_ms);         // stable, like the server's sort
  return keep ? items.indexOf(keep) : null;
}
// The part of the track the main waveform shows (it scrolls and zooms; the lanes follow it), in seconds.
function oscView() {
  const dur = state.wave?.duration || state.current?.duration || 0, ws = state.ws;
  if (ws && dur) {
    try {
      const total = ws.getWrapper().clientWidth, shown = ws.getWidth();
      if (total > 0 && shown > 0) { const s = (ws.getScroll() / total) * dur; return { start: s, end: s + (shown / total) * dur }; }
    } catch {}
  }
  return { start: 0, end: Math.max(1, dur) };
}

async function loadOsc(id) {
  if (osc.drag || osc.saveT || osc.saving) return;    // an edit is under way; its save brings the lanes back
  try {
    const r = await api(`/api/tracks/${id}/osc`);
    if (state.current?.id !== id || osc.drag || osc.saveT || osc.saving) return;
    const fresh = osc.trackId !== id;
    if (!fresh && JSON.stringify(r.lanes) === JSON.stringify(osc.lanes)) return;
    osc.trackId = id; osc.lanes = r.lanes;
    if (fresh || osc.sel.lane == null || osc.sel.lane >= osc.lanes.length) osc.sel = { lane: osc.lanes.length ? 0 : null, item: null };
    else if (osc.sel.item != null && osc.sel.item >= laneItems(osc.lanes[osc.sel.lane]).length) osc.sel.item = null;
    if (state.focus) renderDetail();                  // the tool button shows the count; the section the lanes
  } catch (e) { fail(e); }
}
// Save the whole list (one undo per save). Keyboard bursts use saveLanesSoon: one save 0.6 s after the last key.
async function saveLanes(message) {
  clearTimeout(osc.saveT); osc.saveT = null;
  const id = osc.trackId;
  if (id == null) return;
  osc.saving++;
  try {
    const r = await api(`/api/tracks/${id}/osc`, { method: "PUT", body: { lanes: osc.lanes } });
    toast(message, r.undo);
    // The server's copy is the checked one (names filled in, values in range); take it unless an edit started meanwhile.
    if (osc.trackId === id && !osc.drag && !osc.saveT) osc.lanes = r.lanes;
  } catch (e) {
    fail(e);
    osc.saving--;
    osc.trackId = null; loadOsc(id);                 // back to what is saved
    return;
  }
  osc.saving--;
  if (osc.trackId !== id) return;
  if (osc.drag) drawOsc();                           // don't swap the canvases under a drag
  else { buildOscRows(); renderOscProps(); drawOsc(); }
}
function saveLanesSoon(message) { clearTimeout(osc.saveT); osc.saveT = setTimeout(() => saveLanes(message), 600); }

// The tool-row button that opens and closes the section (remembered on this computer).
function oscButton() {
  const n = osc.trackId === state.current?.id ? osc.lanes.length : 0;
  return h("button", { class: "tb word", "aria-pressed": String(!!state.oscOpen),
                       title: `Show automation: OSC lanes for lights and visuals${n ? ` (${plural(n, "lane")})` : ""}`,
                       onclick: () => { state.oscOpen = !state.oscOpen; try { localStorage.setItem("oscOpen", state.oscOpen ? "1" : "0"); } catch {} renderDetail(); } },
    icon("zap", "ic sm"), n ? `Automation (${n})` : "Automation");
}
function renderOsc() {
  const t = state.current;
  if (!t || !state.oscOpen) { osc.rows = []; return; }
  const on = !!state.settings?.osc_audition, loaded = osc.trackId === t.id;
  const live = (state.settings?.osc_targets || []).filter((x) => x.enabled && x.host);
  fill(oscSec,
    h("div", { class: "osc-head" },
      secH("Show automation"),
      loaded ? h("button", { class: "ghost small", disabled: !t.analysed_at, onclick: draftOsc,
                             title: t.analysed_at ? "Adds Intensity, Scenes, Strobe and Pulse lanes worked out from the sections, drops and beat grid. Nothing is replaced; Undo removes them." : "Analyse the track first" }, "Draft from analysis") : null,
      loaded ? h("button", { class: "ghost small", onclick: () => addLane("envelope"), title: "A value that moves with the music, for example light intensity" }, "+ Envelope") : null,
      loaded ? h("button", { class: "ghost small", onclick: () => addLane("message"), title: "One-off messages at set times, for example a scene change on the drop" }, "+ Messages") : null,
      h("span", { class: "spacer" }),
      h("button", { class: "ghost small", "aria-pressed": String(on), onclick: () => setAudition(!on),
                    title: "Send this track's lanes to the OSC targets while it plays here, as DECK001 will" }, on ? "Sending while previewing" : "Send while previewing")),
    on && !live.length ? h("div", { class: "warn-line" }, h("span", {}, "No OSC target is switched on, so nothing is sent. Set one up in Settings → OSC.")) : null,
    loaded && !osc.lanes.length ? h("div", { class: "muted osc-hint" }, "No lanes. Draft them from the analysis, or add an envelope or a message lane. The export writes them to the card and DECK001 sends them while the track plays.") : null,
    loaded && osc.lanes.length ? oscStack : null,
    loaded && osc.lanes.length ? oscProps : null);
  buildOscRows(); renderOscProps(); drawOsc();
}

// One row per lane: a dot (click to choose the lane, as the waveform's lanes) and a canvas on the waveform's time axis.
function buildOscRows() {
  const focused = osc.rows.findIndex((r) => r.cv === document.activeElement);
  osc.rows = osc.lanes.map((l, i) => {
    const env = isEnv(l);
    const label = h("button", { class: "olabel" + (i === osc.sel.lane ? " active" : "") + (l.muted ? " off" : ""), type: "button",
                                "aria-label": `Choose lane ${l.name}`, title: `${l.name}${l.muted ? " (muted)" : ""}: ${env ? l.address : plural(l.messages.length, "message")}`,
                                onclick: () => selectOsc(i, null) }, h("i"));
    const cv = h("canvas", { class: "olane " + (env ? "env" : "msg"), tabindex: "0", role: "img",
      "aria-label": `${l.name}, ${env ? `envelope, ${plural(l.points.length, "point")}` : plural(l.messages.length, "message")}. Left and Right choose ${env ? "a point" : "a message"}, Alt+Left and Alt+Right move it a beat (with Shift 10 ms), ${env ? "Up and Down change its value, " : ""}Insert adds one at the playhead, Delete removes it, Enter jumps to it, Page Up and Page Down go to the other lanes.` });
    cv.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      const hit = oscHit(i, e);
      selectOsc(i, hit.item);
      if (hit.item == null) return;
      e.preventDefault(); cv.focus({ preventScroll: true });
      cv.setPointerCapture(e.pointerId);
      osc.drag = { lane: i, it: laneItems(osc.lanes[i])[hit.item], x0: e.clientX, y0: e.clientY, moved: false };
    });
    cv.addEventListener("pointermove", (e) => {
      const d = osc.drag;
      if (!d || d.lane !== i) { cv.style.cursor = oscHit(i, e).item != null ? "grab" : ""; return; }
      if (!d.moved && Math.hypot(e.clientX - d.x0, e.clientY - d.y0) < 3) return;      // a click, not a drag
      d.moved = true;
      const p = oscPoint(i, e), l = osc.lanes[i];
      d.it.t_ms = snapMs(p.ms, e.shiftKey);
      if (isEnv(l)) d.it.v = Math.round(p.v * 1000) / 1000;
      osc.sel.item = sortLane(l, d.it);
      drawOsc();
    });
    const end = () => {
      const d = osc.drag;
      osc.drag = null;
      if (d?.moved) { renderOscProps(); saveLanes(env ? "Point moved" : "Message moved"); }
    };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);
    cv.addEventListener("dblclick", (e) => {
      const hit = oscHit(i, e);
      if (hit.item != null) player.currentTime = laneItems(osc.lanes[i])[hit.item].t_ms / 1000;
      else addOscItem(i, hit.ms, hit.v, e.shiftKey);
    });
    cv.addEventListener("contextmenu", (e) => { e.preventDefault(); const hit = oscHit(i, e); if (hit.item != null) deleteOscItem(i, hit.item); });
    cv.addEventListener("keydown", (e) => oscKey(i, e));
    // The lane's name over it, like the waveform lanes' names.
    return { label, cv, box: h("div", { class: "owrap" }, cv, h("span", { class: "lane-tip" }, `${l.name}${l.muted ? " · muted" : ""}`)) };
  });
  fill(oscStack, osc.rows.flatMap((r) => [r.label, r.box]));
  if (focused >= 0) osc.rows[Math.min(focused, osc.rows.length - 1)]?.cv.focus({ preventScroll: true });
}

// Pointer position in a lane: time (ms) and normalised value, plus the mapping back to pixels (CSS px).
function oscPoint(i, e) {
  const r = osc.rows[i].cv.getBoundingClientRect(), v = oscView(), span = Math.max(1e-6, v.end - v.start), pad = 4;
  const x = e.clientX - r.left, y = e.clientY - r.top;
  return { x, y, ms: (v.start + (x / r.width) * span) * 1000, v: Math.max(0, Math.min(1, 1 - (y - pad) / (r.height - 2 * pad))),
           X: (ms) => ((ms / 1000 - v.start) / span) * r.width, Y: (val) => r.height - pad - val * (r.height - 2 * pad) };
}
// The point or message under the pointer (within 8 px), if any.
function oscHit(i, e) {
  const l = osc.lanes[i], p = oscPoint(i, e);
  let item = null, best = 8;
  laneItems(l).forEach((it, k) => {
    const dx = p.X(it.t_ms) - p.x;
    if (Math.abs(dx) > best) return;
    const d = isEnv(l) ? Math.hypot(dx, p.Y(it.v) - p.y) : Math.abs(dx);
    if (d < best) { best = d; item = k; }
  });
  return { ...p, item };
}

function selectOsc(lane, item) {
  const changed = lane !== osc.sel.lane || item !== osc.sel.item;
  osc.sel = { lane, item };
  osc.rows.forEach((r, k) => r.label.classList.toggle("active", k === lane));
  if (changed) renderOscProps();
  drawOsc();
}
function addOscItem(i, ms, v, free) {
  const l = osc.lanes[i], t_ms = snapMs(ms, free), items = laneItems(l);
  // A new message repeats the one before it (address and values), so a run of cues is quick to place.
  const prev = [...items].reverse().find((x) => x.t_ms <= t_ms) || items[0];
  const it = isEnv(l) ? { t_ms, v: Math.round(v * 1000) / 1000, curve: prev?.curve || "linear" }
                      : { t_ms, address: prev?.address || "/dkprp/cue", args: prev ? [...prev.args] : [] };
  items.push(it);
  selectOsc(i, sortLane(l, it));
  saveLanes(`${isEnv(l) ? "Point" : "Message"} added at ${fmtClock(t_ms / 1000)}`);
}
function deleteOscItem(i, k) {
  const l = osc.lanes[i];
  laneItems(l).splice(k, 1);
  selectOsc(i, null);
  saveLanes(isEnv(l) ? "Point deleted" : "Message deleted");
}
function addLane(kind) {
  const n = osc.lanes.filter((l) => l.kind === kind).length + 1;
  osc.lanes.push(kind === "envelope"
    ? { kind, name: `Envelope ${n}`, address: `/dkprp/envelope/${n}`, type: "float", min: 0, max: 1, targets: ["A"], muted: false, points: [] }
    : { kind, name: `Messages ${n}`, targets: ["A"], muted: false, messages: [] });
  osc.sel = { lane: osc.lanes.length - 1, item: null };
  if (osc.lanes.length === 1) renderOsc();          // the lanes box appears with the first lane
  saveLanes(kind === "envelope" ? "Envelope lane added" : "Message lane added");
}
function removeLane(i) {
  const [l] = osc.lanes.splice(i, 1);
  osc.sel = { lane: osc.lanes.length ? Math.min(i, osc.lanes.length - 1) : null, item: null };
  saveLanes(`Lane “${l.name}” deleted`).then(() => { if (!osc.lanes.length) renderDetail(); });
}
async function draftOsc() {
  const id = state.current?.id;
  try {
    const r = await api(`/api/tracks/${id}/osc/draft`, { body: {} });
    if (state.current?.id !== id) return;
    osc.trackId = id; osc.lanes = r.lanes;
    osc.sel = { lane: r.lanes.length - r.added, item: null };
    toast(`${plural(r.added, "lane")} drafted from the analysis`, r.undo);
    renderDetail();
  } catch (e) { fail(e); }
}

// Keys on a focused lane (see the lane's aria-label). Handled keys stop here, so Delete and Backspace never reach the
// track list or close the track.
function oscKey(i, e) {
  const l = osc.lanes[i], items = laneItems(l), k = osc.sel.lane === i ? osc.sel.item : null, now = player.currentTime * 1000;
  const done = () => { e.preventDefault(); e.stopPropagation(); };
  if (e.key === "Delete" || e.key === "Backspace") { done(); if (k != null) deleteOscItem(i, k); return; }
  if (e.key === "Insert" || e.key === "+" || e.key === "=") { done(); addOscItem(i, now, isEnv(l) ? levelAt(l, now) : 0, e.shiftKey); return; }
  if (e.key === "Enter" && k != null) { done(); player.currentTime = items[k].t_ms / 1000; return; }
  if (e.key === "Home" || e.key === "End") { done(); if (items.length) selectOsc(i, e.key === "Home" ? 0 : items.length - 1); return; }
  if (e.key === "PageUp" || e.key === "PageDown") {
    done();
    const n = i + (e.key === "PageDown" ? 1 : -1);
    if (osc.rows[n]) { selectOsc(n, null); osc.rows[n].cv.focus(); }
    return;
  }
  if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && !e.altKey) {
    done();
    if (!items.length) return;
    const dir = e.key === "ArrowRight" ? 1 : -1;
    // Nothing chosen yet: start from the playhead.
    let n = k != null ? k + dir : dir > 0 ? items.findIndex((x) => x.t_ms >= now) : items.findLastIndex((x) => x.t_ms <= now);
    if (n < 0 && k == null) n = dir > 0 ? items.length - 1 : 0;
    selectOsc(i, Math.max(0, Math.min(items.length - 1, n)));
    return;
  }
  if (k == null) return;
  const it = items[k];
  if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && e.altKey) {
    done();
    const dir = e.key === "ArrowRight" ? 1 : -1, beat = effectiveGrid(state.current)?.period_ms || 500;
    it.t_ms = e.shiftKey ? Math.max(0, Math.round(it.t_ms + dir * 10)) : snapMs(it.t_ms + dir * beat, false);
    osc.sel.item = sortLane(l, it);
    renderOscProps(); drawOsc();
    saveLanesSoon(isEnv(l) ? "Point moved" : "Message moved");
  } else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && isEnv(l)) {
    done();
    it.v = Math.round(Math.max(0, Math.min(1, it.v + (e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? 0.01 : 0.05))) * 1000) / 1000;
    renderOscProps(); drawOsc();
    saveLanesSoon("Point value changed");
  }
}

// The chosen lane's settings, and the chosen point or message.
function renderOscProps() {
  const i = osc.sel.lane, l = osc.lanes[i];
  const focusKey = oscProps.contains(document.activeElement) ? document.activeElement.dataset.k : null;
  if (!l) { oscProps.replaceChildren(); return; }
  const env = isEnv(l), items = laneItems(l), k = osc.sel.item, it = k != null ? items[k] : null;
  const edit = (fn, message) => { fn(); saveLanes(message); };
  const num = (s) => (String(s).trim() === "" || !Number.isFinite(+s) ? null : +s);
  const field = (key, label, value, set, attrs = {}) => {
    const el = h("input", { value: value ?? "", "data-k": key, spellcheck: "false", ...attrs });
    el.addEventListener("change", () => set(el.value));
    return h("label", {}, label, el);
  };
  const choice = (key, label, value, options, set) => {
    const el = h("select", { "data-k": key }, options.map(([v, text]) => h("option", { value: v, selected: v === value }, text)));
    el.addEventListener("change", () => set(el.value));
    return h("label", {}, label, el);
  };
  const timeField = (what) => field("t", "Time (s)", (it.t_ms / 1000).toFixed(3), (s) => {
    const n = num(s);
    if (n == null || n < 0) return renderOscProps();
    edit(() => { it.t_ms = Math.round(n * 1000); osc.sel.item = sortLane(l, it); }, `${what} moved`);
  }, { type: "number", step: "0.001", min: "0" });
  const itemButtons = (what) => h("div", { class: "osc-btns" },
    h("button", { class: "ghost small", "data-k": "jump", onclick: () => { player.currentTime = it.t_ms / 1000; } }, "Jump to it"),
    h("button", { class: "ghost small", "data-k": "del", onclick: () => deleteOscItem(i, k) }, `Delete ${what}`));
  let itemBox;
  if (it && env) {
    itemBox = h("div", { class: "osc-item" }, h("div", { class: "osc-item-h" }, `Point ${k + 1} of ${items.length}`),
      h("div", { class: "fields osc-fields" }, timeField("Point"),
        field("v", `Value (${l.min} to ${l.max})`, envValue(l, it.v), (s) => {
          const n = num(s);
          if (n == null) return renderOscProps();
          edit(() => { it.v = l.max === l.min ? 0 : Math.max(0, Math.min(1, (n - l.min) / (l.max - l.min))); }, "Point value changed");
        }, { type: "number", step: "any" }),
        choice("c", "To the next point", it.curve, [["linear", "Slide (linear)"], ["step", "Hold (step)"]], (c) => edit(() => { it.curve = c; }, "Point curve changed"))),
      itemButtons("point"));
  } else if (it) {
    itemBox = h("div", { class: "osc-item" }, h("div", { class: "osc-item-h" }, `Message ${k + 1} of ${items.length}`),
      h("div", { class: "fields osc-fields" }, timeField("Message"),
        field("ma", "OSC address", it.address, (s) => edit(() => { it.address = s.trim(); }, "Message address changed")),
        field("args", "Values", fmtArgs(it.args), (s) => edit(() => { it.args = parseArgs(s); }, "Message values changed"),
              { placeholder: "e.g. 1 0.5 \"drop\"", title: "Numbers or text, separated by spaces. A whole number is sent as an int, other numbers as a float, text as a string; quotes keep spaces." })),
      itemButtons("message"));
  } else {
    itemBox = h("div", { class: "muted osc-hint" }, env
      ? "Double-click the lane to add a point. Drag a point to move it: it snaps to the beat, hold Shift to place it freely. Right-click deletes."
      : "Double-click the lane to add a message; it copies the one before it. Drag to move (snaps to the beat, Shift places freely). Right-click deletes.");
  }
  const targetTitle = (n) => {
    const t = (state.settings?.osc_targets || []).find((x) => x.name === n);
    return t?.host ? `${n}: ${t.host}:${t.port}${t.enabled ? "" : " (switched off in Settings → OSC)"}` : `${n}: not set up (Settings → OSC)`;
  };
  fill(oscProps,
    h("div", { class: "osc-lane-h" }, h("b", {}, l.name), h("span", { class: "muted" }, env ? "Envelope" : "Messages"), h("span", { class: "spacer" }),
      h("button", { class: "ghost small", "data-k": "mute", "aria-pressed": String(!!l.muted), title: "A muted lane sends nothing (here or on the deck)",
                    onclick: () => edit(() => { l.muted = !l.muted; }, l.muted ? "Lane muted" : "Lane unmuted") }, l.muted ? "Muted" : "Mute"),
      h("button", { class: "danger small", "data-k": "dellane", onclick: () => removeLane(i) }, "Delete lane")),
    h("div", { class: "fields osc-fields" },
      field("name", "Name", l.name, (s) => edit(() => { l.name = s.trim(); }, "Lane renamed")),
      env ? field("addr", "OSC address", l.address, (s) => edit(() => { l.address = s.trim(); }, "Lane address changed"), { title: "Starts with /, no spaces" }) : null,
      env ? choice("type", "Sends", l.type, [["float", "Decimal (f)"], ["int", "Whole number (i)"]], (s) => edit(() => { l.type = s; }, "Value type changed")) : null,
      env ? field("min", "Lowest", l.min, (s) => { const n = num(s); n == null ? renderOscProps() : edit(() => { l.min = n; }, "Lowest value changed"); }, { type: "number", step: "any" }) : null,
      env ? field("max", "Highest", l.max, (s) => { const n = num(s); n == null ? renderOscProps() : edit(() => { l.max = n; }, "Highest value changed"); }, { type: "number", step: "any" }) : null),
    h("div", { class: "osc-row" }, h("span", { class: "muted" }, "Send to"),
      h("span", { class: "seg", role: "group", "aria-label": "Targets" }, OSC_TARGETS.map((n) => h("button", { type: "button", "data-k": `tg${n}`, "aria-pressed": String(l.targets.includes(n)), title: targetTitle(n),
        onclick: () => edit(() => { l.targets = l.targets.includes(n) ? l.targets.filter((x) => x !== n) : [...l.targets, n].sort(); }, `Target ${n} ${l.targets.includes(n) ? "removed" : "added"}`) }, n))),
      l.targets.length ? null : h("span", { class: "warn-line" }, h("span", {}, "No target: this lane sends nothing"))),
    itemBox);
  if (focusKey) oscProps.querySelector(`[data-k="${focusKey}"]`)?.focus();
}

// Lanes on the waveform's time axis: bar lines as a guide for the snapping, the envelope as a line (filled under it),
// messages as markers with their address, and the playhead. The box is always dark, like the waveforms.
function drawOsc() {
  if (!osc.rows.length || !state.current) return;
  const v = oscView(), span = Math.max(1e-6, v.end - v.start), dpr = devicePixelRatio || 1;
  const g = effectiveGrid(state.current), accent = cssVar("--accent") || "#f0574c";
  osc.rows.forEach(({ cv }, i) => {
    const l = osc.lanes[i];
    const W = Math.round(cv.clientWidth * dpr), H = Math.round(cv.clientHeight * dpr);
    if (!l || !W || !H) return;
    if (cv.width !== W) cv.width = W;
    if (cv.height !== H) cv.height = H;
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, W, H);
    const X = (ms) => ((ms / 1000 - v.start) / span) * W;
    if (g?.period_ms > 0) {
      const bar = g.period_ms * bpb(g), first = g.first_beat_ms + g.downbeat_index * g.period_ms;
      if ((bar / 1000 / span) * W > 6 * dpr) {
        ctx.fillStyle = "rgba(242,242,242,0.10)";
        for (let k = Math.floor((v.start * 1000 - first) / bar); first + k * bar <= v.end * 1000; k++) {
          const x = X(first + k * bar);
          if (x >= 0) ctx.fillRect(Math.round(x), 0, dpr, H);
        }
      }
    }
    const chosen = i === osc.sel.lane, col = chosen ? accent : "#d6d6da", sel = chosen ? osc.sel.item : null;
    ctx.globalAlpha = l.muted ? 0.35 : 1;
    const items = laneItems(l);
    if (isEnv(l) && items.length) {
      const pad = 4 * dpr, Y = (val) => H - pad - val * (H - 2 * pad);
      const line = new Path2D();
      line.moveTo(Math.min(0, X(items[0].t_ms)), Y(items[0].v));
      items.forEach((p, k) => {
        if (k > 0 && items[k - 1].curve === "step") line.lineTo(X(p.t_ms), Y(items[k - 1].v));
        line.lineTo(X(p.t_ms), Y(p.v));
      });
      line.lineTo(Math.max(W, X(items[items.length - 1].t_ms)), Y(items[items.length - 1].v));
      const area = new Path2D(line);
      area.lineTo(W, H); area.lineTo(0, H); area.closePath();
      ctx.fillStyle = withAlpha(chosen ? accent : "#d6d6da", 0.14);
      ctx.fill(area);
      ctx.strokeStyle = col; ctx.lineWidth = 1.5 * dpr; ctx.lineJoin = "round";
      ctx.stroke(line);
      // Handles, unless they would sit on top of each other (a pulse at low zoom); the chosen one always.
      const visible = items.filter((p) => { const x = X(p.t_ms); return x >= -6 && x <= W + 6; }).length;
      const dense = visible > W / (8 * dpr);
      items.forEach((p, k) => {
        const x = X(p.t_ms);
        if (x < -6 || x > W + 6 || (dense && k !== sel)) return;
        ctx.beginPath(); ctx.arc(x, Y(p.v), (k === sel ? 4.5 : 3) * dpr, 0, Math.PI * 2);
        ctx.fillStyle = k === sel ? accent : "#0b0b0d"; ctx.fill();
        ctx.strokeStyle = k === sel ? "#f2f2f2" : col; ctx.lineWidth = 1.5 * dpr; ctx.stroke();
      });
    } else if (!isEnv(l)) {
      ctx.font = `600 ${10 * dpr}px ${cssVar("--f-text") || "sans-serif"}`;
      ctx.textBaseline = "middle";
      let free = -Infinity;                         // labels only where they don't overlap the previous one
      items.forEach((m, k) => {
        const x = X(m.t_ms);
        if (x < -2 || x > W) return;
        ctx.fillStyle = k === sel ? accent : col;
        ctx.fillRect(Math.round(x) - (k === sel ? dpr : 0), 0, (k === sel ? 3 : 2) * dpr, H);
        if (x >= free || k === sel) {
          const text = msgLabel(m);
          ctx.fillText(text, x + 4 * dpr, H / 2);
          free = x + ctx.measureText(text).width + 10 * dpr;
        }
      });
    }
    ctx.globalAlpha = 1;
    const px = X(player.currentTime * 1000);
    if (px >= 0 && px <= W) { ctx.fillStyle = PLAYHEAD; ctx.fillRect(Math.round(px) - dpr, 0, 2 * dpr, H); }
  });
}

// Audition. With the practice engine the server follows the player by itself (osc.rs reads its position). When the
// page's own <audio> plays (no output device, or "Browser player" in Settings), the page reports it: on play, pause and
// seek and once a second; the server follows the clock in between. Only while "Send while previewing" is on.
function oscReport(seek = false, playing = !player.audio.paused && !player.audio.ended) {
  if (player.engine || !state.settings?.osc_audition || !state.current) return;
  osc.lastReport = performance.now();
  api("/api/osc/audition", { body: { track_id: state.current.id, position_ms: player.audio.currentTime * 1000, playing,
                                     rate: player.audio.playbackRate, seek } }).catch(() => {});
}
async function setAudition(on) {
  try {
    state.settings = await api("/api/settings", { method: "PUT", body: { osc_audition: on } });
    toast(on ? "Lanes are sent to the OSC targets while the track plays here" : "Audition off: DKPRP sends nothing");
    if (state.focus) renderDetail();
    renderOscSettings();
    oscReport(true);
  } catch (e) { fail(e); }
}
// The lanes' playhead moves every frame while playing (the waveform's does too).
function oscTick() {
  if (osc.ticking) return;
  osc.ticking = true;
  const frame = () => { drawOsc(); if (!player.paused && osc.rows.length) requestAnimationFrame(frame); else osc.ticking = false; };
  requestAnimationFrame(frame);
}
player.addEventListener("play", oscTick);
player.addEventListener("pause", () => drawOsc());
player.addEventListener("timeupdate", () => { if (player.paused) drawOsc(); });     // a seek while paused
{
  const a = player.audio;
  a.addEventListener("play", () => oscReport());
  a.addEventListener("playing", () => oscReport());
  for (const ev of ["pause", "waiting", "ended", "emptied"]) a.addEventListener(ev, () => oscReport(false, false));
  a.addEventListener("seeked", () => oscReport(true));
  a.addEventListener("ratechange", () => oscReport());
  a.addEventListener("timeupdate", () => { if (!a.paused && performance.now() - osc.lastReport > 1000) oscReport(); });
}
addEventListener("resize", () => drawOsc());

// Settings → OSC: targets A-E (address, port, on), the audition switch and DECK001's IP address for the tablet layout.
function renderOscSettings() {
  const box = $("#oscTargets");
  if (!box) return;
  const s = state.settings || {};
  $("#oscAudition").checked = !!s.osc_audition;
  $("#oscDeckAddress").value = s.osc_deck_address || "";
  fill(box, h("div", { class: "osc-tr osc-th", "aria-hidden": "true" }, h("span", {}, ""), h("span", {}, "Address"), h("span", {}, "Port"), h("span", {}, "")),
    (s.osc_targets || []).map((t) => h("div", { class: "osc-tr", "data-name": t.name },
      h("b", {}, t.name),
      h("input", { class: "host", value: t.host, placeholder: "e.g. 192.168.1.50", spellcheck: "false", "aria-label": `Target ${t.name}: IP address or computer name` }),
      h("input", { class: "port", type: "number", min: "1", max: "65535", value: t.port, "aria-label": `Target ${t.name}: port` }),
      h("label", { class: "check osc-on" }, h("input", { type: "checkbox", class: "on", checked: !!t.enabled, "aria-label": `Target ${t.name} on` }), "On"))));
}
$("#oscSave")?.addEventListener("click", async () => {
  const targets = $$("#oscTargets .osc-tr[data-name]").map((r) => ({ name: r.dataset.name, host: $(".host", r).value.trim(), port: +$(".port", r).value, enabled: $(".on", r).checked }));
  try {
    state.settings = await api("/api/settings", { method: "PUT", body: { osc_targets: targets, osc_audition: $("#oscAudition").checked,
                                                                         osc_deck_address: $("#oscDeckAddress").value.trim() } });
    renderOscSettings();
    toast("OSC settings saved");
    if (state.focus) renderDetail();
    oscReport(true);
  } catch (e) { fail(e); }
});
// Settings → Tablet control: the OSC/PILOT layout for DECK001 (src/oscpilot.rs). The desktop app asks where to save it;
// in a browser there is no save dialog, so the browser downloads it.
$("#oscPilotSave")?.addEventListener("click", async () => {
  try {
    const r = await api("/api/oscpilot/layout", { body: {} });
    if (r.unavailable) {
      h("a", { href: "/api/oscpilot/layout", download: "DECK001.plt" }).click();
      toast("OSC/PILOT layout downloaded: open DECK001.plt in OSC/PILOT");
    } else if (r.saved) toast(`Saved ${r.saved}. Open it in OSC/PILOT`);
  } catch (e) { fail(e); }
});

// Settings: waveform theme and style, with a preview drawn the same way as the real waveform.
function drawWavePreview() {
  const cv = $("#wavePreview"), N = 420, dpr = devicePixelRatio || 1;
  if (cv.clientWidth) { cv.width = Math.round(cv.clientWidth * dpr); cv.height = Math.round(cv.clientHeight * dpr); }  // real pixels, so bars match the waveform
  const ctx = cv.getContext("2d");
  const env = (t) => (t < 0.15 ? 0.4 : t < 0.3 ? 0.62 : t < 0.55 ? 0.95 : t < 0.68 ? 0.38 : t < 0.9 ? 0.97 : 0.45);
  const wob = (i, s) => 0.55 + 0.45 * Math.abs(Math.sin(i * 0.9 + s) * Math.cos(i * 0.23 + s * 2));
  const bands = [0, 1, 2].map((q) => Float32Array.from({ length: N }, (_, i) => env(i / N) * wob(i, q * 1.7) * [1, 0.7, 0.35][q]));
  ctx.fillStyle = "#0b0b0d"; ctx.fillRect(0, 0, cv.width, cv.height);
  drawWave(Float32Array.from({ length: N }, (_, i) => i / (N - 1)), ctx, bands, wavePalette());
}
function initWaveSettings() {
  fill($("#waveTheme"), Object.entries(WAVE_THEMES).map(([k, v]) => h("option", { value: k, selected: k === waveTheme }, v.name)));
  fill($("#waveStyle"), Object.entries(WAVE_STYLES).map(([k, v]) => h("option", { value: k, selected: k === waveStyle }, v.name)));
  const apply = () => {
    waveTheme = $("#waveTheme").value; waveStyle = $("#waveStyle").value;
    try { localStorage.setItem("waveTheme", waveTheme); localStorage.setItem("waveStyle", waveStyle); } catch {}
    drawWavePreview();
    if (state.current) { buildWaves(); renderDetail(); }
  };
  $("#waveTheme").addEventListener("change", apply);
  $("#waveStyle").addEventListener("change", apply);
  drawWavePreview();
  addEventListener("resize", () => { if ($("#view-settings").classList.contains("active")) drawWavePreview(); });
}
initWaveSettings();

// ── Jobs ─────────────────────────────────────────────────────────────────────
let pollTimer = null, lastActive = 0;
const isActive = (j) => j.status === "running" || j.status === "queued";
async function pollJobs() {
  clearTimeout(pollTimer);
  try { state.jobs = await api("/api/jobs"); } catch { state.jobs = []; }
  const active = state.jobs.filter(isActive);
  const running = active.filter((j) => j.status === "running");
  $("#jobsDot").classList.toggle("busy", active.length > 0);
  $("#jobsLabel").textContent = active.length ? String(active.length) : "";
  const prog = running.length ? running.reduce((a, j) => a + (j.progress || 0), 0) / running.length : 0;
  $("#jobsRing").style.strokeDasharray = `${(prog * 56.6).toFixed(1)} 56.6`;
  $("#jobsBtn").title = !active.length ? "Prepare: analyse, make stems, convert. Nothing is running"
    : [running.length ? `${running.length} running` : null, active.length - running.length ? `${active.length - running.length} queued` : null].filter(Boolean).join(" · ");
  if (!$("#jobsPanel").hidden) renderJobs();
  renderInlineJobs();
  updateStatusCells();
  watchImports();
  if (lastActive && active.length < lastActive) {     // something finished
    loadTracks();
    if (state.models) loadModels();
    if (state.current) openTrack(state.current.id);
    if (exp.root) updatePlan();
  } else if (state.current && active.some((j) => j.track_id === state.current.id && j.kind === "stems")) {
    renderStemProgress();
  }
  if ((state.models?.stems_model?.job || state.models?.roformer?.job || state.modelDiag?.job) && $("#view-settings").classList.contains("active")) loadModels();
  lastActive = active.length;
  pollTimer = setTimeout(pollJobs, active.length ? 1000 : 4000);
}
// Stem progress of the open track, without re-rendering the whole workspace (keeps edits in fields).
function renderStemProgress() {
  const j = jobFor(state.current.id, "stems"), bar = $("#detail .tp-stems .progress > i"), lbl = $("#detail .tp-stems .stem-state");
  if (!j || j.status !== "running") return;
  if (bar) bar.style.width = `${j.progress * 100}%`;
  if (lbl) lbl.textContent = `Making… ${Math.round(j.progress * 100)}%`;
}
function jobEl(j) {
  const label = { queued: "Queued", running: `${Math.round(j.progress * 100)}%`, done: "Done", failed: "Failed", cancelled: "Cancelled" }[j.status];
  return h("div", { class: `job ${j.status}` },
    h("div", { class: "row" }, h("b", { title: j.title }, j.title), h("span", { class: `pill ${j.status}` }, label),
      isActive(j) ? h("button", { class: "ghost small", onclick: () => api(`/api/jobs/${j.id}/cancel`, { body: {} }).then(pollJobs) }, "Cancel") : null,
      j.status === "failed" && j.retry ? h("button", { class: "ghost small", onclick: () => retryJob(j.id).catch(fail) }, "Retry") : null),
    j.status === "running" ? h("div", { class: "progress" }, h("i", { style: `width:${j.progress * 100}%` })) : null,
    j.message ? h("div", { class: "msg" }, j.message) : null);
}
// Imports started from this page: when one ends, show the library as it is now and say what happened.
function watchImports() {
  for (const id of state.importing) {
    const j = state.jobs.find((x) => x.id === id);
    if (!j) { if (state.jobs.length) state.importing.delete(id); continue; }
    if (isActive(j)) continue;
    state.importing.delete(id);
    loadTracks();
    if (j.status === "failed") {
      const t = toast(j.message || "Some music couldn't be added", null, true);
      t.append(h("button", { onclick: () => { t.remove(); retryJob(j.id).catch(fail); } }, "Retry"));
    } else if (j.status === "done") toast(j.message || "Done");
  }
}
function renderJobs() {
  const act = state.jobs.filter(isActive), fin = state.jobs.filter((j) => !isActive(j));
  $("#jobsList").replaceChildren(...(state.jobs.length
    ? [act.length ? h("div", { class: "job-group" }, `Active · ${act.length}`) : null, ...act.map(jobEl),
       fin.length ? h("div", { class: "job-group" }, `Finished · ${fin.length}`) : null, ...fin.map(jobEl)].filter(Boolean)
    : [h("p", { class: "muted", style: "padding:12px" }, "Nothing running.")]));
}
function renderInlineJobs() {
  for (const [slot, kind] of [["#exportJob", "export"], ["#deckJob", "deck_install"]]) {
    const j = state.jobs.find((x) => x.kind === kind);
    const el = $(slot);
    if (!el) continue;
    if (!j) { el.replaceChildren(); continue; }
    el.replaceChildren(jobEl(j));
    // An install that just ended: show the deck as it is now.
    if (kind === "deck_install" && !isActive(j) && state.deckJobSeen !== j.id) {
      state.deckJobSeen = j.id;
      if (j.status === "done") toast(`DECK001 now runs ${j.result?.installed}`);
      if ($("#view-deck").classList.contains("active")) loadDeck();
    }
    if (kind === "export" && j.status === "done" && j.result) {
      el.append(h("div", { class: "plan" }, h("b", {}, "Export complete"),
        h("div", {}, `Exported ${j.result.tracks} tracks (${j.result.copied} files copied), ${j.result.playlists} playlists, ${j.result.stems} with stems` +
          (j.result.samplers ? `, ${plural(j.result.samplers, "sampler kit")}.` : ".") +
          (j.result.missing_files ? ` ${j.result.missing_files} files were missing and skipped.` : "")),
        cardCheck(j.result.check),
        ...(j.result.sampler_problems || []).map((x) => h("div", { class: "warn-line" }, icon("alert", "ic sm"), h("span", {}, x))),
        ...deckWarnings(j.result.warnings)));
    }
  }
  // Only one export at a time: the button waits while one is queued or running, and the plan
  // is worked out again once it ends (a small export can finish between two polls).
  const ej = state.jobs.find((x) => x.kind === "export"), ejKey = ej ? `${ej.id}:${isActive(ej)}` : "";
  if (exp.root && ej && isActive(ej)) $("#doExport").disabled = true;
  if (exp.jobKey !== undefined && ejKey !== exp.jobKey && ej && !isActive(ej) && exp.root) updatePlan();
  exp.jobKey = ejKey;
}
function toggleJobs(show = $("#jobsPanel").hidden) {
  $("#jobsPanel").hidden = !show;
  $("#jobsBtn").setAttribute("aria-expanded", String(show));
  if (show) { renderJobs(); $("#closeJobs").focus(); } else $("#jobsBtn").focus();
}
$("#jobsBtn").addEventListener("click", () => toggleJobs());
$("#closeJobs").addEventListener("click", () => toggleJobs(false));
$("#clearJobs").addEventListener("click", () => api("/api/jobs/clear", { body: {} }).then(pollJobs));
$("#prepareAll").addEventListener("click", () => api("/api/prepare", { body: {} }).then((r) => { toast(`Analysing ${r.analyse}, stems for ${r.stems}, converting ${r.convert}`); loadTracks(); pollJobs(); }).catch(fail));

// ── Export view ──────────────────────────────────────────────────────────────
const exp = { root: null, drives: [], plan: null };
// The card column can be folded away (the card glyph in the top bar); it opens by itself on wide windows.
function setCardOpen(on) {
  $(".app").classList.toggle("no-card", !on);
  $("#cardBtn").setAttribute("aria-pressed", String(on));
  try { localStorage.setItem("cardOpen", on ? "1" : "0"); } catch {}
  if (on) loadExport().catch(() => {});
  window.dispatchEvent(new Event("resize"));
}
// From Settings or the Deck view the card isn't on screen: the button then goes to the library with the card open.
$("#cardBtn").addEventListener("click", () => {
  if (!$("#view-library").classList.contains("active")) return showView("export");
  setCardOpen($(".app").classList.contains("no-card"));
});
function renderCardCount() { $("#cardCount").textContent = exp.root && exp.plan?.tracks ? String(exp.plan.tracks) : ""; }
// A rekordbox library we didn't write is never overwritten. Merging into it isn't built yet.
function foreignLibrary(why) {
  return h("div", { class: "suggest" },
    h("span", {}, why, " Exporting would replace it, so DKPRP won't."),
    h("button", { class: "ghost small", onclick: () => { exp.root = null; loadExport(); } }, "Choose another drive"));
}

// Files are copied as they are; these are the ones the deck can't decode.
// The read-back check after an export (usb::validate): every file on the card opened and compared with its
// source. Problems are found here, not in the booth.
function cardCheck(c) {
  if (!c) return null;
  if (!c.problems?.length) return h("div", { class: "ok-line" }, icon("check", "ic sm"), h("span", {}, `Checked: ${plural(c.files, "file")} on the card read back as written.`));
  return h("div", { class: "warn-line" }, icon("alert", "ic sm"),
    h("span", {}, `${plural(c.problems.length, "problem")} on the card: ${c.problems[0]}${c.problems.length > 1 ? ` (+${c.problems.length - 1} more)` : ""}. Export again, or try another drive.`,
      c.problems.length > 1 ? h("button", { class: "ghost small", onclick: () => notice("Card check", h("ul", { class: "plain" }, ...c.problems.map((x) => h("li", {}, x)))) }, "All") : null));
}
function deckWarnings(list) {
  if (!list || !list.length) return [];
  return [h("div", { class: "warn-line" }, h("b", {}, `${plural(list.length, "track")} won't play on the DECK001`), " (they're still copied, CDJs play them):"),
    h("div", { class: "warns" }, list.map((w) => h("div", { class: "muted" }, `${w.title}: ${w.problem}`)))];
}
const driveName = (d) => `${d.label || "Drive"} (${d.root})`;
async function loadExport() {
  const drives = await api(`/api/drives?all=${$("#allDrives").checked}`).catch(() => []);
  exp.drives = drives;
  if (!drives.some((d) => d.root === exp.root && !d.problem)) exp.root = null;
  $("#drives").replaceChildren(...(drives.length ? drives.map((d) => {
    // Drives the deck can't read (NTFS, APFS...) are shown, with the reason, but can't be chosen.
    const chosen = exp.root === d.root;
    const used = d.total ? (d.total - d.free) / d.total : 0;
    const c = h("button", { class: "card" + (chosen ? " chosen" : ""), disabled: !!d.problem, role: "radio", "aria-checked": String(chosen) },
      h("div", { class: "c-top" }, h("b", {}, driveName(d)), chosen ? h("span", { class: "c-sel" }, "Selected") : null),
      h("div", { class: "muted" }, `${d.removable ? "Removable" : "Fixed disk"} · ${d.filesystem}`),
      h("div", { class: "bar", title: `${Math.round(used * 100)}% used` }, h("i", { style: `width:${used * 100}%` })),
      h("div", { class: "muted tnum" }, `${fmtBytes(d.free)} free of ${fmtBytes(d.total)}`),
      d.problem ? h("div", { class: "alert-text" }, d.problem) : null,
      d.has_export ? h("div", { class: "muted" }, "Has a rekordbox library") : null);
    c.addEventListener("click", () => { exp.root = d.root; loadExport(); });
    return c;
  }) : [h("p", { class: "muted" }, "No removable drives")]));
  const lists = state.playlists.filter((p) => !p.is_folder);
  const ticked = new Set($$("#exportPlaylists input:checked").map((i) => +i.value));
  $("#exportPlaylists").replaceChildren(...(lists.length ? lists.map((p) => h("label", { class: "check" }, h("input", { type: "checkbox", value: p.id, checked: ticked.has(p.id) }), `${p.name} (${p.count})`))
    : [h("span", { class: "muted" }, "No playlists")]));
  $("#jogArt").checked = !!state.settings?.export_jog_art;
  updatePlan();
}
$$("input[name=scope]").forEach((r) => r.addEventListener("change", () => { $("#exportPlaylists").hidden = $("input[name=scope]:checked").value !== "playlists"; updatePlan(); }));
$("#exportPlaylists").addEventListener("change", updatePlan);
$("#includeStems").addEventListener("change", updatePlan);
// Covers for DECK001's jog display: a setting, so the choice carries over to the next export.
$("#jogArt").addEventListener("change", async (e) => {
  state.settings = await api("/api/settings", { method: "PUT", body: { export_jog_art: e.target.checked } });
});
$("#refreshDrives").addEventListener("click", loadExport);
$("#allDrives").addEventListener("change", loadExport);
function exportBody() {
  const scope = $("input[name=scope]:checked").value;
  const ids = scope === "playlists" ? $$("#exportPlaylists input:checked").map((i) => +i.value) : null;
  return { root: exp.root, playlist_ids: ids, include_stems: $("#includeStems").checked };
}
// The target box: which drive, and how much of it the export will fill.
function renderTarget(p) {
  const box = $("#exportTarget"), d = exp.drives.find((x) => x.root === exp.root);
  box.classList.toggle("set", !!d);
  if (!d) { box.replaceChildren(h("b", {}, "No drive"), h("span", { class: "muted" }, exp.drives.length ? "Choose one below" : "Insert a card or a USB stick")); return; }
  const used = d.total ? (d.total - d.free) / d.total : 0, need = p && d.total ? Math.min(1 - used, p.bytes / d.total) : 0;
  fill(box, h("span", { class: "t-label" }, "Target"), h("b", {}, driveName(d)),
    h("span", { class: "muted" }, `${d.filesystem} · ${fmtBytes(d.free)} free of ${fmtBytes(d.total)}`),
    h("div", { class: "bar", "aria-hidden": "true" }, h("i", { style: `width:${used * 100}%` }),
      p ? h("i", { class: p.fits ? "need" : "over", style: `left:${used * 100}%;width:${(p.fits ? need : 1 - used) * 100}%` }) : null),
    p ? h("span", { class: "muted tnum" }, p.fits ? `Uses up to ${fmtBytes(p.bytes)}, leaving about ${fmtBytes(Math.max(0, p.free - p.bytes))}` : `Needs ${fmtBytes(p.bytes)}, only ${fmtBytes(p.free)} free`) : null);
}
// The set strip: one playlist as the scope is a set, and the card column shows it the way it will play: the
// energy curve, the order with the transition verdict between each pair (click for the reasons), running
// time, the deck's load estimate, and "Order by" (ClubCraft's planner; undoable).
function setStrip(s) {
  const ts = s.tracks, n = ts.length;
  if (!n) return null;
  const W = 300, H = 36;
  const pts = s.energy.map((e, i) => `${(n > 1 ? i / (n - 1) : 0.5) * W},${H - 2 - ((e || 1) - 1) / 9 * (H - 6)}`);
  const curve = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  for (const [k, v] of Object.entries({ class: "set-curve", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": `Energy: ${s.energy.map((e) => e ?? "?").join(", ")}` })) curve.setAttribute(k, v);
  curve.innerHTML = `<polyline points="${pts.join(" ")}" fill="none" stroke="var(--accent)" stroke-width="2" vector-effect="non-scaling-stroke"/>` +
    pts.map((p) => `<circle cx="${p.split(",")[0]}" cy="${p.split(",")[1]}" r="2.5" fill="var(--accent)"/>`).join("");
  const v = s.verdicts, verdictText = v.no ? `${plural(v.no, "transition")} won't work` : v.ok ? `${v.ok} to check` : v.unknown === n - 1 ? "analyse the tracks to check the transitions" : "every transition works";
  const orderBy = (e) => openMenu(e.currentTarget, [{ head: "Order the set" },
    ...[["auto", "Balanced", "shuffle"], ["key", "By key", "key"], ["tempo", "By tempo", "clock"], ["energy", "Rising energy", "arrow-right"]].map(([by, label, ic]) => ({ icon: ic, label,
      run: async () => { try { const r = await api(`/api/sets/${s.playlist.id}/order`, { body: { by } }); toast(`${s.playlist.name} ordered ${label.toLowerCase()}`, r.undo); loadTracks(); updatePlan(); } catch (e) { fail(e); } } }))]);
  const rowsEl = [];
  ts.forEach((t, i) => {
    if (i > 0) {
      const tr = s.transitions[i - 1];
      rowsEl.push(h("button", { class: `set-tr ${tr ? tr.verdict : "unknown"}`, title: tr ? tr.reasons.map((r) => (r.ok ? "✓ " : "! ") + r.text).join("\n") : "Analyse both tracks to check this transition",
        "aria-label": tr ? `Transition ${tr.score} of 100` : "Transition unknown",
        onclick: (e) => tr && openMenu(e.currentTarget, [{ head: `${ts[i - 1].title || "?"} → ${t.title || "?"} · ${tr.beats / 4} bars · ${tr.score}` }, ...tr.reasons.map((r) => ({ icon: r.ok ? "check" : "alert", label: r.text, run: () => {} }))]) },
        h("i")));
    }
    rowsEl.push(h("div", { class: "set-row", onclick: () => openFocus(t.id) }, h("span", { class: "set-n" }, String(i + 1)), h("span", { class: "set-title" }, t.title || "Untitled"),
      h("span", { class: "set-meta" }, t.bpm ? fmtBpm(t.bpm) : "", " ", t.shifted_camelot || t.camelot || ""), readinessCell(t)));
  });
  return h("details", { class: "set-strip", open: true },
    h("summary", {}, h("b", {}, "Set · "), `${plural(n, "track")} · ${fmtDur(s.duration_s)} · ${verdictText}`),
    curve,
    h("div", { class: "set-tools" }, h("span", { class: "muted" }, `Loads in about ${Math.max(1, Math.round(s.load_s))} s on the deck`),
      h("button", { class: "ghost small", onclick: orderBy, title: "Reorder this playlist with the planner (undoable)" }, icon("shuffle", "ic sm"), " Order by…")),
    h("div", { class: "set-list" }, rowsEl));
}
let planSeq = 0;
// The dry run: what each track needs before you export. Nothing is written until you press Export.
function dryRun(p) {
  const rows = (p.details || []).filter((d) => d.notes.length);
  if (!p.details?.length) return null;
  const skipped = p.details.filter((d) => d.skipped).length;
  return h("details", { class: "dry-run", open: rows.some((d) => d.skipped || d.notes.some((n) => /can't be played|missing/.test(n))) ? true : null },
    h("summary", {}, rows.length ? `Check before exporting: ${plural(rows.length, "track")} with notes${skipped ? `, ${skipped} skipped` : ""}` : "Check before exporting: nothing to flag"),
    rows.length ? h("ul", {}, rows.map((d) => h("li", {}, h("b", {}, `${d.artist ? d.artist + " – " : ""}${d.title || "Untitled"}`), h("ul", {}, d.notes.map((n) => h("li", { class: d.skipped ? "alert-text" : "" }, n)))))) : null);
}
async function updatePlan() {
  const plan = $("#plan"), btn = $("#doExport"), seq = ++planSeq;
  btn.disabled = true; $("#doExport .eb-n").textContent = ""; btn.title = "Export"; btn.setAttribute("aria-label", "Export");
  plan.classList.remove("bad");
  renderTarget(null);
  if (!exp.root) { plan.textContent = ""; exp.plan = null; renderCardCount(); updateStatusCells(); return; }
  const body = exportBody();
  if (body.playlist_ids && !body.playlist_ids.length) { plan.textContent = "Tick at least one playlist."; return; }
  plan.textContent = "Working out the plan…";
  try {
    const p = await api("/api/export/plan", { body });
    if (seq !== planSeq) return;           // a newer choice is already being planned
    exp.plan = p;
    renderTarget(p);
    plan.classList.toggle("bad", !p.fits || !!p.target_problem || !!p.foreign_library);
    fill(plan,
      h("dl", { class: "kv" },
        h("dt", {}, "Tracks"), h("dd", {}, String(p.tracks)),
        h("dt", {}, "Playlists"), h("dd", {}, String(p.playlists)),
        h("dt", {}, "With stems"), h("dd", {}, body.include_stems ? String(p.with_stems) : "Stems off"),
        h("dt", {}, "Size"), h("dd", {}, `up to ${fmtBytes(p.bytes)} (${fmtBytes(p.free)} free)`),
        // Sampler kits: the DJ ticks which go on the stick (ui/sampler.js spPlanKits, POCKETDECK/samplers).
        h("dt", {}, "Sampler kits"), h("dd", {}, spPlanKits(p.samplers))),
      p.unanalysed ? h("div", { class: "muted" }, `${p.unanalysed} tracks aren't analysed yet; they'll be analysed during the export (slower).`) : null,
      p.set ? setStrip(p.set) : null,
      dryRun(p),
      ...deckWarnings(p.warnings),
      p.fits ? null : h("div", { class: "alert-text" }, h("b", {}, "Doesn't fit. "), "Choose fewer playlists or turn off stems."),
      p.target_problem ? h("div", { class: "alert-text" }, p.target_problem) : null,
      p.foreign_library ? foreignLibrary(p.foreign_library) : null,
      !p.tracks ? h("div", { class: "muted" }, "Nothing to export.") : null);
    const busy = state.jobs.some((j) => j.kind === "export" && isActive(j));
    btn.disabled = !p.fits || !p.tracks || !!p.target_problem || !!p.foreign_library || busy;
    const d = exp.drives.find((x) => x.root === exp.root);
    if (!btn.disabled) { $("#doExport .eb-n").textContent = String(p.tracks); btn.title = `Export ${plural(p.tracks, "track")} to ${d?.label || d?.root || "drive"}`; btn.setAttribute("aria-label", btn.title); }
    renderCardCount(); updateStatusCells();
  } catch (e) { if (seq === planSeq) plan.textContent = e.message; }
}
$("#doExport").addEventListener("click", async () => {
  $("#doExport").disabled = true;
  await api("/api/export", { body: exportBody() }).catch(fail);
  pollJobs();
});

// ── Deck view (DECK001) ──────────────────────────────────────────────────────
// Firmware for the Raspberry Pi 4 deck: installed straight over the USB-C cable (src/deck_link.rs, deck 2.2.135+),
// or put on a USB stick (src/firmware.rs). MIDI learn lives here too (ui/midi.js).
const newer = (a, b) => { const x = a.split(".").map(Number), y = (b || "0.0.0").split(".").map(Number); for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return x[i] > y[i]; return false; };
async function checkDeck() {
  [state.firmware, state.deck] = await Promise.all([api("/api/firmware").catch(() => []), api("/api/deck/status").catch((e) => ({ reachable: false, error: e.message }))]);
  renderDeckPill();
}
function renderDeckPill() {
  const d = state.deck, newest = state.firmware?.[0], ok = !!d?.reachable;
  $("#deckDot").className = "dot corner" + (ok ? " ok" : "");
  $("#deckPillLabel").textContent = ok ? `DECK001 ${d.running} connected` : newest ? `DECK001 firmware ${newest.version} ready` : "DECK001";
  $("#deckPill").title = ok ? `DECK001 ${d.running} on USB-C${newest && newer(newest.version, d.running) ? ` · ${newest.version} ready to install` : ""} (opens Deck)`
    : `DECK001 not connected${newest ? ` · firmware ${newest.version} ready` : ""} (opens Deck)`;
}
let pairWatch = null;
function renderDeckConn() {
  const d = state.deck || {}, box = $("#deckConn");
  if (!d.reachable) {
    fill(box, h("div", { class: "conn-row" }, h("span", { class: "dot" }), h("span", {}, h("b", {}, "Not connected. "),
      "Plug this PC into the deck's USB-C port. Needs deck firmware 2.2.135 or newer (see below).")));
    return;
  }
  const pairing = !!pairWatch;
  fill(box,
    h("div", { class: "conn-row" }, h("span", { class: "dot ok" }),
      h("span", {}, h("b", {}, `DECK001 ${d.running}`), " · USB-C", d.paired_here ? " · paired" : ""),
      h("span", { class: "spacer" }),
      !d.paired_here ? h("button", { class: "primary small", disabled: pairing, onclick: pairDeck }, pairing ? "Waiting for the deck…" : "Pair") : null),
    !d.dev ? h("div", { class: "alert-text" }, "DEV SOURCE UPDATES is off on the deck: turn it on in Settings › UPDATES.") : null,
    d.allowed === false ? h("div", { class: "alert-text" }, "INSTALL FROM DKPRP is off on the deck (it starts off): turn it on in Settings › UPDATES, next to DEV SOURCE UPDATES.") : null,
    d.install?.state === "waiting" ? h("div", { class: "alert-text" }, "Waiting: stop playback on the deck and it installs.") : null,
    pairing ? h("div", { class: "pair-code" }, "On the deck: Settings › UPDATES. Check the code ", h("b", { class: "tnum" }, pairWatch.code), " and press PAIR.") : null);
}
async function pairDeck() {
  try {
    const r = await api("/api/deck/pair", { body: {} });
    const started = Date.now();
    pairWatch = { code: r.code };
    renderDeckConn();
    const tick = async () => {
      state.deck = await api("/api/deck/status").catch(() => state.deck);
      if (state.deck?.paired_here) { pairWatch = null; toast("Paired with DECK001"); return loadDeck(); }
      if (Date.now() - started > 3 * 60e3) { pairWatch = null; toast("Pairing timed out: press Pair again", null, true); return loadDeck(); }
      setTimeout(tick, 2000);
    };
    setTimeout(tick, 2000);
  } catch (e) { pairWatch = null; fail(e); renderDeckConn(); }
}
async function loadDeck() {
  await checkDeck();
  renderDeckConn();
  const drives = await api("/api/drives").catch(() => []);
  const d = state.deck || {}, list = state.firmware;
  const usable = drives.filter((x) => !x.problem);
  const busy = state.jobs?.some((j) => j.kind === "deck_install" && isActive(j));
  fill($("#fwList"), list.length ? list.map((f, i) => {
    const running = d.reachable && d.running === f.version;
    const canInstall = d.reachable && d.paired_here && d.dev && d.allowed && newer(f.version, d.running) && !busy;
    const why = !d.reachable ? "Connect the deck over USB-C" : !d.paired_here ? "Pair with the deck first" : !d.dev ? "Turn on DEV SOURCE UPDATES on the deck"
      : !d.allowed ? "Turn on INSTALL FROM DKPRP on the deck"
      : !newer(f.version, d.running) ? `The deck runs ${d.running}` : busy ? "An install is running" : `Install ${f.version} on DECK001`;
    const sel = h("select", { "aria-label": `USB stick for ${f.version}` },
      ...(usable.length ? usable.map((x) => h("option", { value: x.root }, `${x.label || "USB"} (${x.root.replace(/\\$/, "")})`))
                        : [h("option", { value: "" }, "No USB stick")]));
    return h("div", { class: "fw-row" + (i === 0 ? " newest" : "") },
      h("div", { class: "fw-id" }, h("b", { class: "tnum" }, f.version),
        h("span", { class: "muted small-print" }, running ? "running on the deck" : `${f.name} · ${(f.bytes / 1e6).toFixed(1)} MB${i === 0 ? " · newest" : ""}`)),
      h("button", { class: (canInstall ? "primary" : "ghost") + " small", disabled: !canInstall, title: why, onclick: async () => {
        try { await api("/api/deck/install", { body: { name: f.name } }); pollJobs(); loadDeck(); } catch (e) { fail(e); }
      } }, "Install"),
      sel,
      h("button", { class: "ghost small", disabled: !usable.length, title: "Copy to the stick's root for BUILD & INSTALL on the deck", onclick: async (e) => {
        if (!sel.value) return;
        e.target.disabled = true;
        try {
          const r = await api("/api/firmware/to_stick", { body: { name: f.name, root: sel.value } });
          toast(`${f.name} is on the stick. On the deck: Settings › Updates › DEV SOURCE UPDATES › BUILD & INSTALL`);
          if (r.others?.length) toast(`The stick also has ${r.others.join(", ")}: pick ${f.version} on the deck`, null, true);
        } catch (err) { fail(err); }
        e.target.disabled = false;
      } }, "Put on stick"),
      h("button", { class: "tb small", "aria-label": `Remove ${f.version} from DKPRP`, title: "Remove from DKPRP (not from the deck or any stick)", onclick: async () => {
        await api(`/api/firmware/${encodeURIComponent(f.name)}`, { method: "DELETE" }).catch(fail);
        loadDeck();
      } }, icon("x", "ic sm")));
  }) : [h("p", { class: "muted" }, "No firmware yet. Add a release ZIP (DECK001_vX.Y.Z.zip).")]);
}
async function addFirmware(body) {
  try {
    const r = await api("/api/firmware", { body });
    toast(`DECK001 ${r.version} checked (${r.files} files, every SHA-256 matches)`);
    loadDeck();
  } catch (e) { fail(e); }
}
$("#deckRefresh").addEventListener("click", loadDeck);
$("#deckPill").addEventListener("click", () => showView("deck"));
$("#fwAdd").addEventListener("click", () => $("#fwFile").click());
$("#fwFile").addEventListener("change", async () => {
  const f = $("#fwFile").files[0];
  if (!f) return;
  const fd = new FormData(); fd.append("file", f);
  $("#fwFile").value = "";
  await addFirmware(fd);
});

// ── Settings view ────────────────────────────────────────────────────────────
async function loadSettings() {
  state.settings = await api("/api/settings");
  const f = $("#settingsForm");
  for (const [k, v] of Object.entries(state.settings)) {
    const el = f.elements[k];
    if (!el) continue;
    if (el.type === "checkbox") el.checked = !!v; else el.value = v;
  }
  renderOscSettings();
  state.system = await api("/api/system");
  await loadModels();
  const hist = await api("/api/history");
  $("#history").replaceChildren(...(hist.length ? hist.slice(0, 60).map((r) => h("div", { class: "h" },
    h("span", { class: "when" }, new Date(r.at * 1000).toLocaleString()),
    h("span", { class: "what" }, r.action.replaceAll("_", " ")),
    r.can_undo ? h("button", { class: "ghost small", onclick: () => doUndo(r.id).then(loadSettings) }, "Undo") : null))
    : [h("p", { class: "muted" }, "No changes yet.")]));
}
function renderSystem() {
  const s = state.system, m = state.models?.stems_model;
  // The stems model (174 MB) isn't in the installer on Windows and Linux: fetched once, checked against the build's hash.
  const model = !m ? "…" : m.present ? h("span", { class: "ok-text" }, icon("check", "ic sm"), "Ready")
    : m.job ? h("span", { class: "muted" }, `Downloading ${Math.round(m.job.progress * 100)}% · ${m.job.message}`)
    : h("span", { class: "row-btns" }, h("span", { class: "muted" }, m.fetchable ? `Not downloaded (${m.bytes ? Math.round(m.bytes / 1e6) + " MB" : "174 MB"}, once)` : "Not found"),
        m.fetchable ? h("button", { class: "small primary", onclick: () => api("/api/models", { body: {} }).then(() => { toast("Downloading the stems model"); pollJobs(); loadModels(); }).catch(fail) }, "Download") : null,
        !m.fetchable ? h("span", { class: "muted" }, `Put htdemucs.onnx in ${m.dir || "the models folder"}`) : null);
  // The practice engine plays through the server's own audio output (tempo, transpose, stems mixer, click); the browser
  // player is the fallback when no output opens, or when chosen here.
  const forced = (() => { try { return localStorage.getItem("player") === "browser"; } catch { return false; } })();
  const playerRow = h("span", { class: "row-btns" },
    h("span", { class: player.engine ? "ok-text" : "muted" }, player.engine ? `Practice engine · ${player.deviceName}` : `Browser player${player.error ? ` (${player.error})` : ""}`),
    h("button", { class: "small", title: forced ? "Use the practice engine again (needs a reload)" : "Use the browser's player instead of the practice engine (needs a reload)",
      onclick: () => { try { forced ? localStorage.removeItem("player") : localStorage.setItem("player", "browser"); } catch {} location.reload(); } }, forced ? "Use the practice engine" : "Use the browser player"));
  // The RoFormer engine (Watershed's model): optional, GPU, fetched once from its original source.
  const rf = state.models?.roformer;
  $("#roformerRow").replaceChildren(...[h("span", { class: "k" }, "RoFormer model"),
    !rf ? h("span", {}, "…") : !rf.built ? h("span", { class: "muted" }, "Not in this build")
      : rf.present ? h("span", { class: "ok-text" }, icon("check", "ic sm"), "Ready")
      : rf.job ? h("span", { class: "muted" }, `Downloading ${Math.round(rf.job.progress * 100)}% · ${rf.job.message}`)
      : h("span", { class: "row-btns" }, h("span", { class: "muted", title: "The model's author declares no licence, so it is downloaded from where it is published, checked, converted here and never bundled" }, `Not downloaded (${Math.round(rf.bytes / 1e6)} MB once, 350 MB kept)`),
          h("button", { class: "small primary", onclick: () => api("/api/models/roformer", { body: {} }).then(() => { toast("Downloading the RoFormer model"); pollJobs(); loadModels(); }).catch(fail) }, "Download")),
    rf && !rf.present && state.settings?.stems_engine === "roformer" ? h("span", { class: "muted note" }, state.models?.stems_model?.present ? "Until it is here, stems are made with htdemucs." : "Until it is here, stems are made with NEEDLE001 (built in).") : null,
    h("span", { class: "muted note" }, "Needs a GPU with Vulkan (Windows, Linux) or Metal (macOS). About 1 to 2 minutes for a song.")].filter(Boolean));
  $("#system").replaceChildren(h("span", { class: "k" }, "Application"), h("span", {}, `DKPRP ${s.version || ""}`),
    h("span", { class: "k" }, "Player"), playerRow,
    h("span", { class: "k" }, "Device"), h("span", {}, "DECK001"),
    h("span", { class: "k" }, "Stems model"), state.settings?.stems_engine === "needle" && m && !m.present
      ? h("span", { class: "muted" }, "Not needed: Needle (NEEDLE001) is built in")
      : m && !m.present && !m.job ? h("span", { class: "row-btns" }, model, h("span", { class: "muted" }, "Until then, stems are made with NEEDLE001 (built in).")) : model,
    h("span", { class: "k" }, "Library and stems"), h("span", {}, s.data_dir || ""));
}
// Settings > Models: one row per model. "Installed" is the file; "Runs" is the last check, which runs the model
// on a test signal (src/modelcheck.rs). A failed check shows its error text in full.
function renderModelDiag() {
  const d = state.modelDiag;
  if (!d) return;
  const mb = (n) => n ? `${Math.round(n / 1e6)} MB` : "";
  const runs = (m) => {
    const c = m.check;
    if (d.job) return h("span", { class: "muted" }, d.job.message === m.id ? "Checking…" : c ? (c.ok ? `${c.backend} · ${(c.ms / 1000).toFixed(1)} s` : "Failed") : "Waiting");
    if (!m.installed) return h("span", { class: "muted" }, m.source === "not in this build" ? "Not in this build" : "Not installed");
    if (!c) return h("span", { class: "muted" }, "Not checked yet");
    return c.ok ? h("span", { class: "ok-text", title: c.detail }, icon("check", "ic sm"), `${c.backend} · ${(c.ms / 1000).toFixed(1)} s`)
                : h("span", { class: "bad-text" }, "Failed");
  };
  const file = (m) => {
    if (m.source !== "download") return m.source === "in the app" ? "In the app" : "";
    if (!m.installed) return mb(m.bytes);
    const sha = m.check?.sha256;
    const whole = !sha ? "" : !m.pinned_sha256 ? " · hash not pinned in this build" : sha === m.pinned_sha256 ? " · hash matches" : " · HASH DIFFERS";
    return mb(m.bytes) + whole;
  };
  // Two lines per model (the panel is narrow): name and whether it runs, then what it is for and its file.
  const rows = d.models.map((m) => h("div", { class: "diag-row" },
    h("b", {}, m.name), runs(m),
    h("span", { class: "muted" }, [m.used_for, file(m)].filter(Boolean).join(" · ")),
    m.check && !m.check.ok && m.installed && !d.job ? h("span", { class: "diag-err" }, m.check.error) : null));
  $("#modelsDiag").replaceChildren(...rows, h("p", { class: "muted note" }, `Folder: ${d.dir}`));
  $("#modelsCheck").disabled = !!d.job;
  $("#modelsCheck").textContent = d.job ? "Checking…" : "Check";
}
function loadModelDiag() { return api("/api/models/diagnostics").then((d) => { state.modelDiag = d; renderModelDiag(); }).catch(() => {}); }
$("#modelsCheck").addEventListener("click", () => api("/api/models/diagnostics", { body: {} }).then(() => { pollJobs(); loadModelDiag(); }).catch(fail));
function loadModels() { loadModelDiag(); return api("/api/models").then((m) => { state.models = m; renderSystem(); }).catch(() => {}); }
$("#settingsForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target, v = {};
  for (const el of f.elements) {
    if (!el.name) continue;
    v[el.name] = el.type === "checkbox" ? el.checked : el.type === "number" ? +el.value : el.value;
  }
  try {
    await api("/api/settings", { method: "PUT", body: v });
    toast("Settings saved");
  } catch (err) { fail(err); }
});

// The mouse's back button (button 3) leaves the open track, like the back arrow.
addEventListener("mouseup", (e) => { if (e.button === 3 && state.focus) { e.preventDefault(); setFocus(false); } });
addEventListener("auxclick", (e) => { if (e.button === 3 && state.focus) e.preventDefault(); });   // no browser history jump

// ── Keyboard ─────────────────────────────────────────────────────────────────
addEventListener("keydown", (e) => {
  const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName);
  if (!$("#modal").hidden) return;                   // the prompt handles its own keys
  if ((e.ctrlKey || e.metaKey) && e.key === "z" && !typing && state.lastUndo) { e.preventDefault(); doUndo(state.lastUndo); return; }
  if (e.altKey && e.key >= "1" && e.key <= "5") { e.preventDefault(); showView(["library", "export", "deck", "settings", "sampler"][+e.key - 1]); return; }
  if (e.key === "Backspace" && !typing && state.focus) { e.preventDefault(); if (state.sel) return setSel(null); return setFocus(false); }   // back from the open track
  if (e.key === "Escape" && !typing) {
    if (!$("#jobsPanel").hidden) return toggleJobs(false);
    if (!$("#playlistsBox").hidden) return setPlaylistsOpen(false);
    if (state.focus && state.sel) return setSel(null);
    if (state.focus) return setFocus(false);
    if (!$("#view-library").classList.contains("active")) return showView("library");
  }
  if (typing || !$("#view-library").classList.contains("active")) return;
  if (e.key === "/") { e.preventDefault(); $("#search").focus(); return; }
  if (e.key === " " && state.current) { e.preventDefault(); togglePlay(); }
  if (e.key === "Delete" && state.selected.size) removeSelected().catch(fail);
  if ((e.ctrlKey || e.metaKey) && e.key === "a") { e.preventDefault(); state.selected = new Set(state.view.map((t) => t.id)); renderTracks(); }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (state.current && e.key >= "1" && e.key <= "8") padPress(+e.key);
  if (state.current && state.focus && (e.key === "," || e.key === ".")) { e.preventDefault(); return stepTrack(e.key === "," ? -1 : 1); }
  if (state.current && state.focus && state.sel && e.key === "Enter" && document.activeElement?.tagName !== "BUTTON") { e.preventDefault(); saveLoop(); }
  if (state.current && (e.key === "m" || e.key === "M")) addMemory(player.currentTime * 1000).catch(fail);
  if (state.current && state.focus && (e.key === "l" || e.key === "L")) toggleLoop();
  if (state.current && (e.key === "i" || e.key === "I")) setMixPoints({ mix_in_ms: Math.round(snapToBeat(player.currentTime * 1000)) });
  if (state.current && (e.key === "o" || e.key === "O")) setMixPoints({ mix_out_ms: Math.round(snapToBeat(player.currentTime * 1000)) });
  if (state.current && (e.code === "BracketLeft" || e.code === "BracketRight")) {
    e.preventDefault();
    gridNudge((e.code === "BracketLeft" ? -1 : 1) * (e.shiftKey ? 10 : 1));
  }
});

// ── Drag to resize: the sidebar and the track panel ─────────────────────────
// A thin handle on the edge: drag it, or focus it and use the arrow keys (Shift = bigger steps); double-click resets.
// The width is kept in the browser (localStorage) and set as a CSS variable, so everything that follows it moves with it.
function makeResizer(handle, { name, label, cssVar, min, max, edge, defaultPx }) {
  const root = document.documentElement;
  const current = () => parseFloat(getComputedStyle(root).getPropertyValue(cssVar)) || defaultPx;
  const clamp = (v) => Math.round(Math.max(min, Math.min(max(), v)));
  const set = (px, save = false) => {
    px = clamp(px);
    root.style.setProperty(cssVar, `${px}px`);
    handle.setAttribute("aria-valuenow", String(px));
    if (save) { try { localStorage.setItem(`size-${name}`, String(px)); } catch {} }
  };
  handle.setAttribute("role", "separator"); handle.setAttribute("aria-orientation", "vertical");
  handle.setAttribute("aria-label", label); handle.tabIndex = 0;
  handle.setAttribute("aria-valuemin", String(min));
  handle.title = `${label} (drag, or arrow keys; double-click to reset)`;
  try { const saved = parseFloat(localStorage.getItem(`size-${name}`)); if (saved) set(saved); } catch {}
  handle.setAttribute("aria-valuenow", String(clamp(current())));
  handle.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
    const x0 = e.clientX, w0 = current();
    handle.classList.add("drag"); document.body.classList.add("resizing");
    const move = (m) => set(w0 + (edge === "right" ? m.clientX - x0 : x0 - m.clientX));
    const up = () => {
      handle.removeEventListener("pointermove", move); handle.removeEventListener("pointerup", up); handle.removeEventListener("pointercancel", up);
      handle.classList.remove("drag"); document.body.classList.remove("resizing");
      set(current(), true); window.dispatchEvent(new Event("resize"));      // the waveforms follow the new width
    };
    handle.addEventListener("pointermove", move); handle.addEventListener("pointerup", up); handle.addEventListener("pointercancel", up);
  });
  handle.addEventListener("keydown", (e) => {
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!d) return;
    e.preventDefault();
    set(current() + d * (edge === "right" ? 1 : -1) * (e.shiftKey ? 64 : 16), true);
    window.dispatchEvent(new Event("resize"));
  });
  handle.addEventListener("dblclick", () => {
    root.style.removeProperty(cssVar);
    try { localStorage.removeItem(`size-${name}`); } catch {}
    handle.setAttribute("aria-valuenow", String(clamp(current())));
    window.dispatchEvent(new Event("resize"));
  });
}
{
  const panelHandle = h("div", { class: "resizer resizer-panel" });
  $("#view-export").before(panelHandle);
  makeResizer(panelHandle, { name: "panel", label: "Resize the card", cssVar: "--panel-w", min: 280, max: () => Math.max(380, innerWidth - 640), edge: "left", defaultPx: 380 });
}

async function refreshAll() {
  await loadPlaylists(); await loadTracks();
  if (state.current) openTrack(state.current.id);
  if ($("#view-sampler").classList.contains("active")) samplerReload().catch(fail);   // an undo may have changed a kit
  if (exp.root && exp.plan?.samplers?.kits?.length) updatePlan();                      // or which kits go on the stick
}
renderTracks();
renderDeckPill();
refreshAll().then(() => {
  pollJobs();
  let open = innerWidth >= 1100;
  try { if (localStorage.getItem("cardOpen") === "0") open = false; } catch {}
  setCardOpen(open);
}).catch(fail);
api("/api/system").then((s) => { state.system = s; renderSystem(); }).catch(() => {});
api("/api/settings").then((s) => { state.settings = s; renderTracks(); }).catch(() => {});
checkDeck();
