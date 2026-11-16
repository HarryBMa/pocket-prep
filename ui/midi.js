// Controller mapper (DECK001 view). Touch a control on a MIDI controller plugged into this computer: it appears as a
// tile. Give it a role (what it does). The profile (src/controllers.rs, <data>/controllers/<id>.json) describes the
// controller; every change is saved and compiled into the deck's own map (<data>/midi/<id>.map), which the export
// copies to the stick. Roles the deck can't do yet are kept and listed as left out, with the reason.
// Loaded after app.js: uses its helpers (h, fill, $, api, toast, fail, icon, ask).

const M = {
  built: false, roles: [], role: {}, kinds: [], values: [], profiles: [], oldMaps: [],
  inputs: [], open: null, prof: null, saved: true, sel: null, tab: "map",
  learnRole: null,          // { role, deck }: the next control touched gets this role
  guide: null,              // { i, steps }: guided setup
  live: new Map(),          // control key -> { values: [], last, t, firstT }
  infer: new Set(),         // ids of controls whose kind is still being worked out from what they send
  seq: 0, timer: null, saveTimer: null, undo: [], leftOut: [], mapText: "", lastTest: null, flash: new Map(),
};
const COLS = 16;
const GUIDE = ["deck.play", "deck.cue", "deck.sync", "deck.tempo.fine", "deck.loop.toggle", "deck.loop.size", "deck.beatjump",
               "deck.hotcue.1", "deck.hotcue.2", "deck.hotcue.3", "deck.hotcue.4", "browse.step", "browse.load"];
const VALUE_LABEL = { gate: "Button (note)", absolute_gate: "Button (CC 127 / 0)", relative_twos: "Encoder (1 up, 127 down)",
  relative_binary: "Encoder (1 up, 65 down)", relative_center: "Encoder (centred on 64)", absolute: "Position (fader / knob, 0-127)" };
const KIND_LABEL = { button: "Button", pad: "Pad", encoder: "Encoder", knob: "Knob", fader: "Fader", platter: "Jog wheel", touch: "Touch" };
const keyOf = (e) => `${e.msg || e.kind}-${e.channel}-${e.number}`;
const ctlKey = (c) => `${c.msg}-${c.channel}-${c.number}`;
const msgText = (c) => `${c.msg === "cc" ? "CC" : "Note"} ${c.number} · ch ${c.channel}`;
const gives = (v) => (v === "gate" || v === "absolute_gate" ? "button" : v === "absolute" ? "absolute" : "relative");
const deckOf = (c) => c.deck || M.prof?.deck || "a";
const roleOn = (r) => !!M.role[r]?.action;
const nameOf = (c) => c.label || (c.role ? `${M.role[c.role]?.label}` : msgText(c));

// ── Panel ────────────────────────────────────────────────────────────────────
function cmPanel() {
  const tab = (id, label) => h("button", { "data-cmtab": id, "aria-pressed": String(M.tab === id), onclick: () => cmTab(id) }, label);
  return h("section", { class: "panel cm", id: "cmPanel", "aria-label": "Controller mapper", tabindex: "-1" },
    h("div", { class: "panel-head" }, h("h2", {}, "Controllers"), h("span", { class: "tag" }, "MIDI"), h("span", { class: "spacer" }),
      h("button", { class: "ghost small", id: "cmUndo", title: "Undo the last change (Ctrl+Z)", onclick: cmUndo, disabled: true }, "Undo")),
    h("div", { class: "cm-row" },
      h("label", { class: "field" }, "Plugged in ", h("select", { id: "cmInput", onchange: (e) => cmOpen(e.target.value).catch(fail) })),
      h("button", { class: "tb small", "aria-label": "Look for MIDI controllers again", title: "Look again", onclick: () => cmInputs().catch(fail) }, icon("refresh", "ic sm")),
      h("label", { class: "field" }, "Profile ", h("select", { id: "cmProfile", onchange: (e) => cmChooseProfile(e.target.value).catch(fail) })),
      h("button", { class: "tb small", id: "cmMore", "aria-label": "Profile settings", title: "Name, ports, start and stop messages, delete", onclick: cmSettings }, icon("more", "ic sm")),
      h("output", { id: "cmLast", class: "cm-last", "aria-live": "polite" })),
    h("div", { class: "cm-row" }, h("div", { class: "seg", role: "group", "aria-label": "View" }, tab("map", "Map"), tab("test", "Test"), tab("deck", "Deck map")),
      h("span", { id: "cmSaved", class: "muted cm-saved" })),
    h("div", { id: "cmBody" }));
}

async function midiInit() {
  if (!M.built) {
    const anchor = $("#deckMidi");
    if (!anchor) return;
    anchor.append(cmPanel());
    M.built = true;
    $("#cmPanel").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "z" && !/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) { e.preventDefault(); cmUndo(); }
      if (e.key === "Escape" && (M.learnRole || M.guide)) { e.stopPropagation(); M.learnRole = null; M.guide = null; cmRender(); }
    });
  }
  await cmLoadList();
  await cmInputs();
  cmRender();
  cmPoll();
}

async function cmLoadList() {
  const r = await api("/api/controllers");
  Object.assign(M, { roles: r.roles, kinds: r.kinds, values: r.values, profiles: r.profiles, oldMaps: r.old_maps });
  M.role = Object.fromEntries(r.roles.map((x) => [x.id, x]));
  cmRenderProfiles();
}

async function cmInputs() {
  const r = await api("/api/midi/inputs");
  M.inputs = r.inputs; M.open = r.open;
  fill($("#cmInput"), h("option", { value: "" }, r.inputs.length ? "Choose a controller" : "No MIDI controller found"),
    r.inputs.map((n) => h("option", { value: n, selected: n === r.open ? true : null }, n)));
  if (!r.open && r.inputs.length === 1) await cmOpen(r.inputs[0]);
}

async function cmOpen(name) {
  const r = await api("/api/midi/open", { body: { name } });
  M.open = r.open;
  $("#cmInput").value = r.open || "";
  $("#cmLast").textContent = r.open ? "Listening. Touch a control." : "";
  if (!r.open) return;
  // The profile that claims this controller, else a new one named after it (saved once something is mapped).
  const found = (await api(`/api/controllers/for_port?port=${encodeURIComponent(r.open)}`)).profile;
  if (found) { cmSetProfile(found, true); cmSendList(found.init); }
  else if (!M.prof || (M.prof.controls.length && !M.prof.match.port.includes(r.open))) cmNewProfile(r.open.replace(/^\d+-\s*/, ""), r.open);
  else if (!M.prof.match.port.includes(r.open)) { M.prof.match.port = [r.open]; }
  cmRender();
}

function cmRenderProfiles() {
  const cur = M.prof?.id;
  const known = M.profiles.some((p) => p.id === cur);
  fill($("#cmProfile"),
    M.profiles.map((p) => h("option", { value: p.id, selected: p.id === cur ? true : null }, p.name)),
    M.prof && !known ? h("option", { value: cur, selected: true }, `${M.prof.name} (new)`) : null,
    h("option", { value: "\u0000new" }, "New profile…"),
    M.oldMaps.length ? h("optgroup", { label: "Maps from the old MIDI learn" },
      M.oldMaps.map((m) => h("option", { value: `\u0000map:${m}` }, `Convert ${m}.map`))) : null);
}

function cmNewProfile(name, port) {
  cmSetProfile({ format: "dkprp-controller", version: 1, id: "", name, maker: null, match: { port: port ? [port] : [] },
    feedback_port: null, init: [], end: [], autoload: true, deck: "a", source: { kind: "learned" }, controls: [] }, false);
}

function cmSetProfile(p, saved) {
  M.prof = p; M.saved = saved; M.sel = null; M.undo = []; M.infer.clear(); M.learnRole = null; M.guide = null;
  cmRenderProfiles();
  cmCompile();
}

async function cmChooseProfile(v) {
  if (v === "\u0000new") {
    const n = await ask("Name of the new controller profile", M.open?.replace(/^\d+-\s*/, "") || "My controller", "Create");
    if (n) cmNewProfile(n.trim(), M.open);
    else cmRenderProfiles();
  } else if (v.startsWith("\u0000map:")) {
    const p = await api("/api/controllers/from_map", { body: { name: v.slice(5) } });
    if (M.open && !p.match.port.length) p.match.port = [M.open];
    cmSetProfile(p, false);
    await cmSaveNow(`Converted ${v.slice(5)}.map into a profile`);
    await cmLoadList();
  } else if (v) {
    cmSetProfile(await api(`/api/controllers/${encodeURIComponent(v)}`), true);
  }
  cmRender();
}

// ── Changes: every one can be undone, and is saved ───────────────────────────
function cmChange(fn, message) {
  M.undo.push(JSON.stringify(M.prof));
  if (M.undo.length > 60) M.undo.shift();
  fn(M.prof);
  M.saved = false;
  cmRender();
  clearTimeout(M.saveTimer);
  M.saveTimer = setTimeout(() => cmSaveNow().catch(fail), 350);
  if (message) {
    const t = h("div", { class: "toast", role: "status" }, message, h("button", { onclick: () => { t.remove(); cmUndo(); } }, "Undo"));
    $("#toasts").append(t); setTimeout(() => t.remove(), 7000);
  }
}
function cmUndo() {
  const prev = M.undo.pop();
  if (!prev) return;
  M.prof = JSON.parse(prev);
  if (M.sel && !M.prof.controls.some((c) => c.id === M.sel)) M.sel = null;
  M.saved = false;
  cmRender();
  clearTimeout(M.saveTimer);
  M.saveTimer = setTimeout(() => cmSaveNow().catch(fail), 150);
}
async function cmSaveNow(message) {
  if (!M.prof) return;
  if (!M.prof.id) M.prof.id = M.prof.name;
  const r = await api(`/api/controllers/${encodeURIComponent(M.prof.id)}`, { method: "PUT", body: M.prof });
  // Keep the UI's own ids and selection; take the server's checked values.
  M.prof = r.profile; M.leftOut = r.left_out; M.mapText = r.map_text; M.saved = true;
  if (!M.profiles.some((p) => p.id === r.profile.id)) await cmLoadList(); else cmRenderProfiles();
  cmRenderStatus();
  if (M.tab === "deck") cmRenderBody();
  if (message) toast(message);
}
async function cmCompile() {
  if (!M.prof) return;
  try {
    const r = await api("/api/controllers/compile", { body: { ...M.prof, id: M.prof.id || M.prof.name } });
    M.leftOut = r.left_out; M.mapText = r.map_text;
    cmRenderStatus();
    if (M.tab === "deck") cmRenderBody();
  } catch {}
}

// ── Controls ─────────────────────────────────────────────────────────────────
function cmFreeCell(w = 2, hgt = 2) {
  const used = (c, r) => M.prof.controls.some((x) => x.pos && c < x.pos[0] + x.pos[2] && x.pos[0] < c + w && r < x.pos[1] + x.pos[3] && x.pos[1] < r + hgt);
  for (let r = 0; r < 60; r += 1) for (let c = 0; c + w <= COLS; c += 1) if (!used(c, r)) return [c, r, w, hgt];
  return [0, 0, w, hgt];
}

// What a control is, from what it has sent: notes are buttons (pads when the velocity varies); a CC that only sends
// 127 / 0 is a button; small steps around 0 or 128 are an endless encoder (two's complement), around 64 / 0 a
// sign-and-magnitude one, around 64 a centred one; many different values in a row are a fader or knob.
function cmInfer(msg, values) {
  if (msg === "note") {
    const on = values.filter((v) => v > 0);
    return { kind: new Set(on).size > 2 ? "pad" : "button", value: "gate" };
  }
  const d = new Set(values);
  if ([...d].every((v) => v === 0 || v === 127) || (d.size <= 2 && d.has(0))) return { kind: "button", value: "absolute_gate" };
  const twos = values.every((v) => v <= 15 || v >= 113), bin = values.every((v) => v <= 15 || (v >= 65 && v <= 79));
  const centre = values.every((v) => v >= 50 && v <= 78) && !d.has(64) && values.length >= 2;
  if (centre && d.size <= 6) return { kind: "encoder", value: "relative_center" };
  if (values.length >= 2 && twos && values.some((v) => v >= 113) && d.size <= 8) return { kind: "encoder", value: "relative_twos" };
  if (values.length >= 2 && bin && values.some((v) => v >= 65) && d.size <= 8) return { kind: "encoder", value: "relative_binary" };
  if (twos && values.every((v) => v <= 15) && d.size <= 3 && values.length >= 2) return { kind: "encoder", value: "relative_twos" };
  return { kind: d.size > 2 ? "knob" : "button", value: d.size > 2 ? "absolute" : "absolute_gate" };
}

function cmFind(e) { return M.prof?.controls.find((c) => c.msg === e.kind && c.channel === e.channel && c.number === e.number); }

function cmAddControl(e) {
  const g = cmInfer(e.kind, M.live.get(keyOf(e))?.values || [e.value]);
  const c = { id: `${e.kind}-${e.channel}-${e.number}`, label: null, kind: g.kind, msg: e.kind, channel: e.channel, number: e.number,
              value: g.value, role: null, deck: null, led: null, pos: cmFreeCell(g.kind === "fader" ? 1 : 2, g.kind === "fader" ? 4 : 2) };
  M.prof.controls.push(c);
  M.infer.add(c.id);
  return c;
}

// A role belongs to one control per deck: giving it to another control takes it from the first.
function cmAssign(p, c, roleId, deck) {
  const d = deck || (M.role[roleId]?.deck_role ? deckOf(c) : null);
  for (const o of p.controls) if (o !== c && o.role === roleId && (o.deck || p.deck) === (d || p.deck)) o.role = null;
  c.role = roleId; c.deck = d && d !== p.deck ? d : null;
}

// ── Incoming MIDI ────────────────────────────────────────────────────────────
function cmEvent(e) {
  const key = keyOf(e);
  const live = M.live.get(key) || { values: [], firstT: performance.now() };
  live.values.push(e.value); if (live.values.length > 40) live.values.shift();
  live.last = e.value; live.t = performance.now();
  M.live.set(key, live);
  $("#cmLast").textContent = `${e.kind === "cc" ? "CC" : "Note"} ${e.number} · ch ${e.channel} · ${e.value}`;
  if (!M.prof) return;
  if (e.kind === "note" && e.value === 0 && !cmFind(e)) return;     // a release before we saw the press
  let c = cmFind(e);
  if (M.tab === "test") { cmTest(e, c); return; }
  if (!c) {
    M.undo.push(JSON.stringify(M.prof));
    c = cmAddControl(e);
    if (!M.learnRole && !M.guide) M.sel = c.id;
    M.saved = false;
    clearTimeout(M.saveTimer); M.saveTimer = setTimeout(() => cmSaveNow().catch(fail), 1200);
  } else if (M.infer.has(c.id) && live.t - live.firstT < 4000) {
    const g = cmInfer(c.msg, live.values);
    if (g.kind !== c.kind || g.value !== c.value) {
      Object.assign(c, g);
      if (c.kind === "fader" || c.kind === "knob") c.pos = c.pos || cmFreeCell();
      M.saved = false; clearTimeout(M.saveTimer); M.saveTimer = setTimeout(() => cmSaveNow().catch(fail), 1200);
    }
  }
  const target = M.learnRole || (M.guide && { role: M.guide.steps[M.guide.i], deck: null });
  if (target && !(e.kind === "note" && e.value === 0)) {
    if (cmAssigning) return;
    cmAssigning = true;
    // Encoders: wait for the turn to tell its kind; buttons: at once.
    setTimeout(() => {
      cmAssigning = false;
      const cc = cmFind(e);
      if (!cc) return;
      const r = M.role[target.role];
      const fits = gives(cc.value) === r.wants;
      cmChange((p) => cmAssign(p, p.controls.find((x) => x.id === cc.id), target.role, target.deck), null);
      M.sel = cc.id;
      const warn = fits ? "" : ` · ${r.wants === "relative" ? "needs an endless encoder" : r.wants === "button" ? "needs a button" : "needs a fader or knob"}: check the value mode`;
      if (M.guide) {
        M.guide.i += 1;
        if (M.guide.i >= M.guide.steps.length) { M.guide = null; toast("Guided setup done"); }
      } else M.learnRole = null;
      $("#cmLast").textContent = `${r.label} → ${nameOf(cc)}${warn}`;
      cmRender();
    }, r_wantsDelay(target.role));
    return;
  }
  cmRenderSurface();
  if (M.sel === c.id) cmRenderLiveValue();
}
let cmAssigning = false;
const r_wantsDelay = (roleId) => (M.role[roleId]?.wants === "button" ? 0 : 700);

// What the deck would do with this message (the firmware's value modes).
function cmTest(e, c) {
  let what;
  if (!c) what = { text: "Not mapped", cls: "none" };
  else if (!c.role) what = { text: `${nameOf(c)}: no role`, cls: "none" };
  else {
    const r = M.role[c.role], v = e.value;
    let amount = "";
    if (c.value === "relative_twos") amount = v < 64 ? `+${v}` : `${v - 128}`;
    else if (c.value === "relative_binary") amount = v < 64 ? `+${v}` : `−${v - 64}`;
    else if (c.value === "relative_center") amount = `${v - 64 >= 0 ? "+" : ""}${v - 64}`;
    else if (c.value === "gate") amount = v > 0 ? "pressed" : "released";
    else if (c.value === "absolute_gate") amount = v >= 64 ? "pressed" : "released";
    else amount = `${Math.round((v / 127) * 100)} %`;
    const left = M.leftOut.find((l) => l.id === c.id);
    what = { text: `Deck ${deckOf(c).toUpperCase()} · ${r.label} · ${amount}`, cls: left ? "later" : "ok",
             note: left ? `Not on the deck: ${left.why}` : (M.saved ? "" : "Saving…") };
  }
  M.lastTest = { ...what, msg: `${e.kind === "cc" ? "CC" : "Note"} ${e.number} · ch ${e.channel} · ${e.value}` };
  if (c) { M.flash.set(c.id, performance.now()); }
  cmRenderSurface();
  cmRenderTest();
}

async function cmPoll() {
  clearTimeout(M.timer);
  if (!$("#view-deck")?.classList.contains("active")) return;
  try {
    const r = await api(`/api/midi/events?since=${M.seq}`);
    if (r.seq < M.seq) M.seq = 0;
    for (const e of r.events) { M.seq = e.seq; cmEvent(e); }
  } catch {}
  M.timer = setTimeout(cmPoll, 40);
}

// ── Rendering ────────────────────────────────────────────────────────────────
function cmTab(t) { M.tab = t; M.learnRole = null; M.guide = null; $$("[data-cmtab]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.cmtab === t))); cmRender(); }

function cmRender() {
  if (!M.built) return;
  $("#cmUndo").disabled = !M.undo.length;
  cmRenderBody();
  cmRenderStatus();
}

function cmRenderStatus() {
  const on = M.prof ? M.prof.controls.filter((c) => c.role && !M.leftOut.some((l) => l.id === c.id)).length : 0;
  $("#cmSaved").textContent = !M.prof ? "" : `${M.prof.controls.length} controls · ${on} work on the deck${M.leftOut.length ? ` · ${M.leftOut.length} waiting for the firmware` : ""} · ${M.saved ? "saved" : "saving…"}`;
}

function cmRenderBody() {
  const body = $("#cmBody");
  if (!body) return;
  if (!M.prof) { fill(body, h("p", { class: "muted" }, "Plug a MIDI controller into this computer, or choose a profile.")); return; }
  if (M.tab === "deck") {
    fill(body, h("div", { class: "cm-deck" },
      h("p", { class: "muted small-print" }, `The deck reads ${M.prof.id ? M.prof.id.replace(/-/g, "_") : "this"}.map (DECK001_MIDI_MAP). The export copies it to the stick (POCKETDECK/midi).`),
      h("pre", { class: "cm-map" }, M.mapText || "(nothing yet)"),
      M.leftOut.length ? h("div", {}, h("h3", {}, "Kept in the profile, not on the deck yet"),
        h("ul", { class: "cm-left" }, M.leftOut.map((l) => h("li", {}, h("b", {}, l.control), ` (${l.role_label}): ${l.why}`)))) : null,
      h("div", { class: "buttons" }, M.saved && M.profiles.some((p) => p.id === M.prof.id)
        ? h("button", { class: "ghost small", onclick: () => api(`/api/midi/maps/${encodeURIComponent(M.prof.id.replace(/-/g, "_"))}/save_as`, { body: {} }).then((r) => r.saved && toast(`Saved ${r.saved}`)).catch(fail) }, "Export .map…") : null)));
    return;
  }
  fill(body, h("div", { class: "cm-body" },
    h("div", { class: "cm-surface-wrap" }, h("div", { class: "cm-surface", id: "cmSurface", "aria-label": "The controller's controls" }),
      M.tab === "map" ? h("p", { class: "muted small-print" }, "Touch a control: it appears here. Drag to arrange like the controller. Click to choose what it does.") : null),
    h("div", { class: "cm-side", id: "cmSide" })));
  cmRenderSurface();
  if (M.tab === "test") cmRenderTest(); else cmRenderSide();
}

function cmTileState(c) {
  if (!c.role) return "free";
  return M.leftOut.some((l) => l.id === c.id) ? "later" : "ok";
}

function cmRenderSurface() {
  const s = $("#cmSurface");
  if (!s || !M.prof) return;
  const rows = Math.max(4, ...M.prof.controls.map((c) => (c.pos ? c.pos[1] + c.pos[3] : 0))) + 1;
  s.style.gridTemplateRows = `repeat(${rows}, var(--cm-cell))`;
  const now = performance.now();
  fill(s, M.prof.controls.map((c) => {
    const pos = c.pos || cmFreeCell();
    const live = M.live.get(ctlKey(c));
    const lit = live && now - live.t < 2500;
    const v = live?.last ?? 0;
    let meter = null;
    if (c.value === "absolute") meter = h("span", { class: "cm-bar", style: `--v:${(v / 127) * 100}%` });
    else if (gives(c.value) === "relative") meter = h("span", { class: "cm-spin", style: `--a:${(live?.values.length || 0) * 24}deg` });
    const pressed = gives(c.value) === "button" && live && (c.value === "gate" ? v > 0 : v >= 64) && now - live.t < 4000;
    const flash = M.flash.get(c.id) && now - M.flash.get(c.id) < 400;
    const r = c.role && M.role[c.role];
    const tile = h("button", {
      class: `cm-tile k-${c.kind} s-${cmTileState(c)}${M.sel === c.id ? " sel" : ""}${pressed ? " down" : ""}${lit ? " live" : ""}${flash ? " flash" : ""}`,
      style: `grid-column:${pos[0] + 1} / span ${pos[2]};grid-row:${pos[1] + 1} / span ${pos[3]}`,
      "aria-pressed": String(M.sel === c.id), "data-id": c.id,
      title: `${nameOf(c)} · ${msgText(c)} · ${KIND_LABEL[c.kind]}${r ? ` · ${r.label}${roleOn(c.role) ? "" : " (not on the deck yet)"}` : ""}`,
    }, h("span", { class: "cm-name" }, c.label || (r ? r.label : KIND_LABEL[c.kind])),
       h("span", { class: "cm-sub" }, r && c.label ? r.label : msgText(c)),
       r && (c.deck || r.deck_role) ? h("span", { class: "cm-deckmark" }, deckOf(c).toUpperCase()) : null, meter);
    tile.addEventListener("pointerdown", (ev) => cmDragStart(ev, c, tile));
    return tile;
  }));
}

// Drag a tile to arrange the drawing like the controller; a click without moving selects it.
function cmDragStart(ev, c, tile) {
  if (M.tab !== "map") { M.sel = c.id; return; }
  const s = $("#cmSurface"), rect = s.getBoundingClientRect(), cell = rect.width / COLS;
  const start = { x: ev.clientX, y: ev.clientY, pos: [...(c.pos || cmFreeCell())] };
  let moved = false;
  tile.setPointerCapture(ev.pointerId);
  const move = (e) => {
    const dc = Math.round((e.clientX - start.x) / cell), dr = Math.round((e.clientY - start.y) / cell);
    if (!moved && Math.abs(e.clientX - start.x) + Math.abs(e.clientY - start.y) < 6) return;
    moved = true;
    const col = Math.max(0, Math.min(COLS - start.pos[2], start.pos[0] + dc)), row = Math.max(0, start.pos[1] + dr);
    tile.style.gridColumn = `${col + 1} / span ${start.pos[2]}`; tile.style.gridRow = `${row + 1} / span ${start.pos[3]}`;
    tile.dataset.to = `${col},${row}`;
  };
  const up = () => {
    tile.removeEventListener("pointermove", move); tile.removeEventListener("pointerup", up);
    if (moved && tile.dataset.to) {
      const [col, row] = tile.dataset.to.split(",").map(Number);
      cmChange((p) => { p.controls.find((x) => x.id === c.id).pos = [col, row, start.pos[2], start.pos[3]]; });
    } else { M.sel = M.sel === c.id ? null : c.id; M.learnRole = null; cmRenderSurface(); cmRenderSide(); }
  };
  tile.addEventListener("pointermove", move); tile.addEventListener("pointerup", up);
}

function cmRoleSelect(c) {
  const groups = {};
  for (const r of M.roles) (groups[r.group] ||= []).push(r);
  const s = h("select", { "aria-label": "What this control does" },
    h("option", { value: "" }, "— nothing —"),
    Object.entries(groups).map(([g, rs]) => h("optgroup", { label: g },
      rs.map((r) => h("option", { value: r.id, selected: c.role === r.id ? true : null },
        `${r.label}${r.action ? "" : "  · deck: later"}${r.wants !== gives(c.value) ? `  · needs ${r.wants === "relative" ? "encoder" : r.wants === "absolute" ? "fader / knob" : "button"}` : ""}`)))));
  s.addEventListener("change", () => cmChange((p) => {
    const x = p.controls.find((y) => y.id === c.id);
    if (s.value) cmAssign(p, x, s.value, x.deck); else { x.role = null; x.deck = null; }
  }));
  return s;
}

function cmRenderSide() {
  const side = $("#cmSide");
  if (!side) return;
  const field = (label, el, hint) => h("label", { class: "rf" }, h("span", {}, label), el, hint ? h("small", { class: "muted" }, hint) : null);
  if (M.guide) {
    const r = M.role[M.guide.steps[M.guide.i]];
    fill(side, h("div", { class: "cm-guide", role: "status" },
      h("p", { class: "muted" }, `Guided setup · ${M.guide.i + 1} of ${M.guide.steps.length}`),
      h("p", { class: "cm-ask" }, `Touch the control for `, h("b", {}, r.label), r.wants === "relative" ? " (turn it)" : ""),
      roleOn(r.id) ? null : h("p", { class: "muted small-print" }, "Saved in the profile; the deck can't do this yet."),
      h("div", { class: "buttons" },
        h("button", { class: "ghost small", disabled: M.guide.i === 0 ? true : null, onclick: () => { M.guide.i -= 1; cmRenderSide(); } }, "Back"),
        h("button", { class: "ghost small", onclick: () => { M.guide.i += 1; if (M.guide.i >= M.guide.steps.length) M.guide = null; cmRender(); } }, "Skip"),
        h("button", { class: "small", onclick: () => { M.guide = null; cmRender(); } }, "Stop"))));
    return;
  }
  const c = M.prof.controls.find((x) => x.id === M.sel);
  if (!c) {
    // Overview: every role, who has it, and a way to give it to a control by touching one.
    const groups = {};
    for (const r of M.roles) (groups[r.group] ||= []).push(r);
    fill(side,
      h("div", { class: "buttons cm-start" }, h("button", { class: "primary small", disabled: M.open ? null : true, title: M.open ? "" : "Plug in a controller first",
        onclick: () => { M.guide = { i: 0, steps: GUIDE }; M.sel = null; cmRender(); } }, "Guided setup")),
      M.learnRole ? h("p", { class: "cm-ask", role: "status" }, "Touch the control for ", h("b", {}, M.role[M.learnRole.role].label), " · Esc to stop") : null,
      Object.entries(groups).map(([g, rs]) => h("details", { class: "cm-roles", open: ["Transport", "Tempo", "Loops"].includes(g) ? true : null },
        h("summary", {}, g, h("span", { class: "muted" }, ` ${rs.filter((r) => M.prof.controls.some((x) => x.role === r.id)).length}/${rs.length}`)),
        h("ul", {}, rs.map((r) => {
          const who = M.prof.controls.filter((x) => x.role === r.id);
          return h("li", { class: M.learnRole?.role === r.id ? "learning" : "" },
            h("span", { class: "cm-rl" }, r.label, r.action ? null : h("span", { class: "cm-later", title: "Saved in the profile; the deck can't do this yet" }, "later")),
            h("span", { class: "cm-who" }, who.length ? who.map((x) => h("button", { class: "link", onclick: () => { M.sel = x.id; cmRender(); } }, `${nameOf(x)}${x.deck ? ` (${x.deck.toUpperCase()})` : ""}`)) : null),
            h("button", { class: M.learnRole?.role === r.id ? "small" : "ghost small", disabled: M.open ? null : true,
              title: M.open ? `Touch a control to make it ${r.label}` : "Plug in a controller first",
              onclick: () => { M.learnRole = M.learnRole?.role === r.id ? null : { role: r.id, deck: null }; cmRenderSide(); } },
              M.learnRole?.role === r.id ? "Cancel" : "Learn"));
        })))));
    return;
  }
  const r = c.role && M.role[c.role];
  const left = M.leftOut.find((l) => l.id === c.id);
  const label = h("input", { value: c.label || "", placeholder: r ? r.label : "Name on the controller" });
  label.addEventListener("change", () => cmChange((p) => { p.controls.find((x) => x.id === c.id).label = label.value.trim() || null; }));
  const kind = h("select", { "aria-label": "Kind" }, M.kinds.map((k) => h("option", { value: k, selected: c.kind === k ? true : null }, KIND_LABEL[k] || k)));
  kind.addEventListener("change", () => { M.infer.delete(c.id); cmChange((p) => { p.controls.find((x) => x.id === c.id).kind = kind.value; }); });
  const okValues = M.values.filter((v) => (c.msg === "note") === (v === "gate"));
  const value = h("select", { "aria-label": "Value mode" }, okValues.map((v) => h("option", { value: v, selected: c.value === v ? true : null }, VALUE_LABEL[v] || v)));
  value.addEventListener("change", () => { M.infer.delete(c.id); cmChange((p) => { p.controls.find((x) => x.id === c.id).value = value.value; }); });
  const deck = h("select", { "aria-label": "Deck" }, ["a", "b"].map((d) => h("option", { value: d, selected: deckOf(c) === d ? true : null }, `Deck ${d.toUpperCase()}`)));
  deck.addEventListener("change", () => cmChange((p) => { const x = p.controls.find((y) => y.id === c.id); if (x.role) cmAssign(p, x, x.role, deck.value); else x.deck = deck.value === p.deck ? null : deck.value; }));
  const ledOn = h("input", { type: "checkbox", checked: c.led ? true : null });
  ledOn.addEventListener("change", () => cmChange((p) => { p.controls.find((x) => x.id === c.id).led = ledOn.checked ? { msg: c.msg, channel: c.channel, number: c.number, on: 127, off: 0 } : null; }));
  const size = (dw, dh) => cmChange((p) => { const x = p.controls.find((y) => y.id === c.id); const ps = x.pos || cmFreeCell();
    x.pos = [ps[0], ps[1], Math.max(1, Math.min(COLS - ps[0], ps[2] + dw)), Math.max(1, Math.min(12, ps[3] + dh))]; });
  fill(side, h("div", { class: "rule-form cm-insp" },
    h("div", { class: "cm-insp-head" }, h("b", {}, nameOf(c)), nameOf(c) !== msgText(c) ? h("span", { class: "muted" }, msgText(c)) : null, h("span", { class: "spacer" }),
      h("button", { class: "tb small", "aria-label": "Close", title: "Close (back to all roles)", onclick: () => { M.sel = null; cmRender(); } }, icon("x", "ic sm"))),
    field("Does", cmRoleSelect(c), r ? (left ? `Kept in the profile. ${left.why[0].toUpperCase()}${left.why.slice(1)}.` : "Works on the deck.") : "Choose what this control does."),
    r && (r.deck_role || c.deck) ? field("Deck", deck) : null,
    field("Name", label),
    field("Kind", kind),
    field("Sends", value, h("span", { id: "cmLiveValue" })),
    field("Light", h("span", { class: "chk-row" }, h("label", { class: "chk" }, ledOn, " has a light (same message)"),
      c.led ? h("button", { class: "ghost small", onclick: () => cmLed(c, true) }, "On") : null,
      c.led ? h("button", { class: "ghost small", onclick: () => cmLed(c, false) }, "Off") : null)),
    field("Size", h("span", { class: "chk-row" }, h("button", { class: "ghost small", onclick: () => size(-1, 0) }, "−W"), h("button", { class: "ghost small", onclick: () => size(1, 0) }, "+W"),
      h("button", { class: "ghost small", onclick: () => size(0, -1) }, "−H"), h("button", { class: "ghost small", onclick: () => size(0, 1) }, "+H"))),
    h("div", { class: "buttons" }, h("button", { class: "ghost small danger", onclick: () => { const id = c.id; M.sel = null;
      cmChange((p) => { p.controls = p.controls.filter((x) => x.id !== id); }, `${nameOf(c)} removed`); } }, "Remove control"))));
  cmRenderLiveValue();
}

function cmRenderLiveValue() {
  const el = $("#cmLiveValue"), c = M.prof?.controls.find((x) => x.id === M.sel);
  if (!el || !c) return;
  const live = M.live.get(ctlKey(c));
  if (!live) { el.textContent = "Touch it to see what it sends"; return; }
  const last = live.values.slice(-8).join(" · ");
  el.textContent = `Last values: ${last}`;
}

function cmRenderTest() {
  const side = $("#cmSide");
  if (!side) return;
  const t = M.lastTest;
  // Clashes: one message with more than one role (the deck would do both).
  const clashes = [];
  const byMsg = new Map();
  for (const c of M.prof.controls) if (c.role) { const k = ctlKey(c); byMsg.set(k, [...(byMsg.get(k) || []), c]); }
  for (const [, cs] of byMsg) if (cs.length > 1) clashes.push(cs);
  fill(side, h("div", { class: "cm-test", "aria-live": "polite" },
    h("p", { class: "muted" }, "Touch any control: this shows what the deck would do."),
    t ? h("div", { class: `cm-result r-${t.cls}` }, h("div", { class: "cm-big" }, t.text), h("div", { class: "muted" }, t.msg), t.note ? h("div", { class: "small-print" }, t.note) : null) : null,
    clashes.length ? h("div", {}, h("h3", {}, "Clashes"), h("ul", {}, clashes.map((cs) => h("li", {}, `${msgText(cs[0])}: ${cs.map((c) => M.role[c.role].label).join(" + ")} (both happen)`)))) : null));
}

// ── Output: lights, start / stop messages ────────────────────────────────────
async function cmSend(bytes) {
  return api("/api/midi/send", { body: { bytes, ports: M.prof?.feedback_port || [] } });
}
function cmLed(c, on) {
  const l = c.led;
  const status = (l.msg === "cc" ? 0xb0 : 0x90) + (l.channel - 1);
  const hex = (n) => n.toString(16).padStart(2, "0").toUpperCase();
  cmSend(`${hex(status)} ${hex(l.number)} ${hex(on ? l.on : l.off)}`).catch(fail);
}
function cmSendList(list) { for (const m of list || []) cmSend(m).catch(() => {}); }

// ── Profile settings ─────────────────────────────────────────────────────────
function cmSettings() {
  if (!M.prof) return;
  const p = M.prof;
  const box = $("#modal .modal-box"), back = document.activeElement;
  const close = () => { $("#modal").hidden = true; back?.focus?.(); };
  const field = (label, el, hint) => h("label", { class: "rf" }, h("span", {}, label), el, hint ? h("small", { class: "muted" }, hint) : null);
  const name = h("input", { value: p.name });
  const maker = h("input", { value: p.maker || "", placeholder: "Optional" });
  const ports = h("input", { value: p.match.port.join(", "), placeholder: "MIDI input names, comma-separated" });
  const fb = h("input", { value: (p.feedback_port || []).join(", "), placeholder: "Only if the output has another name" });
  const init = h("input", { value: p.init.join(", "), placeholder: "e.g. F0 00 20 29 02 0E F7 (hex, comma between messages)" });
  const end = h("input", { value: p.end.join(", "), placeholder: "e.g. B0 00 00" });
  const deck = h("select", {}, ["a", "b"].map((d) => h("option", { value: d, selected: p.deck === d ? true : null }, `Deck ${d.toUpperCase()}`)));
  const auto = h("input", { type: "checkbox", checked: p.autoload ? true : null });
  const list = (el) => el.value.split(",").map((s) => s.trim()).filter(Boolean);
  fill(box, h("h3", {}, "Controller profile"), h("div", { class: "rule-form" },
    field("Name", name), field("Maker", maker),
    field("MIDI input", ports, "This profile is chosen when one of these is plugged in"),
    field("Lights to", fb), field("On connect", init, "Sent when the controller is chosen (mode switches)"),
    field("On close", end, "Sent when DKPRP lets go of it (lights off)"),
    field("Controls", deck, "Deck for controls that don't name one"),
    field("Recognise", h("label", { class: "chk" }, auto, " choose this profile automatically"))),
    h("div", { class: "buttons" },
      p.id && M.profiles.some((x) => x.id === p.id) ? h("button", { class: "ghost danger", onclick: async () => { close(); await cmDelete(); } }, "Delete profile…") : null,
      h("span", { class: "spacer" }),
      h("button", { class: "ghost", onclick: close }, "Cancel"),
      h("button", { class: "primary", onclick: () => {
        for (const [el, what] of [[init, "On connect"], [end, "On close"]])
          if (list(el).some((m) => !/^([0-9a-f]{2})( [0-9a-f]{2})*$/i.test(m))) { toast(`${what}: hex bytes like B0 07 7F`, null, true); return; }
        cmChange((q) => Object.assign(q, { name: name.value.trim() || q.name, maker: maker.value.trim() || null, match: { port: list(ports) },
          feedback_port: list(fb).length ? list(fb) : null, init: list(init), end: list(end), deck: deck.value, autoload: auto.checked }));
        close();
      } }, "Save")));
  $("#modal").hidden = false;
  name.focus();
}

async function cmDelete() {
  const keep = JSON.parse(JSON.stringify(M.prof));
  try {
    await api(`/api/controllers/${encodeURIComponent(keep.id)}`, { method: "DELETE" });
    cmSendList(keep.end);
    M.prof = null;
    await cmLoadList();
    cmRender();
    const t = h("div", { class: "toast", role: "status" }, `Profile ${keep.name} deleted`,
      h("button", { onclick: async () => { t.remove(); cmSetProfile(keep, false); await cmSaveNow(`${keep.name} restored`); cmRender(); } }, "Undo"));
    $("#toasts").append(t); setTimeout(() => t.remove(), 9000);
  } catch (e) { fail(e); }
}

// Start when the DECK001 view opens (and keep listening while it stays open).
new MutationObserver(() => { if ($("#view-deck")?.classList.contains("active")) midiInit().catch(fail); })
  .observe(document.getElementById("view-deck"), { attributes: true, attributeFilter: ["class"] });
// Let go of the controller's lights when DKPRP closes.
addEventListener("beforeunload", () => { if (M.prof?.end?.length) navigator.sendBeacon?.("/api/midi/send", new Blob([JSON.stringify({ bytes: M.prof.end[0], ports: M.prof.feedback_port || [] })], { type: "application/json" })); });
