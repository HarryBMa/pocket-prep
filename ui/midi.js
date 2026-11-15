// MIDI learn (Settings): plug a MIDI controller into this computer, choose an action, press or turn the control.
// Maps are saved in the DECK001 firmware's own format (src/midi.rs, the firmware's config/*.map), copied to the stick
// on export (POCKETDECK/midi/) and can be saved anywhere to copy to the deck (DECK001_MIDI_MAP).
// Loaded after app.js: uses its helpers (h, $, api, toast, fail, icon).

const MIDI = { inputs: [], open: null, maps: [], actions: [], modes: [], map: null, rows: [], seq: 0,
               learning: null, timer: null, last: null, built: false };
const MIDI_MODE_LABEL = { gate: "Button (note)", absolute_gate: "Button (CC)", relative_twos: "Encoder (1 / 127)",
                          relative_binary: "Encoder (1 / 65)" };
const midiCtl = (r) => `${r.kind === "cc" ? "CC" : "Note"} ${r.number} · ch ${r.channel}`;
const midiSame = (a, b) => a.kind === b.kind && a.channel === b.channel && a.number === b.number;

function midiPanel() {
  return h("section", { class: "panel midi", id: "midiPanel", "aria-label": "MIDI learn" },
    h("div", { class: "panel-head" }, h("h2", {}, "MIDI learn"), h("span", { class: "tag" }, "DECK001 map")),
    h("div", { class: "midi-row" },
      h("label", { class: "field" }, "Controller ", h("select", { id: "midiInput", onchange: (e) => midiOpen(e.target.value) })),
      h("button", { class: "tb small", "aria-label": "Look for MIDI controllers again", title: "Look again", onclick: () => midiLoadInputs().catch(fail) }, icon("refresh", "ic sm")),
      h("output", { id: "midiLast", class: "midi-last", "aria-live": "polite" })),
    h("div", { class: "midi-row" },
      h("label", { class: "field" }, "Map ", h("select", { id: "midiMap", onchange: (e) => midiChooseMap(e.target.value).catch(fail) })),
      h("button", { class: "ghost small", id: "midiExport", title: "Save this map as a file, to copy to the deck (DECK001_MIDI_MAP)", onclick: midiSaveAs }, "Export .map…"),
      h("button", { class: "ghost small", id: "midiDelete", title: "Delete this map", onclick: midiDeleteMap }, "Delete")),
    h("table", { class: "midi-table" }, h("thead", {}, h("tr", {}, h("th", {}, "Action"), h("th", {}, "Control"), h("th", {}, "Value"), h("th", {}))),
      h("tbody", { id: "midiRows" })),
    h("p", { class: "muted small-print" }, "Choose an action, press Learn, then press or turn the control. Encoders: turn both ways while learning. ",
      "The deck loads one map, chosen with DECK001_MIDI_MAP (Export .map). The export also copies all maps to the stick (POCKETDECK/midi); ",
      "the deck does not read them from there yet. Learning on the deck itself stays on the deck."));
}

async function midiInit() {
  if (!MIDI.built) {
    const anchor = $("#view-settings .settings-grid > div");
    if (!anchor) return;
    anchor.append(midiPanel());
    MIDI.built = true;
  }
  const meta = await api("/api/midi/maps");
  Object.assign(MIDI, { maps: meta.maps, actions: meta.actions, modes: meta.modes });
  await midiLoadInputs();
  if (!MIDI.map) await midiChooseMap(MIDI.maps[0] || "");
  else midiRenderMaps();
  midiPoll();
}

async function midiLoadInputs() {
  const r = await api("/api/midi/inputs");
  MIDI.inputs = r.inputs; MIDI.open = r.open;
  const sel = $("#midiInput");
  fill(sel, h("option", { value: "" }, r.inputs.length ? "Choose a controller" : "No MIDI controller found"),
    r.inputs.map((n) => h("option", { value: n, selected: n === r.open ? true : null }, n)));
  if (!r.open && r.inputs.length === 1) await midiOpen(r.inputs[0]);
}

async function midiOpen(name) {
  try {
    const r = await api("/api/midi/open", { body: { name } });
    MIDI.open = r.open;
    $("#midiInput").value = r.open || "";
    $("#midiLast").textContent = r.open ? "Listening. Press a control." : "";
    // A new map is named after the controller the first time.
    if (r.open && !MIDI.map) await midiChooseMap("", r.open);
  } catch (e) { fail(e); }
}

function midiRenderMaps() {
  fill($("#midiMap"),
    MIDI.maps.map((n) => h("option", { value: n, selected: n === MIDI.map ? true : null }, n)),
    MIDI.map && !MIDI.maps.includes(MIDI.map) ? h("option", { value: MIDI.map, selected: true }, `${MIDI.map} (not saved yet)`) : null,
    h("option", { value: "\u0000new" }, "New map…"));
  $("#midiDelete").disabled = !MIDI.maps.includes(MIDI.map);
  $("#midiExport").disabled = !MIDI.maps.includes(MIDI.map);
}

async function midiChooseMap(name, suggest) {
  if (name === "\u0000new" || (!name && suggest)) {
    const n = await ask("Name of the new map", (suggest || "My controller").replace(/[^A-Za-z0-9 _-]/g, "").trim() || "My controller", "Create");
    if (!n) { midiRenderMaps(); return; }
    MIDI.map = n.trim().replace(/[^A-Za-z0-9 _-]/g, "").replace(/ /g, "_").slice(0, 60);
    MIDI.rows = [];
  } else if (name) {
    const m = await api(`/api/midi/maps/${encodeURIComponent(name)}`);
    MIDI.map = m.name; MIDI.rows = m.rows;
  } else { MIDI.map = null; MIDI.rows = []; }
  midiRenderMaps();
  midiRenderRows();
}

function midiRenderRows() {
  const body = $("#midiRows");
  if (!body) return;
  fill(body, MIDI.actions.map((a) => {
    const rows = MIDI.rows.filter((r) => r.action === a.name);
    const learning = MIDI.learning?.action === a.name;
    const ctl = learning ? h("span", { class: "midi-wait" }, MIDI.learning.got ? "Turn it both ways…" : "Press or turn the control…")
      : rows.length ? rows.map((r) => h("span", { class: "midi-ctl" }, midiCtl(r))) : h("span", { class: "muted" }, "–");
    const modeSel = rows.length && !learning ? (() => {
      const s = h("select", { "aria-label": `Value mode for ${a.label}`, title: "How the deck reads the control's values" },
        MIDI.modes.filter((m) => (rows[0].kind === "note") === (m === "gate") || rows[0].kind === "cc" && m !== "gate")
          .map((m) => h("option", { value: m, selected: rows[0].mode === m ? true : null }, MIDI_MODE_LABEL[m] || m)));
      s.addEventListener("change", () => midiSave(MIDI.rows.map((r) => (r.action === a.name ? { ...r, mode: s.value } : r)), `${a.label}: ${MIDI_MODE_LABEL[s.value]}`));
      return s;
    })() : null;
    return h("tr", { class: learning ? "learning" : "" },
      h("td", {}, a.label, a.relative ? h("span", { class: "muted" }, " (encoder)") : null),
      h("td", {}, ctl), h("td", {}, modeSel),
      h("td", { class: "midi-act" },
        h("button", { class: learning ? "small" : "ghost small", disabled: !MIDI.open || !MIDI.map ? true : null,
          title: !MIDI.open ? "Choose a controller first" : !MIDI.map ? "Choose or create a map first" : learning ? "Stop learning (Esc)" : `Learn ${a.label}`,
          onclick: () => (learning ? midiStopLearn() : midiLearn(a)) }, learning ? "Cancel" : "Learn"),
        rows.length && !learning ? h("button", { class: "tb small", "aria-label": `Forget ${a.label}`, title: "Forget this control",
          onclick: () => midiSave(MIDI.rows.filter((r) => r.action !== a.name), `${a.label} forgotten`) }, icon("x", "ic sm")) : null));
  }));
}

function midiLearn(a) {
  MIDI.learning = { action: a.name, label: a.label, relative: a.relative, got: null, values: [], t: 0 };
  midiRenderRows();
}
function midiStopLearn() { clearTimeout(MIDI.learning?.done); MIDI.learning = null; midiRenderRows(); }
addEventListener("keydown", (e) => { if (e.key === "Escape" && MIDI.learning) { e.stopPropagation(); midiStopLearn(); } }, true);

// Value mode from what the control sent: notes are buttons; CC buttons send 127 / 0; encoders send small steps,
// either two's complement (127 = one step back) or sign-and-magnitude (65 = one step back).
function midiGuessMode(l) {
  if (l.got.kind === "note") return { mode: "gate" };
  const v = l.values, distinct = new Set(v).size;
  if (!l.relative) return { mode: "absolute_gate" };
  if (distinct > 8)
    return { mode: "relative_twos", warn: "This looks like a fader or knob, not an endless encoder: the deck needs an encoder here" };
  if (v.some((x) => x >= 97)) return { mode: "relative_twos" };
  if (v.some((x) => x >= 65 && x <= 96)) return { mode: "relative_binary" };
  if (v.some((x) => x === 63 || x === 65) && v.some((x) => x === 64)) return { mode: "relative_twos", warn: "This encoder centres on 64, which the deck can't read yet" };
  return { mode: "relative_twos", warn: v.length && v.every((x) => x <= 63) ? "Only turned one way: check the value mode" : null };
}

function midiFinishLearn() {
  const l = MIDI.learning;
  if (!l?.got) return;
  const g = midiGuessMode(l);
  const row = { kind: l.got.kind, channel: l.got.channel, number: l.got.number, action: l.action, mode: g.mode };
  const other = MIDI.rows.find((r) => r.action !== l.action && midiSame(r, row));
  MIDI.learning = null;
  midiSave([...MIDI.rows.filter((r) => r.action !== l.action), row],
    `${l.label}: ${midiCtl(row)}${other ? `. Also used for ${MIDI.actions.find((a) => a.name === other.action)?.label}: both will happen` : ""}${g.warn ? `. ${g.warn}` : ""}`);
}

async function midiSave(rows, message) {
  const before = MIDI.rows;
  // Keep the firmware's order: actions in list order.
  const order = Object.fromEntries(MIDI.actions.map((a, i) => [a.name, i]));
  MIDI.rows = [...rows].sort((a, b) => order[a.action] - order[b.action]);
  midiRenderRows();
  try {
    await api(`/api/midi/maps/${encodeURIComponent(MIDI.map)}`, { method: "PUT", body: { rows: MIDI.rows } });
    if (!MIDI.maps.includes(MIDI.map)) { MIDI.maps = [...MIDI.maps, MIDI.map].sort(); midiRenderMaps(); }
    midiToastUndo(message, before);
  } catch (e) { MIDI.rows = before; midiRenderRows(); fail(e); }
}
function midiToastUndo(message, before) {
  const t = h("div", { class: "toast", role: "status" }, message,
    h("button", { onclick: () => { t.remove(); midiSave(before, "Undone"); } }, "Undo"));
  $("#toasts").append(t);
  setTimeout(() => t.remove(), 9000);
}

async function midiSaveAs() {
  try {
    const r = await api(`/api/midi/maps/${encodeURIComponent(MIDI.map)}/save_as`, { body: {} });
    if (r.saved) toast(`Saved ${r.saved}`);
  } catch (e) { fail(e); }
}
async function midiDeleteMap() {
  if (!MIDI.maps.includes(MIDI.map)) return;
  const keep = { name: MIDI.map, rows: MIDI.rows };
  try {
    await api(`/api/midi/maps/${encodeURIComponent(keep.name)}`, { method: "DELETE" });
    MIDI.maps = MIDI.maps.filter((n) => n !== keep.name);
    await midiChooseMap(MIDI.maps[0] || "");
    const t = h("div", { class: "toast", role: "status" }, `Map ${keep.name} deleted`,
      h("button", { onclick: async () => { t.remove(); MIDI.map = keep.name; await midiSave(keep.rows, `Map ${keep.name} restored`); midiRenderMaps(); } }, "Undo"));
    $("#toasts").append(t); setTimeout(() => t.remove(), 8000);
  } catch (e) { fail(e); }
}

// Poll for MIDI messages while Settings is on screen: show the last one, and feed learning.
async function midiPoll() {
  clearTimeout(MIDI.timer);
  if (!$("#view-settings")?.classList.contains("active")) return;
  try {
    const r = await api(`/api/midi/events?since=${MIDI.seq}`);
    if (r.seq < MIDI.seq) MIDI.seq = 0;                    // the app restarted
    for (const e of r.events) {
      MIDI.seq = e.seq;
      $("#midiLast").textContent = `Last: ${e.kind === "cc" ? "CC" : "Note"} ${e.number} · ch ${e.channel} · value ${e.value}`;
      const l = MIDI.learning;
      if (!l) continue;
      if (!l.got) {
        if (e.kind === "note" && e.value === 0) continue;  // a release before the press
        l.got = { kind: e.kind, channel: e.channel, number: e.number };
        if (e.kind === "note") { midiFinishLearn(); break; }
        l.values.push(e.value);
        midiRenderRows();
        // CC: listen to the same control a little longer to tell buttons from encoders and which encoder kind.
        l.done = setTimeout(midiFinishLearn, 900);
      } else if (midiSame(l.got, e)) l.values.push(e.value);
    }
  } catch {}
  MIDI.timer = setTimeout(midiPoll, MIDI.learning ? 40 : 120);
}

// Start when Settings opens (and keep it current while it stays open).
new MutationObserver(() => { if ($("#view-settings")?.classList.contains("active")) midiInit().catch(fail); })
  .observe(document.getElementById("view-settings"), { attributes: true, attributeFilter: ["class"] });
