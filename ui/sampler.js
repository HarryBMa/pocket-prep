// Sampler kits for DECK001's sampler accessory: a pad box plugged into a deck, or a stand-alone sampler (src/sampler.rs;
// the card format is contract 0.4).
// A kit is eight lanes, each with one sound and its settings, and eight patterns of 16 steps per lane, with one swing.
// Sounds come from any audio file, or from a stretch of a library track (a section, a saved loop, a hot cue, the
// selection; the full mix or one stem): drag it onto a lane. Every edit is saved at once and can be undone. Audition
// plays the pattern here (Web Audio) with the deck's rules: swing on every second tick, A/H/R with the release curve,
// MONO cuts with a 3 ms fade, POLY up to 8 voices.
// Loaded after app.js: uses its helpers (h, fill, $, $$, api, toast, fail, icon, ask, plural, state, pollJobs, fmtMs).

const SP = {
  built: false, kits: [], kit: null, lane: 0, view: "steps", undo: [],
  jobs: new Map(),                  // "kitId:lane" -> { id, status, progress, message }
  watch: null, saving: Promise.resolve(), lastVel: 1,
  src: { track: null, stem: "", take: "bar1" },
  bpm: (() => { try { return +localStorage.getItem("samplerBpm") || 0; } catch { return 0; } })(),
  paint: null, drag: null,
};
const SP_DIRS = [["forward", "→", "Forward"], ["reverse", "←", "Reverse"], ["pingpong", "↔", "Ping-pong"], ["random", "?", "Random"]];
const SP_RATES = [["n", "N", "Sixteenths"], ["d", "D", "Dotted sixteenths (1.5 ×)"], ["t", "T", "Triplet sixteenths (2/3 ×)"]];
const SP_TAKES = [["beat", "Beat"], ["bar1", "1 bar"], ["bar2", "2 bars"], ["bar4", "4 bars"], ["whole", "Whole"]];
const SP_STEMS = [["", "Mix"], ["drums", "Drums"], ["bass", "Bass"], ["other", "Other"], ["vocals", "Vocals"]];
const spPat = () => SP.kit.patterns[SP.kit.pattern];
const spKey = (lane) => `${SP.kit?.id}:${lane}`;
const spBpm = () => SP.bpm || Math.round(SP.src.track?.bpm || state.current?.bpm || 0) || 124;

// ── Loading and saving ───────────────────────────────────────────────────────
async function samplerShow() {
  if (!SP.built) {
    SP.built = true;
    // Leaving the view stops the audition.
    new MutationObserver(() => { if (!$("#view-sampler").classList.contains("active")) spStop(); })
      .observe($("#view-sampler"), { attributes: true, attributeFilter: ["class"] });
  }
  if (!SP.src.track && state.current) SP.src.track = state.current;
  await samplerReload();
}

async function samplerReload() {
  const r = await api("/api/sampler/kits");
  SP.kits = r.kits;
  SP.kit = SP.kits.find((k) => k.id === SP.kit?.id) || SP.kits[0] || null;
  if (SP.src.track) SP.src.track = await api(`/api/tracks/${SP.src.track.id}`).catch(() => null);
  spRender();
  spLoadBuffers();
}

// Save the whole kit (one undo per call). Saves run one after another, so a quick run of edits lands in order.
function spSave(label = null) {
  const kit = SP.kit;
  if (!kit) return Promise.resolve();
  const body = { kit: JSON.parse(JSON.stringify(kit)) };
  SP.saving = SP.saving.then(async () => {
    try {
      const r = await api(`/api/sampler/kits/${kit.id}`, { method: "PUT", body });
      spReplace(r.kit);
      spPushUndo(r.undo);
      if (label) toast(label, r.undo);
    } catch (e) { fail(e); await samplerReload().catch(() => {}); }
  });
  return SP.saving;
}
function spReplace(kit) {
  const i = SP.kits.findIndex((k) => k.id === kit.id);
  if (i >= 0) SP.kits[i] = kit; else SP.kits.push(kit);
  if (SP.kit?.id === kit.id) {
    // Keep what the page shows as it is (the server's copy only rounds); take the samples, which only it changes.
    kit.lanes.forEach((l, n) => { SP.kit.lanes[n].sample = l.sample; SP.kit.lanes[n].name = l.name; });
  }
}
function spPushUndo(hid) {
  if (!hid) return;
  SP.undo.push(hid);
  state.lastUndo = hid;
  const b = $("#spUndo");
  if (b) b.disabled = false;
}
async function spUndo() {
  await SP.saving;
  while (SP.undo.length) {
    const hid = SP.undo.pop();
    try { await api(`/api/undo/${hid}`, { body: {} }); toast("Undone"); break; }
    catch { /* already undone elsewhere (Ctrl+Z, History): try the one before */ }
  }
  await samplerReload();
}

// ── Kits ─────────────────────────────────────────────────────────────────────
async function spNewKit() {
  const name = await ask("Name for the new kit", "", "Make");
  if (name == null) return;
  const r = await api("/api/sampler/kits", { body: { name } });
  SP.kits.push(r.kit); SP.kit = r.kit; SP.lane = 0;
  spPushUndo(r.undo);
  toast(`Kit made: ${r.kit.name}`, r.undo);
  spRender();
}
async function spRenameKit() {
  const name = await ask("Kit name", SP.kit.name, "Rename");
  if (!name) return;
  SP.kit.name = name;
  await spSave(`Kit renamed: ${name}`);
  spRender();
}
async function spDuplicate() {
  const r = await api("/api/sampler/kits", { body: { from: SP.kit.id } });
  SP.kits.push(r.kit); SP.kit = r.kit;
  spPushUndo(r.undo);
  toast(`Copied as ${r.kit.name}`, r.undo);
  spRender();
}
async function spDeleteKit() {
  const k = SP.kit;
  spStop();
  const r = await api(`/api/sampler/kits/${k.id}`, { method: "DELETE" });
  spPushUndo(r.undo);
  toast(`Kit deleted: ${k.name}`, r.undo);
  SP.kits = SP.kits.filter((x) => x.id !== k.id);
  SP.kit = SP.kits[0] || null;
  spRender();
}

// ── Lane sounds (a job each: queued, converting, done) ───────────────────────
async function spAssign(lane, source) {
  if (!SP.kit) return;
  try {
    const r = await api(`/api/sampler/kits/${SP.kit.id}/lanes/${lane}/sample`, { body: source });
    if (r.job) { SP.jobs.set(spKey(lane), { id: r.job, status: "queued", progress: 0, message: "" }); spWatch(); pollJobs(); }
    if (r.kit) { spReplace(r.kit); spPushUndo(r.undo); toast(`Lane ${lane + 1} cleared`, r.undo); }
    spRender();
  } catch (e) { fail(e); }
}
async function spPickFile(lane) {
  const r = await api("/api/pick", { body: { kind: "audio" } });
  const path = r.unavailable ? await ask("Path of an audio file (up to 15 s is used)", "", "Use") : r.paths?.[0];
  if (path) spAssign(lane, { source: { kind: "file", path } });
}
function spWatch() {
  if (SP.watch) return;
  SP.watch = setInterval(async () => {
    let all;
    try { all = await api("/api/jobs"); } catch { return; }
    let reload = false;
    for (const [key, j] of SP.jobs) {
      const s = all.find((x) => x.id === j.id);
      if (!s) { SP.jobs.delete(key); continue; }
      if (j.status === s.status && j.progress === s.progress) continue;
      Object.assign(j, { status: s.status, progress: s.progress, message: s.message });
      if (s.status === "done") {
        reload = true;
        spPushUndo(s.result?.undo);
        toast(`Lane ${s.result.lane + 1}: ${s.result.label}`, s.result?.undo);
        setTimeout(() => { if (SP.jobs.get(key) === j) { SP.jobs.delete(key); spRender(); } }, 2500);
      } else if (s.status === "failed" || s.status === "cancelled") {
        if (s.status === "failed") toast(s.message || "That sound couldn't be made", null, true);
        setTimeout(() => { if (SP.jobs.get(key) === j) { SP.jobs.delete(key); spRender(); } }, 6000);
      }
    }
    if (![...SP.jobs.values()].some((j) => j.status === "queued" || j.status === "running")) { clearInterval(SP.watch); SP.watch = null; }
    if (reload) { await samplerReload(); } else spRender();
  }, 400);
}
function spJobPill(lane) {
  const j = SP.jobs.get(spKey(lane));
  if (!j) return null;
  const text = { queued: "Queued", running: `Converting ${Math.round(j.progress * 100)}%`, done: "Done", failed: "Failed", cancelled: "Cancelled" }[j.status];
  return h("span", { class: `pill ${j.status}`, title: j.message || text }, text);
}

// ── Rendering ────────────────────────────────────────────────────────────────
function spRender() {
  const root = $("#samplerRoot");
  if (!root) return;
  const focusKey = document.activeElement?.dataset?.spk;
  fill(root, spKitsPanel(), SP.kit ? spEditor() : spEmpty(), spSources());
  if (focusKey) $(`[data-spk="${focusKey}"]`, root)?.focus({ preventScroll: true });
  $("#spPlay")?.replaceChildren(icon(SPA.playing ? "pause" : "play"), SPA.playing ? "Stop" : "Play");
}

function spKitsPanel() {
  return h("section", { class: "panel sp-kits", "aria-label": "Kits" },
    h("div", { class: "panel-head" }, h("h2", {}, "Kits"), h("span", { class: "spacer" }),
      h("button", { class: "ghost small", "data-spk": "newkit", onclick: () => spNewKit().catch(fail) }, icon("plus", "ic sm"), "New kit")),
    SP.kits.length
      ? h("div", { class: "sp-kit-list", role: "radiogroup", "aria-label": "Kit" }, SP.kits.map((k) => {
        const on = k.id === SP.kit?.id, sounds = k.lanes.filter((l) => l.sample).length;
        return h("button", { class: "sp-kit", role: "radio", "aria-checked": String(on), "data-spk": `kit-${k.id}`,
          onclick: () => { if (!on) { spStop(); SP.kit = k; SP.lane = 0; spRender(); spLoadBuffers(); } } },
          h("b", {}, k.name), h("span", { class: "muted" }, (sounds ? plural(sounds, "sound") : "No sounds yet") + (k.left_off ? " · not on the stick" : "")));
      }))
      : null,
    h("p", { class: "muted small-print" }, "Kits go on the stick with the next export (POCKETDECK/samplers), up to 64; untick one in Export to leave it off. DECK001 plays kits through a sampler accessory: a pad box plugged into a deck, or a stand-alone sampler."));
}

// ── Export: which kits go on the stick (contract 0.4: the DJ chooses; all by default, at most 64) ──
// Called by app.js updatePlan with the plan's `samplers` ({kits: [{id, name, sounds, missing, on, over}], chosen, max}).
function spPlanKits(s) {
  if (!s?.kits?.length) return "None";
  return h("div", { class: "sp-plan-kits" },
    s.kits.map((k) => h("label", { class: "check" },
      h("input", { type: "checkbox", checked: k.on || k.over ? true : null, "aria-label": `${k.name} on the stick`,
        onchange: (e) => spOnStick(k, e.target.checked) }),
      h("span", {}, `${k.name} (${plural(k.sounds, "sound")}${k.missing ? `, ${k.missing} missing` : ""})`),
      k.over ? h("span", { class: "alert-text" }, ` past ${s.max}, left off`) : null)),
    h("span", { class: "muted" }, `${s.chosen} of at most ${s.max} on the stick`));
}
async function spOnStick(k, on) {
  try {
    const r = await api(`/api/sampler/kits/${k.id}/stick`, { method: "PUT", body: { on } });
    spReplace(r.kit);
    toast(on ? `${k.name} goes on the stick` : `${k.name} left off the stick`, r.undo);
  } catch (e) { fail(e); }
  updatePlan();
}

function spEmpty() {
  return h("section", { class: "panel sp-editor sp-empty" },
    h("p", {}, "A kit is eight lanes of sounds and eight 16-step patterns. DECK001 plays kits through a sampler accessory: a pad box plugged into a deck, or a stand-alone sampler."),
    h("p", { class: "muted" }, "Make one, then drag a drop's loop, a stem slice or any audio file onto a lane."),
    h("button", { class: "primary", onclick: () => spNewKit().catch(fail) }, icon("plus"), "New kit"));
}

function spSeg(label, items, current, set, cls = "") {
  return h("div", { class: `seg ${cls}`, role: "group", "aria-label": label },
    items.map(([v, text, title]) => h("button", { type: "button", "aria-pressed": String(v === current), title: title || text, "data-spk": `${label}-${v}`, onclick: () => set(v) }, text)));
}

function spEditor() {
  const k = SP.kit;
  return h("section", { class: "panel sp-editor", "aria-label": `Kit ${k.name}` },
    h("div", { class: "panel-head" },
      h("h2", { class: "sp-kitname" }, k.name),
      h("button", { class: "tb small", "aria-label": "Rename the kit", title: "Rename", onclick: () => spRenameKit().catch(fail) }, icon("pencil", "ic sm")),
      h("button", { class: "tb small", "aria-label": "Copy the kit", title: "Copy the kit", onclick: () => spDuplicate().catch(fail) }, icon("copy", "ic sm")),
      h("span", { class: "spacer" }),
      h("button", { class: "ghost small", id: "spUndo", title: "Undo the last change to kits (Ctrl+Z)", disabled: !SP.undo.length, onclick: () => spUndo().catch(fail) }, "Undo"),
      h("button", { class: "danger small", title: "Delete the kit (Undo brings it back)", onclick: () => spDeleteKit().catch(fail) }, "Delete")),
    h("div", { class: "sp-transport" },
      h("button", { class: "primary", id: "spPlay", "data-spk": "play", title: "Play the pattern here (Space)", onclick: spToggle }),
      h("label", { class: "sp-bpm" }, "BPM ", h("input", { type: "number", min: "20", max: "999", step: "0.1", value: String(spBpm()), "data-spk": "bpm", "aria-label": "Tempo for the audition",
        onchange: (e) => { const v = Math.min(999, Math.max(20, +e.target.value || 124)); SP.bpm = v; e.target.value = v; try { localStorage.setItem("samplerBpm", String(v)); } catch {} } })),
      h("div", { class: "sp-field" }, h("span", {}, "Pattern"),
        spSeg("Pattern", k.patterns.map((p, n) => [n, p.name, `Pattern ${p.name}: the deck starts on the one chosen here`]), k.pattern,
          (n) => { k.pattern = n; spRender(); spSave(); })),
      h("label", { class: "sp-field sp-swing" }, h("span", {}, "Swing ", h("output", { id: "spSwingOut" }, `${Math.round(k.swing * 100)} %`)),
        h("input", { type: "range", min: "0", max: "75", step: "1", value: String(Math.round(k.swing * 100)), "data-spk": "swing", "aria-label": "Swing",
          oninput: (e) => { k.swing = +e.target.value / 100; $("#spSwingOut").textContent = `${e.target.value} %`; },
          onchange: () => spSave() })),
      h("span", { class: "spacer" }),
      spSeg("View", [["steps", "Steps", "Click or drag to switch steps on and off"], ["vel", "Velocity", "Drag up and down in a step to set how hard it hits"]], SP.view,
        (v) => { SP.view = v; spRender(); }),
      h("button", { class: "ghost small", title: `Clear pattern ${spPat().name} (Undo brings it back)`,
        onclick: () => { spPat().steps = spPat().steps.map((r) => r.map(() => 0)); spRender(); spSave(`Pattern ${spPat().name} cleared`); } }, "Clear")),
    h("div", { class: `sp-grid ${SP.view === "vel" ? "vel" : ""}`, onpointerdown: spPaintStart }, k.lanes.map((l, i) => spLaneRow(l, i))),
    spLanePanel());
}

function spLaneRow(l, i) {
  const sel = i === SP.lane, row = spPat().steps[i], job = spJobPill(i);
  return h("div", { class: `sp-lane${sel ? " sel" : ""}${l.muted ? " muted" : ""}`, "data-drop-lane": i },
    h("button", { class: "sp-lname", "aria-pressed": String(sel), "data-spk": `lane-${i}`, title: "Select the lane: its settings are below", onclick: () => { SP.lane = i; spRender(); } },
      h("span", { class: "sp-num" }, String(i + 1)), h("span", { class: "nm" }, l.name)),
    h("div", { class: "sp-sample" },
      h("button", { class: "tb small", "aria-label": `Lane ${i + 1}: previous sound`, title: "Previous file in the folder, or the stretch before", disabled: !l.sample,
        onclick: () => spAssign(i, { step: -1 }) }, icon("chevron-left", "ic sm")),
      h("button", { class: "sp-sname", "data-spk": `sname-${i}`, title: l.sample ? `${l.sample.label} · ${l.sample.seconds} s. Click to choose another file` : "Choose an audio file, or drag a sound here from Sounds",
        onclick: () => spPickFile(i).catch(fail) }, job || (l.sample ? l.sample.label : h("span", { class: "muted" }, "Empty"))),
      h("button", { class: "tb small", "aria-label": `Lane ${i + 1}: next sound`, title: "Next file in the folder, or the stretch after", disabled: !l.sample,
        onclick: () => spAssign(i, { step: 1 }) }, icon("chevron", "ic sm"))),
    h("button", { class: "sp-mute", "aria-pressed": String(l.muted), "aria-label": `Mute lane ${i + 1}`, title: "Mute: the lane keeps its place in the pattern", "data-spk": `mute-${i}`,
      onclick: () => { l.muted = !l.muted; spRender(); spSave(); } }, "M"),
    h("div", { class: "sp-steps", role: "group", "aria-label": `${l.name}, steps` }, row.map((v, j) =>
      h("button", { class: `sp-step${v > 0 ? " on" : ""}${j >= l.steps ? " out" : ""}${j % 4 === 0 ? " beat" : ""}`, style: `--v:${v}`,
        "data-lane": i, "data-step": j, "data-spk": `s${i}-${j}`, "aria-pressed": String(v > 0),
        "aria-label": `Lane ${i + 1} step ${j + 1}${v > 0 ? `, velocity ${Math.round(v * 100)} %` : ", off"}${j >= l.steps ? " (past the lane's length)" : ""}`,
        onclick: spStepClick, onkeydown: spStepKey }, h("i")))));
}

// A slider whose value is shown beside its name; moving it is heard at once, letting go saves (one undo).
function spSlider(label, value, { min, max, step = 1, fmt = String, toUi = (x) => x, fromUi = (x) => x, reset = null, set, title = "" }) {
  const out = h("output", {}, fmt(value));
  const input = h("input", { type: "range", min: String(min), max: String(max), step: String(step), value: String(toUi(value)), "aria-label": label, title,
    "data-spk": `sl-${label}`,
    oninput: (e) => { const v = fromUi(+e.target.value); set(v); out.textContent = fmt(v); },
    onchange: () => spSave(),
    ondblclick: reset == null ? null : () => { set(reset); spRender(); spSave(); } });
  return h("label", { class: "sp-field" }, h("span", {}, label, " ", out), input);
}

// Envelope times on a curved slider: fine at the short end, up to the deck's limits at the far end.
const spMs = (max) => ({ min: 0, max: 1000, toUi: (ms) => Math.round(1000 * Math.cbrt(ms / max)), fromUi: (x) => Math.round(max * (x / 1000) ** 3), fmt: (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms} ms`) });

function spLanePanel() {
  const i = SP.lane, l = SP.kit.lanes[i], s = l.sample;
  return h("section", { class: "sp-lanepanel", "aria-label": `Lane ${i + 1} settings` },
    h("div", { class: "sp-lp-head" },
      h("b", {}, `Lane ${i + 1}`),
      h("input", { class: "sp-lp-name", value: l.name, maxlength: "24", "aria-label": "Lane name", "data-spk": "lname",
        onchange: (e) => { l.name = e.target.value; spSave(); spRender(); } }),
      h("button", { class: "ghost small", disabled: !s, title: "Hear the sound once, with these settings", onclick: () => spPad(i) }, icon("play", "ic sm"), "Hear"),
      h("span", { class: "sp-lp-sound muted" }, s ? `${s.label} · ${s.seconds} s · ${s.channels === 1 ? "mono" : "stereo"}` : "No sound: drag one from Sounds, or click Empty to choose a file."),
      s ? h("button", { class: "ghost small", title: "Take the sound off this lane (the steps stay)", onclick: () => spAssign(i, { clear: true }) }, "Clear sound") : null),
    h("div", { class: "sp-lp-row" },
      h("div", { class: "sp-field" }, h("span", {}, "Voice"), spSeg("Voice", [[true, "Mono", "A new hit cuts the one before"], [false, "Poly", "Tails overlap (up to 8)"]], l.mono, (v) => { l.mono = v; spRender(); spSave(); })),
      h("div", { class: "sp-field" }, h("span", {}, "Direction"), spSeg("Direction", SP_DIRS, l.direction, (v) => { l.direction = v; spRender(); spSave(); })),
      h("div", { class: "sp-field" }, h("span", {}, "Rate"), spSeg("Rate", SP_RATES, l.rate, (v) => { l.rate = v; spRender(); spSave(); })),
      spSlider("Steps", l.steps, { min: 1, max: 16, title: "Pattern length: lanes of different lengths cycle against each other",
        set: (v) => { l.steps = v; $$(`.sp-step[data-lane="${i}"]`).forEach((c) => c.classList.toggle("out", +c.dataset.step >= v)); } })),
    h("div", { class: "sp-lp-row" },
      spSlider("Pitch", l.pitch, { min: -24, max: 24, step: 1, reset: 0, fmt: (v) => `${v > 0 ? "+" : ""}${v} st`, set: (v) => { l.pitch = v; }, title: "Semitones (the sound gets shorter as it goes up). Double-click: 0" }),
      spSlider("Volume", l.volume, { min: 0, max: 100, reset: 0.75, toUi: (v) => Math.round(v * 100), fromUi: (x) => x / 100, fmt: (v) => `${Math.round(v * 100)} %`, set: (v) => { l.volume = v; }, title: "Double-click: 75 %" }),
      spSlider("Attack", l.attack_ms, { ...spMs(5000), reset: 0, set: (v) => { l.attack_ms = v; } }),
      spSlider("Hold", l.hold_ms, { ...spMs(15000), reset: 0, set: (v) => { l.hold_ms = v; }, title: "Full level after the attack; 0 = the release starts at once" }),
      spSlider("Release", l.release_ms, { ...spMs(15000), reset: 200, set: (v) => { l.release_ms = v; } }),
      spSlider("Curve", l.curve, { min: -100, max: 100, reset: 0, toUi: (v) => Math.round(v * 100), fromUi: (x) => x / 100, fmt: (v) => (v === 0 ? "linear" : v > 0 ? `fast ${Math.round(v * 100)}` : `late ${Math.round(-v * 100)}`),
        set: (v) => { l.curve = v; }, title: "Release curve: right drops fast, left holds and drops late. Double-click: linear" })));
}

// ── Steps: click or drag to paint, velocity view drags levels ─────────────────
function spCell(el) { return el?.closest?.(".sp-step"); }
function spSetStep(el, v) {
  const i = +el.dataset.lane, j = +el.dataset.step;
  v = Math.round(Math.max(0, Math.min(1, v)) * 100) / 100;
  if (spPat().steps[i][j] === v) return;
  spPat().steps[i][j] = v;
  el.style.setProperty("--v", v);
  el.classList.toggle("on", v > 0);
  el.setAttribute("aria-pressed", String(v > 0));
}
function spVelAt(el, y) { const r = el.getBoundingClientRect(); return Math.round((1 - (y - r.top) / r.height) * 20) / 20; }
function spPaintStart(e) {
  const el = spCell(e.target);
  if (!el || e.button !== 0) return;
  e.preventDefault();
  el.focus({ preventScroll: true });
  const vel = SP.view === "vel";
  const cur = spPat().steps[+el.dataset.lane][+el.dataset.step];
  SP.paint = { vel, value: vel ? null : cur > 0 ? 0 : SP.lastVel, moved: false };
  spSetStep(el, vel ? spVelAt(el, e.clientY) : SP.paint.value);
  if (vel && spPat().steps[+el.dataset.lane][+el.dataset.step] > 0) SP.lastVel = spPat().steps[+el.dataset.lane][+el.dataset.step];
  const move = (m) => {
    const c = spCell(document.elementFromPoint(m.clientX, m.clientY));
    if (!c) return;
    SP.paint.moved = true;
    spSetStep(c, vel ? spVelAt(c, m.clientY) : SP.paint.value);
  };
  const up = () => {
    removeEventListener("pointermove", move); removeEventListener("pointerup", up); removeEventListener("pointercancel", up);
    SP.paint = null; SP.clickGuard = performance.now();
    spRender(); spSave();
  };
  addEventListener("pointermove", move); addEventListener("pointerup", up); addEventListener("pointercancel", up);
}
// Keyboard: Space / Enter switch a step (a click from the pointer was already handled on pointer down).
function spStepClick(e) {
  if (e.detail > 0 || performance.now() - (SP.clickGuard || 0) < 300) return;
  const el = e.currentTarget, v = spPat().steps[+el.dataset.lane][+el.dataset.step];
  spSetStep(el, v > 0 ? 0 : SP.lastVel); spRender(); spSave();
}
function spStepKey(e) {
  const el = e.currentTarget, i = +el.dataset.lane, j = +el.dataset.step;
  const go = (li, sj) => $(`.sp-step[data-lane="${li}"][data-step="${sj}"]`)?.focus();
  if (e.key === "ArrowRight") { e.preventDefault(); go(i, (j + 1) % 16); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); go(i, (j + 15) % 16); }
  else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && SP.view === "vel") {
    e.preventDefault();
    const v = spPat().steps[i][j] + (e.key === "ArrowUp" ? 0.1 : -0.1);
    spSetStep(el, v); spSave();
  } else if (e.key === "ArrowUp") { e.preventDefault(); go((i + 7) % 8, j); }
  else if (e.key === "ArrowDown") { e.preventDefault(); go((i + 1) % 8, j); }
}

// ── Sounds: a file, or a stretch of a library track dragged onto a lane ───────
function spRegions(t) {
  const g = t?.grid, out = [];
  if (!t) return out;
  const dur = (t.duration || 0) * 1000;
  const beat = g?.period_ms || 500, bar = beat * (g?.beats_per_bar >= 2 ? g.beats_per_bar : 4);
  const bar0 = g ? g.first_beat_ms + g.downbeat_index * beat : 0;
  const snap = (ms) => Math.max(0, bar0 + Math.round((ms - bar0) / bar) * bar);
  const take = { beat, bar1: bar, bar2: 2 * bar, bar4: 4 * bar }[SP.src.take];
  const region = (kind, label, a, b, title) => {
    const end = Math.min(dur || Infinity, take ? Math.min(b, a + take) : b);
    if (end - a >= 20) out.push({ kind, label, start_ms: Math.round(a), end_ms: Math.round(end), title });
  };
  if (state.current?.id === t.id && state.sel) region("sel", "Selection", state.sel.start_ms, state.sel.end_ms, "The stretch selected on the waveform");
  for (const c of (t.cues || []).filter((c) => !c.slot && c.end_ms > c.start_ms).sort((a, b) => a.start_ms - b.start_ms)) {
    region("loop", c.label || "Loop", c.start_ms, c.end_ms, `Saved loop ${fmtMs(c.start_ms)}–${fmtMs(c.end_ms)}`);
  }
  for (const c of (t.cues || []).filter((c) => c.slot >= 1 && c.slot <= 8).sort((a, b) => a.slot - b.slot)) {
    region("cue", `Cue ${PAD[c.slot - 1]}${c.label ? ` ${c.label}` : ""}`, c.start_ms, dur, `Hot cue ${PAD[c.slot - 1]} at ${fmtMs(c.start_ms)}`);
  }
  for (const s of t.sections || []) {
    const a = snap(s.start_ms);
    region("section", s.kind, a, s.end_ms, `${s.kind}, ${fmtMs(s.start_ms)}–${fmtMs(s.end_ms)}`);
  }
  return out;
}
function spSourceFor(r) {
  const takeLabel = SP_TAKES.find((x) => x[0] === SP.src.take)[1];
  return { source: { kind: "track", track_id: SP.src.track.id, start_ms: r.start_ms, end_ms: r.end_ms, stem: SP.src.stem || null,
                     label: SP.src.take === "whole" ? r.label : `${r.label} ${takeLabel}` } };
}
function spSources() {
  const t = SP.src.track, regions = spRegions(t), stems = t?.stem_files?.length;
  const tracks = state.tracks.filter((x) => x.analysed_at);
  return h("section", { class: "panel sp-sources", "aria-label": "Sounds" },
    h("div", { class: "panel-head" }, h("h2", {}, "Sounds")),
    h("p", { class: "muted small-print" }, `Drag a sound onto a lane, or click it to put it on the selected lane (${SP.lane + 1}). Up to 15 s is used, converted to 16-bit 44.1 kHz.`),
    h("button", { class: "ghost wide-btn", disabled: !SP.kit, onclick: () => spPickFile(SP.lane).catch(fail) }, icon("folder", "ic sm"), "Choose an audio file…"),
    h("div", { class: "sp-src-head" }, "From the library"),
    h("label", { class: "field" }, "Track", h("select", { "data-spk": "srctrack", "aria-label": "Track to take sounds from",
      onchange: async (e) => { SP.src.track = e.target.value ? await api(`/api/tracks/${e.target.value}`).catch(() => null) : null; if (!SP.src.track?.stem_files?.length) SP.src.stem = ""; spRender(); } },
      h("option", { value: "" }, tracks.length ? "Choose a track" : "No analysed tracks in this list"),
      tracks.map((x) => h("option", { value: String(x.id), selected: x.id === t?.id ? true : null }, `${x.artist ? `${x.artist} – ` : ""}${x.title || "Untitled"}`)))),
    t ? h("div", { class: "sp-field" }, h("span", {}, "From"), spSeg("Stem", SP_STEMS.map(([v, l]) => [v, l, v && !stems ? "Make stems for this track first" : l]), SP.src.stem,
      (v) => { if (v && !stems) return toast("This track has no stems yet: make them first"); SP.src.stem = v; spRender(); })) : null,
    t ? h("div", { class: "sp-field" }, h("span", {}, "Take"), spSeg("Take", SP_TAKES, SP.src.take, (v) => { SP.src.take = v; spRender(); })) : null,
    t ? (regions.length
      ? h("div", { class: "sp-chips" }, regions.map((r) => h("button", { class: `chip sp-chip ${r.kind}`, title: `${r.title}. Takes ${((r.end_ms - r.start_ms) / 1000).toFixed(2)} s. Drag onto a lane, or click for lane ${SP.lane + 1}`,
          disabled: !SP.kit, onpointerdown: (e) => spDragArm(e, r), onclick: () => { if (performance.now() - (SP.dragEnded || 0) > 80) spAssign(SP.lane, spSourceFor(r)); } },
          h("i"), icon(r.kind === "loop" ? "repeat" : r.kind === "sel" ? "check" : "deck", "ic sm"), r.label)))
      : h("p", { class: "muted" }, "This track has no sections, loops or cues yet. Open it and select a stretch, or analyse it."))
      : null);
}

// Dragging a sound onto a lane, with the pointer (the desktop window hands HTML drag and drop to the OS).
function spDragArm(e, r) {
  if (e.button !== 0 || !SP.kit) return;
  const d = { r, x: e.clientX, y: e.clientY, on: false, over: null, ghost: null };
  const move = (m) => {
    if (!d.on) {
      if (Math.hypot(m.clientX - d.x, m.clientY - d.y) < 6) return;
      d.on = true;
      d.ghost = h("div", { class: "drag-ghost" }, r.label);
      document.body.append(d.ghost);
      document.body.classList.add("dragging-tracks");
    }
    d.ghost.style.transform = `translate(${m.clientX + 14}px, ${m.clientY + 16}px)`;
    const over = document.elementFromPoint(m.clientX, m.clientY)?.closest?.("[data-drop-lane]") || null;
    if (over !== d.over) { d.over?.classList.remove("drop"); over?.classList.add("drop"); d.over = over; }
  };
  const end = (ok) => {
    removeEventListener("pointermove", move); removeEventListener("pointerup", upOk); removeEventListener("pointercancel", upNo); removeEventListener("keydown", esc, true);
    d.ghost?.remove(); d.over?.classList.remove("drop"); document.body.classList.remove("dragging-tracks");
    if (!d.on) return;
    SP.dragEnded = performance.now();
    if (ok && d.over) { const lane = +d.over.dataset.dropLane; SP.lane = lane; spAssign(lane, spSourceFor(r)); }
  };
  const upOk = () => end(true), upNo = () => end(false);
  const esc = (k) => { if (k.key === "Escape" && d.on) { k.stopPropagation(); end(false); } };
  addEventListener("pointermove", move); addEventListener("pointerup", upOk); addEventListener("pointercancel", upNo); addEventListener("keydown", esc, true);
}

// ── Audition (Web Audio), with the deck's rules (SamplerDsp, firmware sampler_engine) ───
const SPA = { ctx: null, out: null, ready: new Map(), loading: new Map(), playing: false, timer: null, lanes: [], marks: [], raf: 0 };
function spCtx() {
  if (!SPA.ctx) {
    SPA.ctx = new AudioContext();
    SPA.out = SPA.ctx.createGain(); SPA.out.gain.value = 0.9; SPA.out.connect(SPA.ctx.destination);
  }
  return SPA.ctx;
}
function spLoadBuffers() {
  for (const l of SP.kit?.lanes || []) {
    const sha = l.sample?.sha1;
    if (!sha || SPA.ready.has(sha) || SPA.loading.has(sha)) continue;
    SPA.loading.set(sha, fetch(`/api/sampler/samples/${sha}`).then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error("missing"))))
      .then((a) => spCtx().decodeAudioData(a)).then((b) => SPA.ready.set(sha, b)).catch(() => {}).finally(() => SPA.loading.delete(sha)));
  }
}
// Release gain for progress x (0..1) and curve c (-1..1): c >= 0 drops fast, c < 0 holds and drops late.
function spRelease(x, c) {
  const k = 2 ** (5 * Math.abs(c)) - 1;
  return c >= 0 ? (1 - x) / (1 + k * x) : 1 - x / (1 + k * (1 - x));
}
function spCut(v, t) {
  if (v.end <= t) return;
  const p = v.g.gain;
  if (p.cancelAndHoldAtTime) p.cancelAndHoldAtTime(t); else { p.cancelScheduledValues(t); p.setValueAtTime(p.value, t); }
  p.linearRampToValueAtTime(0, t + 0.003);
  try { v.src.stop(t + 0.004); } catch {}
  v.end = t;
}
function spHit(i, l, vel, t) {
  const buf = l.sample && SPA.ready.get(l.sample.sha1);
  if (!buf) return;
  const ctx = SPA.ctx, src = ctx.createBufferSource(), g = ctx.createGain();
  src.buffer = buf; src.playbackRate.value = 2 ** (l.pitch / 12);
  src.connect(g); g.connect(SPA.out);
  const peak = l.volume * vel, a = l.attack_ms / 1000, hold = l.hold_ms / 1000, rel = Math.max(0.001, l.release_ms / 1000);
  g.gain.setValueAtTime(a > 0 ? 0 : peak, t);
  if (a > 0) g.gain.linearRampToValueAtTime(peak, t + a);
  if (hold > 0) g.gain.setValueAtTime(peak, t + a + hold);
  const curve = Float32Array.from({ length: 32 }, (_, n) => peak * spRelease(n / 31, l.curve));
  g.gain.setValueCurveAtTime(curve, t + a + hold, rel);
  const end = Math.min(t + buf.duration / src.playbackRate.value, t + a + hold + rel);
  src.start(t); src.stop(end + 0.005);
  const lane = SPA.lanes[i] || (SPA.lanes[i] = { voices: [] });
  lane.voices = lane.voices.filter((v) => v.end > t);
  if (l.mono) lane.voices.forEach((v) => spCut(v, t));
  else if (lane.voices.length >= 8) spCut(lane.voices.shift(), t);
  lane.voices = lane.voices.filter((v) => v.end > t);
  lane.voices.push({ src, g, end });
}
function spPad(i) {
  const ctx = spCtx();
  ctx.resume();
  spLoadBuffers();
  const l = SP.kit.lanes[i];
  const go = () => spHit(i, l, 1, ctx.currentTime + 0.01);
  if (SPA.ready.has(l.sample?.sha1)) go(); else Promise.all(SPA.loading.values()).then(go);
}
// Which step a lane plays on its k-th tick since the start.
function spIndex(l, k) {
  const n = l.steps;
  if (l.direction === "reverse") return n - 1 - (k % n);
  if (l.direction === "pingpong") { if (n < 2) return 0; const p = k % (2 * n - 2); return p < n ? p : 2 * n - 2 - p; }
  if (l.direction === "random") return Math.floor(Math.random() * n);
  return k % n;
}
function spSchedule() {
  const ctx = SPA.ctx, kit = SP.kit;
  if (!kit) return spStop();
  const horizon = ctx.currentTime + 0.12, six = 60 / spBpm() / 4;
  kit.lanes.forEach((l, i) => {
    const st = SPA.lanes[i] || (SPA.lanes[i] = { voices: [] });
    if (st.next == null) { st.next = SPA.t0; st.k = 0; }
    const len = six * { n: 1, d: 1.5, t: 2 / 3 }[l.rate];
    while (st.next < horizon) {
      // Swing: every second tick in time (not in the pattern) is late by swing × the lane's step length.
      const t = st.next + (st.k % 2 === 1 ? kit.swing * len : 0), j = spIndex(l, st.k);
      const v = kit.patterns[kit.pattern].steps[i][j];
      SPA.marks.push({ t, i, j });
      if (v > 0 && !l.muted) spHit(i, l, v, t);
      st.k++; st.next += len;
    }
  });
}
function spDraw() {
  if (!SPA.playing) return;
  const now = SPA.ctx.currentTime, cur = new Map();
  SPA.marks = SPA.marks.filter((m) => { if (m.t <= now) { cur.set(m.i, m.j); return false; } return true; });
  for (const [i, j] of cur) {
    $$(`.sp-step.now[data-lane="${i}"]`).forEach((e) => e.classList.remove("now"));
    $(`.sp-step[data-lane="${i}"][data-step="${j}"]`)?.classList.add("now");
  }
  SPA.raf = requestAnimationFrame(spDraw);
}
function spStart() {
  if (!SP.kit) return;
  const ctx = spCtx();
  ctx.resume();
  spLoadBuffers();
  Promise.all(SPA.loading.values()).then(() => {
    SPA.playing = true; SPA.lanes = []; SPA.marks = []; SPA.t0 = ctx.currentTime + 0.08;
    clearInterval(SPA.timer);
    SPA.timer = setInterval(spSchedule, 25);
    spSchedule(); spDraw(); spRender();
  });
}
function spStop() {
  if (!SPA.playing) return;
  SPA.playing = false;
  clearInterval(SPA.timer); cancelAnimationFrame(SPA.raf);
  const t = SPA.ctx.currentTime;
  SPA.lanes.forEach((l) => l?.voices.forEach((v) => spCut(v, t)));
  SPA.lanes = []; SPA.marks = [];
  $$(".sp-step.now").forEach((e) => e.classList.remove("now"));
  spRender();
}
function spToggle() { SPA.playing ? spStop() : spStart(); }
// Space plays and stops while the sampler is on screen. In a field it types, and on a button (a step) it presses it.
addEventListener("keydown", (e) => {
  if (e.key !== " " || !$("#view-sampler")?.classList.contains("active") || !$("#modal").hidden) return;
  if (["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(document.activeElement?.tagName)) return;
  e.preventDefault(); spToggle();
});
