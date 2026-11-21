//! OSC/PILOT layout for DECK001 (docs/OSC.md section 3, how to use it: docs/OSCPILOT.md).
//!
//!     pub fn deck001_layout(deck_host: Option<&str>) -> serde_json::Value
//!     pub fn deck001_layout_bytes(deck_host: Option<&str>) -> Vec<u8>    // the same, as file bytes
//!
//! Builds `DECK001.plt`, an OSC/PILOT project (deadmau5's touchscreen OSC surface) that drives the
//! deck through its control API (docs/OSC.md section 2) and shows its state. `deck_host` is the
//! deck's IP address or hostname; `None` or blank writes a placeholder (192.168.1.100) to change in
//! OSC/PILOT's settings. Destination A is that host on port 9000, set inside the project ("project
//! specific" OSC), so opening the file is the whole setup.
//!
//! The .plt format is plain JSON with no public spec. Everything here was learned from OSC/PILOT
//! 1.15.5 itself: its two bundled layouts (`data/default_dj.plt`, `data/default_dj_ipad.plt`), the
//! demo project embedded in `OSCpilot.exe`, and the exe's widget editor, which names the property
//! behind each field (see `prop`). Widget properties are keyed by a number: the property id << 16,
//! plus an index for properties that come in sets (pad X/Y, the five OSC sockets). Values we don't
//! need are written as OSC/PILOT itself writes them for a new widget, so the app sees a normal file.
//!
//! Layout choices, for a 1024 × 768 landscape tablet:
//! - The deck's on/off controls (play, loop, quantize, AUTO PILOT) are triggers: the deck flips on
//!   a press (1) and ignores the release (0). They are momentary buttons, because a toggle widget
//!   sends 0 on every second press, which the deck ignores. A read-only coral "lamp" above each one
//!   is bound to the matching `/deck001/state/...` address, so what is lit is what the deck reports.
//! - LANES takes 0 or 1, so it is a real toggle, also with a lamp.
//! - Step controls (loop size, loop move, beat jump, tempo, browser) are momentary buttons that send
//!   -1 or +1 on press and 0 on release; a step of 0 moves nothing.
//! - Labels and the position bar are bound straight to the state addresses; OSC/PILOT shows
//!   whatever arrives there. They fill in after the first button press (the deck answers whoever
//!   last talked to it) or REFRESH.
//! - Colours: OSC/PILOT has an 8-colour palette per project; ours is DKPRP's dark-mode greys with
//!   Hot Coral for PLAY, the lamps and the position bar only. MIDI is off on every widget.

use serde_json::{json, Map, Value};

/// Destination A when no deck address is known yet.
pub const PLACEHOLDER_HOST: &str = "192.168.1.100";
/// The deck's control port (docs/OSC.md section 2).
pub const DECK_PORT: u16 = 9000;
/// OSC/PILOT's own default "Listen On" port for destination A. The deck answers on the port the
/// tablet sends from, which OSC/PILOT also listens on, so this only matters for a deck feedback
/// target set by hand.
const LISTEN_PORT: u16 = 8000;

/// Logical canvas: a landscape tablet. OSC/PILOT draws widgets at these pixel positions.
const W: i64 = 1024;
const H: i64 = 768;

/// Widget property ids, as OSC/PILOT's widget editor labels them. Only the ones we set are named;
/// the rest keep the values OSC/PILOT writes for a new widget.
mod prop {
    pub const VALUE: u32 = 0x01_0000; // the widget's value; a label's text
    pub const OSC_ADDRESS: u32 = 0x02_0000;
    pub const NAME: u32 = 0x03_0000; // name shown in edit mode
    pub const COLOR: u32 = 0x0A_0000; // index into the project palette
    pub const TOGGLE: u32 = 0x16_0000; // button: toggle (true) or momentary (false)
    pub const HORIZONTAL: u32 = 0x1C_0000; // slider
    pub const MIDI_CH: u32 = 0x23_0000; // "" = no MIDI
    pub const MIDI_CC: u32 = 0x24_0000;
    pub const MIDI_NOTE: u32 = 0x25_0000;
    pub const READ_ONLY: u32 = 0x26_0000;
    pub const FONT_SIZE: u32 = 0x2E_0000; // a string on labels, a number on buttons (as the app writes)
    pub const FONT_COLOR: u32 = 0x2F_0000; // palette index
    pub const BOLD: u32 = 0x30_0000;
    pub const GUID: u32 = 0x38_0000;
    pub const ALIGN: u32 = 0x39_0000; // 0 left, 1 centre, 2 right
    pub const TEXT: u32 = 0x3C_0000; // button caption
    pub const OSC_LOW: u32 = 0x3F_0000; // "OSC OFF" on buttons
    pub const OSC_HIGH: u32 = 0x40_0000; // "ON" on buttons
    pub const OSC_SOCKET: u32 = 0x49_0000; // + 0..4 = destinations A..E
}

/// Palette slots (OSC/PILOT keeps eight colours per project; widgets refer to them by index).
/// Slot 4 is the app's default text colour, slot 1 its default container colour, so those two stay
/// in their usual roles; OSC/PILOT also uses slot 0 for its own edit-mode chrome.
const CORAL: u8 = 0; // Hot Coral (DKPRP dark-mode accent #f26a60)
const LINE: u8 = 1; // #46464c panel outlines
const INK: u8 = 4; // #f2f2f2 main text
const INK_2: u8 = 5; // #b6b6bb secondary text
// #8a8a90 captions and ordinary buttons. A pressed or switched-on button fills with its colour
// under white text, so button colours stay mid-grey: a light grey fill hides the caption.
const MUTED: u8 = 3;
const DIM: u8 = 7; // #6b6b71 housekeeping buttons (REFRESH)

/// RGBA 0..1, in slot order. Slots 2 and 6 are spare greys.
fn palette() -> Value {
    fn rgb(hex: u32) -> Value {
        let c = |shift: u32| ((((hex >> shift) & 0xFF) as f64 / 255.0) * 1e4).round() / 1e4;
        json!([c(16), c(8), c(0), 1])
    }
    Value::Array(
        [0xf26a60, 0x46464c, 0x26262a, 0x8a8a90, 0xf2f2f2, 0xb6b6bb, 0x1c1c1f, 0x6b6b71]
            .into_iter()
            .map(rgb)
            .collect(),
    )
}

/// Widget type numbers in the .plt.
mod kind {
    pub const BUTTON: i64 = 320;
    pub const SLIDER: i64 = 321;
    pub const LABEL: i64 = 324;
    pub const CONTAINER: i64 = 327;
}

/// [left, top, right, bottom] in canvas pixels, as the .plt stores bounds.
type Rect = [i64; 4];

/// Collects the widgets of the one workspace we fill, in drawing order (first = furthest back).
struct Layout {
    widgets: Vec<Value>,
}

impl Layout {
    fn push(&mut self, kind: i64, key: &str, rect: Rect, props: Map<String, Value>) {
        let mut props = props;
        set(&mut props, prop::GUID, json!(guid(key)));
        self.widgets.push(json!({
            "enabled": true,
            "properties": props,
            "bounds": rect,
            "children": [],
            "uiOrder": self.widgets.len(),
            "visible": true,
            "type": kind,
        }));
    }

    /// A panel behind a group of controls.
    fn panel(&mut self, key: &str, rect: Rect) {
        let mut p = common(LINE, key);
        for (k, v) in [
            (0x01_0000, json!(0)),
            (0x0C_0000, json!(true)), // border
            (0x08_0000, json!(0)),
            (0x2D_0000, json!(true)), // background
            (0x29_0000, json!(0)),    // horizontal line
            (0x2A_0000, json!(0)),    // vertical line
            (0x3E_0000, json!(1)),
            (0x0B_0000, json!(0)), // circular
            (0x15_0000, json!(false)),
        ] {
            set(&mut p, k, v);
        }
        self.push(kind::CONTAINER, key, rect, p);
    }

    /// Text. With an address it shows whatever arrives there (strings as they are, numbers to
    /// three decimals); without one it is a fixed caption.
    #[allow(clippy::too_many_arguments)]
    fn label(&mut self, key: &str, rect: Rect, text: &str, address: &str, size: u32, color: u8, bold: bool, align: u8) {
        let mut p = common(color, key);
        set(&mut p, prop::VALUE, json!(text));
        set(&mut p, prop::OSC_ADDRESS, json!(address));
        set(&mut p, 0x0C_0000, json!(false)); // no border
        set(&mut p, prop::FONT_SIZE, json!(size.to_string()));
        set(&mut p, prop::ALIGN, json!(align));
        set(&mut p, 0x3A_0000, json!(4)); // margin
        set(&mut p, 0x3B_0000, json!(false)); // auto size
        set(&mut p, prop::FONT_COLOR, json!(color));
        set(&mut p, prop::BOLD, json!(bold));
        self.push(kind::LABEL, key, rect, p);
    }

    fn caption(&mut self, key: &str, rect: Rect, text: &str) {
        self.label(key, rect, text, "", 12, MUTED, true, 0);
    }

    /// A button sending `on` when pressed (or switched on) and `off` when released (or switched off).
    #[allow(clippy::too_many_arguments)]
    fn button(&mut self, key: &str, rect: Rect, text: &str, address: &str, toggle: bool, on: i64, off: i64, color: u8, size: u32) {
        let mut p = button_props(color, key, address, toggle, false);
        set(&mut p, prop::OSC_LOW, json!(off));
        set(&mut p, prop::OSC_HIGH, json!(on));
        set(&mut p, prop::TEXT, json!(text));
        set(&mut p, prop::FONT_SIZE, json!(size));
        self.push(kind::BUTTON, key, rect, p);
    }

    /// Momentary trigger: 1 on press, 0 on release (the deck ignores the 0).
    fn trigger(&mut self, key: &str, rect: Rect, text: &str, address: &str) {
        self.button(key, rect, text, address, false, 1, 0, MUTED, 16);
    }

    /// A pair of step buttons side by side: -1 on the left, +1 on the right, 0 on release.
    fn steps(&mut self, key: &str, x: i64, y: i64, address: &str, minus: &str, plus: &str) {
        self.button(&format!("{key}-"), [x, y, x + 136, y + 48], minus, address, false, -1, 0, MUTED, 16);
        self.button(&format!("{key}+"), [x + 152, y, x + 288, y + 48], plus, address, false, 1, 0, MUTED, 16);
    }

    /// A read-only button lit while the deck reports 1 at `state_address`, as a bar 24 px tall
    /// just above `over` (the control it belongs to). OSC/PILOT doesn't draw the lit fill of
    /// buttons much under 24 px, and with no border an unlit lamp is only a faint shape.
    fn lamp(&mut self, key: &str, over: Rect, state_address: &str) {
        let [left, top, right, _] = over;
        let mut p = button_props(CORAL, key, state_address, true, true);
        set(&mut p, 0x0C_0000, json!(false)); // no border
        set(&mut p, prop::OSC_LOW, json!(0));
        set(&mut p, prop::OSC_HIGH, json!(1));
        set(&mut p, prop::TEXT, json!(""));
        set(&mut p, prop::FONT_SIZE, json!(16));
        self.push(kind::BUTTON, key, [left, top - 32, right, top - 8], p);
    }

    /// Read-only horizontal bar following a 0..1 state value.
    fn meter(&mut self, key: &str, rect: Rect, state_address: &str) {
        let mut p = common(CORAL, key);
        for (k, v) in [
            (prop::VALUE, json!(0)),
            (prop::OSC_ADDRESS, json!(state_address)),
            (prop::MIDI_CH, json!("")),
            (prop::MIDI_CC, json!("")),
            (prop::MIDI_NOTE, json!("")),
            (0x48_0000, json!("")), // custom out args
            (0x8018_0000, json!(false)),
            (0x18_0000, json!(0.5)), // return to
            (0x801A_0000, json!(false)),
            (0x1D_0000, json!(0.75)), // speed
            (0x17_0000, json!(false)), // bidirectional
            (0x19_0000, json!(8)),     // steps
            (0x8019_0000, json!(false)),
            (prop::READ_ONLY, json!(true)),
            (0x1A_0000, json!(0.5)),
            (0x15_0000, json!(true)),
            (0x1B_0000, json!(true)),
            (prop::HORIZONTAL, json!(true)),
            (0x43_0000, json!(false)),
            (prop::FONT_SIZE, json!(16)),
            (prop::ALIGN, json!(1)),
            (0x3A_0000, json!(4)),
            (0x3B_0000, json!(false)),
            (prop::FONT_COLOR, json!(INK)),
            (prop::BOLD, json!(false)),
        ] {
            set(&mut p, k, v);
        }
        self.push(kind::SLIDER, key, rect, p);
    }
}

/// Properties every widget carries: colour, opacity, value range, loopback off, OSC socket A only.
fn common(color: u8, name: &str) -> Map<String, Value> {
    let mut p = Map::new();
    set(&mut p, prop::COLOR, json!(color));
    set(&mut p, 0x09_0000, json!(1)); // opacity
    set(&mut p, prop::OSC_LOW, json!(0));
    set(&mut p, prop::OSC_HIGH, json!(1));
    set(&mut p, 0x44_0000, json!(false)); // OSC loopback
    for i in 0..5 {
        set(&mut p, prop::OSC_SOCKET + i, json!(i == 0)); // destination A only
    }
    set(&mut p, prop::NAME, json!(name.to_uppercase()));
    p
}

fn button_props(color: u8, name: &str, address: &str, toggle: bool, read_only: bool) -> Map<String, Value> {
    let mut p = common(color, name);
    for (k, v) in [
        (prop::VALUE, json!(0)),
        (0x0C_0000, json!(true)), // border
        (0x08_0000, json!(0)),
        (0x2D_0000, json!(true)), // background
        (0x29_0000, json!(0)),
        (0x2A_0000, json!(0)),
        (0x3E_0000, json!(1)),
        (0x0B_0000, json!(0)),
        (0x15_0000, json!(true)), // constrained
        (prop::TOGGLE, json!(toggle)),
        (prop::OSC_ADDRESS, json!(address)),
        (0x48_0000, json!("")), // custom out args
        (prop::MIDI_CH, json!("")),
        (prop::MIDI_CC, json!("")),
        (prop::MIDI_NOTE, json!("")),
        (0x41_0000, json!(127)), // MIDI velocity
        (0x42_0000, json!(127)), // CC value on
        (0x47_0000, json!("")),  // OSC re-send interval: off
        (prop::ALIGN, json!(1)),
        (0x3A_0000, json!(4)),
        (0x3B_0000, json!(false)),
        (prop::FONT_COLOR, json!(INK)),
        (prop::BOLD, json!(true)),
        (prop::READ_ONLY, json!(read_only)),
        (0x22_0000, json!(false)),
    ] {
        set(&mut p, k, v);
    }
    p
}

/// Property keys are the decimal id as a string; the high-bit ids are written as negative numbers.
fn set(p: &mut Map<String, Value>, id: u32, v: Value) {
    p.insert((id as i32).to_string(), v);
}

/// Stable GUID per widget (FNV-1a of its key), so the same deck gives the same file every time.
fn guid(key: &str) -> String {
    let fnv = |seed: u64| {
        key.bytes().fold(seed, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    };
    let (a, b) = (fnv(0xcbf2_9ce4_8422_2325), fnv(0x6c62_272e_07bb_0142));
    format!(
        "{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}",
        a >> 32,
        (a >> 16) & 0xFFFF,
        a & 0xFFF,
        0x8000 | (b >> 48) & 0x3FFF,
        b & 0xFFFF_FFFF_FFFF
    )
}

/// The DECK001 controls, laid out on one workspace.
fn deck001_widgets() -> Vec<Value> {
    let mut l = Layout { widgets: Vec::new() };
    let s = |name: &str| format!("/deck001/state/{name}");

    // Panels first so they sit behind everything.
    l.panel("header-panel", [16, 16, 1008, 160]);
    l.panel("deck-panel", [16, 176, 336, 752]);
    l.panel("loop-panel", [352, 176, 672, 752]);
    l.panel("browse-panel", [688, 176, 1008, 752]);

    // Header: what's loaded, tempo, keylock, where we are.
    l.label("title", [32, 24, 656, 64], "DECK001", &s("title"), 24, INK, true, 0);
    l.label("artist", [32, 64, 656, 96], "", &s("artist"), 16, INK_2, false, 0);
    l.label("bpm", [672, 24, 776, 64], "-", &s("bpm"), 20, INK, true, 1);
    l.label("tempo", [784, 24, 888, 64], "-", &s("tempo"), 20, INK, true, 1);
    l.label("keylock-mode", [896, 24, 992, 64], "-", &s("keylock"), 16, INK, true, 1);
    l.label("bpm-caption", [672, 64, 776, 88], "BPM", "", 12, MUTED, true, 1);
    l.label("tempo-caption", [784, 64, 888, 88], "TEMPO %", "", 12, MUTED, true, 1);
    l.label("keylock-caption", [896, 64, 992, 88], "KEYLOCK", "", 12, MUTED, true, 1);
    l.label("time", [32, 104, 128, 144], "0:00", &s("time"), 16, INK, true, 0);
    l.meter("position", [144, 112, 880, 136], &s("position"));
    l.label("remain", [896, 104, 992, 144], "-0:00", &s("remain"), 16, INK, true, 2);

    // Left: transport and hot cues. Each on/off control has a lamp just above it.
    let play = [32, 224, 320, 336];
    l.lamp("play-lamp", play, &s("playing"));
    l.button("play", play, "PLAY", "/deck001/play", false, 1, 0, CORAL, 24);
    l.caption("cues-caption", [32, 344, 320, 368], "HOT CUES");
    for i in 0..8 {
        let (x, y) = (32 + (i % 4) * 72, 400 + (i / 4) * 128);
        let (n, pad) = (i + 1, [x, y, x + 64, y + 80]);
        let letter = (b'A' + i as u8) as char;
        l.lamp(&format!("cue{n}-lamp"), pad, &s(&format!("cue/{n}")));
        l.trigger(&format!("cue{n}"), pad, &letter.to_string(), &format!("/deck001/cue/{n}"));
    }
    let quantize = [32, 672, 168, 736];
    l.lamp("quantize-lamp", quantize, &s("quantize"));
    l.trigger("quantize", quantize, "QUANTIZE", "/deck001/quantize");
    l.trigger("keylock", [184, 672, 320, 736], "KEYLOCK", "/deck001/keylock");

    // Middle: loop, beat jump, tempo.
    let looping = [368, 224, 656, 272];
    l.lamp("loop-lamp", looping, &s("loop"));
    l.trigger("loop", looping, "LOOP", "/deck001/loop");
    l.caption("loop-size-caption", [368, 280, 656, 304], "LOOP SIZE");
    l.steps("loop-size", 368, 304, "/deck001/loop/size", "HALVE", "DOUBLE");
    l.caption("loop-move-caption", [368, 352, 656, 376], "LOOP MOVE");
    l.steps("loop-move", 368, 376, "/deck001/loop/move", "BACK", "FORWARD");
    l.caption("beatjump-caption", [368, 424, 656, 448], "BEAT JUMP");
    l.steps("beatjump", 368, 448, "/deck001/beatjump", "BACK", "FORWARD");
    l.caption("tempo-coarse-caption", [368, 504, 656, 528], "TEMPO");
    l.steps("tempo-coarse", 368, 528, "/deck001/tempo/coarse", "-", "+");
    l.caption("tempo-fine-caption", [368, 576, 656, 600], "TEMPO FINE");
    l.steps("tempo-fine", 368, 600, "/deck001/tempo/fine", "-", "+");
    l.trigger("tempo-reset", [368, 672, 656, 736], "RESET TEMPO", "/deck001/tempo/reset");

    // Right: browser, automation, refresh.
    l.caption("browser-caption", [704, 184, 992, 204], "BROWSER");
    l.trigger("browse", [704, 208, 992, 272], "BROWSE", "/deck001/browse");
    l.steps("browse-select", 704, 288, "/deck001/browse/select", "UP", "DOWN");
    l.trigger("load", [704, 352, 992, 416], "LOAD", "/deck001/browse/load");
    l.caption("automation-caption", [704, 424, 992, 448], "AUTOMATION");
    let autopilot = [704, 488, 992, 544];
    l.lamp("autopilot-lamp", autopilot, &s("autopilot"));
    l.trigger("autopilot", autopilot, "AUTO PILOT", "/deck001/autopilot");
    let lanes = [704, 592, 992, 640];
    l.lamp("lanes-lamp", lanes, &s("lanes"));
    l.button("lanes", lanes, "LANES", "/deck001/lanes", true, 1, 0, MUTED, 16);
    l.button("refresh", [704, 672, 992, 736], "REFRESH", "/deck001/refresh", false, 1, 0, DIM, 16);

    l.widgets
}

/// The OSC/PILOT project for DECK001 at `deck_host` (see the module docs).
pub fn deck001_layout(deck_host: Option<&str>) -> Value {
    let host = deck_host.map(str::trim).filter(|h| !h.is_empty()).unwrap_or(PLACEHOLDER_HOST);
    let bounds = [0, 0, W, H];
    // OSC/PILOT always has 32 workspaces; ours is the first, the rest are empty as in a new project.
    let transition = json!({ "properties": { "1900544": 0.5, "3407872": 0, "3473408": 0.05 }, "type": 401 });
    let mut first = Some(deck001_widgets());
    let workspaces: Vec<Value> = (0..32)
        .map(|i| {
            json!({
                "enabled": true,
                "hotkey": [-1],
                "properties": {},
                "bounds": bounds,
                "children": first.take().unwrap_or_default(),
                "uiOrder": i,
                "transitions": [transition, transition, transition, transition],
                "visible": i == 0,
                "type": 300,
                "pinWidgets": false,
            })
        })
        .collect();
    let mut project = json!({
        "sharedTextures": {},
        "rootBounds": bounds,
        "root": {
            "enabled": true,
            "properties": {},
            "bounds": bounds,
            "children": [{
                "enabled": true,
                "properties": { "3342336": 0 }, // selected workspace
                "bounds": bounds,
                "children": workspaces,
                "uiOrder": 1,
                "visible": true,
                "type": 3,
            }],
            "uiOrder": i32::MIN,
            "gridSize": 16,
            "visible": true,
            "type": -1,
        },
        "properties": {},
        "sharedShaders": {},
        "palette": palette(),
        "fileVersion": 1,
        "type": -1,
        "appVersion": "1.15.5",
        // Destination A lives in the project, not in the app settings.
        "project_specific_osc": true,
        "osc_address": host,
        "osc_sendto_port": DECK_PORT,
        "osc_recv_port": LISTEN_PORT,
        "osc_send_bundles": false,
        "osc_tuio_enabled": false,
    });
    for d in ['B', 'C', 'D', 'E'] {
        project[format!("project_specific_osc__{d}")] = json!(false);
    }
    project
}

/// `deck001_layout` as the bytes of a `.plt` file.
pub fn deck001_layout_bytes(deck_host: Option<&str>) -> Vec<u8> {
    serde_json::to_vec_pretty(&deck001_layout(deck_host)).expect("JSON values always serialise")
}

/// The bare host in DKPRP's "DECK001 IP address" setting (Settings → OSC), for destination A:
/// `http://192.168.4.1:80/` → `192.168.4.1`, `deck001.local` → `deck001.local`. None when blank.
pub fn host_from_address(address: &str) -> Option<String> {
    let rest = address.trim();
    let rest = rest.split_once("://").map_or(rest, |(_, r)| r);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = match authority.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),                        // [fe80::1]:80
        None if authority.matches(':').count() == 1 => authority.split(':').next().unwrap_or(""),
        None => authority,                                                     // bare IPv6 or no port
    };
    (!host.is_empty()).then(|| host.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn widgets(v: &Value) -> &Vec<Value> {
        v["root"]["children"][0]["children"][0]["children"].as_array().unwrap()
    }

    fn p<'a>(w: &'a Value, id: u32) -> &'a Value {
        &w["properties"][(id as i32).to_string()]
    }

    fn rect(w: &Value) -> Rect {
        let b = w["bounds"].as_array().unwrap();
        [0, 1, 2, 3].map(|i| b[i].as_i64().unwrap())
    }

    /// Every `/deck001...` address docs/OSC.md names, with "`.../1` … `.../8`" ranges expanded.
    fn spec_addresses() -> BTreeSet<String> {
        let doc = include_str!("../docs/OSC.md");
        let mut set = BTreeSet::new();
        for (i, _) in doc.match_indices("/deck001") {
            let addr: String = doc[i..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '/').collect();
            let after = doc[i + addr.len()..].trim_start_matches('`').trim_start();
            if let (Some(prefix), true) = (addr.strip_suffix("/1"), after.starts_with('…')) {
                (2..=8).for_each(|n| {
                    set.insert(format!("{prefix}/{n}"));
                });
            }
            set.insert(addr);
        }
        set
    }

    #[test]
    fn layout_is_a_plt_with_the_deck_controls() {
        let bytes = deck001_layout_bytes(Some("10.0.0.7"));
        let v: Value = serde_json::from_slice(&bytes).expect("valid JSON");
        assert_eq!(v["fileVersion"], 1);
        assert_eq!(v["rootBounds"], json!([0, 0, 1024, 768]));
        assert_eq!(v["sharedTextures"], json!({}));
        assert_eq!(v["palette"].as_array().unwrap().len(), 8);
        let spaces = v["root"]["children"][0]["children"].as_array().unwrap();
        assert_eq!(spaces.len(), 32);
        assert!(spaces.iter().skip(1).all(|s| s["children"].as_array().unwrap().is_empty()));

        let ws = widgets(&v);
        let addr = |a: &str| ws.iter().filter(|w| p(w, prop::OSC_ADDRESS).as_str() == Some(a)).collect::<Vec<_>>();
        let one = |a: &str, kind: i64| {
            let found = addr(a);
            assert_eq!(found.len(), 1, "{a}");
            assert_eq!(found[0]["type"], kind, "{a}");
            found[0]
        };
        // Triggers are momentary 1/0 buttons, LANES a 1/0 toggle.
        for a in [
            "/deck001/play", "/deck001/loop", "/deck001/tempo/reset", "/deck001/quantize", "/deck001/keylock",
            "/deck001/browse", "/deck001/browse/load", "/deck001/autopilot", "/deck001/refresh",
        ] {
            let w = one(a, kind::BUTTON);
            assert_eq!((p(w, prop::TOGGLE), p(w, prop::OSC_HIGH), p(w, prop::OSC_LOW)), (&json!(false), &json!(1), &json!(0)), "{a}");
        }
        for n in 1..=8 {
            one(&format!("/deck001/cue/{n}"), kind::BUTTON);
            one(&format!("/deck001/state/cue/{n}"), kind::BUTTON);
        }
        assert_eq!(p(one("/deck001/lanes", kind::BUTTON), prop::TOGGLE), true);
        // Steps: a -1 and a +1 button each.
        for a in ["/deck001/loop/size", "/deck001/loop/move", "/deck001/beatjump", "/deck001/tempo/coarse", "/deck001/tempo/fine", "/deck001/browse/select"] {
            let mut highs: Vec<i64> = addr(a).iter().map(|w| p(w, prop::OSC_HIGH).as_i64().unwrap()).collect();
            highs.sort();
            assert_eq!(highs, [-1, 1], "{a}");
        }
        // State: lamps are read-only buttons, text goes to labels, position to a read-only slider.
        for a in ["playing", "loop", "quantize", "lanes", "autopilot"] {
            assert_eq!(p(one(&format!("/deck001/state/{a}"), kind::BUTTON), prop::READ_ONLY), true);
        }
        for a in ["title", "artist", "bpm", "tempo", "keylock", "time", "remain"] {
            one(&format!("/deck001/state/{a}"), kind::LABEL);
        }
        assert_eq!(p(one("/deck001/state/position", kind::SLIDER), prop::READ_ONLY), true);

        // Every address is one the deck knows, nothing talks MIDI, and only destination A is used.
        let spec = spec_addresses();
        assert!(spec.contains("/deck001/cue/5") && spec.contains("/deck001/state/cue/8"));
        for w in ws {
            let a = p(w, prop::OSC_ADDRESS).as_str().unwrap_or("");
            assert!(a.is_empty() || spec.contains(a), "{a} is not in docs/OSC.md");
            for id in [prop::MIDI_CH, prop::MIDI_CC, prop::MIDI_NOTE] {
                assert!(p(w, id).is_null() || p(w, id).as_str() == Some(""), "MIDI on {a}");
            }
            let sockets: Vec<&Value> = (0..5).map(|i| p(w, prop::OSC_SOCKET + i)).collect();
            assert_eq!(sockets, [&json!(true), &json!(false), &json!(false), &json!(false), &json!(false)]);
        }
    }

    #[test]
    fn destination_a_is_the_deck() {
        let v = deck001_layout(Some(" deck001.local "));
        assert_eq!(v["project_specific_osc"], true);
        assert_eq!(v["osc_address"], "deck001.local");
        assert_eq!(v["osc_sendto_port"], 9000);
        assert_eq!(v["project_specific_osc__E"], false);
        for host in [None, Some(""), Some("  ")] {
            assert_eq!(deck001_layout(host)["osc_address"], PLACEHOLDER_HOST);
        }
        // Same input, same file (GUIDs are derived, not random).
        assert_eq!(deck001_layout_bytes(None), deck001_layout_bytes(None));
    }

    #[test]
    fn controls_fit_the_tablet_and_never_overlap() {
        let v = deck001_layout(None);
        let ws = widgets(&v);
        let mut guids = BTreeSet::new();
        for w in ws {
            let [l, t, r, b] = rect(w);
            assert!(0 <= l && l < r && r <= W && 0 <= t && t < b && b <= H, "{:?}", w["bounds"]);
            assert!(guids.insert(p(w, prop::GUID).as_str().unwrap().to_string()), "duplicate GUID");
        }
        // Touch targets (buttons, labels, the bar) must not cover each other; panels sit behind.
        let front: Vec<&Value> = ws.iter().filter(|w| w["type"] != kind::CONTAINER).collect();
        for (i, a) in front.iter().enumerate() {
            for b in &front[i + 1..] {
                let ([al, at, ar, ab], [bl, bt, br, bb]) = (rect(a), rect(b));
                let apart = ar <= bl || br <= al || ab <= bt || bb <= at;
                assert!(apart, "{} overlaps {}", p(a, prop::NAME), p(b, prop::NAME));
            }
        }
    }

    /// Writes target/DECK001.plt for trying the layout in OSC/PILOT:
    /// `cargo test --release oscpilot -- --ignored` (set DECK001_HOST to aim it at a deck).
    #[test]
    #[ignore]
    fn write_sample_layout() {
        let host = std::env::var("DECK001_HOST").ok();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/DECK001.plt");
        std::fs::write(path, deck001_layout_bytes(host.as_deref())).unwrap();
        eprintln!("wrote {path}");
    }
}

#[cfg(test)]
mod host_tests {
    use super::host_from_address as h;

    #[test]
    fn deck_address_setting_becomes_a_host() {
        assert_eq!(h("http://192.168.4.1").as_deref(), Some("192.168.4.1"));
        assert_eq!(h(" http://192.168.4.1:8080/update ").as_deref(), Some("192.168.4.1"));
        assert_eq!(h("deck001.local").as_deref(), Some("deck001.local"));
        assert_eq!(h("http://[fe80::1]:80/").as_deref(), Some("fe80::1"));
        assert_eq!(h("").as_deref(), None);
        assert_eq!(h("http://").as_deref(), None);
    }
}
