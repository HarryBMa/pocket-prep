//! MIDI learn: listen to a MIDI controller plugged into this computer and write MIDI maps in the DECK001 firmware's
//! own format (`config/*.map`, read by the firmware's `midi_input.cpp`):
//!
//!     note|cc  channel(1-16)  number(0-127)  action  mode
//!
//! The actions and modes below are the firmware's (v2.2.134 `parseCommand`): a map line the firmware would refuse is
//! refused here too. Maps live in `<data>/midi/<name>.map`; the export copies them to the stick
//! (`POCKETDECK/midi/`), and "Export .map" saves one anywhere (to copy to the deck's `DECK001_MIDI_MAP`).
//!
//! Input: `midir` (MIT), WinMM on Windows, CoreMIDI on macOS, ALSA on Linux. Only Note On / Note Off / Control
//! Change are kept, as in the firmware; the last 512 are buffered for the page to poll.
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use crate::config;

/// The firmware's actions (name, label, relative: turned by an encoder rather than pressed).
pub const ACTIONS: &[(&str, &str, bool)] = &[
    ("play_toggle", "Play / pause", false),
    ("loop_toggle", "Loop on / off", false),
    ("loop_size", "Loop size", true),
    ("beat_jump", "Beat jump", true),
    ("tempo_coarse", "Tempo (coarse)", true),
    ("tempo_fine", "Tempo (fine)", true),
    ("tempo_reset", "Tempo reset", false),
    ("quantize_toggle", "Quantize on / off", false),
    ("keylock_cycle", "Keylock (cycle)", false),
    ("browse_step", "Browse (scroll)", true),
    ("browse_load", "Browse: load selected", false),
    ("browse_toggle", "Browse open / close", false),
];
/// The firmware's value modes.
pub const MODES: &[&str] = &["gate", "absolute_gate", "relative_twos", "relative_binary"];

struct Event { seq: u64, ms: u64, kind: &'static str, channel: u8, number: u8, value: u8 }

// Two locks: the MIDI callback only ever takes EVENTS, so closing a connection (which may wait for the callback
// thread) while holding CONN can't deadlock.
static CONN: Mutex<Option<(midir::MidiInputConnection<()>, String)>> = Mutex::new(None);
static EVENTS: Mutex<(VecDeque<Event>, u64)> = Mutex::new((VecDeque::new(), 0));
static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn client() -> Result<midir::MidiInput> {
    let mut m = midir::MidiInput::new("DKPRP").map_err(|e| anyhow!("MIDI is not available: {e}"))?;
    m.ignore(midir::Ignore::All);   // SysEx, clock, active sensing
    Ok(m)
}

/// Names of the MIDI inputs on this computer.
pub fn inputs() -> Result<Value> {
    let m = client()?;
    let names: Vec<String> = m.ports().iter().filter_map(|p| m.port_name(p).ok()).collect();
    let open = CONN.lock().unwrap().as_ref().map(|c| c.1.clone());
    Ok(json!({"inputs": names, "outputs": outputs(), "open": open}))
}

/// Listen to the input called `name` (closes the one before). An empty name just closes.
pub fn open(name: &str) -> Result<Value> {
    let mut conn_slot = CONN.lock().unwrap();
    if let Some((c, _)) = conn_slot.take() { c.close(); }
    if name.is_empty() { return Ok(json!({"open": null})); }
    let m = client()?;
    let port = m.ports().into_iter().find(|p| m.port_name(p).ok().as_deref() == Some(name))
        .ok_or_else(|| anyhow!("MIDI input not found: {name}"))?;
    let start = *START.get_or_init(Instant::now);
    let conn = m.connect(&port, "dkprp-learn", move |_, bytes, _| {
        if bytes.len() < 3 { return; }
        let (status, a, b) = (bytes[0], bytes[1] & 0x7F, bytes[2] & 0x7F);
        let (kind, value) = match status & 0xF0 {
            0x80 => ("note", 0),
            0x90 => ("note", b),
            0xB0 => ("cc", b),
            _ => return,
        };
        let mut ev = EVENTS.lock().unwrap();
        ev.1 += 1;
        let seq = ev.1;
        ev.0.push_back(Event { seq, ms: start.elapsed().as_millis() as u64, kind, channel: (status & 0x0F) + 1, number: a, value });
        if ev.0.len() > 512 { ev.0.pop_front(); }
    }, ()).map_err(|e| anyhow!("Could not open {name}: {e}"))?;
    *conn_slot = Some((conn, name.to_string()));
    Ok(json!({"open": name}))
}

/// Messages received after `since` (a sequence number), and the newest sequence number.
pub fn events(since: u64) -> Value {
    let open = CONN.lock().unwrap().as_ref().map(|c| c.1.clone());
    let ev = EVENTS.lock().unwrap();
    let list: Vec<Value> = ev.0.iter().filter(|e| e.seq > since).map(|e| json!({
        "seq": e.seq, "ms": e.ms, "kind": e.kind, "channel": e.channel, "number": e.number, "value": e.value})).collect();
    json!({"seq": ev.1, "open": open, "events": list})
}

// ── Output (LEDs, a controller's start / stop messages) ───────────────────────

static OUT: Mutex<Option<(midir::MidiOutputConnection, String)>> = Mutex::new(None);

/// Names of the MIDI outputs on this computer.
pub fn outputs() -> Vec<String> {
    let Ok(m) = midir::MidiOutput::new("DKPRP") else { return vec![] };
    m.ports().iter().filter_map(|p| m.port_name(p).ok()).collect()
}

/// The same device's output: a name in `wanted` first, then the input's own name, then the same name without the
/// numbers Windows puts around it ("2- Pico MIDI" / "Pico MIDI 1").
pub fn pick_output(wanted: &[String], input: Option<&str>) -> Option<String> {
    let outs = outputs();
    let core = |s: &str| s.trim().trim_start_matches(|c: char| c.is_ascii_digit() || c == '-' || c == ' ')
        .trim_end_matches(|c: char| c.is_ascii_digit() || c == ' ').to_lowercase();
    for w in wanted.iter().map(String::as_str).chain(input) {
        if let Some(o) = outs.iter().find(|o| o.eq_ignore_ascii_case(w)) { return Some(o.clone()); }
        if let Some(o) = outs.iter().find(|o| !core(w).is_empty() && core(o) == core(w)) { return Some(o.clone()); }
    }
    None
}

/// Sends raw MIDI bytes (one or more complete messages) to the output called `port`.
pub fn send(port: &str, bytes: &[u8]) -> Result<()> {
    let mut slot = OUT.lock().unwrap();
    if slot.as_ref().map(|s| s.1.as_str()) != Some(port) {
        if let Some((c, _)) = slot.take() { c.close(); }
        let m = midir::MidiOutput::new("DKPRP").map_err(|e| anyhow!("MIDI is not available: {e}"))?;
        let p = m.ports().into_iter().find(|p| m.port_name(p).ok().as_deref() == Some(port))
            .ok_or_else(|| anyhow!("MIDI output not found: {port}"))?;
        let c = m.connect(&p, "dkprp-out").map_err(|e| anyhow!("Could not open {port}: {e}"))?;
        *slot = Some((c, port.to_string()));
    }
    let (c, _) = slot.as_mut().unwrap();
    // midir wants one message per send: split at status bytes (SysEx runs to F7).
    let mut i = 0;
    while i < bytes.len() {
        let end = if bytes[i] == 0xF0 { bytes[i..].iter().position(|b| *b == 0xF7).map(|p| i + p + 1).unwrap_or(bytes.len()) }
                  else { bytes[i + 1..].iter().position(|b| *b >= 0x80).map(|p| i + 1 + p).unwrap_or(bytes.len()) };
        c.send(&bytes[i..end]).map_err(|e| anyhow!("Sending to {port} failed: {e}"))?;
        i = end;
    }
    Ok(())
}

/// The input being listened to, if any.
pub fn open_input() -> Option<String> {
    CONN.lock().unwrap().as_ref().map(|c| c.1.clone())
}

// ── Maps ─────────────────────────────────────────────────────────────────────

pub fn maps_dir() -> PathBuf { config::data_dir().join("midi") }

/// A map name that is safe as a file name on every system.
fn clean_name(name: &str) -> Result<String> {
    let n: String = name.trim().chars().filter(|c| c.is_ascii_alphanumeric() || "-_ ".contains(*c)).take(60).collect();
    let n = n.trim().replace(' ', "_");
    if n.is_empty() { Err(anyhow!("Give the map a name (letters, digits, - or _)")) } else { Ok(n) }
}

/// One map line, checked exactly as the firmware checks it. `Ok(None)` for blank lines and comments.
pub fn parse_line(line: &str) -> Result<Option<Value>> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') { return Ok(None); }
    let f: Vec<&str> = line.split_whitespace().collect();
    if f.len() < 5 { return Err(anyhow!("Needs 5 fields: {line}")); }
    let kind = f[0];
    let channel: i64 = f[1].parse().map_err(|_| anyhow!("Channel is not a number: {line}"))?;
    let number: i64 = f[2].parse().map_err(|_| anyhow!("Number is not a number: {line}"))?;
    if kind != "note" && kind != "cc" { return Err(anyhow!("Must start with note or cc: {line}")); }
    if !(1..=16).contains(&channel) { return Err(anyhow!("Channel must be 1-16: {line}")); }
    if !(0..=127).contains(&number) { return Err(anyhow!("Number must be 0-127: {line}")); }
    if !ACTIONS.iter().any(|a| a.0 == f[3]) { return Err(anyhow!("The deck has no action {}: {line}", f[3])); }
    if !MODES.contains(&f[4]) { return Err(anyhow!("The deck has no value mode {}: {line}", f[4])); }
    Ok(Some(json!({"kind": kind, "channel": channel, "number": number, "action": f[3], "mode": f[4]})))
}

pub fn list_maps() -> Result<Value> {
    let mut names: Vec<String> = std::fs::read_dir(maps_dir()).map(|d| d.filter_map(|e| e.ok())
        .filter_map(|e| e.path().file_stem().filter(|_| e.path().extension().is_some_and(|x| x == "map")).map(|s| s.to_string_lossy().to_string()))
        .collect()).unwrap_or_default();
    names.sort();
    let actions: Vec<Value> = ACTIONS.iter().map(|(n, l, r)| json!({"name": n, "label": l, "relative": r})).collect();
    Ok(json!({"maps": names, "actions": actions, "modes": MODES}))
}

pub fn read_map(name: &str) -> Result<Value> {
    let n = clean_name(name)?;
    let text = std::fs::read_to_string(maps_dir().join(format!("{n}.map")))?;
    let mut rows = vec![];
    for line in text.lines() { if let Ok(Some(r)) = parse_line(line) { rows.push(r); } }
    Ok(json!({"name": n, "rows": rows}))
}

/// The map as the firmware reads it.
pub fn map_text(name: &str, rows: &[Value]) -> Result<String> {
    let mut s = format!("# DECK001 MIDI map \"{name}\", made with DKPRP's MIDI learn ({}).\n\
                         # Format: note|cc  channel(1..16)  note-or-cc(0..127)  action  value-mode\n\
                         # Load it on the deck with DECK001_MIDI_MAP=/path/to/{name}.map\n",
                        chrono::Local::now().format("%Y-%m-%d %H:%M"));
    for r in rows {
        let line = format!("{} {} {} {} {}", r["kind"].as_str().unwrap_or(""), r["channel"].as_i64().unwrap_or(0),
                           r["number"].as_i64().unwrap_or(-1), r["action"].as_str().unwrap_or(""), r["mode"].as_str().unwrap_or(""));
        parse_line(&line)?;   // refuse what the firmware would refuse
        s.push_str(&line);
        s.push('\n');
    }
    Ok(s)
}

pub fn write_map(name: &str, rows: &[Value]) -> Result<Value> {
    let n = clean_name(name)?;
    let text = map_text(&n, rows)?;
    std::fs::create_dir_all(maps_dir())?;
    let path = maps_dir().join(format!("{n}.map"));
    let tmp = path.with_extension("map.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)?;
    Ok(json!({"name": n, "rows": rows.len()}))
}

pub fn delete_map(name: &str) -> Result<Value> {
    let n = clean_name(name)?;
    std::fs::remove_file(maps_dir().join(format!("{n}.map")))?;
    Ok(json!({"deleted": n}))
}

/// Copy every map to the stick (POCKETDECK/midi/). Returns how many.
pub fn copy_to_card(pocketdeck: &std::path::Path) -> Result<usize> {
    let Ok(dir) = std::fs::read_dir(maps_dir()) else { return Ok(0) };
    let files: Vec<PathBuf> = dir.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "map")).collect();
    if files.is_empty() { return Ok(0); }
    let out = pocketdeck.join("midi");
    std::fs::create_dir_all(&out)?;
    for f in &files { std::fs::copy(f, out.join(f.file_name().unwrap()))?; }
    Ok(files.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_checked_as_the_firmware_checks_them() {
        assert!(parse_line("# comment").unwrap().is_none());
        let r = parse_line("note 1 36 play_toggle gate").unwrap().unwrap();
        assert_eq!((r["kind"].as_str(), r["channel"].as_i64(), r["number"].as_i64()), (Some("note"), Some(1), Some(36)));
        assert!(parse_line("cc 1 20 tempo_fine relative_twos").unwrap().is_some());
        for bad in ["cc 0 20 tempo_fine relative_twos", "cc 1 128 tempo_fine relative_twos", "pb 1 1 play_toggle gate",
                    "note 1 36 hotcue_1 gate", "note 1 36 play_toggle toggle", "note 1 36 play_toggle"] {
            assert!(parse_line(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn map_text_round_trips_and_refuses_bad_rows() {
        let rows = vec![json!({"kind": "note", "channel": 1, "number": 36, "action": "play_toggle", "mode": "gate"}),
                        json!({"kind": "cc", "channel": 2, "number": 21, "action": "browse_step", "mode": "relative_twos"})];
        let text = map_text("Test", &rows).unwrap();
        let back: Vec<Value> = text.lines().filter_map(|l| parse_line(l).unwrap()).collect();
        assert_eq!(back, rows);
        assert!(map_text("Test", &[json!({"kind": "note", "channel": 1, "number": 36, "action": "nope", "mode": "gate"})]).is_err());
        assert_eq!(clean_name(" My K2 / left ").unwrap(), "My_K2__left");
        assert!(clean_name("///").is_err());
    }
}
