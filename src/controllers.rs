//! Controller profiles: a MIDI controller described once, by what each control is and what it does
//! (`DECK001_controllers_configurator.md`, "DKPRP controller profile, version 1").
//!
//! `<data>/controllers/<id>.json`:
//!
//!     { "format": "dkprp-controller", "version": 1, "id", "name", "maker",
//!       "match": { "port": [names] }, "feedback_port": [names] | null, "init": [hex], "end": [hex], "autoload",
//!       "source": { "kind": "own|learned|map|talisman|mixxx", "ref" },
//!       "controls": [ { "id", "label", "kind", "msg", "channel", "number", "value", "role", "deck",
//!                       "led": {"msg","channel","number","on","off"} | null, "pos": [col,row,w,h] } ] }
//!
//! The deck still reads its own `.map` (midi.rs): every save compiles the profile into `<data>/midi/<id>.map`, so
//! the stick export carries it. What the firmware can't do yet (hot cues, faders, deck B, LEDs...) stays in the
//! profile and is reported as left out, with the reason, so a profile needs no change when the firmware learns it.
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::path::PathBuf;

use crate::{config, midi};

/// A role: what a control does. (id, label, group, wants, firmware action)
/// `wants`: "button" (pressed), "relative" (turned: endless encoder), "absolute" (a position: fader / knob).
pub struct Role {
    pub id: &'static str,
    pub label: &'static str,
    pub group: &'static str,
    pub wants: &'static str,
    pub action: Option<&'static str>,
}

const fn r(id: &'static str, label: &'static str, group: &'static str, wants: &'static str, action: Option<&'static str>) -> Role {
    Role { id, label, group, wants, action }
}

/// Every role DKPRP knows, in the order the UI lists them. Roles with an `action` reach the deck today (the
/// firmware's 12 actions, midi::ACTIONS); the rest are kept for when the firmware has them.
pub const ROLES: &[Role] = &[
    r("deck.play", "Play / pause", "Transport", "button", Some("play_toggle")),
    r("deck.cue", "Cue", "Transport", "button", None),
    r("deck.sync", "Sync", "Transport", "button", None),
    r("deck.platter", "Jog wheel", "Transport", "relative", None),
    r("deck.tempo", "Tempo (coarse)", "Tempo", "relative", Some("tempo_coarse")),
    r("deck.tempo.fine", "Tempo (fine)", "Tempo", "relative", Some("tempo_fine")),
    r("deck.tempo.reset", "Tempo reset", "Tempo", "button", Some("tempo_reset")),
    r("deck.tempo.fader", "Tempo fader", "Tempo", "absolute", None),
    r("deck.keylock", "Keylock (cycle)", "Tempo", "button", Some("keylock_cycle")),
    r("deck.loop.toggle", "Loop on / off", "Loops", "button", Some("loop_toggle")),
    r("deck.loop.size", "Loop size", "Loops", "relative", Some("loop_size")),
    r("deck.beatjump", "Beat jump", "Loops", "relative", Some("beat_jump")),
    r("deck.quantize", "Quantize on / off", "Loops", "button", Some("quantize_toggle")),
    r("deck.hotcue.1", "Hot cue A", "Hot cues", "button", None),
    r("deck.hotcue.2", "Hot cue B", "Hot cues", "button", None),
    r("deck.hotcue.3", "Hot cue C", "Hot cues", "button", None),
    r("deck.hotcue.4", "Hot cue D", "Hot cues", "button", None),
    r("deck.hotcue.5", "Hot cue E", "Hot cues", "button", None),
    r("deck.hotcue.6", "Hot cue F", "Hot cues", "button", None),
    r("deck.hotcue.7", "Hot cue G", "Hot cues", "button", None),
    r("deck.hotcue.8", "Hot cue H", "Hot cues", "button", None),
    r("deck.grid.nudge", "Beat grid nudge", "Grid and key", "relative", None),
    r("deck.key.shift", "Key shift", "Grid and key", "relative", None),
    r("deck.stem.mute.1", "Mute drums", "Stems", "button", None),
    r("deck.stem.mute.2", "Mute bass", "Stems", "button", None),
    r("deck.stem.mute.3", "Mute other", "Stems", "button", None),
    r("deck.stem.mute.4", "Mute vocals", "Stems", "button", None),
    r("mixer.volume", "Channel volume", "Mixer", "absolute", None),
    r("mixer.eq.high", "EQ high", "Mixer", "absolute", None),
    r("mixer.eq.mid", "EQ mid", "Mixer", "absolute", None),
    r("mixer.eq.low", "EQ low", "Mixer", "absolute", None),
    r("mixer.crossfader", "Crossfader", "Mixer", "absolute", None),
    r("fx.on", "FX on / off", "FX", "button", None),
    r("fx.amount", "FX amount", "FX", "absolute", None),
    r("browse.step", "Browse (scroll)", "Browser", "relative", Some("browse_step")),
    r("browse.load", "Load selected", "Browser", "button", Some("browse_load")),
    r("browse.toggle", "Browser open / close", "Browser", "button", Some("browse_toggle")),
];

/// Control kinds and value modes the profile can hold. The firmware reads gate, absolute_gate, relative_twos and
/// relative_binary (midi::MODES).
pub const KINDS: &[&str] = &["button", "pad", "encoder", "knob", "fader", "platter", "touch"];
pub const VALUES: &[&str] = &["gate", "absolute_gate", "relative_twos", "relative_binary", "relative_center", "absolute"];

pub fn role(id: &str) -> Option<&'static Role> {
    ROLES.iter().find(|r| r.id == id)
}

/// What a value mode gives: a press, a turn or a position.
fn value_gives(v: &str) -> &'static str {
    match v {
        "gate" | "absolute_gate" => "button",
        "relative_twos" | "relative_binary" | "relative_center" => "relative",
        _ => "absolute",
    }
}

pub fn dir() -> PathBuf {
    config::data_dir().join("controllers")
}

/// A file-safe id from a name: lower case letters, digits and dashes.
pub fn slug(name: &str) -> String {
    let mut s = String::new();
    for c in name.trim().to_lowercase().chars() {
        if c.is_ascii_alphanumeric() { s.push(c) } else if !s.ends_with('-') { s.push('-') }
    }
    let s = s.trim_matches('-').chars().take(50).collect::<String>();
    if s.is_empty() { "controller".into() } else { s }
}

/// Checks a profile and fills defaults. Errors name the control, so the UI can say what to fix.
pub fn normalise(p: &Value) -> Result<Value> {
    let o = p.as_object().ok_or_else(|| anyhow!("A controller profile is a JSON object"))?;
    let name = o.get("name").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).unwrap_or("My controller").to_string();
    let id = o.get("id").and_then(Value::as_str).map(slug).unwrap_or_else(|| slug(&name));
    let strings = |k: &str| -> Vec<Value> {
        o.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(|s| json!(s)).collect()).unwrap_or_default()
    };
    let ports: Vec<Value> = o.get("match").and_then(|m| m.get("port")).and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(|s| json!(s)).collect()).unwrap_or_default();
    let hex_ok = |s: &Value| s.as_str().is_some_and(|s| parse_hex(s).is_ok());
    for k in ["init", "end"] {
        if let Some(bad) = strings(k).iter().find(|s| !hex_ok(s)) {
            return Err(anyhow!("{k}: {bad} isn't MIDI bytes in hex (e.g. B0 07 7F)"));
        }
    }
    let mut seen_ids = std::collections::HashSet::new();
    let mut controls = vec![];
    for (i, c) in o.get("controls").and_then(Value::as_array).cloned().unwrap_or_default().iter().enumerate() {
        let c = c.as_object().ok_or_else(|| anyhow!("Control {} isn't an object", i + 1))?;
        let msg = c.get("msg").and_then(Value::as_str).unwrap_or("");
        let ch = c.get("channel").and_then(Value::as_i64).unwrap_or(0);
        let num = c.get("number").and_then(Value::as_i64).unwrap_or(-1);
        let what = format!("{} {} ch {}", if msg == "cc" { "CC" } else { "Note" }, num, ch);
        if msg != "note" && msg != "cc" { return Err(anyhow!("Control {}: message must be note or cc", i + 1)); }
        if !(1..=16).contains(&ch) { return Err(anyhow!("{what}: channel must be 1-16")); }
        if !(0..=127).contains(&num) { return Err(anyhow!("{what}: number must be 0-127")); }
        let kind = c.get("kind").and_then(Value::as_str).filter(|k| KINDS.contains(k)).unwrap_or(if msg == "note" { "button" } else { "knob" });
        let value = c.get("value").and_then(Value::as_str).unwrap_or(if msg == "note" { "gate" } else { "absolute" });
        if !VALUES.contains(&value) { return Err(anyhow!("{what}: unknown value mode {value}")); }
        if msg == "note" && value != "gate" { return Err(anyhow!("{what}: a note is a button (value mode gate)")); }
        if msg == "cc" && value == "gate" { return Err(anyhow!("{what}: a CC button is absolute_gate")); }
        let role_id = c.get("role").and_then(Value::as_str).filter(|r| !r.is_empty());
        if let Some(r) = role_id {
            if role(r).is_none() { return Err(anyhow!("{what}: unknown role {r}")); }
        }
        let deck = c.get("deck").and_then(Value::as_str).filter(|d| *d == "a" || *d == "b");
        let mut cid = c.get("id").and_then(Value::as_str).map(slug).unwrap_or_else(|| format!("{msg}-{ch}-{num}"));
        while !seen_ids.insert(cid.clone()) { cid.push('x'); }
        let led = c.get("led").filter(|l| l.is_object()).map(|l| {
            let lm = l["msg"].as_str().filter(|m| *m == "note" || *m == "cc").unwrap_or("note");
            json!({"msg": lm, "channel": l["channel"].as_i64().filter(|c| (1..=16).contains(c)).unwrap_or(ch),
                   "number": l["number"].as_i64().filter(|n| (0..=127).contains(n)).unwrap_or(num),
                   "on": l["on"].as_i64().filter(|n| (0..=127).contains(n)).unwrap_or(127),
                   "off": l["off"].as_i64().filter(|n| (0..=127).contains(n)).unwrap_or(0)})
        });
        let pos: Vec<i64> = c.get("pos").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_i64).collect()).unwrap_or_default();
        let pos = if pos.len() == 4 && pos.iter().all(|v| (0..100).contains(v)) && pos[2] > 0 && pos[3] > 0 { json!(pos) } else { Value::Null };
        controls.push(json!({
            "id": cid, "label": c.get("label").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()),
            "kind": kind, "msg": msg, "channel": ch, "number": num, "value": value,
            "role": role_id, "deck": deck, "led": led, "pos": pos,
        }));
    }
    let source = o.get("source").filter(|s| s.is_object()).cloned().unwrap_or(json!({"kind": "learned"}));
    Ok(json!({
        "format": "dkprp-controller", "version": 1, "id": id, "name": name,
        "maker": o.get("maker").and_then(Value::as_str),
        "match": {"port": ports}, "feedback_port": if strings("feedback_port").is_empty() { Value::Null } else { json!(strings("feedback_port")) },
        "init": strings("init"), "end": strings("end"),
        "autoload": o.get("autoload").and_then(Value::as_bool).unwrap_or(true),
        "deck": o.get("deck").and_then(Value::as_str).filter(|d| *d == "a" || *d == "b").unwrap_or("a"),
        "source": source, "controls": controls,
    }))
}

/// "B0 07 7F" -> bytes; each 00-FF.
pub fn parse_hex(s: &str) -> Result<Vec<u8>> {
    let out: Result<Vec<u8>, _> = s.split_whitespace().map(|b| u8::from_str_radix(b, 16)).collect();
    let out = out.map_err(|_| anyhow!("not hex bytes"))?;
    if out.is_empty() { return Err(anyhow!("empty")); }
    Ok(out)
}

/// The profile as the firmware's map: the rows it can take, and what is left out and why.
pub fn compile(p: &Value) -> (Vec<Value>, Vec<Value>) {
    let default_deck = p["deck"].as_str().unwrap_or("a");
    let (mut rows, mut left_out) = (vec![], vec![]);
    let mut seen = std::collections::HashSet::new();
    for c in p["controls"].as_array().into_iter().flatten() {
        let Some(role) = c["role"].as_str().and_then(role) else { continue };
        let name = c["label"].as_str().map(str::to_string).unwrap_or_else(|| {
            format!("{} {} ch {}", if c["msg"] == "cc" { "CC" } else { "Note" }, c["number"], c["channel"])
        });
        let deck = c["deck"].as_str().unwrap_or(default_deck);
        let value = c["value"].as_str().unwrap_or("");
        let why = if role.action.is_none() {
            Some("the deck can't do this yet".to_string())
        } else if deck == "b" && role.group != "Browser" {
            Some("the deck has one deck in its MIDI maps today (deck B waits for the firmware)".to_string())
        } else if value_gives(value) != role.wants {
            Some(match (role.wants, value_gives(value)) {
                ("relative", "absolute") => "needs an endless encoder; this control sends positions (fader / knob)".to_string(),
                ("button", _) => "needs a button".to_string(),
                _ => format!("needs a {}", role.wants),
            })
        } else if value == "relative_center" {
            Some("encoders that centre on 64 can't be read by the deck yet".to_string())
        } else {
            None
        };
        let key = (c["msg"].as_str().unwrap_or("").to_string(), c["channel"].as_i64(), c["number"].as_i64(), role.action);
        match why {
            Some(w) => left_out.push(json!({"id": c["id"], "control": name, "role": role.id, "role_label": role.label, "why": w})),
            None if seen.insert(key) => rows.push(json!({"kind": c["msg"], "channel": c["channel"], "number": c["number"],
                                                          "action": role.action, "mode": value})),
            None => {}
        }
    }
    // The firmware's order: actions in midi::ACTIONS order.
    let order = |a: &Value| midi::ACTIONS.iter().position(|x| Some(x.0) == a["action"].as_str()).unwrap_or(99);
    rows.sort_by_key(order);
    (rows, left_out)
}

pub fn map_name(id: &str) -> String {
    id.replace('-', "_")
}

pub fn list() -> Result<Value> {
    let mut out = vec![];
    if let Ok(rd) = std::fs::read_dir(dir()) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().is_some_and(|x| x == "json") {
                if let Some(v) = std::fs::read(&p).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
                    out.push(json!({"id": v["id"], "name": v["name"], "ports": v["match"]["port"], "controls": v["controls"].as_array().map(Vec::len)}));
                }
            }
        }
    }
    out.sort_by_key(|v| v["name"].as_str().unwrap_or("").to_lowercase());
    // Maps made with the old MIDI learn that no profile owns yet: offered for conversion.
    let owned: Vec<String> = out.iter().filter_map(|v| v["id"].as_str().map(map_name)).collect();
    let maps: Vec<Value> = midi::list_maps()?["maps"].as_array().cloned().unwrap_or_default()
        .into_iter().filter(|m| m.as_str().is_some_and(|m| !owned.contains(&m.to_string()))).collect();
    let roles: Vec<Value> = ROLES.iter().map(|r| json!({"id": r.id, "label": r.label, "group": r.group, "wants": r.wants,
                                                       "action": r.action, "deck_role": r.id.starts_with("deck.") || r.id.starts_with("mixer.volume") || r.id.starts_with("mixer.eq")})).collect();
    Ok(json!({"profiles": out, "old_maps": maps, "roles": roles, "kinds": KINDS, "values": VALUES}))
}

pub fn read(id: &str) -> Result<Value> {
    let path = dir().join(format!("{}.json", slug(id)));
    let v: Value = serde_json::from_slice(&std::fs::read(&path).map_err(|_| anyhow!("No controller profile {id}"))?)?;
    normalise(&v)
}

/// Saves the profile and its compiled `.map`. Returns the profile, the map text and what was left out.
pub fn write(p: &Value) -> Result<Value> {
    let p = normalise(p)?;
    let id = p["id"].as_str().unwrap_or("controller").to_string();
    std::fs::create_dir_all(dir())?;
    let path = dir().join(format!("{id}.json"));
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&p)?)?;
    std::fs::rename(&tmp, &path)?;
    let (rows, left_out) = compile(&p);
    midi::write_map(&map_name(&id), &rows)?;
    let text = midi::map_text(&map_name(&id), &rows)?;
    Ok(json!({"profile": p, "map": map_name(&id), "map_text": text, "left_out": left_out}))
}

/// Deletes the profile and its `.map`; returns the profile so the UI can undo by saving it again.
pub fn delete(id: &str) -> Result<Value> {
    let p = read(id)?;
    let id = p["id"].as_str().unwrap_or("").to_string();
    std::fs::remove_file(dir().join(format!("{id}.json")))?;
    let _ = midi::delete_map(&map_name(&id));
    Ok(json!({"deleted": p}))
}

/// A map made with the old MIDI learn as a profile (one control per line; the role from the action).
pub fn from_map(name: &str) -> Result<Value> {
    let m = midi::read_map(name)?;
    let mut controls: Vec<Value> = vec![];
    for (i, row) in m["rows"].as_array().into_iter().flatten().enumerate() {
        let role = ROLES.iter().find(|r| r.action == row["action"].as_str()).map(|r| r.id);
        let mode = row["mode"].as_str().unwrap_or("gate");
        let kind = match value_gives(mode) { "relative" => "encoder", _ => "button" };
        controls.push(json!({"msg": row["kind"], "channel": row["channel"], "number": row["number"], "value": mode,
                             "kind": kind, "role": role, "deck": "a", "pos": [(i % 8) as i64 * 2, (i / 8) as i64 * 2, 2, 2]}));
    }
    let n = m["name"].as_str().unwrap_or(name);
    normalise(&json!({"name": n.replace('_', " "), "id": slug(n), "source": {"kind": "map", "ref": format!("{n}.map")}, "controls": controls}))
}

/// The profile that claims a MIDI port (its `match.port` names, case-insensitive, or a prefix of it), if any.
pub fn for_port(port: &str) -> Result<Option<Value>> {
    let p = port.to_lowercase();
    // Windows adds "2- " or " 1" around the same device: compare without those.
    let core = |s: &str| s.trim().trim_start_matches(|c: char| c.is_ascii_digit() || c == '-' || c == ' ').trim_end_matches(|c: char| c.is_ascii_digit() || c == ' ').to_lowercase();
    if let Ok(rd) = std::fs::read_dir(dir()) {
        for e in rd.flatten() {
            let Some(v) = std::fs::read(e.path()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { continue };
            if v["autoload"] == json!(false) { continue; }
            let hit = v["match"]["port"].as_array().into_iter().flatten().filter_map(Value::as_str)
                .any(|m| m.to_lowercase() == p || (!core(m).is_empty() && core(m) == core(port)));
            if hit { return Ok(Some(normalise(&v)?)); }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctl(v: Value) -> Value { v }

    fn profile() -> Value {
        normalise(&json!({"name": "Pico Test", "match": {"port": ["Pico MIDI"]}, "controls": [
            ctl(json!({"msg": "note", "channel": 1, "number": 36, "value": "gate", "kind": "button", "role": "deck.play", "label": "PLAY"})),
            ctl(json!({"msg": "cc", "channel": 1, "number": 20, "value": "relative_twos", "kind": "encoder", "role": "deck.tempo.fine"})),
            ctl(json!({"msg": "cc", "channel": 1, "number": 7, "value": "absolute", "kind": "fader", "role": "deck.tempo.fine"})),
            ctl(json!({"msg": "note", "channel": 1, "number": 40, "value": "gate", "kind": "pad", "role": "deck.hotcue.1"})),
            ctl(json!({"msg": "note", "channel": 2, "number": 36, "value": "gate", "kind": "button", "role": "deck.play", "deck": "b"})),
            ctl(json!({"msg": "cc", "channel": 1, "number": 21, "value": "relative_twos", "kind": "encoder", "role": "browse.step"})),
            ctl(json!({"msg": "cc", "channel": 1, "number": 22, "value": "absolute_gate", "kind": "button", "role": null})),
        ]})).unwrap()
    }

    #[test]
    fn compiles_what_the_deck_reads_and_says_why_for_the_rest() {
        let p = profile();
        assert_eq!(p["id"], "pico-test");
        let (rows, left) = compile(&p);
        let lines: Vec<String> = rows.iter().map(|r| format!("{} {} {} {} {}", r["kind"].as_str().unwrap(), r["channel"], r["number"],
                                                              r["action"].as_str().unwrap(), r["mode"].as_str().unwrap())).collect();
        assert_eq!(lines, ["note 1 36 play_toggle gate", "cc 1 20 tempo_fine relative_twos", "cc 1 21 browse_step relative_twos"]);
        let why: Vec<(&str, &str)> = left.iter().map(|l| (l["role"].as_str().unwrap(), l["why"].as_str().unwrap())).collect();
        assert_eq!(why.len(), 3, "{why:?}");
        assert!(why[0].1.contains("endless encoder"), "fader on tempo fine: {why:?}");
        assert!(why[1].1.contains("can't do this yet"), "hot cue: {why:?}");
        assert!(why[2].1.contains("deck B"), "{why:?}");
        // Every compiled line is one the firmware accepts.
        assert!(midi::map_text("t", &rows).is_ok());
    }

    #[test]
    fn refuses_what_cant_be_true() {
        let bad = |c: Value| normalise(&json!({"name": "x", "controls": [c]})).unwrap_err().to_string();
        assert!(bad(json!({"msg": "note", "channel": 0, "number": 1})).contains("channel"));
        assert!(bad(json!({"msg": "cc", "channel": 1, "number": 128})).contains("number"));
        assert!(bad(json!({"msg": "note", "channel": 1, "number": 1, "value": "relative_twos"})).contains("button"));
        assert!(bad(json!({"msg": "cc", "channel": 1, "number": 1, "role": "deck.fly"})).contains("unknown role"));
        assert!(normalise(&json!({"name": "x", "init": ["F0 7E 7F 06 01 F7"]})).is_ok());
        assert!(normalise(&json!({"name": "x", "init": ["hello"]})).is_err());
        // Two controls with the same id get distinct ids.
        let p = normalise(&json!({"name": "x", "controls": [{"id": "a", "msg": "cc", "channel": 1, "number": 1}, {"id": "a", "msg": "cc", "channel": 1, "number": 2}]})).unwrap();
        assert_ne!(p["controls"][0]["id"], p["controls"][1]["id"]);
    }

    #[test]
    fn every_firmware_action_has_a_role() {
        for (a, _, relative) in midi::ACTIONS {
            let r = ROLES.iter().find(|r| r.action == Some(a)).unwrap_or_else(|| panic!("no role for {a}"));
            assert_eq!(r.wants == "relative", *relative, "{a}");
        }
        assert_eq!(slug(" My K2 / Left "), "my-k2-left");
    }
}

/// Profiles on the real data folder: save (writes the .map), old map -> profile, port matching, delete. Called from
/// usb.rs's database test, which owns the process-wide data folder.
#[cfg(test)]
pub fn data_test() {
    let p = write(&json!({"name": "Test Pico", "match": {"port": ["Pico MIDI"]}, "controls": [
        {"msg": "note", "channel": 1, "number": 36, "value": "gate", "kind": "button", "role": "deck.play"},
        {"msg": "cc", "channel": 1, "number": 20, "value": "relative_binary", "kind": "encoder", "role": "deck.beatjump"},
        {"msg": "note", "channel": 1, "number": 40, "value": "gate", "kind": "pad", "role": "deck.hotcue.2"}]})).unwrap();
    assert_eq!(p["left_out"].as_array().unwrap().len(), 1);
    let m = midi::read_map("test_pico").unwrap();
    assert_eq!(m["rows"].as_array().unwrap().len(), 2);
    // An old map converts to a profile with the same lines.
    let back = from_map("test_pico").unwrap();
    let (rows, _) = compile(&back);
    assert_eq!(json!(rows), m["rows"]);
    // Port matching, also with Windows' numbering around the name.
    assert_eq!(for_port("Pico MIDI").unwrap().unwrap()["id"], "test-pico");
    assert_eq!(for_port("2- Pico MIDI").unwrap().unwrap()["id"], "test-pico");
    assert!(for_port("Launchpad X").unwrap().is_none());
    let listed = list().unwrap();
    assert!(listed["profiles"].as_array().unwrap().iter().any(|p| p["id"] == "test-pico"));
    assert!(!listed["old_maps"].as_array().unwrap().iter().any(|m| m == "test_pico"), "a profile's own map isn't offered for conversion");
    delete("test-pico").unwrap();
    assert!(read("test-pico").is_err() && midi::read_map("test_pico").is_err());
}
