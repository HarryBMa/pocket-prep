//! rekordbox: the collection XML (rekordbox: File > Export Collection in xml format).
//!
//! `COLLECTION/TRACK` has the file (`Location`, a file:// URL), and its cues as `POSITION_MARK`s (seconds;
//! `Num` -1 = memory cue, 0-7 = hot cue A-H; `Type` 0 = cue, 4 = loop). `PLAYLISTS/NODE` is the folder tree
//! (`Type` 0 folder, 1 playlist) whose playlist entries point at tracks by `TrackID` (KeyType 0) or by
//! `Location` (KeyType 1).
//!
//! Read with a tolerant event parser rather than a fixed schema: rekordbox versions add attributes, and one odd
//! track must not stop a whole library from importing (it is skipped and listed instead).

use anyhow::{anyhow, Context, Result};
use quick_xml::events::{BytesStart, Event};
use std::collections::HashMap;
use std::path::Path;

use super::{Cue, Library, Node, Track};

/// `file://localhost/C:/Music/A%20B.mp3` -> `C:\Music\A B.mp3` (Windows) or `/Users/x/A B.mp3`.
pub fn location_to_path(loc: &str) -> String {
    let rest = loc.strip_prefix("file://localhost").or_else(|| loc.strip_prefix("file://")).unwrap_or(loc);
    let decoded = percent_encoding::percent_decode_str(rest).decode_utf8_lossy().to_string();
    // "/C:/Music/x.mp3": a Windows drive path behind the URL's slash.
    let b = decoded.as_bytes();
    if b.len() >= 3 && b[0] == b'/' && b[1].is_ascii_alphabetic() && b[2] == b':' {
        return decoded[1..].replace('/', "\\");
    }
    decoded
}

#[allow(deprecated)] // unescape_value: fine for rekordbox's plain XML 1.0 attributes
fn attrs(e: &BytesStart) -> HashMap<String, String> {
    e.attributes().flatten().filter_map(|a| {
        let k = String::from_utf8_lossy(a.key.as_ref()).to_string();
        a.unescape_value().ok().map(|v| (k, v.to_string()))
    }).collect()
}

/// A rekordbox position mark as a DKPRP cue, or why it isn't one.
fn mark_to_cue(a: &HashMap<String, String>) -> std::result::Result<Cue, &'static str> {
    let num: i64 = a.get("Num").and_then(|v| v.trim().parse().ok()).ok_or("no Num")?;
    let kind: i64 = a.get("Type").and_then(|v| v.trim().parse().ok()).ok_or("no Type")?;
    let start: f64 = a.get("Start").and_then(|v| v.trim().parse().ok()).ok_or("no Start")?;
    let end: Option<f64> = a.get("End").and_then(|v| v.trim().parse().ok());
    if !start.is_finite() || start < 0.0 {
        return Err("negative time");
    }
    let slot = match num {
        -1 => 0,
        0..=7 => num + 1,
        _ => return Err("hot cue beyond H"),
    };
    let ms = |s: f64| (s * 1000.0).round() as i64;
    let end_ms = match kind {
        0 => None,
        4 => Some(end.map(ms).filter(|e| *e > ms(start)).ok_or("loop without an end")?),
        // 1 fade-in, 2 fade-out, 3 load point: no CDJ cue type for these.
        _ => return Err("fade or load marker"),
    };
    let label = a.get("Name").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    Ok(Cue { slot, start_ms: ms(start), end_ms, label })
}

pub fn parse(xml: &str) -> Result<Library> {
    let mut r = quick_xml::Reader::from_str(xml);
    let mut lib = Library { source: "rekordbox", ..Default::default() };
    let mut by_id: HashMap<String, usize> = HashMap::new();
    let mut by_location: HashMap<String, usize> = HashMap::new();
    let mut skipped_marks: HashMap<&'static str, usize> = HashMap::new();
    let mut seen_root = false;
    let (mut in_collection, mut in_playlists) = (false, false);
    let mut current: Option<usize> = None;          // the collection TRACK being read
    // The playlist tree: a stack of open folders; a playlist being read with its key type.
    let mut stack: Vec<(String, Vec<Node>)> = vec![];
    let mut playlist: Option<(String, bool, Vec<String>)> = None;   // (name, by location, keys)
    let mut root_nodes: Vec<Node> = vec![];
    loop {
        let ev = r.read_event().map_err(|e| anyhow!("The XML is broken near byte {}: {e}", r.buffer_position()))?;
        let (start, empty) = match &ev {
            Event::Start(e) => (Some(e.clone()), false),
            Event::Empty(e) => (Some(e.clone()), true),
            _ => (None, false),
        };
        if let Some(e) = start {
            let name = e.name().as_ref().to_vec();
            match name.as_slice() {
                b"DJ_PLAYLISTS" => seen_root = true,
                b"COLLECTION" => in_collection = !empty,
                b"PLAYLISTS" => in_playlists = !empty,
                b"TRACK" if in_collection => {
                    let a = attrs(&e);
                    let Some(loc) = a.get("Location").filter(|l| !l.is_empty()) else {
                        lib.notes.push(format!("Track {} has no file location: skipped", a.get("Name").map(String::as_str).unwrap_or("?")));
                        continue;
                    };
                    let t = Track {
                        path: location_to_path(loc),
                        title: a.get("Name").cloned().filter(|s| !s.is_empty()),
                        artist: a.get("Artist").cloned().filter(|s| !s.is_empty()),
                        size: a.get("Size").and_then(|s| s.parse().ok()),
                        duration_s: a.get("TotalTime").and_then(|s| s.parse().ok()),
                        cues: vec![],
                    };
                    let i = lib.tracks.len();
                    if let Some(id) = a.get("TrackID") {
                        by_id.insert(id.clone(), i);
                    }
                    by_location.insert(loc.clone(), i);
                    lib.tracks.push(t);
                    current = if empty { None } else { Some(i) };
                }
                b"POSITION_MARK" => {
                    if let Some(i) = current {
                        match mark_to_cue(&attrs(&e)) {
                            Ok(c) => lib.tracks[i].cues.push(c),
                            Err(why) => *skipped_marks.entry(why).or_default() += 1,
                        }
                    }
                }
                b"NODE" if in_playlists => {
                    let a = attrs(&e);
                    let name = a.get("Name").cloned().unwrap_or_default();
                    match a.get("Type").map(String::as_str) {
                        Some("0") => {
                            if empty {
                                push_node(&mut stack, &mut root_nodes, Node::Folder { name, children: vec![] });
                            } else {
                                stack.push((name, vec![]));
                            }
                        }
                        Some("1") => {
                            let by_loc = a.get("KeyType").map(String::as_str) == Some("1");
                            if empty {
                                push_node(&mut stack, &mut root_nodes, Node::Playlist { name, tracks: vec![] });
                            } else {
                                playlist = Some((name, by_loc, vec![]));
                            }
                        }
                        _ => {}
                    }
                }
                b"TRACK" if playlist.is_some() => {
                    if let (Some(p), Some(k)) = (playlist.as_mut(), attrs(&e).get("Key")) {
                        p.2.push(k.clone());
                    }
                }
                _ => {}
            }
            continue;
        }
        match ev {
            Event::End(e) => match e.name().as_ref() {
                b"COLLECTION" => in_collection = false,
                b"PLAYLISTS" => in_playlists = false,
                b"TRACK" if in_collection => current = None,
                b"NODE" if in_playlists => {
                    if let Some((name, by_loc, keys)) = playlist.take() {
                        let tracks = keys.iter().filter_map(|k| if by_loc { by_location.get(k) } else { by_id.get(k) }).copied().collect();
                        push_node(&mut stack, &mut root_nodes, Node::Playlist { name, tracks });
                    } else if let Some((name, children)) = stack.pop() {
                        push_node(&mut stack, &mut root_nodes, Node::Folder { name, children });
                    }
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
    }
    if !seen_root {
        return Err(anyhow!("This isn't a rekordbox collection XML (no DJ_PLAYLISTS)"));
    }
    // rekordbox wraps the tree in one ROOT folder.
    lib.playlists = match root_nodes.as_slice() {
        [Node::Folder { name, children }] if name == "ROOT" => children.clone(),
        _ => root_nodes,
    };
    let mut why: Vec<_> = skipped_marks.into_iter().collect();
    why.sort();
    for (w, n) in why {
        lib.notes.push(format!("{n} rekordbox marker{} skipped ({w})", if n == 1 { "" } else { "s" }));
    }
    Ok(lib)
}

fn push_node(stack: &mut [(String, Vec<Node>)], root: &mut Vec<Node>, n: Node) {
    match stack.last_mut() {
        Some((_, kids)) => kids.push(n),
        None => root.push(n),
    }
}

pub fn read(path: &Path) -> Result<Library> {
    let bytes = std::fs::read(path).with_context(|| format!("can't read {}", path.display()))?;
    parse(&String::from_utf8_lossy(&bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locations() {
        assert_eq!(location_to_path("file://localhost/C:/Music/PioneerDJ/Demo%20Tracks/Demo%20Track%201.mp3"),
                   r"C:\Music\PioneerDJ\Demo Tracks\Demo Track 1.mp3");
        assert_eq!(location_to_path("file://localhost/Users/harry/Music/S%C3%A5ng%20%231.flac"), "/Users/harry/Music/Sång #1.flac");
    }

    /// rekordbox 5.8.6's own export (rekordcrate's test data).
    #[test]
    fn reads_a_real_rekordbox_xml() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/import/rekordbox/database.xml");
        let lib = read(&p).unwrap();
        assert_eq!(lib.tracks.len(), 6);
        let demo = lib.tracks.iter().find(|t| t.title.as_deref() == Some("Demo Track 1")).unwrap();
        assert_eq!(demo.size, Some(6_899_624));
        assert!(demo.path.ends_with("Demo Track 1.mp3"), "{}", demo.path);
        // Four memory cues, 15 s apart from the first beat.
        assert_eq!(demo.cues.iter().map(|c| (c.slot, c.start_ms)).collect::<Vec<_>>(), [(0, 25), (0, 15_025), (0, 30_025), (0, 45_025)]);
        assert_eq!(lib.playlists, vec![
            Node::Folder { name: "Folder".into(), children: vec![Node::Playlist { name: "Sub Playlist".into(), tracks: vec![4, 5] }] },
            Node::Playlist { name: "Playlist1".into(), tracks: vec![4, 5] },
            Node::Playlist { name: "EmptyPlaylist".into(), tracks: vec![] },
        ]);
    }

    #[test]
    fn hot_cues_loops_folders_and_odd_entries() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<DJ_PLAYLISTS Version="1.0.0"><PRODUCT Name="rekordbox" Version="7.1.3" Company="AlphaTheta"/>
<COLLECTION Entries="3">
 <TRACK TrackID="11" Name="A &amp; B" Artist="X" Size="100" TotalTime="200" Location="file://localhost/D:/M/a.mp3" NewAttribute7="?">
  <TEMPO Inizio="0.1" Bpm="124.00" Metro="4/4" Battito="1"/>
  <POSITION_MARK Name="Drop" Type="0" Start="64.100" Num="0" Red="40" Green="226" Blue="20"/>
  <POSITION_MARK Name="" Type="4" Start="32.1" End="40.1" Num="2"/>
  <POSITION_MARK Name="" Type="4" Start="50" End="58" Num="-1"/>
  <POSITION_MARK Name="" Type="3" Start="1" Num="-1"/>
  <POSITION_MARK Name="" Type="4" Start="9" Num="1"/>
 </TRACK>
 <TRACK TrackID="12" Name="no location"/>
 <TRACK TrackID="13" Name="C" Location="file://localhost/D:/M/c%20d.wav"/>
</COLLECTION>
<PLAYLISTS><NODE Type="0" Name="ROOT" Count="2">
 <NODE Name="Sets" Type="0" Count="2">
  <NODE Name="Friday" Type="1" KeyType="0" Entries="2"><TRACK Key="13"/><TRACK Key="11"/></NODE>
  <NODE Name="Empty" Type="1" KeyType="0" Entries="0"/>
 </NODE>
 <NODE Name="By path" Type="1" KeyType="1" Entries="1"><TRACK Key="file://localhost/D:/M/a.mp3"/></NODE>
</NODE></PLAYLISTS></DJ_PLAYLISTS>"#;
        let lib = parse(xml).unwrap();
        assert_eq!(lib.tracks.len(), 2);
        assert_eq!(lib.tracks[0].title.as_deref(), Some("A & B"));
        assert_eq!(lib.tracks[0].cues, vec![
            Cue { slot: 1, start_ms: 64_100, end_ms: None, label: Some("Drop".into()) },
            Cue { slot: 3, start_ms: 32_100, end_ms: Some(40_100), label: None },
            Cue { slot: 0, start_ms: 50_000, end_ms: Some(58_000), label: None },
        ]);
        assert!(lib.notes.iter().any(|n| n.contains("no file location")), "{:?}", lib.notes);
        assert!(lib.notes.iter().any(|n| n.contains("fade or load")) && lib.notes.iter().any(|n| n.contains("loop without an end")), "{:?}", lib.notes);
        assert_eq!(lib.playlists, vec![
            Node::Folder { name: "Sets".into(), children: vec![
                Node::Playlist { name: "Friday".into(), tracks: vec![1, 0] },
                Node::Playlist { name: "Empty".into(), tracks: vec![] },
            ] },
            Node::Playlist { name: "By path".into(), tracks: vec![0] },
        ]);
        assert!(parse("<html/>").is_err());
    }
}
