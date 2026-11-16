//! Serato DJ: the `_Serato_` folder and the cue tags inside the audio files.
//!
//! - `_Serato_/database V2`: every track Serato knows on that drive (path, title, artist, file size).
//! - `_Serato_/Subcrates/<a>%%<b>.crate`: crates; `%%` nests a crate inside another.
//! - Hot cues and saved loops are not in the database: Serato writes them into each audio file's tags
//!   (`Serato Markers2`: an ID3 GEOB frame in MP3 / AIFF / WAV, `SERATO_MARKERS_V2` in FLAC, `serato_markers2`
//!   in Ogg, `----:com.serato.dj:markersv2` in MP4).
//!
//! Formats from Jan Holthuis' serato-tags notes (CC BY-SA 4.0) and triseratops; the test data is Serato's own
//! output from those projects (tests/fixtures/import/README.md). Paths in the database and the crates are relative
//! to the root of the drive the `_Serato_` folder is on.

use anyhow::{anyhow, Context, Result};
use base64::Engine;
use std::path::{Path, PathBuf};

use super::{Cue, Library, Node, Track};

/// One Serato cue or saved loop from a file's tags.
#[derive(Debug, Clone, PartialEq)]
pub enum Marker {
    /// Hot cue `index` (0 = A .. 7 = H) at `ms`.
    Cue { index: u8, ms: u32, name: String },
    /// Saved loop `index` (0-7) from `start` to `end` ms.
    Loop { index: u8, start: u32, end: u32, name: String },
}

/// Serato's TLV records: 4-byte tag, 4-byte big-endian length, data.
fn records(mut b: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = vec![];
    while b.len() >= 8 {
        let tag = [b[0], b[1], b[2], b[3]];
        let n = u32::from_be_bytes([b[4], b[5], b[6], b[7]]) as usize;
        let Some(data) = b.get(8..8 + n) else { break };
        out.push((tag, data));
        b = &b[8 + n..];
    }
    out
}

fn utf16be(b: &[u8]) -> String {
    let units: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
    String::from_utf16_lossy(&units).trim_end_matches('\0').to_string()
}

/// A track of `database V2`: path relative to the drive root, as Serato wrote it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DbTrack {
    pub path: String,
    pub title: Option<String>,
    pub artist: Option<String>,
    pub size: Option<u64>,
}

pub fn parse_database(bytes: &[u8]) -> Result<Vec<DbTrack>> {
    let recs = records(bytes);
    match recs.first() {
        Some((t, v)) if t == b"vrsn" && utf16be(v).contains("Serato") => {}
        _ => return Err(anyhow!("This isn't a Serato database (no Serato version record)")),
    }
    let mut out = vec![];
    for (tag, data) in recs {
        if &tag != b"otrk" {
            continue;
        }
        let mut t = DbTrack::default();
        for (f, v) in records(data) {
            match &f {
                b"pfil" => t.path = utf16be(v),
                b"tsng" => t.title = Some(utf16be(v)).filter(|s| !s.is_empty()),
                b"tart" => t.artist = Some(utf16be(v)).filter(|s| !s.is_empty()),
                // ufsb: the file size in bytes (tsiz is the rounded "14.6MB" shown in Serato)
                b"ufsb" if v.len() == 4 => t.size = Some(u32::from_be_bytes([v[0], v[1], v[2], v[3]]) as u64),
                _ => {}
            }
        }
        if !t.path.is_empty() {
            out.push(t);
        }
    }
    Ok(out)
}

/// A crate's track paths, in Serato's order.
pub fn parse_crate(bytes: &[u8]) -> Result<Vec<String>> {
    let recs = records(bytes);
    if !recs.first().is_some_and(|(t, v)| t == b"vrsn" && utf16be(v).contains("Crate")) {
        return Err(anyhow!("not a Serato crate"));
    }
    Ok(recs.iter().filter(|(t, _)| t == b"otrk")
        .flat_map(|(_, d)| records(d).into_iter().filter(|(f, _)| f == b"ptrk").map(|(_, v)| utf16be(v)))
        .filter(|p| !p.is_empty()).collect())
}

/// Base64 the way Serato writes it: line feeds every 72 characters, no padding, sometimes one character too
/// many (Holzhaus: append "A"), null padding at the end.
fn b64(text: &[u8]) -> Result<Vec<u8>> {
    let mut s: Vec<u8> = text.iter().copied().filter(|c| c.is_ascii_alphanumeric() || *c == b'+' || *c == b'/').collect();
    if s.len() % 4 == 1 {
        s.push(b'A');
    }
    while s.len() % 4 != 0 {
        s.push(b'=');
    }
    // Serato's encoder can leave stray bits in the last character; decoders that Serato reads with ignore them.
    use base64::engine::{general_purpose::GeneralPurpose, DecodePaddingMode, GeneralPurposeConfig};
    const LENIENT: GeneralPurpose = GeneralPurpose::new(&base64::alphabet::STANDARD,
        GeneralPurposeConfig::new().with_decode_allow_trailing_bits(true).with_decode_padding_mode(DecodePaddingMode::Indifferent));
    Ok(LENIENT.decode(&s)?)
}

/// Cues and loops from a `Serato Markers2` payload (GEOB data: `01 01`, then base64).
pub fn parse_markers2(payload: &[u8]) -> Result<Vec<Marker>> {
    let body = payload.strip_prefix(&[1u8, 1][..]).ok_or_else(|| anyhow!("Markers2 header missing"))?;
    // The base64 text ends at the first null byte (the rest is padding).
    let end = body.iter().position(|b| *b == 0).unwrap_or(body.len());
    parse_entries(&b64(&body[..end])?)
}

/// The decoded entries: `01 01`, then (type NUL, u32 length, data) until an empty type.
fn parse_entries(raw: &[u8]) -> Result<Vec<Marker>> {
    let mut b = raw.strip_prefix(&[1u8, 1][..]).ok_or_else(|| anyhow!("Markers2 data header missing"))?;
    let mut out = vec![];
    let cstr = |d: &[u8]| String::from_utf8_lossy(&d[..d.iter().position(|c| *c == 0).unwrap_or(d.len())]).trim().to_string();
    let be32 = |d: &[u8], at: usize| d.get(at..at + 4).map(|x| u32::from_be_bytes([x[0], x[1], x[2], x[3]]));
    while let Some(nul) = b.iter().position(|c| *c == 0) {
        let kind = &b[..nul];
        if kind.is_empty() {
            break;
        }
        let Some(n) = be32(b, nul + 1) else { break };
        let Some(d) = b.get(nul + 5..nul + 5 + n as usize) else { break };
        match kind {
            b"CUE" if d.len() >= 13 => out.push(Marker::Cue { index: d[1], ms: be32(d, 2).unwrap_or(0), name: cstr(&d[12..]) }),
            b"LOOP" if d.len() >= 21 => out.push(Marker::Loop {
                index: d[1], start: be32(d, 2).unwrap_or(0), end: be32(d, 6).unwrap_or(0), name: cstr(&d[20..]),
            }),
            _ => {} // COLOR, BPMLOCK, FLIP, unknown: skipped by length
        }
        b = &b[nul + 5 + n as usize..];
    }
    Ok(out)
}

/// FLAC and MP4 store the GEOB-like record base64-encoded in a text field: "application/octet-stream" NUL,
/// NUL (no file name), "Serato Markers2" NUL, then the payload. Ogg stores the decoded entries directly
/// (base64 of `01 01 COLOR ...`, no header and no second base64 layer).
pub fn parse_text_field(text: &str) -> Result<Vec<Marker>> {
    let raw = b64(text.as_bytes())?;
    let mut rest: &[u8] = &raw;
    if rest.starts_with(b"application/octet-stream\0") {
        for _ in 0..3 {
            let p = rest.iter().position(|c| *c == 0).ok_or_else(|| anyhow!("Markers2 field header cut short"))?;
            rest = &rest[p + 1..];
        }
    }
    // Decoded entries have a NUL right after the first type name; the GEOB payload is base64 text there.
    if rest.starts_with(&[1, 1]) && rest.iter().skip(2).take(12).any(|c| *c == 0) {
        return parse_entries(rest);
    }
    parse_markers2(rest)
}

/// A GEOB frame's body: encoding byte, MIME type (latin-1, NUL), file name, description (in the encoding,
/// NUL or NUL NUL), then the data. Returns (description, data).
pub fn parse_geob(frame: &[u8]) -> Option<(String, &[u8])> {
    let (&enc, rest) = frame.split_first()?;
    let mime_end = rest.iter().position(|c| *c == 0)?;
    let mut rest = &rest[mime_end + 1..];
    let wide = enc == 1 || enc == 2;
    let take = |r: &mut &[u8]| -> Option<String> {
        let (s, n) = if wide {
            let i = r.chunks(2).position(|c| c == [0, 0])?;
            (utf16be(r[..i * 2].strip_prefix(&[0xFE, 0xFF][..]).unwrap_or(&r[..i * 2])), i * 2 + 2)
        } else {
            let i = r.iter().position(|c| *c == 0)?;
            (String::from_utf8_lossy(&r[..i]).to_string(), i + 1)
        };
        *r = &r[n.min(r.len())..];
        Some(s)
    };
    take(&mut rest)?; // file name
    let desc = take(&mut rest)?;
    Some((desc, rest))
}

/// Serato's cues and loops in an audio file's tags (empty when it has none or the format isn't one Serato tags).
pub fn read_file_markers(path: &Path) -> Result<Vec<Marker>> {
    use lofty::config::ParseOptions;
    use lofty::file::AudioFile;
    use lofty::id3::v2::{Frame, Id3v2Tag};
    let ext = crate::library::ext(path);
    let opts = ParseOptions::new().read_properties(false);
    let mut f = std::fs::File::open(path).with_context(|| format!("can't open {}", path.display()))?;
    let from_id3 = |t: Option<&Id3v2Tag>| -> Result<Vec<Marker>> {
        for fr in t.into_iter().flatten() {
            if let Frame::Binary(b) = fr {
                if fr.id_str() == "GEOB" {
                    if let Some((desc, data)) = parse_geob(&b.data) {
                        if desc == "Serato Markers2" {
                            return parse_markers2(data);
                        }
                    }
                }
            }
        }
        Ok(vec![])
    };
    match ext.as_str() {
        "mp3" => from_id3(lofty::mpeg::MpegFile::read_from(&mut f, opts)?.id3v2()),
        "aif" | "aiff" => from_id3(lofty::iff::aiff::AiffFile::read_from(&mut f, opts)?.id3v2()),
        "wav" => from_id3(lofty::iff::wav::WavFile::read_from(&mut f, opts)?.id3v2()),
        "flac" => {
            let file = lofty::flac::FlacFile::read_from(&mut f, opts)?;
            match file.vorbis_comments().and_then(|v| v.get("SERATO_MARKERS_V2")) {
                Some(text) => parse_text_field(text),
                None => from_id3(file.id3v2()),
            }
        }
        "ogg" => {
            let file = lofty::ogg::VorbisFile::read_from(&mut f, opts)?;
            file.vorbis_comments().get("serato_markers2").map(parse_text_field).unwrap_or(Ok(vec![]))
        }
        "m4a" | "mp4" | "aac" | "alac" => {
            use lofty::mp4::{AtomData, AtomIdent};
            let file = lofty::mp4::Mp4File::read_from(&mut f, opts)?;
            let ident = AtomIdent::Freeform { mean: "com.serato.dj".into(), name: "markersv2".into() };
            for d in file.ilst().and_then(|i| i.get(&ident)).into_iter().flat_map(|a| a.data()) {
                match d {
                    AtomData::UTF8(s) | AtomData::UTF16(s) => return parse_text_field(s),
                    AtomData::Unknown { data, .. } => return parse_text_field(&String::from_utf8_lossy(data)),
                    _ => {}
                }
            }
            Ok(vec![])
        }
        _ => Ok(vec![]),
    }
}

/// Serato hot cue `index` 0-7 becomes DKPRP hot cue slot 1-8; saved loops become memory loops (Serato's loop
/// slots are separate from its cue slots, so they can't share the eight hot cue slots).
pub fn to_cues(markers: &[Marker]) -> Vec<Cue> {
    let name = |s: &str| Some(s.to_string()).filter(|s| !s.is_empty());
    markers.iter().filter_map(|m| match m {
        Marker::Cue { index, ms, name: n } if *index < 8 => Some(Cue { slot: *index as i64 + 1, start_ms: *ms as i64, end_ms: None, label: name(n) }),
        Marker::Loop { index, start, end, name: n } if end > start => Some(Cue {
            slot: 0, start_ms: *start as i64, end_ms: Some(*end as i64),
            label: name(n).or_else(|| Some(format!("Loop {}", index + 1))),
        }),
        _ => None,
    }).collect()
}

/// The drive root that Serato's relative paths start from: `C:\` for a `_Serato_` anywhere on C:,
/// `/Volumes/<name>/` for a Mac drive, else `/`.
pub fn volume_root(serato: &Path) -> PathBuf {
    let mut root = PathBuf::new();
    for c in serato.components() {
        match c {
            std::path::Component::Prefix(_) | std::path::Component::RootDir => root.push(c.as_os_str()),
            _ => break,
        }
    }
    let parts: Vec<_> = serato.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
    if parts.len() > 2 && parts[1] == "Volumes" {
        root.push("Volumes");
        root.push(&parts[2]);
    }
    root
}

/// Where a relative Serato path points: the drive root, or (a `_Serato_` folder that isn't at a drive root,
/// e.g. a copied library) the folder that holds `_Serato_`, whichever has the file.
fn locate(serato: &Path, rel: &str) -> String {
    let rel = rel.trim_start_matches(['/', '\\']);
    let rel: PathBuf = rel.split(['/', '\\']).collect();
    let candidates = [volume_root(serato).join(&rel), serato.parent().unwrap_or(serato).join(&rel)];
    let hit = candidates.iter().find(|p| p.exists()).unwrap_or(&candidates[0]);
    hit.to_string_lossy().to_string()
}

/// A database (or crate-only) track with the cues from its file, when the file is there.
fn with_cues(serato: &Path, t: &DbTrack, notes: &mut Vec<String>) -> Track {
    let path = locate(serato, &t.path);
    let mut track = Track { path: path.clone(), title: t.title.clone(), artist: t.artist.clone(), size: t.size, ..Default::default() };
    if Path::new(&path).exists() {
        match read_file_markers(Path::new(&path)) {
            Ok(m) => track.cues = to_cues(&m),
            Err(e) => notes.push(format!("{}: Serato cues unreadable ({e})", t.path)),
        }
    }
    track
}

/// Reads a `_Serato_` folder: the tracks, their cues (from each file that is there), and the crates.
pub fn read(serato: &Path, progress: &dyn Fn(f64, &str)) -> Result<Library> {
    let db_path = serato.join("database V2");
    let bytes = std::fs::read(&db_path).with_context(|| format!("no Serato database at {}", db_path.display()))?;
    let db = parse_database(&bytes)?;
    let mut lib = Library { source: "serato", ..Default::default() };
    let mut index = std::collections::HashMap::new();
    for (i, t) in db.iter().enumerate() {
        if i % 25 == 0 {
            progress(0.8 * i as f64 / db.len().max(1) as f64, &format!("Reading Serato cues {}/{}", i, db.len()));
        }
        let track = with_cues(serato, t, &mut lib.notes);
        index.insert(t.path.to_lowercase().replace('\\', "/"), lib.tracks.len());
        lib.tracks.push(track);
    }
    // Crates: "A%%B.crate" is crate B inside crate A. DKPRP folders can't hold tracks, so a crate with both
    // tracks and sub-crates becomes a folder holding its sub-crates plus a playlist of its own tracks.
    let mut crates: Vec<(Vec<String>, Vec<usize>)> = vec![];
    if let Ok(rd) = std::fs::read_dir(serato.join("Subcrates")) {
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| crate::library::ext(p) == "crate").collect();
        files.sort();
        for f in files {
            let name = f.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let tracks = match std::fs::read(&f).map_err(anyhow::Error::from).and_then(|b| parse_crate(&b)) {
                Ok(t) => t,
                Err(e) => { lib.notes.push(format!("Crate {name}: {e}")); continue; }
            };
            let mut ids = vec![];
            for p in tracks {
                let key = p.to_lowercase().replace('\\', "/");
                let i = *index.entry(key).or_insert_with(|| {
                    // In a crate but not in the database (Serato keeps them in step, but not always): still a track.
                    lib.tracks.push(with_cues(serato, &DbTrack { path: p.clone(), ..Default::default() }, &mut lib.notes));
                    lib.tracks.len() - 1
                });
                ids.push(i);
            }
            crates.push((name.split("%%").map(str::to_string).collect(), ids));
        }
    }
    lib.playlists = crate_tree(&crates);
    progress(0.8, "Serato library read");
    Ok(lib)
}

/// Builds the folder tree from crate name paths.
pub fn crate_tree(crates: &[(Vec<String>, Vec<usize>)]) -> Vec<Node> {
    fn insert(nodes: &mut Vec<Node>, path: &[String], tracks: &[usize], has_children: bool) {
        let name = path[0].clone();
        if path.len() == 1 {
            if has_children {
                let folder = folder(nodes, &name);
                if !tracks.is_empty() {
                    folder.push(Node::Playlist { name, tracks: tracks.to_vec() });
                }
            } else {
                nodes.push(Node::Playlist { name, tracks: tracks.to_vec() });
            }
        } else {
            let kids = folder(nodes, &name);
            insert(kids, &path[1..], tracks, has_children);
        }
    }
    fn folder<'a>(nodes: &'a mut Vec<Node>, name: &str) -> &'a mut Vec<Node> {
        let i = match nodes.iter().position(|n| matches!(n, Node::Folder { name: f, .. } if f == name)) {
            Some(i) => i,
            None => { nodes.push(Node::Folder { name: name.to_string(), children: vec![] }); nodes.len() - 1 }
        };
        match &mut nodes[i] { Node::Folder { children, .. } => children, _ => unreachable!() }
    }
    let mut root = vec![];
    for (path, tracks) in crates {
        if path.is_empty() || path.iter().any(|p| p.is_empty()) {
            continue;
        }
        let has_children = crates.iter().any(|(p, _)| p.len() > path.len() && p[..path.len()] == path[..]);
        insert(&mut root, path, tracks, has_children);
    }
    root
}

/// Where Serato libraries usually are: `~/Music/_Serato_` and `<drive>/_Serato_` on every drive.
pub fn find_libraries() -> Vec<String> {
    let mut out = vec![];
    if let Some(m) = dirs::audio_dir().or_else(|| dirs::home_dir().map(|h| h.join("Music"))) {
        out.push(m.join("_Serato_"));
    }
    for d in crate::export::usb::list_drives(true) {
        if let Some(r) = d["root"].as_str() {
            out.push(Path::new(r).join("_Serato_"));
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.into_iter().filter(|p| p.join("database V2").is_file()).map(|p| p.to_string_lossy().to_string())
        .filter(|p| seen.insert(p.to_lowercase())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/import").join(rel)
    }

    #[test]
    fn reads_a_real_serato_database_and_crates() {
        let db = parse_database(&std::fs::read(data("serato/usb_drive/_Serato_/database V2")).unwrap()).unwrap();
        assert_eq!(db.len(), 4);
        assert_eq!(db[0].path, "CASSIUS_-_99_Keller 2016 RE-EDIT -.mp3");
        assert_eq!(db[0].size, Some(0x00e9_c104)); // "14.6MB" in Serato
        assert!(db[1].title.as_deref().unwrap().starts_with("Lipps, Inc-Funky Town"));
        let fh = parse_crate(&std::fs::read(data("serato/usb_drive/_Serato_/Subcrates/French House.crate")).unwrap()).unwrap();
        assert_eq!(fh, ["ALAN BRAXE - INTRO ( Max Padovani Remix).mp3", "CASSIUS_-_99_Keller 2016 RE-EDIT -.mp3"]);
        assert!(parse_database(b"not serato").is_err());
    }

    #[test]
    fn reads_the_whole_serato_folder() {
        let lib = read(&data("serato/usb_drive/_Serato_"), &|_, _| {}).unwrap();
        assert_eq!(lib.tracks.len(), 4);
        let names: Vec<String> = lib.playlists.iter().map(|n| match n { Node::Playlist { name, .. } | Node::Folder { name, .. } => name.clone() }).collect();
        assert_eq!(names, ["80s Mashup", "French House"]);
        // A copied _Serato_ folder (not at a drive root) looks next to itself for the files.
        assert!(lib.tracks[0].path.ends_with("CASSIUS_-_99_Keller 2016 RE-EDIT -.mp3"));
    }

    #[test]
    fn nested_crates_become_folders() {
        let tree = crate_tree(&[(vec!["House".into()], vec![0]), (vec!["House".into(), "Deep".into()], vec![1]), (vec!["Disco".into()], vec![2])]);
        assert_eq!(tree, vec![
            Node::Folder { name: "House".into(), children: vec![Node::Playlist { name: "House".into(), tracks: vec![0] }, Node::Playlist { name: "Deep".into(), tracks: vec![1] }] },
            Node::Playlist { name: "Disco".into(), tracks: vec![2] },
        ]);
    }

    /// Serato's own tag dumps (serato-tags): one per format Serato writes.
    #[test]
    fn markers2_from_every_format() {
        let geob = |d: &str| parse_markers2(&std::fs::read(data(&format!("serato/tags/{d}/Serato Markers2.octet-stream"))).unwrap()).unwrap();
        // Five named hot cues at known positions (the folder name says where they are).
        let m = geob("id3-hotcue-positions");
        let cues: Vec<(u8, u32)> = m.iter().filter_map(|x| match x { Marker::Cue { index, ms, .. } => Some((*index, *ms)), _ => None }).collect();
        // Serato stores what it played, not the rounded times in the folder name.
        assert_eq!(cues, [(0, 0), (1, 218_456), (2, 60_004), (3, 108), (4, 1_015)], "{m:?}");
        let named = geob("id3-hotcues-with-names");
        assert!(named.contains(&Marker::Cue { index: 1, ms: 218_456, name: "äöüß".into() }), "{named:?}");
        let loops = geob("id3-saved-loops");
        assert!(loops.iter().any(|x| matches!(x, Marker::Loop { start, end, .. } if end > start)), "{loops:?}");
        // FLAC, Ogg and MP4 keep the same data as base64 text; AIFF as a GEOB frame like MP3.
        for (fmt, file) in [("flac", "Serato Markers2.octet-stream"), ("mp4", "Serato Markers2.octet-stream"), ("ogg", "serato_markers2.octet-stream")] {
            let raw = std::fs::read(data(&format!("serato/tags/{fmt}-hotcues-and-loops/{file}"))).unwrap();
            let m = parse_text_field(&String::from_utf8_lossy(&raw)).unwrap();
            assert!(m.iter().any(|x| matches!(x, Marker::Cue { .. })), "{fmt}: {m:?}");
            assert!(m.iter().any(|x| matches!(x, Marker::Loop { .. })), "{fmt}: {m:?}");
        }
        let aif = geob("aif-hotcues-and-loops");
        assert!(aif.contains(&Marker::Loop { index: 2, start: 92_080, end: 100_428, name: "Electric Guitar".into() }), "{aif:?}");
    }

    /// The whole path through lofty: a WAV with Serato's own Markers2 data in an ID3 GEOB frame, the frame
    /// Serato writes into MP3s.
    #[test]
    fn reads_markers_from_an_audio_file() {
        use lofty::config::WriteOptions;
        use lofty::id3::v2::{BinaryFrame, Frame, FrameId, Id3v2Tag};
        use lofty::tag::TagExt;
        let dir = std::env::temp_dir().join(format!("dkprp_serato_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("t.wav");
        let y = crate::testaudio::music(44100, 5.0, 120.0, 0.1, crate::testaudio::A_MINOR);
        std::fs::write(&wav, crate::testaudio::wav(44100, &y)).unwrap();
        assert!(read_file_markers(&wav).unwrap().is_empty());
        let payload = std::fs::read(data("serato/tags/id3-hotcues-with-names/Serato Markers2.octet-stream")).unwrap();
        let mut geob = vec![0u8];
        geob.extend(b"application/octet-stream\0\0Serato Markers2\0");
        geob.extend(&payload);
        let mut tag = Id3v2Tag::new();
        tag.insert(Frame::Binary(BinaryFrame::new(FrameId::Valid(std::borrow::Cow::Borrowed("GEOB")), geob)));
        tag.save_to_path(&wav, WriteOptions::default()).unwrap();
        let m = read_file_markers(&wav).unwrap();
        assert!(m.contains(&Marker::Cue { index: 0, ms: 0, name: "Hello, World!".into() }), "{m:?}");
        assert_eq!(to_cues(&m).len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Any MP3 through lofty's MPEG reader (not in the repo): Serato's cues if it has them, none (and no error)
    /// if it doesn't. `DKPRP_SERATO_MP3=<path> cargo test -- --ignored serato_mp3_file`.
    #[test]
    #[ignore]
    fn serato_mp3_file() {
        let p = std::env::var("DKPRP_SERATO_MP3").expect("set DKPRP_SERATO_MP3");
        let m = read_file_markers(Path::new(&p)).unwrap();
        eprintln!("{} Serato markers: {m:?}", m.len());
    }

    #[test]
    fn serato_slots_map_to_dkprp_slots() {
        let c = to_cues(&[Marker::Cue { index: 0, ms: 412, name: "Start".into() }, Marker::Cue { index: 7, ms: 9000, name: String::new() },
                          Marker::Cue { index: 9, ms: 1, name: String::new() }, Marker::Loop { index: 2, start: 1000, end: 3000, name: String::new() },
                          Marker::Loop { index: 3, start: 5000, end: 5000, name: String::new() }]);
        assert_eq!(c, vec![
            Cue { slot: 1, start_ms: 412, end_ms: None, label: Some("Start".into()) },
            Cue { slot: 8, start_ms: 9000, end_ms: None, label: None },
            Cue { slot: 0, start_ms: 1000, end_ms: Some(3000), label: Some("Loop 3".into()) },
        ]);
    }

    #[test]
    fn drive_roots() {
        if cfg!(windows) {
            assert_eq!(volume_root(Path::new(r"C:\Users\Harry\Music\_Serato_")), PathBuf::from(r"C:\"));
            assert_eq!(volume_root(Path::new(r"E:\_Serato_")), PathBuf::from(r"E:\"));
        } else {
            assert_eq!(volume_root(Path::new("/Users/harry/Music/_Serato_")), PathBuf::from("/"));
            assert_eq!(volume_root(Path::new("/Volumes/USB/_Serato_")), PathBuf::from("/Volumes/USB"));
        }
    }
}
