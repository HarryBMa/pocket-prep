//! 1.8 on synthetic libraries: `tests/import_libraries/gen.py` writes a Serato drive and a rekordbox collection
//! XML from the formats' public documentation (no code shared with this importer) and says in `expected.json`
//! what it wrote. This reads them, previews, imports and undoes, and compares with what was written.
//!
//! Synthetic, not real: it shows the importer agrees with the documentation, not with every Serato / rekordbox
//! version. Called from usb.rs's database test (the database location is process-wide). Needs Python 3
//! (`DKPRP_PYTHON` to say which; skipped with one line when there is none); `DKPRP_SYNTH_BULK` sets the number of bulk tracks (default 1200).

use super::*;
use std::time::Instant;

type C = (i64, i64, Option<i64>, Option<String>);

fn key(p: &str) -> String {
    path_key(p)
}

/// None when there is no Python 3 on this machine (and `DKPRP_PYTHON` doesn't name one): the test is skipped.
/// A Python that is there but fails to write the libraries is a failure.
fn generate(out: &Path) -> Option<Value> {
    use std::process::Command;
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/import_libraries/gen.py");
    let bulk = std::env::var("DKPRP_SYNTH_BULK").unwrap_or_else(|_| "1200".into());
    let is_py3 = |py: &str| Command::new(py).args(["-c", "import sys; sys.exit(sys.version_info[0] != 3)"]).status().map(|s| s.success()).unwrap_or(false);
    let py = match std::env::var("DKPRP_PYTHON") {
        Ok(py) => py,
        Err(_) => ["python3", "python"].into_iter().find(|py| is_py3(py))?.to_string(),
    };
    let ok = Command::new(&py).arg(&script).arg(out).args(["--bulk", &bulk]).status().map(|s| s.success()).unwrap_or(false);
    assert!(ok, "tests/import_libraries/gen.py failed with {py}");
    Some(serde_json::from_slice(&std::fs::read(out.join("expected.json")).unwrap()).unwrap())
}

fn sorted(mut v: Vec<C>) -> Vec<C> {
    v.sort();
    v
}

fn lib_cues(t: &Track) -> Vec<C> {
    sorted(t.cues.iter().map(|c| (c.slot, c.start_ms, c.end_ms, c.label.clone())).collect())
}

fn db_cues(id: i64) -> Vec<(C, Option<String>)> {
    let mut v: Vec<(C, Option<String>)> = library::cues(id).unwrap().iter().map(|q| {
        ((q["slot"].as_i64().unwrap(), q["start_ms"].as_i64().unwrap(), q["end_ms"].as_i64(), q["label"].as_str().map(str::to_string)),
         q["source"].as_str().map(str::to_string))
    }).collect();
    v.sort();
    v
}

fn track_id(path: &str) -> Option<i64> {
    db::query("SELECT id, path FROM tracks WHERE deleted=0", &[]).unwrap().iter()
        .find(|r| key(r["path"].as_str().unwrap_or("")) == key(path)).and_then(|r| r["id"].as_i64())
}

fn track_count() -> i64 {
    db::query("SELECT COUNT(*) n FROM tracks WHERE deleted=0", &[]).unwrap()[0]["n"].as_i64().unwrap()
}

fn duration_ms(id: i64) -> i64 {
    (db::track(id).unwrap().unwrap()["duration"].as_f64().unwrap() * 1000.0) as i64
}

fn name(s: &Value) -> Option<String> {
    s.as_str().map(str::to_string).filter(|s| !s.is_empty())
}

/// What a Serato track's cues and loops are in DKPRP (serato.rs: cue index 0-7 = slot 1-8, loops = memory loops).
fn serato_cues(t: &Value) -> Vec<C> {
    if t["on_disk"] != json!(true) || t["tags"] == json!(false) {
        return vec![];
    }
    let cues = t["cues"].as_array().unwrap().iter().map(|c| (c["index"].as_i64().unwrap() + 1, c["ms"].as_i64().unwrap(), None, name(&c["name"])));
    let loops = t["loops"].as_array().unwrap().iter().map(|l| {
        (0, l["start"].as_i64().unwrap(), l["end"].as_i64(), name(&l["name"]).or_else(|| Some(format!("Loop {}", l["index"].as_i64().unwrap() + 1))))
    });
    sorted(cues.chain(loops).collect())
}

/// What a rekordbox track's position marks are in DKPRP (rekordbox.rs: Num -1 = memory, 0-7 = hot cue A-H;
/// Type 0 cue, 4 loop; fades, load points, loops without an end and hot cues beyond H are left out).
fn rekordbox_cues(t: &Value) -> Vec<C> {
    let ms = |v: &Value| (v.as_f64().unwrap() * 1000.0).round() as i64;
    sorted(t["marks"].as_array().unwrap().iter().filter_map(|m| {
        let (num, kind) = (m["num"].as_i64().unwrap(), m["type"].as_i64().unwrap());
        let end = match kind { 0 => None, 4 => Some(m["end"].as_f64().map(|_| ms(&m["end"]))?), _ => return None };
        (-1..=7).contains(&num).then(|| (num + 1, ms(&m["start"]), end, name(&m["name"])))
    }).collect())
}

/// The track whose path ends with `rel` (a file that is nowhere keeps Serato's path under the drive root).
fn find<'a>(lib: &'a Library, rel: &str) -> (usize, &'a Track) {
    let end = format!("/{}", key(rel));
    lib.tracks.iter().enumerate().find(|(_, t)| key(&t.path).ends_with(&end)).unwrap_or_else(|| panic!("{rel} not in the library that was read"))
}

/// Playlists as (path of names, track indexes). A Serato crate with sub-crates is a folder holding a playlist
/// of the same name: that playlist stands for the crate.
fn flat(nodes: &[Node], prefix: &[String], out: &mut Vec<(Vec<String>, Vec<usize>)>) {
    for n in nodes {
        match n {
            Node::Folder { name, children } => flat(children, &[prefix, std::slice::from_ref(name)].concat(), out),
            Node::Playlist { name, tracks } if prefix.last() == Some(name) => out.push((prefix.to_vec(), tracks.clone())),
            Node::Playlist { name, tracks } => out.push(([prefix, std::slice::from_ref(name)].concat(), tracks.clone())),
        }
    }
}

fn playlist_id(path: &[&str]) -> i64 {
    let tree = library::playlist_tree().unwrap();
    path.iter().fold(0, |parent, n| {
        tree.iter().find(|p| p["parent_id"] == json!(parent) && p["name"] == json!(n)).unwrap_or_else(|| panic!("no playlist {path:?}"))["id"].as_i64().unwrap()
    })
}

pub fn run(tmp: &Path) {
    let out = tmp.join("synthetic");
    let Some(exp) = generate(&out) else {
        eprintln!("synthetic import test skipped: Python 3 not found");
        return;
    };
    serato(&exp["serato"]);
    rekordbox(&exp["rekordbox"], tmp);
}

fn serato(e: &Value) {
    let abs = |t: &Value| t["abs"].as_str().unwrap().to_string();
    let tracks = e["tracks"].as_array().unwrap();
    let role = |r: &str| tracks.iter().find(|t| t["role"] == json!(r)).unwrap();

    // Read.
    let t0 = Instant::now();
    let lib = serato::read(Path::new(e["serato_dir"].as_str().unwrap()), &|_, _| {}).unwrap();
    eprintln!("synthetic Serato: read {} tracks in {:.2?}", lib.tracks.len(), t0.elapsed());
    let gone = e["not_in_database_and_gone"].as_array().unwrap().len();
    assert_eq!(lib.tracks.len(), tracks.len() + gone);
    for t in tracks {
        let (_, got) = find(&lib, t["rel"].as_str().unwrap());
        assert_eq!(lib_cues(got), serato_cues(t), "{}", t["rel"]);
        if t["in_database"] == json!(true) {
            assert_eq!((got.title.as_deref(), got.artist.as_deref(), got.size), (t["title"].as_str(), t["artist"].as_str(), t["size"].as_u64()), "{}", t["rel"]);
        }
    }
    assert!(lib.notes.iter().any(|n| n.contains("Broken")), "{:?}", lib.notes);
    assert_eq!(lib.notes.len(), 1, "{:?}", lib.notes);
    let mut crates = vec![];
    flat(&lib.playlists, &[], &mut crates);
    let want = e["crates"].as_array().unwrap();
    assert_eq!(crates.len(), want.len(), "{crates:?}");
    for c in want {
        let path: Vec<String> = c["path"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
        let (_, got) = crates.iter().find(|(p, _)| *p == path).unwrap_or_else(|| panic!("crate {path:?} missing: {crates:?}"));
        let want_ix: Vec<usize> = c["tracks"].as_array().unwrap().iter().map(|r| find(&lib, r.as_str().unwrap()).0).collect();
        assert_eq!(*got, want_ix, "crate {path:?}");
    }

    // The DJ already has one of the tracks, with cues of their own.
    let mine = library::import_paths(&[abs(role("mine"))]).unwrap()[0];
    library::set_cues(mine, &[json!({"slot": 1, "start_ms": 777, "label": "Mine"}), json!({"slot": 0, "start_ms": 5000})]).unwrap();
    let mine_before = db_cues(mine);
    let before = track_count();

    // Preview.
    let o = Options { add: Add::All, cues: true, replace_cues: false, playlists: true, search: vec![] };
    let t0 = Instant::now();
    let p = plan(&lib, &o).unwrap();
    eprintln!("synthetic Serato: preview in {:.2?}", t0.elapsed());
    let missing = 1 + gone;
    assert_eq!((p["tracks"].as_u64(), p["in_library"].as_u64(), p["missing"].as_u64(), p["to_add"].as_u64()),
               (Some(lib.tracks.len() as u64), Some(1), Some(missing as u64), Some((lib.tracks.len() - 1 - missing) as u64)), "{p}");
    assert_eq!(p["cues"]["conflicts"], json!(1), "{p}");
    assert_eq!(track_count(), before, "a preview writes nothing");
    assert_eq!(db_cues(mine), mine_before);

    // Import, twice over (import, undo, import again, undo again: each undo puts everything back).
    for round in 0..2 {
        let t0 = Instant::now();
        let r = apply(&lib, &o, &|_, _| {}).unwrap();
        eprintln!("synthetic Serato: import {} in {:.2?}", round + 1, t0.elapsed());
        assert_eq!(track_count(), before + (lib.tracks.len() - 1 - missing) as i64);
        for t in tracks.iter().filter(|t| t["on_disk"] == json!(true) && t["role"] != json!("mine")) {
            let id = track_id(&abs(t)).unwrap_or_else(|| panic!("{} not added", t["rel"]));
            let dur = duration_ms(id);
            let want: Vec<C> = serato_cues(t).into_iter().filter(|c| c.1 < dur).collect();
            let got = db_cues(id);
            assert_eq!(got.iter().map(|c| c.0.clone()).collect::<Vec<_>>(), want, "{}", t["rel"]);
            assert!(got.iter().all(|c| c.1.as_deref() == Some("serato")), "{}", t["rel"]);
        }
        assert_eq!(db_cues(track_id(&abs(role("past_end"))).unwrap()).len(), 1);
        // The DJ's hot cue A and memory cue stayed; Serato's B and its loop came in next to them.
        let s = |c: C| (c, Some("serato".to_string()));
        assert_eq!(db_cues(mine), vec![
            ((0, 5000, None, None), None), s((0, 73_000, Some(76_871), Some("Serato loop".into()))),
            ((1, 777, None, Some("Mine".into())), None), s((2, 41_000, None, Some("Serato B".into()))),
        ]);
        let bulk = tracks.iter().filter(|t| t["role"] == json!("bulk")).count();
        assert_eq!(library::playlist_track_ids(playlist_id(&["From Serato", "Big", "Big"])).unwrap().len(), bulk);
        assert_eq!(library::playlist_track_ids(playlist_id(&["From Serato", "Big", "First hundred"])).unwrap().len(), bulk.min(100));
        assert_eq!(library::playlist_track_ids(playlist_id(&["From Serato", "House", "Deep", "Late Night ☾"])).unwrap().len(), 2, "a track twice in a crate is once in the playlist");
        assert_eq!(library::playlist_track_ids(playlist_id(&["From Serato", "Empty"])).unwrap().len(), 0);
        // Missing, crate-only and backslash-path tracks: the first is left out, the others are there.
        assert_eq!(library::playlist_track_ids(playlist_id(&["From Serato", "Edge cases"])).unwrap().len(), 2);

        let t0 = Instant::now();
        assert!(db::undo(r["undo"].as_i64().unwrap()).unwrap());
        eprintln!("synthetic Serato: undo {} in {:.2?}", round + 1, t0.elapsed());
        assert_eq!(track_count(), before, "undo {} hides the tracks the import added", round + 1);
        assert_eq!(db_cues(mine), mine_before);
        assert!(library::playlist_tree().unwrap().iter().all(|p| p["name"] != "From Serato"));
    }
}

fn rekordbox(e: &Value, tmp: &Path) {
    use crate::export::usb;
    let tracks = e["tracks"].as_array().unwrap();
    let role = |r: &str| tracks.iter().find(|t| t["role"] == json!(r)).unwrap();
    let abs = |t: &Value| t["abs"].as_str().unwrap().to_string();

    // Read.
    let t0 = Instant::now();
    let lib = rekordbox::read(Path::new(e["xml"].as_str().unwrap())).unwrap();
    eprintln!("synthetic rekordbox: read {} tracks in {:.2?}", lib.tracks.len(), t0.elapsed());
    assert_eq!(lib.tracks.len(), tracks.len());
    assert!(lib.notes.iter().any(|n| n.contains("no file location")), "{:?}", lib.notes);
    let by_id: HashMap<i64, usize> = tracks.iter().enumerate().map(|(i, t)| (t["id"].as_i64().unwrap(), i)).collect();
    let by_loc: HashMap<&str, usize> = tracks.iter().enumerate().map(|(i, t)| (t["location"].as_str().unwrap(), i)).collect();
    for (i, t) in tracks.iter().enumerate() {
        let got = &lib.tracks[i];
        assert_eq!(lib_cues(got), rekordbox_cues(t), "{}", t["name"]);
        assert_eq!((got.title.as_deref(), got.artist.as_deref(), got.size), (t["name"].as_str(), t["artist"].as_str(), t["size"].as_u64()), "{}", t["name"]);
        if !["mac_path", "win_path", "missing", "mine"].iter().any(|r| t["role"] == json!(r)) {
            assert_eq!(key(&got.path), key(&abs(t)), "Location of {}", t["name"]);
        }
    }
    assert_eq!(lib.tracks[by_id[&role("win_path")["id"].as_i64().unwrap()]].path, r"Q:\DJ\Sets 2026\Win Track.flac");
    fn same(want: &[Value], got: &[Node], by_id: &HashMap<i64, usize>, by_loc: &HashMap<&str, usize>) {
        assert_eq!(want.len(), got.len(), "{got:?}");
        for (w, g) in want.iter().zip(got) {
            match g {
                Node::Folder { name, children } => {
                    assert_eq!((w["type"].as_str(), w["name"].as_str()), (Some("folder"), Some(name.as_str())));
                    same(w["children"].as_array().unwrap(), children, by_id, by_loc);
                }
                Node::Playlist { name, tracks } => {
                    assert_eq!((w["type"].as_str(), w["name"].as_str()), (Some("playlist"), Some(name.as_str())));
                    let keys: Vec<usize> = w["keys"].as_array().unwrap().iter()
                        .filter_map(|k| k.as_i64().and_then(|id| by_id.get(&id)).or_else(|| k.as_str().and_then(|l| by_loc.get(l))).copied()).collect();
                    assert_eq!(*tracks, keys, "playlist {name}");
                }
            }
        }
    }
    same(e["playlists"].as_array().unwrap(), &lib.playlists, &by_id, &by_loc);

    // The DJ already has one of the tracks (rekordbox knows it at another path), with a hot cue A of their own.
    let mine = library::import_paths(&[abs(role("mine"))]).unwrap()[0];
    library::set_cues(mine, &[json!({"slot": 1, "start_ms": 777, "label": "Mine"})]).unwrap();
    let mine_before = db_cues(mine);
    let before = track_count();

    // Preview: tracks that are not where the XML says are found in the search folder (a Mac path with
    // decomposed accents, a Windows path on a drive that isn't here); one file is gone.
    let search: Vec<PathBuf> = e["search"].as_array().unwrap().iter().map(|s| PathBuf::from(s.as_str().unwrap())).collect();
    let o = Options { add: Add::All, cues: true, replace_cues: false, playlists: true, search };
    let t0 = Instant::now();
    let p = plan(&lib, &o).unwrap();
    eprintln!("synthetic rekordbox: preview in {:.2?}", t0.elapsed());
    assert_eq!((p["in_library"].as_u64(), p["missing"].as_u64(), p["to_add"].as_u64()), (Some(1), Some(1), Some(tracks.len() as u64 - 2)), "{p}");
    assert_eq!(p["missing_list"][0]["path"], json!(r"Q:\DJ\Gone\Gone From Disk.mp3"), "{p}");
    assert_eq!(p["matched_by"]["name_and_size"], json!(1), "{p}");
    assert_eq!(p["cues"]["conflicts"], json!(1), "{p}");
    assert_eq!(track_count(), before, "a preview writes nothing");

    let t0 = Instant::now();
    let r = apply(&lib, &o, &|_, _| {}).unwrap();
    eprintln!("synthetic rekordbox: import in {:.2?}", t0.elapsed());
    assert_eq!(track_count(), before + tracks.len() as i64 - 2);
    for t in tracks.iter().filter(|t| !["missing", "mine"].iter().any(|r| t["role"] == json!(r))) {
        let id = track_id(&abs(t)).unwrap_or_else(|| panic!("{} not added", t["name"]));
        let dur = duration_ms(id);
        let want: Vec<C> = rekordbox_cues(t).into_iter().filter(|c| c.1 < dur).collect();
        assert_eq!(db_cues(id).iter().map(|c| c.0.clone()).collect::<Vec<_>>(), want, "{}", t["name"]);
    }
    let rb = |c: C| (c, Some("rekordbox".to_string()));
    assert_eq!(db_cues(mine), vec![
        rb((0, 73_000, None, Some("rekordbox memory".into()))),
        ((1, 777, None, Some("Mine".into())), None), rb((2, 41_000, None, Some("rekordbox B".into()))),
    ]);
    let ids = |path: &[&str]| library::playlist_track_ids(playlist_id(path)).unwrap();
    let friday = ids(&["From rekordbox", "Sets", "2026", "Friday ☾ <late>"]);
    assert_eq!(friday.len(), 4, "the missing track is left out");
    assert_eq!(ids(&["From rekordbox", "Sets", "2026", "Warmup"]).len(), 2);
    assert_eq!(ids(&["From rekordbox", "Warmup"]).len(), 3, "two playlists of the same name in different folders");
    assert_eq!(ids(&["From rekordbox", "By Location"]).len(), 2);
    assert_eq!(ids(&["From rekordbox", "Dupes & unknown"]).len(), 3);
    assert_eq!(ids(&["From rekordbox", "All bulk"]).len(), tracks.iter().filter(|t| t["role"] == json!("bulk")).count());
    playlist_id(&["From rekordbox", "Empty Folder"]);
    playlist_id(&["From rekordbox", "Sets", "Empty"]);

    // The imported cues on a stick: the PDB and ANLZ files read back (odd characters in names and paths included).
    let card = tmp.join("synthetic_card");
    let s = usb::export_to(&card.to_string_lossy(), Some(&[playlist_id(&["From rekordbox", "Sets", "2026", "Friday ☾ <late>"])][..]), false, &|_, _| {}, &|| false).unwrap();
    assert_eq!(s["check"]["problems"], json!([]), "{}", s["check"]);
    let anlz = usb::read_back_cues(&card).unwrap();
    let main = role("main");
    let (hot, mem) = &anlz[db::track(friday[0]).unwrap().unwrap()["title"].as_str().unwrap()];
    let want = rekordbox_cues(main);
    assert_eq!(hot.len(), want.iter().filter(|c| c.0 > 0).count(), "{hot:?}");
    assert_eq!(mem.len(), want.iter().filter(|c| c.0 == 0).count(), "{mem:?}");
    assert!(hot.contains(&(7, 186_058, Some(193_800))), "{hot:?}");

    let t0 = Instant::now();
    assert!(db::undo(r["undo"].as_i64().unwrap()).unwrap());
    eprintln!("synthetic rekordbox: undo in {:.2?}", t0.elapsed());
    assert_eq!(track_count(), before);
    assert_eq!(db_cues(mine), mine_before);
    assert!(library::playlist_tree().unwrap().iter().all(|p| p["name"] != "From rekordbox"));
}
