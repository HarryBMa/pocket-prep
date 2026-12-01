//! The models, and the one that isn't in the installer.
//!
//! `htdemucs.onnx` (174 MB, the stems model) is not bundled on Windows and Linux: it is fetched
//! once, when the user asks, into `<data>/models/`, and checked against the SHA-256 that the build
//! pinned in `models/manifest.json` (CI writes that file from the exported model it also publishes
//! as a release asset; the file in git pins the model published as release `models-htdemucs-1`, and a
//! development checkout also uses the model from `models/`).
//! On macOS the CoreML model is still bundled. The small files (`htdemucs.json`, the 12 MB mood
//! model) ship in the app and are copied next to the fetched one, so ClubCraft reads one folder.
//! After that first fetch nothing needs a network.

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::{config, jobs};

const MANIFEST: &str = include_str!("../models/manifest.json");
pub const STEMS_MODEL: &str = "htdemucs.onnx";
const SMALL: &[&str] = &["htdemucs.json", "htdemucs_mood.onnx"];

pub fn manifest() -> Value {
    serde_json::from_str(MANIFEST).unwrap_or(json!({}))
}

/// The folder ClubCraft reads: `<data>/models`.
pub fn dir() -> PathBuf {
    config::data_dir().join("models")
}

/// A model file or folder from the app bundle, or from `models/` in a development checkout. Each name is looked for
/// in every folder: a development build has the small files next to the exe (Tauri copies its resources there) and
/// the 174 MB model only in the checkout, so taking the first folder that has `htdemucs.json` hid the model.
fn bundled(name: &str) -> Option<PathBuf> {
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf())).unwrap_or_default();
    [exe_dir.join("models"), exe_dir.join("../Resources/models"), PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models")]
        .into_iter().map(|d| d.join(name)).find(|p| p.exists())
}

fn same_size(a: &Path, b: &Path) -> bool {
    match (std::fs::metadata(a), std::fs::metadata(b)) { (Ok(x), Ok(y)) => x.len() == y.len() && x.len() > 0, _ => false }
}

fn copy_dir(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for e in std::fs::read_dir(src)? {
        let e = e?;
        let to = dst.join(e.file_name());
        if e.file_type()?.is_dir() { copy_dir(&e.path(), &to)?; } else if !same_size(&e.path(), &to) { std::fs::copy(e.path(), &to)?; }
    }
    Ok(())
}

/// Called once at start-up, before any thread: fill `<data>/models` from the bundle (the small
/// files always; the big ones when the bundle has them) and point ClubCraft at it.
pub fn prepare() -> Result<()> {
    let d = dir();
    std::fs::create_dir_all(&d)?;
    for name in SMALL.iter().chain([STEMS_MODEL].iter()) {
        let to = d.join(name);
        if let Some(from) = bundled(name).filter(|from| !same_size(from, &to)) {
            std::fs::copy(&from, &to).map_err(|e| anyhow!("copying {name} into the data folder: {e}"))?;
        }
    }
    if let Some(ml) = bundled("htdemucs.mlmodelc").filter(|p| p.is_dir()) { copy_dir(&ml, &d.join("htdemucs.mlmodelc"))?; }
    std::env::set_var("CLUBCRAFT_MODELS", &d);
    Ok(())
}

/// Whether stems can be made: the ONNX model, or the CoreML one on macOS.
pub fn stems_ready() -> bool {
    let d = dir();
    d.join(STEMS_MODEL).exists() || d.join("htdemucs.mlmodelc").is_dir()
}

/// What the Settings page shows: present, the size and address the build pinned, and the job in flight.
pub fn status() -> Value {
    let m = manifest();
    let entry = &m[STEMS_MODEL];
    let job = jobs::listing().into_iter().find(|j| j.kind == "models" && matches!(j.status.as_str(), "queued" | "running")).map(|j| json!({"id": j.id, "progress": j.progress, "message": j.message}));
    json!({
        "stems_model": {"present": stems_ready(), "bytes": entry["bytes"], "url": entry["url"],
                        "fetchable": entry["url"].is_string() && entry["sha256"].is_string(), "job": job, "dir": dir()},
    })
}

/// Fetch the stems model as a job (the io lane); the file counts only once its hash matches.
pub fn fetch() -> Result<i64> {
    let m = manifest();
    let (Some(url), Some(sha)) = (m[STEMS_MODEL]["url"].as_str(), m[STEMS_MODEL]["sha256"].as_str()) else {
        bail!("This build has no address for the stems model. Put htdemucs.onnx in {}", dir().display());
    };
    if stems_ready() { bail!("The stems model is already here"); }
    if status()["stems_model"]["job"].is_object() { bail!("Already downloading"); }
    let (url, sha) = (url.to_string(), sha.to_string());
    let bytes = m[STEMS_MODEL]["bytes"].as_u64();
    Ok(jobs::submit("models", "Stems model (htdemucs)", "io", None, move |h| {
        download(&url, &sha, bytes, &dir().join(STEMS_MODEL), &|f, msg| h.progress(f, msg), &|| h.cancelled())?;
        Ok(Some(json!({"file": STEMS_MODEL})))
    }))
}

/// SHA-256 of a file, as lower-case hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut f, &mut hasher)?;
    Ok(format!("{:x}", hasher.finalize()))
}

/// Download `url` to `to` through `<to>.part`, renamed only once the SHA-256 matches (so `to` is never a partial
/// file). A `.part` left by a dropped connection or a closed app is continued with an HTTP Range request; Cancel and
/// a wrong hash remove it.
fn download(url: &str, sha: &str, expect: Option<u64>, to: &Path, progress: &dyn Fn(f64, &str), cancel: &dyn Fn() -> bool) -> Result<()> {
    progress(0.0, "Connecting");
    let part = to.with_extension("part");
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    // What an earlier try left: hash it, then ask only for the rest.
    let mut got = 0u64;
    if let Ok(mut old) = std::fs::File::open(&part) {
        loop {
            let n = old.read(&mut buf)?;
            if n == 0 { break; }
            hasher.update(&buf[..n]);
            got += n as u64;
        }
    }
    if expect.is_some_and(|e| got > e) { got = 0; hasher = Sha256::new(); }   // longer than the model: not ours, start over
    if got == 0 || expect != Some(got) {
        let client = reqwest::blocking::Client::builder().timeout(None).build()?;
        let mut req = client.get(url);
        if got > 0 { req = req.header("Range", format!("bytes={got}-")); }
        let mut r = req.send()?.error_for_status()?;
        if got > 0 && r.status() != reqwest::StatusCode::PARTIAL_CONTENT { got = 0; hasher = Sha256::new(); }   // the server sent the whole file
        let total = r.content_length().map(|n| n + got).or(expect).unwrap_or(0);
        let mut f = std::fs::OpenOptions::new().create(true).write(true).append(got > 0).truncate(got == 0).open(&part)?;
        loop {
            // A dropped connection ends here with the error and keeps the part for the next try.
            let n = r.read(&mut buf)?;
            if n == 0 { break; }
            if cancel() { drop(f); let _ = std::fs::remove_file(&part); bail!("Cancelled"); }
            f.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            got += n as u64;
            if total > 0 { progress((got as f64 / total as f64) * 0.98, &format!("{} of {} MB", got >> 20, total >> 20)); }
        }
        f.flush()?;
    }
    let hex = format!("{:x}", hasher.finalize());
    if hex != sha {
        let _ = std::fs::remove_file(&part);
        bail!("The downloaded file doesn't match the build's hash (got {}…, wanted {}…). Nothing was kept.", &hex[..12], &sha[..12]);
    }
    progress(0.99, "Checking");
    std::fs::rename(&part, to)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    /// One HTTP exchange: serves `body`, honouring `Range: bytes=N-`, and hands back the request it got.
    fn serve_once(body: Vec<u8>) -> (String, std::thread::JoinHandle<String>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m.onnx", l.local_addr().unwrap());
        (url, std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut req = vec![];
            let mut b = [0u8; 1];
            while !req.ends_with(b"\r\n\r\n") { s.read_exact(&mut b).unwrap(); req.push(b[0]); }
            let req = String::from_utf8_lossy(&req).to_lowercase();
            let from = req.lines().find_map(|l| l.strip_prefix("range: bytes=")).and_then(|r| r.trim_end_matches('-').parse::<usize>().ok());
            let (status, rest) = match from { Some(n) => ("206 Partial Content", &body[n..]), None => ("200 OK", &body[..]) };
            write!(s, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", rest.len()).unwrap();
            s.write_all(rest).unwrap();
            req
        }))
    }

    #[test]
    fn download_resumes_a_part_file_and_checks_the_hash() {
        let dir = std::env::temp_dir().join(format!("dkprp_models_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let to = dir.join("m.onnx");
        let body: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let sha = format!("{:x}", Sha256::digest(&body));
        let quiet = |_: f64, _: &str| {};

        // A third of the file is already here: only the rest is asked for, and the whole file's hash is checked.
        std::fs::write(to.with_extension("part"), &body[..100_000]).unwrap();
        let (url, server) = serve_once(body.clone());
        download(&url, &sha, Some(body.len() as u64), &to, &quiet, &|| false).unwrap();
        assert!(server.join().unwrap().contains("range: bytes=100000-"));
        assert_eq!(std::fs::read(&to).unwrap(), body);
        assert!(!to.with_extension("part").exists());

        // A wrong hash keeps nothing: neither the file nor the part.
        std::fs::remove_file(&to).unwrap();
        let (url, server) = serve_once(body.clone());
        let e = download(&url, &"0".repeat(64), Some(body.len() as u64), &to, &quiet, &|| false).unwrap_err();
        server.join().unwrap();
        assert!(e.to_string().contains("doesn't match"), "{e}");
        assert!(!to.exists() && !to.with_extension("part").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The address and hash this build pins really give the model (174 MB from the network: run on request).
    #[test]
    #[ignore]
    fn the_pinned_stems_model_downloads_and_matches() {
        let m = manifest();
        let (url, sha) = (m[STEMS_MODEL]["url"].as_str().expect("no url pinned"), m[STEMS_MODEL]["sha256"].as_str().expect("no hash pinned"));
        let to = std::env::temp_dir().join(format!("dkprp_fetch_{}.onnx", std::process::id()));
        download(url, sha, m[STEMS_MODEL]["bytes"].as_u64(), &to, &|_, _| {}, &|| false).unwrap();
        assert_eq!(std::fs::metadata(&to).unwrap().len(), m[STEMS_MODEL]["bytes"].as_u64().unwrap());
        let _ = std::fs::remove_file(&to);
    }
}
