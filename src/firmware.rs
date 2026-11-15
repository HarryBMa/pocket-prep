//! DECK001 firmware on a USB stick (the Raspberry Pi 4 deck).
//!
//! The deck installs firmware from a **source ZIP in the stick's root**: Settings > Updates > DEV SOURCE UPDATES >
//! BUILD & INSTALL, after which the Pi builds and installs it (firmware `tools/dev_source_update.py`, v2.2.85+;
//! INSTALL_v2.2.134.md). No SSH, Mac updater or signing. The deck only accepts an archive that passes its own check,
//! so [`check`] repeats that check exactly (name, size, member count, safe paths, `RELEASE_MANIFEST.json` with a
//! SHA-256 for every file, the essential build files, and the version compiled into `firmware_version.cpp`):
//! a ZIP DKPRP accepts is one the deck accepts.
//!
//! Firmware *patches* (`DECK001_2.2.134h3.zip`: a diff plus changed `src/` files, for the brother to review) are not
//! installable and are refused with that explanation. Checked releases are kept in `<data>/firmware/`.
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

const MAX_ZIP: u64 = 16 * 1024 * 1024;
const MAX_TOTAL: u64 = 80 * 1024 * 1024;
const MAX_FILE: u64 = 32 * 1024 * 1024;
const MAX_FILES: usize = 1400;
const ESSENTIAL: &[&str] = &["Makefile", "check_deps.sh", "verify_release.sh", "firmware_version.cpp",
                             "tools/boot_release_manager.py", "tools/pi_incremental_cache.py"];

pub fn dir() -> PathBuf { crate::config::data_dir().join("firmware") }

/// `DECK001_vX.Y.Z.zip` -> "X.Y.Z" (each part 1-6 digits), as the deck's FILENAME rule.
fn version_of(name: &str) -> Option<String> {
    let v = name.strip_prefix("DECK001_v")?.strip_suffix(".zip")?;
    let parts: Vec<&str> = v.split('.').collect();
    (parts.len() == 3 && parts.iter().all(|p| (1..=6).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit()))).then(|| v.to_string())
}

/// Path inside the archive -> path relative to `prefix/`, or None when unsafe (the deck's `_safe_member`).
fn safe_member(name: &str, prefix: &str) -> Option<String> {
    if name.contains('\\') || name.contains('\0') || name.len() > 260 || name.starts_with('/') { return None; }
    let parts: Vec<&str> = name.split('/').collect();
    if parts.len() < 2 || parts[0] != prefix || parts.iter().any(|p| p.is_empty() || *p == "." || *p == "..") { return None; }
    Some(parts[1..].join("/"))
}

/// Why this looks like a patch rather than a release (for a clearer refusal).
fn patch_hint(name: &str, names: &[String]) -> Option<String> {
    let looks = name.starts_with("DECK001_") && !name.starts_with("DECK001_v")
        || names.iter().any(|n| n == "PATCH_NOTE.md" || n.ends_with("/PATCH_NOTE.md"));
    looks.then(|| "This is a firmware patch (a diff for review), not an installable release. The deck only installs \
                   full release ZIPs named DECK001_vX.Y.Z.zip; patches go to the firmware's owner first.".to_string())
}

/// Check a firmware source ZIP exactly as the deck does. Ok: {version, files, bytes, name}.
pub fn check(path: &Path) -> Result<Value> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
    let meta = std::fs::symlink_metadata(path).with_context(|| format!("Can't read {}", path.display()))?;
    let file = std::fs::File::open(path)?;
    let mut z = zip::ZipArchive::new(file).map_err(|e| anyhow!("Not a ZIP file: {e}"))?;
    let names: Vec<String> = (0..z.len()).filter_map(|i| z.by_index_raw(i).ok().map(|f| f.name().to_string())).collect();
    let Some(version) = version_of(&name) else {
        bail!(patch_hint(&name, &names).unwrap_or_else(|| format!("The deck only installs files named DECK001_vX.Y.Z.zip (this is {name})")));
    };
    if !meta.is_file() || meta.file_type().is_symlink() || meta.len() == 0 || meta.len() > MAX_ZIP {
        bail!("The deck refuses archives over 16 MB (this is {:.1} MB)", meta.len() as f64 / 1e6);
    }
    let prefix = format!("DECK001_v{version}");
    if z.len() > MAX_FILES || z.len() < 15 { bail!("Unusual number of files ({}): not a DECK001 source release", z.len()); }
    let (mut seen, mut total) = (HashSet::new(), 0u64);
    for i in 0..z.len() {
        let f = z.by_index_raw(i)?;
        let rel = safe_member(f.name(), &prefix).filter(|_| !f.is_dir())
            .ok_or_else(|| anyhow!("Unsafe or unexpected entry: {}", f.name()))?;
        if !seen.insert(rel) { bail!("Duplicate entry: {}", f.name()); }
        if let Some(mode) = f.unix_mode() {
            let kind = mode & 0o170000;
            if kind != 0 && kind != 0o100000 { bail!("Links and special files are not allowed: {}", f.name()); }
        }
        if f.size() > MAX_FILE || f.compressed_size() > MAX_ZIP { bail!("Oversized entry: {}", f.name()); }
        total += f.size();
        if total > MAX_TOTAL { bail!("Expands to more than 80 MB"); }
    }
    let marker = format!("{prefix}/RELEASE_MANIFEST.json");
    let manifest: Value = {
        let mut f = z.by_name(&marker).map_err(|_| anyhow!(patch_hint(&name, &names)
            .unwrap_or_else(|| "RELEASE_MANIFEST.json is missing: not a DECK001 source release".into())))?;
        if f.size() > 2 * 1024 * 1024 { bail!("RELEASE_MANIFEST.json is too large"); }
        let mut s = Vec::new();
        f.read_to_end(&mut s)?;
        serde_json::from_slice(&s).map_err(|_| anyhow!("RELEASE_MANIFEST.json is not valid JSON"))?
    };
    if manifest["version"].as_str() != Some(version.as_str()) || manifest["format"].as_i64() != Some(1)
        || manifest["kind"].as_str() != Some("DECK001-full-source") {
        bail!("The manifest is not for DECK001 source {version}");
    }
    let entries = manifest["files"].as_object().ok_or_else(|| anyhow!("The manifest has no file list"))?;
    let listed: HashSet<String> = entries.keys().cloned().collect();
    let mut present = seen.clone();
    present.remove("RELEASE_MANIFEST.json");
    if listed != present { bail!("The manifest's file list does not match the archive"); }
    if let Some(m) = ESSENTIAL.iter().find(|e| !listed.contains(**e)) { bail!("Essential build file missing: {m}"); }
    for (rel, d) in entries {
        let (Some(size), Some(sha)) = (d["size"].as_u64(), d["sha256"].as_str()) else { bail!("Bad manifest entry: {rel}") };
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) { bail!("Bad SHA-256 for {rel}"); }
        let mut f = z.by_name(&format!("{prefix}/{rel}"))?;
        if f.size() != size { bail!("Size does not match the manifest: {rel}"); }
        let mut h = Sha256::new();
        std::io::copy(&mut f, &mut h)?;
        if format!("{:x}", h.finalize()) != sha { bail!("SHA-256 does not match the manifest: {rel}"); }
    }
    let mut v = String::new();
    z.by_name(&format!("{prefix}/firmware_version.cpp"))?.read_to_string(&mut v).ok();
    if !v.contains(&format!("kVersion[] = \"{version}\"")) { bail!("The version compiled into firmware_version.cpp is not {version}"); }
    Ok(json!({"name": name, "version": version, "files": entries.len(), "bytes": meta.len()}))
}

fn sha256_file(p: &Path) -> Result<String> {
    let mut h = Sha256::new();
    std::io::copy(&mut std::fs::File::open(p)?, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

/// Check a ZIP and keep it in DKPRP's firmware folder.
pub fn add(path: &Path) -> Result<Value> {
    let info = check(path)?;
    std::fs::create_dir_all(dir())?;
    let dst = dir().join(info["name"].as_str().unwrap());
    if dst != path {
        let tmp = dst.with_extension("zip.part");
        std::fs::copy(path, &tmp)?;
        std::fs::rename(&tmp, &dst)?;
    }
    Ok(info)
}

/// The kept releases, newest version first.
pub fn list() -> Result<Value> {
    let mut out: Vec<(Vec<u32>, Value)> = vec![];
    if let Ok(d) = std::fs::read_dir(dir()) {
        for e in d.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if let Some(v) = version_of(&name) {
                let key = v.split('.').map(|p| p.parse().unwrap_or(0)).collect();
                out.push((key, json!({"name": name, "version": v, "bytes": e.metadata().map(|m| m.len()).unwrap_or(0)})));
            }
        }
    }
    out.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(json!(out.into_iter().map(|x| x.1).collect::<Vec<_>>()))
}

pub fn remove(name: &str) -> Result<Value> {
    version_of(name).ok_or_else(|| anyhow!("Not a firmware file"))?;
    std::fs::remove_file(dir().join(name))?;
    Ok(json!({"removed": name}))
}

/// Put a kept release, unchanged, in the root of a removable drive; re-check the copy. Other DECK001 ZIPs already in
/// the root are listed, not touched (the deck shows what it finds).
pub fn put_on_stick(name: &str, root: &Path) -> Result<Value> {
    version_of(name).ok_or_else(|| anyhow!("Not a firmware file"))?;
    if let Some(p) = crate::export::usb::target_problem(root) { bail!(p); }
    let src = dir().join(name);
    check(&src)?;
    let dst = root.join(name);
    let tmp = root.join(format!("{name}.part"));
    std::fs::copy(&src, &tmp).with_context(|| format!("Writing to {}", root.display()))?;
    std::fs::rename(&tmp, &dst)?;
    if sha256_file(&dst)? != sha256_file(&src)? { bail!("The copy on the stick does not match: try another stick"); }
    let others: Vec<String> = std::fs::read_dir(root).map(|d| d.flatten().map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n != name && n.starts_with("DECK001_") && n.ends_with(".zip")).collect()).unwrap_or_default();
    Ok(json!({"written": dst.to_string_lossy(), "others": others}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A minimal release the deck's rules accept, built in memory.
    fn release(dir: &Path, version: &str, tamper: bool) -> PathBuf {
        let prefix = format!("DECK001_v{version}");
        let mut files: Vec<(String, Vec<u8>)> = ESSENTIAL.iter().map(|e| (e.to_string(), b"x\n".to_vec())).collect();
        files.retain(|f| f.0 != "firmware_version.cpp");
        files.push(("firmware_version.cpp".into(), format!("const char kVersion[] = \"{version}\";\n").into_bytes()));
        for i in 0..12 { files.push((format!("src/f{i}.cpp"), format!("// {i}\n").into_bytes())); }
        let mut man = serde_json::Map::new();
        for (n, b) in &files {
            let mut h = Sha256::new(); h.update(b);
            man.insert(n.clone(), json!({"size": b.len(), "sha256": format!("{:x}", h.finalize())}));
        }
        let manifest = json!({"version": version, "format": 1, "kind": "DECK001-full-source", "files": man});
        let path = dir.join(format!("{prefix}.zip"));
        let mut z = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        let o = zip::write::FileOptions::default();
        for (n, b) in &files {
            z.start_file(format!("{prefix}/{n}"), o).unwrap();
            z.write_all(if tamper && n == "src/f3.cpp" { b"// X\n" } else { b }).unwrap(); // same size, other bytes
        }
        z.start_file(format!("{prefix}/RELEASE_MANIFEST.json"), o).unwrap();
        z.write_all(manifest.to_string().as_bytes()).unwrap();
        z.finish().unwrap();
        path
    }

    #[test]
    fn accepts_a_release_and_refuses_what_the_deck_refuses() {
        let d = std::env::temp_dir().join(format!("dkprp_fw_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let ok = check(&release(&d, "2.2.200", false)).unwrap();
        assert_eq!((ok["version"].as_str(), ok["files"].as_u64()), (Some("2.2.200"), Some(18)));
        let bad = d.join("t"); std::fs::create_dir_all(&bad).unwrap();
        let e = check(&release(&bad, "2.2.201", true)).unwrap_err().to_string();
        assert!(e.contains("SHA-256"), "{e}");
        let renamed = d.join("DECK001_2.2.200h1.zip");
        std::fs::copy(d.join("DECK001_v2.2.200.zip"), &renamed).unwrap();
        assert!(check(&renamed).unwrap_err().to_string().contains("patch"));
        assert_eq!(version_of("DECK001_v2.2.134.zip").as_deref(), Some("2.2.134"));
        assert!(version_of("DECK001_v2.2.134h.zip").is_none() && version_of("DECK001_v2.2.zip").is_none());
        assert_eq!(safe_member("DECK001_v1.2.3/a/b.cpp", "DECK001_v1.2.3").as_deref(), Some("a/b.cpp"));
        assert!(safe_member("DECK001_v1.2.3/../x", "DECK001_v1.2.3").is_none() && safe_member("other/x", "DECK001_v1.2.3").is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The real releases on this PC, if present: they must pass. FIRMWARE_ZIPS=<path>;<path>
    #[test]
    #[ignore]
    fn real_releases_pass() {
        for p in std::env::var("FIRMWARE_ZIPS").unwrap_or_default().split(';').filter(|s| !s.is_empty()) {
            println!("{p}: {:?}", check(Path::new(p)));
        }
    }
}
