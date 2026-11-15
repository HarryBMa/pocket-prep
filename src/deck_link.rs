//! DKPRP LINK: install DECK001 firmware straight from DKPRP over the USB-C cable.
//!
//! The deck (firmware v2.2.135+, `dkprp_link.cpp`) listens on its USB-C cable link only (USB Ethernet, `usb0`,
//! 10.12.194.1:47011). Line protocol, one connection at a time:
//!   deck:  `DKPRP1 <nonce> <running version> <dev 0|1> <paired 0|1>`
//!   us:    `STATUS` | `PAIR <key>` | `CHECK <mac>` | `UPLOAD <ver> <size> <sha256> <mac>` (then `GO`, then bytes)
//!          | `INSTALL <ver> <mac>` | `QUIT`;  deck: `OK <json>` | `ERR <message>`
//! mac = HMAC-SHA256(key, nonce + "|" + message), hex. The key (32 random bytes) is ours, made on Pair and kept in
//! `<data>/deck_link.key`; the deck keeps it only after someone presses PAIR on its Settings > UPDATES card.
//! Uploads and installs also need INSTALL FROM DKPRP switched on at the deck (off by default).
//!
//! An install: upload (the deck checks and stages it exactly like a USB stick), then ask. The deck installs only
//! when playback is stopped, builds it, test-boots it and rolls back on failure; we wait for it to come back
//! running the new version.
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const DEFAULT_ADDRESS: &str = "10.12.194.1:47011";

fn address() -> String {
    crate::config::load_settings()["deck_link"].as_str().map(str::trim).filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_ADDRESS).to_string()
}

fn key_path() -> PathBuf { crate::config::data_dir().join("deck_link.key") }

fn load_key() -> Option<Vec<u8>> {
    let text = std::fs::read_to_string(key_path()).ok()?;
    let k = unhex(text.trim())?;
    (k.len() == 32).then_some(k)
}

fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

fn unhex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 { return None; }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

/// HMAC-SHA256 (RFC 2104), as the deck computes it.
pub fn hmac(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 { k[..32].copy_from_slice(&Sha256::digest(key)); } else { k[..key.len()].copy_from_slice(key); }
    let (mut ipad, mut opad) = ([0u8; 64], [0u8; 64]);
    for i in 0..64 { ipad[i] = k[i] ^ 0x36; opad[i] = k[i] ^ 0x5c; }
    let inner = Sha256::new().chain_update(ipad).chain_update(msg).finalize();
    Sha256::new().chain_update(opad).chain_update(inner).finalize().into()
}

/// The 6-digit code the deck shows: SHA256("DKPRP-pair" + key + nonce), first u32 LE % 1e6.
pub fn pair_code(key: &[u8], nonce: &str) -> String {
    let d = Sha256::new().chain_update(b"DKPRP-pair").chain_update(key).chain_update(nonce.as_bytes()).finalize();
    format!("{:06}", u32::from_le_bytes([d[0], d[1], d[2], d[3]]) % 1_000_000)
}

fn version_key(v: &str) -> Vec<u32> { v.split('.').map(|p| p.parse().unwrap_or(0)).collect() }

struct Conn {
    reader: BufReader<TcpStream>,
    writer: TcpStream,
    nonce: String,
    running: String,
    dev: bool,
    paired: bool,
}

impl Conn {
    fn open(addr: &str, connect_timeout: Duration) -> Result<Conn> {
        let sock = addr.to_socket_addrs().context("Bad DECK001 address")?.next().ok_or_else(|| anyhow!("Bad DECK001 address"))?;
        let s = TcpStream::connect_timeout(&sock, connect_timeout)
            .map_err(|_| anyhow!("DECK001 is not connected (USB-C cable, firmware 2.2.135 or newer)"))?;
        s.set_read_timeout(Some(Duration::from_secs(20)))?;
        s.set_write_timeout(Some(Duration::from_secs(20)))?;
        s.set_nodelay(true).ok();
        let mut c = Conn { reader: BufReader::new(s.try_clone()?), writer: s, nonce: String::new(), running: String::new(), dev: false, paired: false };
        let hello = c.line()?;
        let p: Vec<&str> = hello.split_whitespace().collect();
        if p.len() != 5 || p[0] != "DKPRP1" { bail!("Not a DECK001 DKPRP LINK: {hello}"); }
        (c.nonce, c.running, c.dev, c.paired) = (p[1].into(), p[2].into(), p[3] == "1", p[4] == "1");
        Ok(c)
    }
    fn line(&mut self) -> Result<String> {
        let mut s = String::new();
        if self.reader.read_line(&mut s)? == 0 { bail!("DECK001 closed the connection"); }
        Ok(s.trim_end().to_string())
    }
    fn cmd(&mut self, line: &str) -> Result<String> {
        self.writer.write_all(format!("{line}\n").as_bytes())?;
        self.line()
    }
    fn ok(&mut self, line: &str) -> Result<Value> {
        let r = self.cmd(line)?;
        Self::parse(&r)
    }
    /// The reply to something already sent (the upload's bytes).
    fn reply(&mut self) -> Result<Value> {
        let r = self.line()?;
        Self::parse(&r)
    }
    fn parse(r: &str) -> Result<Value> {
        match r.strip_prefix("OK ") {
            Some(j) => Ok(serde_json::from_str(j)?),
            None => bail!("{}", r.strip_prefix("ERR ").unwrap_or(r)),
        }
    }
    fn mac(&self, key: &[u8], msg: &str) -> String { hex(&hmac(key, format!("{}|{msg}", self.nonce).as_bytes())) }
    fn paired_here(&mut self, key: Option<&[u8]>) -> Result<bool> {
        let Some(k) = key else { return Ok(false) };
        if !self.paired { return Ok(false); }
        let m = self.mac(k, "CHECK");
        Ok(self.ok(&format!("CHECK {m}"))?["paired_here"].as_bool() == Some(true))
    }
}

impl Drop for Conn {
    fn drop(&mut self) { let _ = self.writer.write_all(b"QUIT\n"); }
}

/// The deck as seen over the cable: reachable, running version, DEV SOURCE, paired with this PC, update state.
pub fn status() -> Value {
    let addr = address();
    match Conn::open(&addr, Duration::from_millis(1200)).and_then(|mut c| {
        let mut s = c.ok("STATUS")?;
        s["paired_here"] = json!(c.paired_here(load_key().as_deref())?);
        Ok(s)
    }) {
        Ok(mut s) => { s["reachable"] = json!(true); s["address"] = json!(addr); s }
        Err(e) => json!({"reachable": false, "address": addr, "error": e.to_string()}),
    }
}

/// Start pairing: a new key; the deck shows the request on Settings > UPDATES. Returns the code to compare.
pub fn pair() -> Result<Value> {
    let mut key = [0u8; 32];
    getrandom::getrandom(&mut key).map_err(|e| anyhow!("No randomness: {e}"))?;
    let mut c = Conn::open(&address(), Duration::from_millis(2000))?;
    let r = c.ok(&format!("PAIR {}", hex(&key)))?;
    let code = pair_code(&key, &c.nonce);
    if r["code"].as_str() != Some(code.as_str()) { bail!("The deck's pairing code does not match: not pairing"); }
    std::fs::create_dir_all(crate::config::data_dir())?;
    std::fs::write(key_path(), hex(&key) + "\n")?;
    Ok(json!({"code": code, "fingerprint": r["fingerprint"]}))
}

/// Install a kept firmware release on the deck and wait until it runs it. Long: the deck builds it (minutes).
pub fn install(zip: &Path, version: &str, h: &crate::jobs::Handle) -> Result<Value> {
    let key = load_key().ok_or_else(|| anyhow!("Pair DKPRP with DECK001 first"))?;
    let addr = address();
    let mut c = Conn::open(&addr, Duration::from_millis(2000))?;
    if !c.paired_here(Some(&key))? { bail!("DECK001 is not paired with this PC: press Pair"); }
    if !c.dev { bail!("Turn on DEV SOURCE UPDATES on the deck (Settings › UPDATES)"); }
    if c.ok("STATUS")?["allowed"].as_bool() != Some(true) {
        bail!("Turn on INSTALL FROM DKPRP on the deck (Settings › UPDATES); it is off by default");
    }
    let from = c.running.clone();
    if version_key(version) <= version_key(&from) { bail!("The deck already runs {from}; {version} is not newer"); }

    let data = std::fs::read(zip)?;
    let sha = hex(&Sha256::digest(&data));
    let header = format!("UPLOAD|{version}|{}|{sha}", data.len());
    let go = c.cmd(&format!("UPLOAD {version} {} {sha} {}", data.len(), c.mac(&key, &header)))?;
    if go != "GO" { bail!("{}", go.strip_prefix("ERR ").unwrap_or(&go)); }
    for (i, chunk) in data.chunks(64 * 1024).enumerate() {
        c.writer.write_all(chunk)?;
        h.progress(0.25 * ((i + 1) * 64 * 1024).min(data.len()) as f64 / data.len() as f64, "Sending to DECK001");
    }
    h.progress(0.25, "DECK001 is checking it");
    // The deck verifies every file of the release before it answers (a few seconds on the Pi).
    c.writer.set_read_timeout(Some(Duration::from_secs(150)))?;
    let staged = c.reply()?;
    c.writer.set_read_timeout(Some(Duration::from_secs(20)))?;
    if h.cancelled() { bail!("Cancelled before installing (the release stays on the deck, not installed)"); }
    let m = c.mac(&key, &format!("INSTALL|{version}"));
    c.ok(&format!("INSTALL {version} {m}"))?;

    // The deck installs when nothing plays.
    let mut said_wait = false;
    loop {
        std::thread::sleep(Duration::from_millis(700));
        let st = match c.ok("STATUS") { Ok(s) => s, Err(_) => break };  // the app exited: installing
        match st["install"]["state"].as_str() {
            Some("waiting") if !said_wait => { said_wait = true; h.progress(0.3, "Stop playback on DECK001 to install"); }
            Some("refused") => bail!("DECK001 refused: {}", st["install"]["detail"].as_str().unwrap_or("?")),
            Some("installing") => break,
            _ => {}
        }
    }
    drop(c);

    // Building (make -j1 on the Pi), then a test boot. Wait for the deck to come back.
    let started = Instant::now();
    let limit = Duration::from_secs(45 * 60);
    let mut seen_down = false;
    while started.elapsed() < limit {
        let secs = started.elapsed().as_secs();
        h.progress(0.35 + 0.6 * (secs as f64 / 900.0).min(1.0), &format!("DECK001 is building {version} ({}:{:02})", secs / 60, secs % 60));
        std::thread::sleep(Duration::from_secs(3));
        match Conn::open(&addr, Duration::from_millis(1500)) {
            Err(_) => seen_down = true,
            Ok(c) if c.running == version => {
                return Ok(json!({"installed": version, "previous": from, "staged": staged["release"]}));
            }
            Ok(mut c) => {
                // Back (or still) on the old version after it went down, or for too long: the build or the test
                // boot failed and the deck kept/rolled back to the previous firmware.
                if seen_down || started.elapsed() > Duration::from_secs(90) {
                    let st = c.ok("STATUS").unwrap_or_default();
                    let why = st["update"]["detail"].as_str().filter(|d| !d.is_empty())
                        .unwrap_or("the new firmware did not start").to_string();
                    bail!("DECK001 is still on {}: {why}. The previous firmware is running.", c.running);
                }
            }
        }
    }
    bail!("DECK001 did not come back with {version} within 45 minutes; check the deck")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crypto_matches_the_deck() {
        // RFC 4231 cases 1, 2 and 6 (the deck's tests use the same vectors).
        assert_eq!(hex(&hmac(&[0x0b; 20], b"Hi There")), "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
        assert_eq!(hex(&hmac(b"Jefe", b"what do ya want for nothing?")), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
        assert_eq!(hex(&hmac(&[0xaa; 131], b"Test Using Larger Than Block-Size Key - Hash Key First")),
                   "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
        let code = pair_code(&[1u8; 32], "00112233445566778899aabbccddeeff");
        assert_eq!(code.len(), 6);
        assert_eq!(unhex(&hex(&[0, 255, 16])), Some(vec![0, 255, 16]));
        assert!(unhex("0g").is_none() && unhex("abc").is_none());
        assert!(version_key("2.2.135") > version_key("2.2.134") && version_key("2.2.99") < version_key("2.2.134"));
    }
}
