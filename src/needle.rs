//! Needle: the DECK001 stem separator (model NEEDLE001): drums, bass, other, vocals.
//!
//! The C++ lives in `native/needle/` (copies of the firmware's files, which must stay byte-identical to it: see
//! `native/needle/MANIFEST.md`); `needle_ffi.cpp` gives it a plain C ABI and the weights (`needle001.nwt`, 8.8 MB) are
//! compiled into the app. Stems made here are the stems the deck makes for the same audio: same code, same weights.
//!
//! Quality (SDR averaged over the four stems, same scoring for all): MUSDB18-HQ test 5.76 dB (htdemucs_ft: 8.98 dB,
//! the previous Needle: 4.52 dB); MoisesDB test 6.97 dB. Speed on a desktop CPU: about 5-7x real time with 4 threads,
//! no GPU, no download. So it is the fast engine and the deck-identical one; htdemucs stays the quality default.
use std::os::raw::{c_char, c_double, c_int, c_void};

/// The Needle model in `native/needle/needle001.nwt`. Record it with every stems file so a later model can find them.
pub const MODEL: &str = "NEEDLE001";

/// The audio must be at this rate.
pub const RATE: u32 = 44100;

static WEIGHTS: &[u8] = include_bytes!("../native/needle/needle001.nwt");

/// Four stems in the deck's order (drums, bass, other, vocals), each (left, right). Same layout as `stems::StemAudio`.
pub type Stems = [(Vec<f32>, Vec<f32>); 4];

/// Mirror of `NeedleInfoC` in `native/needle/needle_ffi.cpp`. Field order and types must match exactly.
#[repr(C)]
#[derive(Default)]
struct NeedleInfoC {
    model: [c_char; 16],
    sample_rate: c_int,
    n_fft: c_int,
    hop: c_int,
    bins: c_int,
    frames: c_int,
    overlap: c_int,
    taps: c_int,
    sources: c_int,
    channels: c_int,
    reserved: [c_int; 3],
    params: c_double,
}

type ProgressFn = extern "C" fn(fraction: c_double, user: *mut c_void) -> c_int;

extern "C" {
    fn needle_abi_version() -> c_int;
    fn needle_open_memory(data: *const c_void, bytes: usize, err: *mut c_char, err_len: usize) -> *mut c_void;
    fn needle_close(h: *mut c_void);
    fn needle_info(h: *mut c_void, out: *mut NeedleInfoC) -> c_int;
    fn needle_separate(h: *mut c_void, left: *const f32, right: *const f32, n: usize, out: *mut f32, threads: c_int,
                       progress: Option<ProgressFn>, user: *mut c_void, err: *mut c_char, err_len: usize) -> c_int;
}

/// What the loaded model says about itself.
#[derive(Debug, Clone)]
pub struct Info {
    pub model: String,
    pub sample_rate: u32,
    pub params: u64,
}

/// A loaded Needle model. Not re-entrant: one separation at a time per `Needle` (hence `&mut self`).
pub struct Needle {
    h: *mut c_void,
    info: Info,
}

// The C++ object has no thread affinity; it may move between threads, it just must not run twice at once.
unsafe impl Send for Needle {}

fn err_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

extern "C" fn trampoline(fraction: c_double, user: *mut c_void) -> c_int {
    let f = unsafe { &mut *(user as *mut &mut dyn FnMut(f64) -> bool) };
    f(fraction) as c_int
}

impl Needle {
    /// Loads NEEDLE001 (compiled into the app). About 50 ms.
    pub fn open() -> Result<Self, String> {
        let abi = unsafe { needle_abi_version() };
        if abi != 1 {
            return Err(format!("needle: native code has ABI {abi}, this wrapper expects 1"));
        }
        let mut err = [0 as c_char; 256];
        let h = unsafe { needle_open_memory(WEIGHTS.as_ptr() as *const c_void, WEIGHTS.len(), err.as_mut_ptr(), err.len()) };
        if h.is_null() {
            return Err(err_string(&err));
        }
        let mut ci = NeedleInfoC::default();
        unsafe { needle_info(h, &mut ci) };
        let info = Info { model: err_string(&ci.model), sample_rate: ci.sample_rate as u32, params: ci.params as u64 };
        Ok(Self { h, info })
    }

    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Separates planar stereo at [`RATE`]. `threads` 0 = cores - 1. `progress(fraction)` is called after every
    /// 3-second chunk; return false to cancel. `Ok(None)` when cancelled.
    pub fn separate(&mut self, left: &[f32], right: &[f32], threads: i32, mut progress: impl FnMut(f64) -> bool)
                    -> Result<Option<Stems>, String> {
        if left.len() != right.len() {
            return Err("needle: left and right differ in length".into());
        }
        let n = left.len();
        let mut out = vec![0f32; 8 * n];
        let mut err = [0 as c_char; 256];
        let mut cb: &mut dyn FnMut(f64) -> bool = &mut progress;
        let user = &mut cb as *mut &mut dyn FnMut(f64) -> bool as *mut c_void;
        let ok = unsafe {
            needle_separate(self.h, left.as_ptr(), right.as_ptr(), n, out.as_mut_ptr(), threads, Some(trampoline), user,
                            err.as_mut_ptr(), err.len())
        };
        if ok == 0 {
            let e = err_string(&err);
            return if e.is_empty() { Ok(None) } else { Err(e) };
        }
        let ch = |i: usize| out[i * n..(i + 1) * n].to_vec();
        Ok(Some([(ch(0), ch(1)), (ch(2), ch(3)), (ch(4), ch(5)), (ch(6), ch(7))]))
    }
}

impl Drop for Needle {
    fn drop(&mut self) {
        unsafe { needle_close(self.h) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(name: &str) -> Vec<u8> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/needle").join(name);
        std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    }

    fn read_f32(name: &str) -> Vec<f32> {
        read(name).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// The reference stems are stored as float16 (precise to about 66 dB).
    fn read_f16(name: &str) -> Vec<f32> {
        read(name).chunks_exact(2).map(|c| {
            let h = u16::from_le_bytes([c[0], c[1]]) as u32;
            let (e, m) = ((h >> 10) & 31, h & 1023);
            let mag = if e == 0 { m as f32 * 2f32.powi(-24) } else { (m | 1024) as f32 * 2f32.powi(e as i32 - 25) };
            if h & 0x8000 != 0 { -mag } else { mag }
        }).collect()
    }

    #[test]
    fn opens_needle001() {
        let n = Needle::open().unwrap();
        assert_eq!(n.info().model, MODEL);
        assert_eq!(n.info().sample_rate, RATE);
        assert!(n.info().params > 4_000_000);
    }

    /// The same separation as PyTorch (fixtures from export_needle_c.py): > 50 dB on every stem, and the four
    /// stems add up to the mix.
    ///
    /// The fixtures are 4 s of a MUSDB18-HQ song and its stems: third-party music, so they are not in git
    /// (.gitignore). They come with the NEEDLE001 package (MANIFEST.md has their MD5s); without them this test
    /// says so and passes, and `modelcheck` still runs NEEDLE001 on generated audio.
    #[test]
    fn matches_pytorch() {
        if !std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/needle/mix.f32").exists() {
            eprintln!("skipped: tests/fixtures/needle/mix.f32 and stems.f16 are not here (copy them from the NEEDLE001 package)");
            return;
        }
        let mix = read_f32("mix.f32");
        let want = read_f16("stems.f16");
        let n = mix.len() / 2;
        let (l, r): (Vec<f32>, Vec<f32>) = mix.chunks_exact(2).map(|c| (c[0], c[1])).unzip();
        let mut calls = 0;
        let stems = Needle::open().unwrap().separate(&l, &r, 2, |_| { calls += 1; true }).unwrap().unwrap();
        assert!(calls >= 1);
        for (s, (sl, sr)) in stems.iter().enumerate() {
            for (c, got) in [sl, sr].into_iter().enumerate() {
                let w = &want[(2 * s + c) * n..(2 * s + c + 1) * n];
                let sig: f64 = w.iter().map(|&v| (v as f64).powi(2)).sum();
                let err: f64 = w.iter().zip(got).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum();
                let sdr = 10.0 * ((sig + 1e-20) / (err + 1e-20)).log10();
                assert!(sdr > 50.0, "stem {s} channel {c}: {sdr:.1} dB");
            }
        }
        for i in (0..n).step_by(997) {
            let sum: f32 = stems.iter().map(|s| s.0[i]).sum();
            assert!((sum - l[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn cancel_returns_none() {
        let l = crate::testaudio::music(44100, 4.0, 124.0, 0.1, crate::testaudio::A_MINOR);
        let r = l.clone();
        assert!(Needle::open().unwrap().separate(&l, &r, 1, |_| false).unwrap().is_none());
    }
}
