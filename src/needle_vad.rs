//! Vocal activity from a vocal stem (NEEDLE001's task 1.5), through the C ABI in `needle_vad_ffi.cpp` (vad ABI 1).
//! The same C++ as the package (`needle_vad.cpp`): where the voice is, as the `vocals` object of contract 0.2
//! section 4, and the vocal entries after a gap, for suggested cues. Not for an audio thread.
//!
//! `first_vocal_ms` is not produced here: keep the existing value (the 1.5 check did not pass for any stems model).
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_int};

/// The ABI this wrapper was written for.
pub const ABI: i32 = 1;

extern "C" {
    fn needle_vad_abi_version() -> c_int;
    fn needle_vad_analyze(stems_model: *const c_char, stem: *const f32, mix: *const f32, frames: usize, channels: c_int, rate: c_int,
                          sections_ms: *const c_int, n_sections: c_int, partial_ms: *const c_int, gap_ms: c_int, error: *mut *mut c_char) -> *mut c_char;
    fn needle_vad_entries(in_ms: *const c_int, out_ms: *const c_int, confidence: *const c_float, n: c_int, gap_ms: c_int,
                          e_in: *mut c_int, e_out: *mut c_int, e_conf: *mut c_float, cap: c_int) -> c_int;
    fn needle_vad_free(s: *mut c_char);
}

/// A sung stretch (contract 0.2 `regions`), or an entry after a gap: `in_ms` is where the vocals start, `out_ms`
/// where they end, `confidence` the mean voice probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Region {
    pub in_ms: i32,
    pub out_ms: i32,
    pub confidence: f32,
}

pub fn abi_version() -> i32 {
    // SAFETY: no arguments, no state.
    unsafe { needle_vad_abi_version() }
}

/// Runs the stage. Returns JSON `{"vocals": {...}, "entries": [{"in_ms","out_ms","confidence"}, ...]}`:
/// `vocals` is the object for `POCKETDECK/analysis` (stems_model, method, tag, sung_fraction, hop_ms, activity,
/// partial, regions, sections); `entries` are the vocal entries after a gap of `gap_ms` (not part of that file;
/// empty for `gap_ms` <= 0).
///
/// `stems_model`: "NEEDLE001", "htdemucs" or "roformer" (also "needle001", "htdemucs_ft"). Any other name is an
/// error; there is no fallback. `stem`, `mix`: interleaved PCM of the vocal stem and of the mix it came from, the
/// same length, `channels` 1 or 2, `rate` 44100 (the stems file's rate). `sections_ms`: (start, end) pairs, e.g.
/// the phrases; empty = `"sections": null`. `partial_ms`: the range the stems cover when not the whole track.
pub fn analyze(stems_model: &str, stem: &[f32], mix: &[f32], channels: u32, rate: u32, sections_ms: &[(i32, i32)],
               partial_ms: Option<(i32, i32)>, gap_ms: i32) -> Result<String, String> {
    if channels == 0 || stem.is_empty() || stem.len() != mix.len() || stem.len() % channels as usize != 0 {
        return Err("needle vad: stem and mix must be the same length, a whole number of frames".into());
    }
    let name = CString::new(stems_model).map_err(|_| "needle vad: bad stems model name".to_string())?;
    let sections: Vec<c_int> = sections_ms.iter().flat_map(|&(a, b)| [a, b]).collect();
    let partial = partial_ms.map(|(a, b)| [a, b]);
    let mut error: *mut c_char = std::ptr::null_mut();
    // SAFETY: every pointer outlives the call; the slices hold frames * channels samples; `sections` holds
    // 2 * n_sections ints; `partial` is null or two ints.
    let p = unsafe {
        needle_vad_analyze(name.as_ptr(), stem.as_ptr(), mix.as_ptr(), stem.len() / channels as usize, channels as c_int, rate as c_int,
                           if sections.is_empty() { std::ptr::null() } else { sections.as_ptr() }, sections_ms.len() as c_int,
                           partial.as_ref().map_or(std::ptr::null(), |r| r.as_ptr()), gap_ms, &mut error)
    };
    // SAFETY: NUL-terminated strings from the library, freed with its own free (which takes null).
    let take = |q: *mut c_char| {
        let s = if q.is_null() { None } else { Some(unsafe { CStr::from_ptr(q) }.to_string_lossy().into_owned()) };
        unsafe { needle_vad_free(q) };
        s
    };
    let (json, why) = (take(p), take(error));
    json.ok_or_else(|| why.unwrap_or_else(|| "needle vad: failed".into()))
}

/// The vocal entries after a gap from regions already known (e.g. read back from the analysis file): regions closer
/// than `gap_ms` are joined. For suggested cues DKPRP passes two bars of the track's tempo in ms.
pub fn entries(regions: &[Region], gap_ms: i32) -> Vec<Region> {
    let n = regions.len();
    let ins: Vec<c_int> = regions.iter().map(|r| r.in_ms).collect();
    let outs: Vec<c_int> = regions.iter().map(|r| r.out_ms).collect();
    let conf: Vec<c_float> = regions.iter().map(|r| r.confidence).collect();
    let (mut ein, mut eout, mut econf) = (vec![0 as c_int; n], vec![0 as c_int; n], vec![0 as c_float; n]);
    // SAFETY: all six arrays hold n elements; the library writes at most `cap` = n entries.
    let count = unsafe {
        needle_vad_entries(ins.as_ptr(), outs.as_ptr(), conf.as_ptr(), n as c_int, gap_ms, ein.as_mut_ptr(), eout.as_mut_ptr(), econf.as_mut_ptr(), n as c_int)
    };
    (0..count.clamp(0, n as c_int) as usize).map(|i| Region { in_ms: ein[i], out_ms: eout[i], confidence: econf[i] }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 20 s: a sung-like tone at 2-4 s, 5.5-6.5 s and 14-17 s over a backing; (stem, mix), mono.
    fn track() -> (Vec<f32>, Vec<f32>) {
        let (rate, mut seed) = (44100usize, 12345u32);
        let (mut stem, mut mix) = (Vec::with_capacity(20 * rate), Vec::with_capacity(20 * rate));
        for i in 0..20 * rate {
            let t = i as f64 / rate as f64;
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((seed >> 8) as f64 / 8388608.0 - 1.0) * 0.05;
            let backing = noise + (2.0 * std::f64::consts::PI * 55.0 * t).sin() * (-(t % 0.5) * 12.0).exp() * 0.3;
            let mut voice = 0.0;
            if (2.0..4.0).contains(&t) || (5.5..6.5).contains(&t) || (14.0..17.0).contains(&t) {
                let f0 = 200.0 * (1.0 + 0.01 * (2.0 * std::f64::consts::PI * 5.0 * t).sin());
                for h in 1..=8 {
                    voice += 0.12 * (2.0 * std::f64::consts::PI * f0 * h as f64 * t).sin() / h as f64;
                }
            }
            stem.push((voice + 0.02 * backing) as f32);
            mix.push((voice + backing) as f32);
        }
        (stem, mix)
    }

    #[test]
    fn abi_is_the_one_this_wrapper_knows() {
        assert_eq!(abi_version(), ABI);
    }

    #[test]
    fn vocals_object_and_entries() {
        let (stem, mix) = track();
        for (name, written, method) in [("NEEDLE001", "NEEDLE001", "NEEDLE001-vad 3"), ("htdemucs_ft", "htdemucs", "NEEDLE001-vad 2"), ("roformer", "roformer", "NEEDLE001-vad 1")] {
            let json = analyze(name, &stem, &mix, 1, 44100, &[(0, 8000), (8000, 12000), (12000, 20000)], None, 4000).unwrap();
            assert!(json.starts_with(&format!("{{\"vocals\":{{\"stems_model\":\"{written}\",\"method\":\"{method}\",\"tag\":\"vocal\"")), "{json}");
            let (vocals, entries) = json.split_once(",\"entries\":").unwrap();
            assert_eq!(vocals.matches("\"in_ms\"").count(), 3, "{name}: three sung stretches");
            assert_eq!(entries.matches("\"in_ms\"").count(), 2, "{name}: two entries after a 4-s gap");
            assert!(vocals.contains("\"hop_ms\":100") && vocals.contains("\"partial\":null"));
            assert!(vocals.contains("{\"start_ms\":8000,\"end_ms\":12000,\"tag\":\"instrumental\",\"sung_fraction\":0.0000}"), "{json}");
            assert!(!json.contains("first_vocal"));
        }
    }

    #[test]
    fn partial_and_no_sections() {
        let (stem, mix) = track();
        let json = analyze("NEEDLE001", &stem, &mix, 1, 44100, &[], Some((0, 10000)), 0).unwrap();
        assert!(json.contains("\"partial\":[0,10000]") && json.contains("\"sections\":null") && json.ends_with("\"entries\":[]}"), "{json}");
        assert_eq!(json.matches("\"in_ms\"").count(), 2);
    }

    #[test]
    fn unknown_model_and_bad_input_are_errors() {
        let (stem, mix) = track();
        let e = analyze("demucs_v3", &stem, &mix, 1, 44100, &[], None, 0).unwrap_err();
        assert!(e.contains("unknown stems model \"demucs_v3\""), "{e}");
        assert!(analyze("NEEDLE001", &stem, &mix, 1, 48000, &[], None, 0).unwrap_err().contains("44100"));
        assert!(analyze("NEEDLE001", &stem, &mix[1..], 1, 44100, &[], None, 0).is_err());
        assert!(analyze("NEEDLE001", &[], &[], 1, 44100, &[], None, 0).is_err());
    }

    #[test]
    fn entries_from_stored_regions() {
        let r = |a, b, c| Region { in_ms: a, out_ms: b, confidence: c };
        let regions = [r(1000, 2000, 1.0), r(2500, 3500, 0.5), r(6000, 6500, 0.8), r(12000, 13000, 0.6)];
        let e = entries(&regions, 4000);
        assert_eq!(e.len(), 2);
        assert_eq!((e[0].in_ms, e[0].out_ms, e[1].in_ms, e[1].out_ms), (1000, 6500, 12000, 13000));
        assert!((e[0].confidence - 0.76).abs() < 1e-3);
        assert_eq!(entries(&regions, 400).len(), 4);
        assert!(entries(&[], 4000).is_empty());
    }
}
