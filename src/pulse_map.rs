//! MAP001, PULSE001's phrase model (task 1.2), through the C ABI in `pulse_ffi.cpp` (ABI 4). The same C++ as the
//! deck (`pulse_map.cpp`), so the app and the deck write the same phrases. Not for an audio thread.
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int};

extern "C" {
    fn pulse_map_analyze(grid_json: *const c_char, interleaved: *const f32, frames: usize, channels: c_int, rate: c_int,
                         weights_path: *const c_char, threads: c_int) -> *mut c_char;
    fn pulse_map_shown_label(label: *const c_char, confidence: c_double, threshold: c_double) -> *const c_char;
    fn pulse_grid_free(s: *mut c_char);
}

/// The grid JSON (contract 0.1) with `phrases` from MAP001 and `phrases_source` "pulse"; phrases it had are
/// replaced. `interleaved`: the whole track, `channels` 1 or 2. `weights_path`: the MAP weights file
/// (`map001.pmw`). None: not a valid grid, the weights cannot be read, or fewer than 2 bars.
pub fn analyze(grid_json: &str, interleaved: &[f32], channels: u32, rate: u32, weights_path: &str, threads: u32) -> Option<String> {
    if channels == 0 || rate == 0 || interleaved.is_empty() || interleaved.len() % channels as usize != 0 {
        return None;
    }
    let (g, w) = (CString::new(grid_json).ok()?, CString::new(weights_path).ok()?);
    // SAFETY: the pointers outlive the call; the slice holds frames * channels samples.
    let p = unsafe {
        pulse_map_analyze(g.as_ptr(), interleaved.as_ptr(), interleaved.len() / channels as usize, channels as c_int,
                          rate as c_int, w.as_ptr(), threads as c_int)
    };
    if p.is_null() {
        return None;
    }
    // SAFETY: a NUL-terminated string from the library, freed with its own free.
    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { pulse_grid_free(p) };
    Some(s)
}

/// The label to show for a phrase: the label when it is a known one, "other" when it is not, and "other" when
/// `confidence` is known and below `threshold` (None: MAP001's default, 0.5). Keep the stored label as it is.
pub fn shown_label(label: &str, confidence: Option<f64>, threshold: Option<f64>) -> &'static str {
    let Ok(c) = CString::new(label) else { return "other" };
    // SAFETY: c outlives the call; the result is a constant string of the library.
    let p = unsafe { pulse_map_shown_label(c.as_ptr(), confidence.unwrap_or(f64::NAN), threshold.unwrap_or(-1.0)) };
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("other")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shown_label_rule() {
        assert_eq!(shown_label("cooldown", Some(0.8), None), "cooldown");
        assert_eq!(shown_label("cooldown", Some(0.3), None), "other");
        assert_eq!(shown_label("cooldown", None, None), "cooldown"); // unknown confidence: shown
        assert_eq!(shown_label("Chorus 2", Some(0.9), None), "other"); // unknown label
        assert_eq!(shown_label("drop", Some(0.3), Some(0.2)), "drop");
    }

    #[test]
    fn analyze_needs_weights_and_a_grid() {
        let pcm = vec![0.0f32; 44100];
        assert!(analyze("{}", &pcm, 1, 44100, "no-such-file.pmw", 1).is_none());
    }
}
