//! Grid sidecar v2 (contract 0.1, `claude/DECK001_contracts_v2.md`): safe wrappers around the shared C++
//! (`native/pulse/pulse_grid.cpp`) through the C ABI in `pulse_ffi.cpp` (ABI 3). DKPRP keeps `serde_json` for
//! storage; the maths (beat times, warp anchors, history, validity) is never reimplemented here, so the app and
//! the deck give the same numbers.
//!
//! Every string the C side returns is freed with `pulse_grid_free` (also the `*error` of `pulse_grid_check`);
//! the wrappers below do that, callers only see `String`s.
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_int};

extern "C" {
    fn pulse_grid_check(json: *const c_char, error: *mut *mut c_char) -> *mut c_char;
    fn pulse_grid_beat_times(json: *const c_char, out: *mut c_double, n: c_int) -> c_int;
    fn pulse_grid_warp_anchors(json: *const c_char, sample_rate: c_double, out: *mut c_double, n: c_int) -> c_int;
    fn pulse_grid_push_history(json: *const c_char, by: *const c_char, what: *const c_char) -> *mut c_char;
    fn pulse_grid_undo(json: *const c_char) -> *mut c_char;
    fn pulse_grid_fallback(json: *const c_char) -> *mut c_char;
    fn pulse_grid_other_octave(json: *const c_char) -> c_double;
    fn pulse_grid_take_downbeat_alt(json: *const c_char, by: *const c_char) -> *mut c_char;
    fn pulse_grid_set_downbeat(json: *const c_char, downbeat_beat: c_int, by: *const c_char) -> *mut c_char;
    fn pulse_grid_free(s: *mut c_char);
}

/// Take ownership of a string the C side returned (NULL = None) and free it with `pulse_grid_free`.
fn take(p: *mut c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    // SAFETY: p is a NUL-terminated string allocated by the C side; it is read once and freed once, here.
    let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
    unsafe { pulse_grid_free(p) };
    Some(s)
}

/// The sidecar normalised (validity rules §4.6, field order §6, compact, unknown fields kept), or why it is not
/// a valid grid. Write the stick copy from this output so the text on the stick is the shared writer's (§13).
pub fn check(json: &str) -> Result<String, String> {
    let c = CString::new(json).map_err(|_| "NUL in JSON".to_string())?;
    let mut err: *mut c_char = std::ptr::null_mut();
    // SAFETY: c outlives the call; err receives NULL or a string we free in take().
    let out = unsafe { pulse_grid_check(c.as_ptr(), &mut err) };
    let why = take(err);
    take(out).ok_or_else(|| why.unwrap_or_else(|| "invalid grid".to_string()))
}

/// t(i) in seconds for every beat (i = 0 .. beat_count - 1). For the PQTZ: `floor(1000 t + 0.5)` ms (R3).
pub fn beat_times(json: &str) -> Option<Vec<f64>> {
    let c = CString::new(json).ok()?;
    // SAFETY: NULL out asks for the count only.
    let n = unsafe { pulse_grid_beat_times(c.as_ptr(), std::ptr::null_mut(), 0) };
    if n < 0 {
        return None;
    }
    let mut v = vec![0.0; n as usize];
    // SAFETY: v holds n doubles.
    let m = unsafe { pulse_grid_beat_times(c.as_ptr(), v.as_mut_ptr(), n) };
    if m != n {
        return None;
    }
    Some(v)
}

/// One warp anchor for CLAMP001 (contract 0.3 §2): source frame, beat counted from the bar line, hard step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anchor {
    pub source_frame: f64,
    pub beat: f64,
    pub hard: bool,
}

/// The anchors `dsw_map_build` takes (0.1 §4.5), at the decoded file's sample rate.
pub fn warp_anchors(json: &str, sample_rate: f64) -> Option<Vec<Anchor>> {
    let c = CString::new(json).ok()?;
    // SAFETY: NULL out asks for the count only.
    let n = unsafe { pulse_grid_warp_anchors(c.as_ptr(), sample_rate, std::ptr::null_mut(), 0) };
    if n < 0 {
        return None;
    }
    let mut v = vec![0.0; 3 * n as usize];
    // SAFETY: v holds n triples.
    let m = unsafe { pulse_grid_warp_anchors(c.as_ptr(), sample_rate, v.as_mut_ptr(), n) };
    if m != n {
        return None;
    }
    Some(v.chunks(3).map(|a| Anchor { source_frame: a[0], beat: a[1], hard: a[2] != 0.0 }).collect())
}

/// The file with its current grid pushed onto the history (§7.1). Call before changing the grid; `by` is
/// `pulse` / `dkprp` / `deck` / `user`, `what` one of `analysed`, `reanalysed`, `nudge`, `bpm`, `downbeat`,
/// `beats_per_bar`, `reset`, `imported`. None when the JSON or the words are not valid.
pub fn push_history(json: &str, by: &str, what: &str) -> Option<String> {
    let (c, b, w) = (CString::new(json).ok()?, CString::new(by).ok()?, CString::new(what).ok()?);
    // SAFETY: all three strings outlive the call.
    take(unsafe { pulse_grid_push_history(c.as_ptr(), b.as_ptr(), w.as_ptr()) })
}

/// The file with `history[0]` made current. None when there is nothing to undo.
pub fn undo(json: &str) -> Option<String> {
    let c = CString::new(json).ok()?;
    // SAFETY: c outlives the call.
    take(unsafe { pulse_grid_undo(c.as_ptr()) })
}

/// What to play a tempo-map track on with the warp off (§8, D1): the old reader's constant grid, or None
/// (analyse the track as before). Constant grids come back unchanged.
pub fn fallback(json: &str) -> Option<String> {
    let c = CString::new(json).ok()?;
    // SAFETY: c outlives the call.
    take(unsafe { pulse_grid_fallback(c.as_ptr()) })
}

/// The other tempo octave (0.1 §6 addition of 23 Nov 2026): Some(2.0) or Some(0.5); None when there is none (outside
/// 60-200 BPM) or the JSON is not a valid grid. Offer it on a press; apply it as a "bpm" edit.
pub fn other_octave(json: &str) -> Option<f64> {
    let c = CString::new(json).ok()?;
    // SAFETY: c outlives the call.
    let f = unsafe { pulse_grid_other_octave(c.as_ptr()) };
    if f > 0.0 { Some(f) } else { None }
}

/// Taking the bar-line alternative (history entry, swap, gap negated). None: no usable alternative or its gap is null.
pub fn take_downbeat_alt(json: &str, by: &str) -> Option<String> {
    let (c, b) = (CString::new(json).ok()?, CString::new(by).ok()?);
    // SAFETY: both outlive the call.
    take(unsafe { pulse_grid_take_downbeat_alt(c.as_ptr(), b.as_ptr()) })
}

/// Any downbeat_beat edit with the alternative's rules (bar +1 and the like). None: invalid grid or value.
pub fn set_downbeat(json: &str, downbeat_beat: i32, by: &str) -> Option<String> {
    let (c, b) = (CString::new(json).ok()?, CString::new(by).ok()?);
    // SAFETY: both outlive the call.
    take(unsafe { pulse_grid_set_downbeat(c.as_ptr(), downbeat_beat as c_int, b.as_ptr()) })
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE: &str = r#"{"format":"deck001-grid","version":2,"min_reader":2,"file_path":null,"file_size":null,
      "source":"pulse","model":"PULSE001","made_by":"DKPRP 0.8.3","made_at":1794700000,"kind":"tempo_map",
      "target_bpm":115.934,"target_set_by":"auto","beats_per_bar":4,"downbeat_beat":1,"beat_count":412,
      "segments":[{"beat":0,"t":0.412318,"bpm0":114.9,"bpm1":115.6},{"beat":160,"t":83.709754,"bpm0":115.6,"bpm1":116.8},
                  {"beat":320,"t":166.326667,"bpm0":116.8,"bpm1":116.8}],
      "confidence":{"tempo_doubt":0.06,"bar_doubt":0.11,"fit_rms_ms":6.2,"max_stretch":0.0089},
      "phrases":null,"phrases_source":null,"history":[]}"#;

    #[test]
    fn check_normalises_and_explains() {
        let n = check(EXAMPLE).expect("valid");
        assert!(n.starts_with(r#"{"format":"deck001-grid","version":2"#));
        assert_eq!(check(&n).unwrap(), n);
        let bad = EXAMPLE.replace("83.709754", "84.0");
        assert!(check(&bad).unwrap_err().contains("continuous"));
    }

    #[test]
    fn beat_times_and_anchors() {
        let t = beat_times(EXAMPLE).unwrap();
        assert_eq!(t.len(), 412);
        assert_eq!((1000.0 * t[411] + 0.5).floor(), 213073.0);
        let a = warp_anchors(EXAMPLE, 44100.0).unwrap();
        assert_eq!(a.len(), 412);
        assert_eq!(a[1].beat, 0.0);
        assert!(a.iter().all(|x| !x.hard));
    }

    #[test]
    fn one_press_choices() {
        let g = check(EXAMPLE).unwrap();
        assert_eq!(other_octave(&g), None);                    // 115.934 BPM: x2 is over 200, /2 under 60
        assert!(take_downbeat_alt(&g, "user").is_none());       // no alternative in the example
        let with = g.replace("\"max_stretch\":0.0089", "\"max_stretch\":0.0089,\"downbeat_alt\":3,\"downbeat_alt_gap\":0.05,\"downbeat_alt_for\":[412,4]");
        let t = take_downbeat_alt(&with, "user").expect("swap");
        assert!(t.contains("\"downbeat_beat\":3") && t.contains("\"downbeat_alt\":1") && t.contains("\"downbeat_alt_gap\":-0.05"));
        let s = set_downbeat(&with, 2, "dkprp").expect("step");
        assert!(s.contains("\"downbeat_alt_gap\":null") && take_downbeat_alt(&s, "user").is_none());
    }

    #[test]
    fn history_and_undo() {
        let h = push_history(EXAMPLE, "user", "nudge").unwrap();
        assert!(h.contains(r#""what":"nudge""#));
        assert!(push_history(EXAMPLE, "user", "dance").is_none());
        let u = undo(&h).unwrap();
        assert!(u.contains(r#""segments":[{"beat":0,"t":0.412318,"bpm0":114.9,"bpm1":115.6}"#));
        assert!(u.contains(r#""history":[]"#));
        assert!(undo(EXAMPLE).is_none());
    }
}
