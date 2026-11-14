//! CLAMP // 001 (formerly deck-stretch): DECK001's time-stretch (keylock) and key-shift engine, for Rust. The crate,
//! the repository and the C API keep the name deck-stretch.
//!
//! The engine is the C library of the deck-stretch repository (`csrc/ds_stretch.c`), a port of Signalsmith Stretch
//! 1.3.2 whose key shift measures each partial's frequency and moves it exactly: a steady tone lands within 1 cent at
//! any shift from −12 to +12 semitones. It is the same code the deck runs, built the same way, so a host that plays
//! through it hears what DECK001 plays with CLAMP // 001 as its keylock engine.
//!
//! One [`DeckStretch`] is one stereo stream. It allocates on [`DeckStretch::new`] only: the processing calls are
//! safe to make from a real-time audio callback.
//!
//! # Timing
//! The stream rate is `input frames / output frames` per call, between [`MIN_RATE`] and [`MAX_RATE`] (playback speed
//! 0.5x to 2x); the engine clamps it there. The output is delayed: when input up to position `fed` has been supplied
//! at rate `r`, the output frame being produced is input position `fed - input_latency - output_latency * r`
//! ([`DeckStretch::input_latency`], [`DeckStretch::output_latency`]).
//!
//! [`DeckStretch::seek`] only fills the input history (unlike Signalsmith's seek, it does not fill the output side),
//! so after a bare seek the first `output_latency` output frames are silent. To start at a new position with sound
//! from the first frame, as the deck does: [`DeckStretch::plan_start`] says which input range to supply, and
//! [`DeckStretch::start`] seeds the history with it and renders the latency away. The next output frame is then the
//! requested position, and the stream continues from [`Start::next`].
//!
//! # Threads
//! Instances may run on different threads (the build uses a thread-local scratch). One instance must not be used
//! from two threads at once, which `&mut self` already ensures.

#![deny(unsafe_op_in_unsafe_fn)]

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::os::raw::c_int;
use std::ptr::NonNull;
use std::sync::Once;

/// Channels per instance: one stereo stream.
pub const CHANNELS: usize = 2;
/// Slowest stream rate (input frames per output frame) the engine runs at; slower requests are clamped.
pub const MIN_RATE: f32 = 0.5;
/// Fastest stream rate the engine runs at; faster requests are clamped.
pub const MAX_RATE: f32 = 2.0;
/// Largest key shift the engine accepts, in semitones (a frequency factor of 1/4 to 4). It sounds best within
/// about ±7 semitones, and the deck offers ±12.
pub const MAX_SEMITONES: f32 = 24.0;

/// Output frames per engine call in the interleaved functions, and the input capacity that goes with it.
const CHUNK: usize = 1024;
const IN_CAP: usize = 4 * CHUNK + 4;

#[repr(C)]
struct Raw {
    _private: [u8; 0],
}

extern "C" {
    fn ds_init(s: *mut Raw, channels: c_int);
    fn ds_reset(s: *mut Raw);
    fn ds_input_latency() -> c_int;
    fn ds_output_latency() -> c_int;
    fn ds_seek(s: *mut Raw, input: *const *const f32, frames: c_int, rate: f32);
    fn ds_seek_length() -> c_int;
    fn ds_stagger(s: *mut Raw, frames: c_int);
    fn ds_set_pitch(s: *mut Raw, factor: f32);
    fn ds_process(s: *mut Raw, input: *const *const f32, in_frames: c_int, output: *const *mut f32, out_frames: c_int);
    fn ds_ffi_sizeof() -> usize;
    fn ds_ffi_alignof() -> usize;
}

/// The engine fills its shared tables on first use without a lock: do that once, before any instance exists.
fn init_tables() {
    static TABLES: Once = Once::new();
    // SAFETY: ds_input_latency only fills the shared tables (once) and returns a constant.
    TABLES.call_once(|| unsafe {
        ds_input_latency();
    });
}

/// One stereo time-stretch and key-shift stream. See the crate documentation for timing.
pub struct DeckStretch {
    raw: NonNull<Raw>,
    layout: Layout,
    /// Planar scratch for the interleaved functions: left and right, input and output.
    scratch_in: [Vec<f32>; 2],
    scratch_out: [Vec<f32>; 2],
    semitones: f32,
}

// SAFETY: the engine state is owned by this value and only reached through `&mut self`; the shared tables are
// read-only after `init_tables`, and the FFT scratch is thread-local.
unsafe impl Send for DeckStretch {}

impl DeckStretch {
    /// A stereo stream at rate 1 without key shift. Allocates about 1 MB.
    pub fn new() -> Self {
        init_tables();
        // SAFETY: plain functions without arguments.
        let (size, align) = unsafe { (ds_ffi_sizeof(), ds_ffi_alignof()) };
        let layout = Layout::from_size_align(size, align.max(32)).expect("ds_stretch layout");
        // SAFETY: the layout has a non-zero size.
        let raw = NonNull::new(unsafe { alloc_zeroed(layout) }.cast::<Raw>()).unwrap_or_else(|| handle_alloc_error(layout));
        // SAFETY: `raw` points to zeroed memory of ds_stretch's size and alignment.
        unsafe { ds_init(raw.as_ptr(), CHANNELS as c_int) };
        Self {
            raw,
            layout,
            scratch_in: [vec![0.0; IN_CAP], vec![0.0; IN_CAP]],
            scratch_out: [vec![0.0; CHUNK], vec![0.0; CHUNK]],
            semitones: 0.0,
        }
    }

    /// Input frames between the last input supplied and the centre of the block being analysed (2048 today).
    pub fn input_latency() -> usize {
        init_tables();
        // SAFETY: returns a constant.
        unsafe { ds_input_latency() as usize }
    }

    /// Output frames by which the output is delayed (3072 today).
    pub fn output_latency() -> usize {
        init_tables();
        // SAFETY: returns a constant.
        unsafe { ds_output_latency() as usize }
    }

    /// Input frames to give [`DeckStretch::seek`] after a reset.
    pub fn seek_length() -> usize {
        init_tables();
        // SAFETY: returns a constant.
        unsafe { ds_seek_length() as usize }
    }

    /// Clears the history and the output; the key shift is kept.
    pub fn reset(&mut self) {
        // SAFETY: `raw` is a live, initialised ds_stretch.
        unsafe { ds_reset(self.raw.as_ptr()) };
    }

    /// Key shift in semitones (fractions allowed), tempo unchanged; 0 is off and costs nothing. Takes effect from
    /// the next analysis block (every 1024 output frames). Clamped to ±[`MAX_SEMITONES`].
    pub fn set_semitones(&mut self, semitones: f32) {
        let s = if semitones.is_finite() { semitones.clamp(-MAX_SEMITONES, MAX_SEMITONES) } else { 0.0 };
        self.semitones = s;
        let factor = if s == 0.0 { 1.0 } else { 2f32.powf(s / 12.0) };
        // SAFETY: `raw` is a live, initialised ds_stretch.
        unsafe { ds_set_pitch(self.raw.as_ptr(), factor) };
    }

    /// The key shift last set, in semitones.
    pub fn semitones(&self) -> f32 {
        self.semitones
    }

    /// Delays the next block by `frames` output frames (below 1024) so that several instances do their heavy work in
    /// different calls. Output timing is unchanged. Call after [`DeckStretch::reset`] or [`DeckStretch::seek`].
    pub fn stagger(&mut self, frames: usize) {
        // SAFETY: `raw` is a live, initialised ds_stretch.
        unsafe { ds_stagger(self.raw.as_ptr(), frames.min(1023) as c_int) };
    }

    /// Preloads input history without producing output: planar left and right of equal length. Consecutive calls
    /// append. `rate` is the rate playback will continue at.
    pub fn seek(&mut self, left: &[f32], right: &[f32], rate: f32) {
        let frames = left.len().min(right.len());
        for start in (0..frames).step_by(IN_CAP) {
            let end = (start + IN_CAP).min(frames);
            let input = [left[start..end].as_ptr(), right[start..end].as_ptr()];
            // SAFETY: two channel pointers, each valid for `end - start` frames.
            unsafe { ds_seek(self.raw.as_ptr(), input.as_ptr(), (end - start) as c_int, rate) };
        }
    }

    /// The input a cold start at input position `frame` needs, at rate `rate` (clamped to the engine's range): see
    /// [`Start`] and [`DeckStretch::start`].
    pub fn plan_start(frame: f64, rate: f32) -> Start {
        let r = f64::from(rate.clamp(MIN_RATE, MAX_RATE));
        let (inl, outl) = (Self::input_latency() as f64, Self::output_latency() as f64);
        // Output frames to render and discard: enough for the input latency and the output latency to pass.
        let prime = ((inl / r + outl) / 64.0).ceil() as usize * 64;
        let next = frame + inl + outl * r;
        let end = next.floor() as i64;
        let prime_input = (prime as f64 * r).round() as i64;
        let first = end - prime_input - Self::seek_length() as i64;
        Start { first, len: (end - first) as usize, prime, next }
    }

    /// The largest [`Start::len`] any rate needs, for sizing buffers in advance.
    pub fn max_start_len() -> usize {
        [MIN_RATE, 1.0, MAX_RATE].iter().map(|&r| Self::plan_start(0.0, r).len).max().unwrap_or(0) + 2
    }

    /// Cold start: resets, seeds the history with the first [`DeckStretch::seek_length`] frames of `input`
    /// (interleaved stereo, [`Start::len`] frames from [`Start::first`]) and renders the rest into
    /// [`Start::prime`] output frames that are thrown away. Afterwards the next output frame is the position given to
    /// [`DeckStretch::plan_start`]; continue feeding input from position [`Start::next`] (its integer part is the
    /// next input frame). The key shift set before is kept. Nothing allocates; it costs about as much as playing
    /// `prime` frames.
    pub fn start(&mut self, input: &[f32], plan: &Start, rate: f32) {
        let seed = Self::seek_length().min(input.len() / 2);
        self.reset();
        self.seek_interleaved(&input[..seed * 2], rate);
        self.render(&input[seed * 2..], plan.prime, None);
    }

    /// [`DeckStretch::seek`] for interleaved stereo input.
    pub fn seek_interleaved(&mut self, input: &[f32], rate: f32) {
        let frames = input.len() / 2;
        for start in (0..frames).step_by(IN_CAP) {
            let end = (start + IN_CAP).min(frames);
            let n = end - start;
            deinterleave(&input[start * 2..end * 2], &mut self.scratch_in);
            let ptrs = [self.scratch_in[0].as_ptr(), self.scratch_in[1].as_ptr()];
            // SAFETY: two channel pointers, each valid for `n` frames.
            unsafe { ds_seek(self.raw.as_ptr(), ptrs.as_ptr(), n as c_int, rate) };
        }
    }

    /// Consumes all of the planar input and fills the planar output: rate = input length / output length (between
    /// [`MIN_RATE`] and [`MAX_RATE`]). With an empty output nothing happens and the input is dropped.
    pub fn process(&mut self, input: [&[f32]; 2], output: [&mut [f32]; 2]) {
        let n_in = input[0].len().min(input[1].len());
        let [left, right] = output;
        let n_out = left.len().min(right.len());
        if n_out == 0 {
            return;
        }
        let ip = [input[0].as_ptr(), input[1].as_ptr()];
        let op = [left.as_mut_ptr(), right.as_mut_ptr()];
        // SAFETY: two input pointers valid for `n_in` frames and two output pointers valid for `n_out` frames.
        unsafe { ds_process(self.raw.as_ptr(), ip.as_ptr(), n_in as c_int, op.as_ptr(), n_out as c_int) };
    }

    /// [`DeckStretch::process`] for interleaved stereo: consumes all of `input`, fills all of `output`. Runs the
    /// engine in calls of up to 1024 output frames, sharing the input out in proportion; nothing allocates.
    pub fn process_interleaved(&mut self, input: &[f32], output: &mut [f32]) {
        let n_out = output.len() / 2;
        self.render(input, n_out, Some(output));
    }

    /// Runs the engine over all of `input` into `n_out` frames, copied to `output` if given.
    fn render(&mut self, input: &[f32], n_out: usize, mut output: Option<&mut [f32]>) {
        let n_in = input.len() / 2;
        let (mut i0, mut o0) = (0usize, 0usize);
        while o0 < n_out {
            let o1 = (o0 + CHUNK).min(n_out);
            let mut i1 = (n_in as u128 * o1 as u128 / n_out as u128) as usize;
            i1 = i1.min(i0 + IN_CAP); // only binds far outside the engine's rate range
            let (ni, no) = (i1 - i0, o1 - o0);
            deinterleave(&input[i0 * 2..i1 * 2], &mut self.scratch_in);
            let ip = [self.scratch_in[0].as_ptr(), self.scratch_in[1].as_ptr()];
            let op = [self.scratch_out[0].as_mut_ptr(), self.scratch_out[1].as_mut_ptr()];
            // SAFETY: input pointers valid for `ni <= IN_CAP` frames, output pointers for `no <= CHUNK` frames.
            unsafe { ds_process(self.raw.as_ptr(), ip.as_ptr(), ni as c_int, op.as_ptr(), no as c_int) };
            if let Some(out) = output.as_deref_mut() {
                for (k, frame) in out[o0 * 2..o1 * 2].chunks_exact_mut(2).enumerate() {
                    frame[0] = self.scratch_out[0][k];
                    frame[1] = self.scratch_out[1][k];
                }
            }
            i0 = i1;
            o0 = o1;
        }
    }
}

/// The input range a cold start needs ([`DeckStretch::plan_start`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    /// First input frame to supply; below zero means silence before the start of the material.
    pub first: i64,
    /// Input frames to supply from `first`, to [`DeckStretch::start`].
    pub len: usize,
    /// Output frames [`DeckStretch::start`] renders and throws away.
    pub prime: usize,
    /// Input position the stream continues from (fractional; the next input frame is its integer part, which is
    /// `first + len`).
    pub next: f64,
}

impl Default for DeckStretch {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DeckStretch {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout; the engine holds no other resources.
        unsafe { dealloc(self.raw.as_ptr().cast::<u8>(), self.layout) };
    }
}

fn deinterleave(input: &[f32], out: &mut [Vec<f32>; 2]) {
    let [left, right] = out;
    for (k, frame) in input.chunks_exact(2).enumerate() {
        left[k] = frame[0];
        right[k] = frame[1];
    }
}
