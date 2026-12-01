//! The waveform sidecar: POCKETDECK/wave/xxxxxxxx.dkw, the deck's waveform measured once here instead of on the deck.
//!
//! Bars of 1/5 beat on the track's beat grid (DKPRP LIVE's CONTOUR bars, live_contour.h), each with the full-band level
//! and the low-band core (the look the P4 draws today) and three band levels (bass, mids, highs) for the frequency view,
//! and an overview of 512 bins over the whole track. The levels are the P4's own measure (p4_test_audio.cpp `measure`):
//! the mid of both sides, RMS over 1024-frame bins, one-pole low passes at 150 Hz (core), 250 Hz and 2.5 kHz (band
//! split), scaled ×2 (×2.5 for the core) to 0-255. A bar's level and core are the loudest bin it touches, its bands
//! the RMS over those bins, so a card's bars look like the ones the deck would measure.
//!
//! Layout (all little-endian), version 1; the reader is DECK001's wave_sidecar.h:
//!
//! ```text
//!  0  [u8; 4]  magic "DKWV"
//!  4  u16      version (1)            6  u16  min_reader (1): a reader older than this ignores the file
//!  8  u16      header bytes (64)     10  u8   bars per beat (5)      11  u8  bytes per bar (5)
//! 12  u32      sample rate of the audio the levels were measured on
//! 16  u64      frames in that audio
//! 24  f64      first beat, seconds   32  f64  seconds per beat (the grid the bars are on)
//! 40  i32      index of the first bar (bar k covers beats [k/5, (k+1)/5) from the first beat; < 0 before it)
//! 44  u32      bar count             48  u16  overview bins (512)    50  u8  bytes per overview bin (3)   51  u8  flags (0)
//! 52  u32      size of the audio file on the card (low 32 bits): the deck ignores a sidecar for another file
//! 56  u32      CRC-32 (IEEE) of every byte after the header
//! 60  u32      reserved (0)
//! 64  bars:    bar count × [level, core, bass, mids, highs]
//!     overview: bins × [level, core, highs] (bin j covers the track's [j/512, (j+1)/512))
//! ```
//! A reader skips `header bytes` to the bars and uses `bytes per bar` / `bytes per overview bin` as strides, so later
//! versions can add fields at the end of each without breaking version-1 readers.

pub const MAGIC: &[u8; 4] = b"DKWV";
pub const VERSION: u16 = 1;
pub const HEADER: usize = 64;
pub const BARS_PER_BEAT: u32 = 5;
pub const BAR_BYTES: usize = 5;
pub const OVERVIEW_BINS: usize = 512;
pub const OVERVIEW_BYTES: usize = 3;
const BIN_FRAMES: usize = 1024;

/// Per-bin levels: (level, core, bass, mids, highs), each 0-255, as the P4 measures them.
fn bins(left: &[f32], right: &[f32], rate: u32) -> Vec<[u8; 5]> {
    let r = rate as f32;
    let pole = |hz: f32| 1.0 - (-2.0 * std::f32::consts::PI * hz / r).exp();
    let (k_low, k_bass, k_mids) = (pole(150.0), pole(250.0), pole(2500.0));
    let (mut lp, mut lb, mut lm) = (0f32, 0f32, 0f32);
    let mut sum = [0f32; 5];
    let mut out = Vec::with_capacity(left.len() / BIN_FRAMES + 1);
    let level = |s: f32, n: usize, gain: f32| ((s / n as f32).sqrt() * gain * 255.0).min(255.0) as u8;
    let mut n = 0;
    for (l, rr) in left.iter().zip(right) {
        let x = (l + rr) * 0.5;
        lp += k_low * (x - lp);
        lb += k_bass * (x - lb);
        lm += k_mids * (x - lm);
        let (mid, high) = (lm - lb, x - lm);
        sum[0] += x * x;
        sum[1] += lp * lp;
        sum[2] += lb * lb;
        sum[3] += mid * mid;
        sum[4] += high * high;
        n += 1;
        if n == BIN_FRAMES {
            out.push([level(sum[0], n, 2.0), level(sum[1], n, 2.5), level(sum[2], n, 2.0), level(sum[3], n, 2.0), level(sum[4], n, 2.0)]);
            sum = [0.0; 5];
            n = 0;
        }
    }
    if n > 0 {   // the last, partial bin (the P4 drops it; the bars at the very end keep their level)
        out.push([level(sum[0], n, 2.0), level(sum[1], n, 2.5), level(sum[2], n, 2.0), level(sum[3], n, 2.0), level(sum[4], n, 2.0)]);
    }
    out
}

/// A bar over bins [i0, i1]: the loudest level and core, the bands' RMS (p4_test_audio.cpp `bands`).
fn bar(b: &[[u8; 5]]) -> [u8; 5] {
    let mut out = [0u8; 5];
    let mut e = [0f32; 3];
    for v in b {
        out[0] = out[0].max(v[0]);
        out[1] = out[1].max(v[1]);
        for k in 0..3 {
            e[k] += (v[2 + k] as f32).powi(2);
        }
    }
    for k in 0..3 {
        out[2 + k] = (e[k] / b.len().max(1) as f32).sqrt().round().min(255.0) as u8;
    }
    out
}

/// The sidecar for decoded audio on a grid (first beat and beat length in seconds). None without a usable grid.
pub fn build(left: &[f32], right: &[f32], rate: u32, first_beat_s: f64, seconds_per_beat: f64, audio_size: u64) -> Option<Vec<u8>> {
    if rate == 0 || !(seconds_per_beat > 0.05 && seconds_per_beat < 10.0) || !first_beat_s.is_finite() || left.is_empty() {
        return None;
    }
    let frames = left.len().min(right.len());
    let bins = bins(&left[..frames], &right[..frames], rate);
    let duration = frames as f64 / rate as f64;
    let w = seconds_per_beat / BARS_PER_BEAT as f64;
    let first = (-first_beat_s / w).floor() as i64;                    // the bar that covers 0 s
    let end = ((duration - first_beat_s) / w).ceil() as i64;            // one past the bar that covers the end
    let count = (end - first).max(0) as usize;
    let bin_at = |s: f64| (s * rate as f64 / BIN_FRAMES as f64).max(0.0);
    let mut out = Vec::with_capacity(HEADER + count * BAR_BYTES + OVERVIEW_BINS * OVERVIEW_BYTES);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(HEADER as u16).to_le_bytes());
    out.extend_from_slice(&[BARS_PER_BEAT as u8, BAR_BYTES as u8]);
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(frames as u64).to_le_bytes());
    out.extend_from_slice(&first_beat_s.to_le_bytes());
    out.extend_from_slice(&seconds_per_beat.to_le_bytes());
    out.extend_from_slice(&(first as i32).to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&(OVERVIEW_BINS as u16).to_le_bytes());
    out.extend_from_slice(&[OVERVIEW_BYTES as u8, 0]);
    out.extend_from_slice(&(audio_size as u32).to_le_bytes());
    out.extend_from_slice(&[0; 8]);                                    // CRC (below) and reserved
    let last = bins.len().saturating_sub(1);
    for k in first..end {
        let t0 = first_beat_s + k as f64 * w;
        let i0 = (bin_at(t0).floor() as usize).min(last);
        let i1 = ((bin_at(t0 + w).ceil() as usize).saturating_sub(1)).clamp(i0, last);
        out.extend_from_slice(&bar(&bins[i0..=i1]));
    }
    for j in 0..OVERVIEW_BINS {
        let i0 = (j * bins.len() / OVERVIEW_BINS).min(last);
        let i1 = ((j + 1) * bins.len() / OVERVIEW_BINS).clamp(i0 + 1, bins.len());
        let s = &bins[i0..i1];
        let max = |k: usize| s.iter().map(|v| v[k]).max().unwrap_or(0);
        out.extend_from_slice(&[max(0), max(1), max(4)]);
    }
    let crc = crc32(&out[HEADER..]);
    out[56..60].copy_from_slice(&crc.to_le_bytes());
    Some(out)
}

/// Whether `old` (a sidecar already on the card) was made by this version for the same file on the same grid: the export
/// then keeps it instead of decoding the track again.
pub fn still_valid(old: &[u8], first_beat_s: f64, seconds_per_beat: f64, audio_size: u64) -> bool {
    let u16_at = |o: usize| u16::from_le_bytes([old[o], old[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes(old[o..o + 4].try_into().unwrap());
    let f64_at = |o: usize| f64::from_le_bytes(old[o..o + 8].try_into().unwrap());
    old.len() >= HEADER && &old[..4] == MAGIC && u16_at(4) == VERSION && u32_at(52) == audio_size as u32
        && f64_at(24) == first_beat_s && f64_at(32) == seconds_per_beat
        && old.len() == HEADER + u32_at(44) as usize * BAR_BYTES + OVERVIEW_BINS * OVERVIEW_BYTES
        && u32_at(56) == crc32(&old[HEADER..])
}

/// CRC-32 (IEEE 802.3, as zlib's crc32), bitwise: a sidecar is a few tens of KB.
pub fn crc32(b: &[u8]) -> u32 {
    let mut c = !0u32;
    for &x in b {
        c ^= x as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}

/// The jog display's cover (POCKETDECK/art/xxxxxxxx.jpg): the artwork cropped to a centred square and scaled to
/// 240 × 240, the round GC9A01's size, as a baseline JPEG (what small decoders such as TJpgDec read).
pub fn jog_art(img: &image::DynamicImage) -> image::RgbImage {
    let (w, h) = (img.width(), img.height());
    let s = w.min(h);
    img.crop_imm((w - s) / 2, (h - s) / 2, s, s).resize_exact(240, 240, image::imageops::FilterType::Triangle).to_rgb8()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_matches_zlib() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    /// A kick on every beat at 120 BPM from 0.25 s: the bars that start a beat are loud with a strong core and bass, the
    /// ones between are quiet; the header and the overview read back as written.
    #[test]
    fn bars_sit_on_the_grid() {
        let rate = 44_100u32;
        let (fb, spb) = (0.25, 0.5);
        let n = rate as usize * 10;
        let y: Vec<f32> = (0..n).map(|i| {
            let t = i as f64 / rate as f64;
            let ph = (t - fb).rem_euclid(spb);
            if t >= fb && ph < 0.08 { (2.0 * std::f64::consts::PI * 60.0 * ph).sin() as f32 * 0.8 } else { 0.0 }
        }).collect();
        let f = build(&y, &y, rate, fb, spb, 1234).unwrap();
        assert_eq!(&f[..4], MAGIC);
        let first = i32::from_le_bytes(f[40..44].try_into().unwrap());
        let count = u32::from_le_bytes(f[44..48].try_into().unwrap()) as usize;
        assert_eq!(first, -3, "bars before the first beat, back to 0 s");
        assert_eq!(count as i64, (((10.0 - fb) / 0.1) as f64).ceil() as i64 - first as i64);
        assert_eq!(f.len(), HEADER + count * BAR_BYTES + OVERVIEW_BINS * OVERVIEW_BYTES);
        let bar = |k: i32| &f[HEADER + (k - first) as usize * BAR_BYTES..][..BAR_BYTES];
        for beat in 1..15 {
            let on = bar(beat * 5);
            let between = bar(beat * 5 + 3);
            assert!(on[0] > 100 && on[1] > 100 && on[2] > on[4], "beat {beat}: {on:?}");
            assert!(between[0] == 0 && between[1] == 0, "beat {beat}, 3/5: {between:?}");
        }
        assert!(still_valid(&f, fb, spb, 1234));
        assert!(!still_valid(&f, fb, spb, 1235) && !still_valid(&f, fb + 0.001, spb, 1234));
        let ov = &f[HEADER + count * BAR_BYTES..];
        let loud = ov.chunks(3).filter(|b| b[0] > 100).count();
        assert!(loud > 50 && loud < 300, "the kicks, and the gaps between them, show in the overview: {loud}");
        assert!(build(&y, &y, rate, fb, 0.0, 0).is_none(), "no grid, no sidecar");
        // DECK001's reader test (tests/test_wave_sidecar.cpp) reads this very file: DKW_FIXTURE_OUT=<path> writes it.
        if let Ok(p) = std::env::var("DKW_FIXTURE_OUT") {
            std::fs::write(p, &f).unwrap();
        }
    }

    #[test]
    fn jog_art_is_square() {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(600, 400, image::Rgb([200, 10, 10])));
        let a = jog_art(&img);
        assert_eq!(a.dimensions(), (240, 240));
    }
}
