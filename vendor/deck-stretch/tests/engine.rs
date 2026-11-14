//! Behaviour of the Rust build of the engine: pitch accuracy, level, seek timing, threads, interleaved = planar.

use deck_stretch::DeckStretch;
use std::f64::consts::TAU;

const RATE: f64 = 48_000.0;

/// Stereo interleaved sine, the right channel a quarter turn later.
fn sine(freq: f64, frames: usize, amp: f32) -> Vec<f32> {
    (0..frames)
        .flat_map(|i| {
            let p = TAU * freq * i as f64 / RATE;
            [amp * p.sin() as f32, amp * (p + 1.0).sin() as f32]
        })
        .collect()
}

/// Streams `input` (interleaved) at `rate` in 64-frame output blocks, like the deck, from a fresh instance.
fn stream(s: &mut DeckStretch, input: &[f32], rate: f64) -> Vec<f32> {
    let frames = input.len() / 2;
    let out_frames = (frames as f64 / rate) as usize / 64 * 64;
    let mut out = vec![0.0; out_frames * 2];
    let (mut acc, mut used) = (0.0f64, 0usize);
    for block in out.chunks_exact_mut(128) {
        acc += 64.0 * rate;
        let n = (acc as usize - used).min(frames - used);
        s.process_interleaved(&input[used * 2..(used + n) * 2], block);
        used += n;
    }
    out
}

/// Frequency of the left channel near `guess` Hz: the slope of the phase of its demodulation by `guess`, over the
/// second half of the signal.
fn frequency(x: &[f32], guess: f64) -> f64 {
    let left: Vec<f64> = x.iter().step_by(2).map(|&v| v as f64).collect();
    let half = left.len() / 2;
    let win = 2048;
    let mut phases = Vec::new();
    let mut k = half;
    while k + win <= left.len() {
        let (mut re, mut im) = (0.0, 0.0);
        for i in 0..win {
            let w = 0.5 - 0.5 * (TAU * i as f64 / win as f64).cos();
            let p = TAU * guess * (k + i) as f64 / RATE;
            re += w * left[k + i] * p.cos();
            im -= w * left[k + i] * p.sin();
        }
        phases.push(((k + win / 2) as f64, im.atan2(re)));
        k += win / 2;
    }
    // unwrap, then a least-squares line
    let mut unwrapped = vec![phases[0].1];
    for w in phases.windows(2) {
        let mut d = w[1].1 - w[0].1;
        while d > std::f64::consts::PI {
            d -= TAU;
        }
        while d < -std::f64::consts::PI {
            d += TAU;
        }
        unwrapped.push(unwrapped.last().unwrap() + d);
    }
    let n = phases.len() as f64;
    let mx = phases.iter().map(|p| p.0).sum::<f64>() / n;
    let my = unwrapped.iter().sum::<f64>() / n;
    let sxy: f64 = phases.iter().zip(&unwrapped).map(|(p, y)| (p.0 - mx) * (y - my)).sum();
    let sxx: f64 = phases.iter().map(|p| (p.0 - mx).powi(2)).sum();
    guess + sxy / sxx * RATE / TAU
}

fn cents(f: f64, target: f64) -> f64 {
    1200.0 * (f / target).log2()
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
}

#[test]
fn latencies_are_the_engines() {
    assert_eq!(DeckStretch::input_latency() + DeckStretch::output_latency(), 4096 + 1024);
    assert!(DeckStretch::seek_length() >= DeckStretch::input_latency());
}

#[test]
fn key_shift_is_within_a_cent() {
    for &(freq, rate) in &[(55.0, 1.0), (110.0, 1.0), (440.0, 1.0), (440.0, 1.1), (1000.0, 0.9)] {
        for &semis in &[-12.0, -7.0, -5.0, -1.0, 2.0, 3.0, 7.0, 12.0] {
            let mut s = DeckStretch::new();
            s.set_semitones(semis as f32);
            let out = stream(&mut s, &sine(freq, 6 * 48_000, 0.5), rate);
            let target = freq * 2f64.powf(semis / 12.0);
            let err = cents(frequency(&out, target), target);
            assert!(err.abs() < 1.0, "{freq} Hz, {semis:+} semitones, rate {rate}: {err:+.3} cents");
        }
    }
}

#[test]
fn level_is_kept() {
    for &(rate, semis) in &[(1.0, 0.0), (0.8, 0.0), (1.16, -2.0), (0.92, 5.0)] {
        let mut s = DeckStretch::new();
        s.set_semitones(semis);
        let out = stream(&mut s, &sine(440.0, 4 * 48_000, 0.5), rate);
        let level = rms(&out[out.len() / 2..]);
        let db = 20.0 * (level / (0.5 / 2f64.sqrt())).log10();
        assert!(db.abs() < 0.5, "rate {rate}, {semis:+} semitones: {db:+.2} dB");
    }
}

#[test]
fn start_puts_the_target_frame_first() {
    // Silence, then a click at one second; start so the click is due 0.25 s after playback starts.
    let mut input = vec![0.0f32; 3 * 48_000 * 2];
    let click = 48_000;
    for i in 0..48 {
        let v = 0.8 * (1.0 - i as f32 / 48.0);
        input[(click + i) * 2] = v;
        input[(click + i) * 2 + 1] = v;
    }
    for &rate in &[0.5f64, 1.0, 1.25, 2.0] {
        let target = click as f64 - 0.25 * 48_000.0 * rate; // the input position that should be heard first
        let mut s = DeckStretch::new();
        let plan = DeckStretch::plan_start(target, rate as f32);
        assert!(plan.first >= 0 && plan.len <= DeckStretch::max_start_len());
        let first = plan.first as usize;
        s.start(&input[first * 2..(first + plan.len) * 2], &plan, rate as f32);
        assert_eq!(first + plan.len, plan.next as usize);
        let out = stream(&mut s, &input[(first + plan.len) * 2..], rate);
        assert!(out[..64].iter().all(|v| v.abs() < 1e-3), "rate {rate}: the start is not silent before the click");
        let peak = out.chunks_exact(2).map(|f| f[0].abs()).enumerate().fold((0, 0.0f32), |a, (i, v)| if v > a.1 { (i, v) } else { a });
        let expected = 0.25 * 48_000.0;
        let error_ms = (peak.0 as f64 - expected) / 48.0;
        assert!(error_ms.abs() < 2.0, "rate {rate}: click {error_ms:+.2} ms from where the start put it");
    }
}

#[test]
fn start_gives_sound_from_the_first_frame() {
    let input = sine(440.0, 3 * 48_000, 0.5);
    for &rate in &[0.5f32, 1.0, 2.0] {
        let mut s = DeckStretch::new();
        let plan = DeckStretch::plan_start(48_000.0, rate);
        let first = plan.first as usize;
        s.start(&input[first * 2..(first + plan.len) * 2], &plan, rate);
        let mut out = vec![0.0f32; 256 * 2];
        let n = (256.0 * rate) as usize;
        s.process_interleaved(&input[(first + plan.len) * 2..(first + plan.len + n) * 2], &mut out);
        let level = rms(&out[..128]);
        assert!(level > 0.3, "rate {rate}: first 64 frames at rms {level:.3}");
    }
}

#[test]
fn instances_on_threads_match_one_thread() {
    let input = sine(220.0, 3 * 48_000, 0.4);
    let run = |semis: f32| {
        let mut s = DeckStretch::new();
        s.set_semitones(semis);
        stream(&mut s, &input, 1.08)
    };
    let alone = [run(0.0), run(3.0), run(-5.0), run(7.0)];
    let threads: Vec<_> = [0.0, 3.0, -5.0, 7.0]
        .into_iter()
        .map(|semis| {
            let input = input.clone();
            std::thread::spawn(move || {
                let mut s = DeckStretch::new();
                s.set_semitones(semis);
                stream(&mut s, &input, 1.08)
            })
        })
        .collect();
    for (k, t) in threads.into_iter().enumerate() {
        assert!(t.join().unwrap() == alone[k], "instance {k} differs on its own thread");
    }
}

#[test]
fn interleaved_equals_planar() {
    let input = sine(330.0, 2 * 48_000, 0.4);
    let mut a = DeckStretch::new();
    let mut b = DeckStretch::new();
    a.set_semitones(4.0);
    b.set_semitones(4.0);
    let inter = stream(&mut a, &input, 0.92);
    let left: Vec<f32> = input.iter().step_by(2).copied().collect();
    let right: Vec<f32> = input.iter().skip(1).step_by(2).copied().collect();
    let (mut acc, mut used) = (0.0f64, 0usize);
    let mut planar = Vec::new();
    for _ in 0..inter.len() / 128 {
        acc += 64.0 * 0.92;
        let n = acc as usize - used;
        let (mut l, mut r) = ([0.0f32; 64], [0.0f32; 64]);
        b.process([&left[used..used + n], &right[used..used + n]], [&mut l, &mut r]);
        used += n;
        for i in 0..64 {
            planar.push(l[i]);
            planar.push(r[i]);
        }
    }
    assert!(inter == planar);
}
