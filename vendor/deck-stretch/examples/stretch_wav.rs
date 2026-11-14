//! stretch_wav in.wav out.wav rate [semitones]: the Rust build of the engine on a stereo WAV, streamed exactly as
//! the C repository's pc/stretch_cli does it (64-frame output blocks, the latency removed), so the two outputs can be
//! compared. Reads 16-bit PCM or 32-bit float WAV, writes 32-bit float.

use deck_stretch::DeckStretch;
use std::fs;

fn read_wav(path: &str) -> (Vec<f32>, u32, u16) {
    let b = fs::read(path).expect("read wav");
    assert!(&b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "not a WAV file");
    let (mut fmt, mut ch, mut sr, mut bits) = (0u16, 0u16, 0u32, 0u16);
    let mut p = 12;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let len = u32::from_le_bytes(b[p + 4..p + 8].try_into().unwrap()) as usize;
        let body = &b[p + 8..(p + 8 + len).min(b.len())];
        if id == b"fmt " {
            fmt = u16::from_le_bytes([body[0], body[1]]);
            ch = u16::from_le_bytes([body[2], body[3]]);
            sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes([body[14], body[15]]);
            if fmt == 0xFFFE {
                fmt = u16::from_le_bytes([body[24], body[25]]);
            }
        } else if id == b"data" {
            let samples: Vec<f32> = match (fmt, bits) {
                (3, 32) => body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                (1, 16) => body.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
                _ => panic!("unsupported WAV: format {fmt}, {bits} bits"),
            };
            return (samples, sr, ch);
        }
        p += 8 + len + (len & 1);
    }
    panic!("no data chunk");
}

fn write_wav(path: &str, x: &[f32], sr: u32, ch: u16) {
    let data = x.len() * 4;
    let mut b = Vec::with_capacity(44 + data);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&((36 + data) as u32).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&3u16.to_le_bytes());
    b.extend_from_slice(&ch.to_le_bytes());
    b.extend_from_slice(&sr.to_le_bytes());
    b.extend_from_slice(&(sr * ch as u32 * 4).to_le_bytes());
    b.extend_from_slice(&(ch * 4).to_le_bytes());
    b.extend_from_slice(&32u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data as u32).to_le_bytes());
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, b).expect("write wav");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: stretch_wav in.wav out.wav rate [semitones]");
        std::process::exit(1);
    }
    let (src, sr, ch) = read_wav(&a[1]);
    assert_eq!(ch, 2, "stereo only");
    let rate: f64 = a[3].parse().unwrap();
    let mut s = DeckStretch::new();
    if let Some(k) = a.get(4) {
        s.set_semitones(k.parse().unwrap());
    }
    let len = src.len() / 2;
    let out_len = (len as f64 / rate + 0.5) as usize;
    let delay = (DeckStretch::output_latency() as f64 + DeckStretch::input_latency() as f64 / rate + 0.5) as usize;
    let total = out_len + delay + 64;
    let mut dst = vec![0.0f32; total * 2];
    let mut buf = vec![0.0f32; 512];
    let (mut acc, mut used) = (0.0f64, 0usize);
    let mut o = 0;
    while o + 64 <= total {
        acc += 64.0 * rate;
        let n = acc as usize - used;
        for i in 0..n {
            let k = used + i;
            buf[2 * i] = if k < len { src[2 * k] } else { 0.0 };
            buf[2 * i + 1] = if k < len { src[2 * k + 1] } else { 0.0 };
        }
        used += n;
        s.process_interleaved(&buf[..2 * n], &mut dst[o * 2..(o + 64) * 2]);
        o += 64;
    }
    write_wav(&a[2], &dst[delay * 2..(delay + out_len) * 2], sr, 2);
}
