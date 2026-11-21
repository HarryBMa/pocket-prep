//! The audio file the export puts on the drive: 16-bit stereo PCM, WAV by default or AIFF (Settings, `export_audio`).
//!
//! The deck's engine plays PCM only (WAV and AIFF; decided 21 Nov), and a PCM file has no encoder delay, so the grid
//! and cues made here land on the same samples on the deck and on a CDJ. The file is made from the same decode the
//! analysis used (`decode_native`: every sample the decoder gives, no gapless trimming), so sample `n` of the
//! exported file is sample `n` of what was analysed.
//!
//! - **16 bit, always.** Every CDJ that plays WAV / AIFF plays 16 bit; 24 bit is not played by the older ones, and
//!   the deck firmware reads 16-bit PCM. A source of 16 bit or less is written bit for bit; anything else (MP3, M4A,
//!   24-bit or float files, resampled audio) is reduced with triangular dither, as the 16-bit FLAC copies were.
//! - **44.1 or 48 kHz.** Those rates are kept. Others are resampled: multiples and fractions of 44.1 kHz to 44.1,
//!   the rest to 48 (windowed sinc, no delay: time `t` stays time `t`).
//! - **WAV**: `RIFF`, a 16-byte `fmt ` chunk (format 1, plain PCM, not WAVE_FORMAT_EXTENSIBLE, which some CDJs
//!   refuse) and `data`. Nothing else: no tag chunk, because tags in WAV files have no one agreed form. The title,
//!   artist and the rest reach the player through export.pdb.
//! - **AIFF**: `FORM AIFF`, `COMM`, `SSND`, then an `ID3 ` chunk with the text tags (the usual place for tags in
//!   AIFF). No artwork in the file (it is in PIONEER/Artwork).

use anyhow::{anyhow, Context, Result};
use std::path::Path;

/// Plain RIFF and AIFF sizes are 32 bit, and FAT32 files end at 4 GB: about 6 h 45 min at 44.1 kHz.
pub const MAX_BYTES: u64 = u32::MAX as u64 - 4096;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    Wav,
    Aiff,
}

impl Format {
    /// From the `export_audio` setting ("wav" or "aiff"; anything else is WAV).
    pub fn from_setting(v: Option<&str>) -> Format {
        if v == Some("aiff") { Format::Aiff } else { Format::Wav }
    }
    pub fn ext(self) -> &'static str {
        match self { Format::Wav => "wav", Format::Aiff => "aiff" }
    }
}

/// The rate a source of `rate` Hz is exported at.
pub fn target_rate(rate: u32) -> u32 {
    match rate {
        44_100 | 48_000 => rate,
        r if r > 0 && (r % 11_025 == 0 || 44_100 % r == 0) => 44_100,
        _ => 48_000,
    }
}

/// Bytes of the exported file for `seconds` of audio from a source of `rate` Hz (for the plan; the header and the
/// AIFF tag add a few hundred bytes).
pub fn bytes_for(seconds: f64, rate: u32) -> u64 {
    (seconds.max(0.0) * target_rate(rate) as f64).round() as u64 * 4 + 44
}

/// 16-bit interleaved stereo. `exact`: the samples are 16-bit values already (written bit for bit); otherwise
/// triangular dither of plus or minus one step, as the FLAC copies had (same generator and seed).
pub fn to_i16(left: &[f32], right: &[f32], exact: bool) -> Vec<i16> {
    let mut seed = 0x1234_5678u32;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed as f32 / u32::MAX as f32 };
    let mut pcm = Vec::with_capacity(left.len() * 2);
    for (l, r) in left.iter().zip(right) {
        for c in [l, r] {
            let v = if exact { (c * 32768.0).round() } else { (c * 32767.0 + (rnd() - rnd())).round() };
            pcm.push(v.clamp(-32768.0, 32767.0) as i16);
        }
    }
    pcm
}

pub fn wav_bytes(pcm: &[i16], rate: u32) -> Vec<u8> {
    let data = (pcm.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend(b"RIFF");
    out.extend((36 + data).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());            // PCM
    out.extend(2u16.to_le_bytes());            // channels
    out.extend(rate.to_le_bytes());
    out.extend((rate * 4).to_le_bytes());      // bytes per second
    out.extend(4u16.to_le_bytes());            // bytes per frame
    out.extend(16u16.to_le_bytes());           // bits
    out.extend(b"data");
    out.extend(data.to_le_bytes());
    pcm.iter().for_each(|s| out.extend(s.to_le_bytes()));
    out
}

/// `rate` as the 80-bit extended float AIFF's COMM chunk wants.
fn extended(rate: u32) -> [u8; 10] {
    let mut out = [0u8; 10];
    if rate > 0 {
        let shift = rate.leading_zeros();
        out[..2].copy_from_slice(&(16383u16 + 31 - shift as u16).to_be_bytes());
        out[2..].copy_from_slice(&((rate as u64) << (32 + shift)).to_be_bytes());
    }
    out
}

/// `id3`: a whole ID3v2 tag for the `ID3 ` chunk, or empty for none.
pub fn aiff_bytes(pcm: &[i16], rate: u32, id3: &[u8]) -> Vec<u8> {
    let data = pcm.len() * 2;
    let mut chunks = Vec::with_capacity(64 + data + id3.len());
    chunks.extend(b"COMM");
    chunks.extend(18u32.to_be_bytes());
    chunks.extend(2u16.to_be_bytes());
    chunks.extend((pcm.len() as u32 / 2).to_be_bytes());   // sample frames
    chunks.extend(16u16.to_be_bytes());
    chunks.extend(extended(rate));
    chunks.extend(b"SSND");
    chunks.extend((8 + data as u32).to_be_bytes());
    chunks.extend([0u8; 8]);                               // offset, block size
    pcm.iter().for_each(|s| chunks.extend(s.to_be_bytes()));
    if !id3.is_empty() {
        chunks.extend(b"ID3 ");
        chunks.extend((id3.len() as u32).to_be_bytes());
        chunks.extend(id3);
        if id3.len() % 2 == 1 {
            chunks.push(0);
        }
    }
    let mut out = Vec::with_capacity(12 + chunks.len());
    out.extend(b"FORM");
    out.extend((4 + chunks.len() as u32).to_be_bytes());
    out.extend(b"AIFF");
    out.extend(chunks);
    out
}

/// An ID3v2.3 tag (UTF-16 text frames, what rekordbox and CDJs read in AIFF files) from (frame id, text) pairs.
pub fn id3_tag(frames: &[(&str, String)]) -> Vec<u8> {
    let mut body = vec![];
    for (id, text) in frames.iter().filter(|(_, t)| !t.is_empty()) {
        let mut data = vec![1u8, 0xFF, 0xFE];              // UTF-16 with a byte order mark
        text.encode_utf16().for_each(|u| data.extend(u.to_le_bytes()));
        body.extend(id.as_bytes());
        body.extend((data.len() as u32).to_be_bytes());
        body.extend([0u8, 0]);
        body.extend(data);
    }
    if body.is_empty() {
        return body;
    }
    let n = body.len() as u32;
    let mut out = vec![b'I', b'D', b'3', 3, 0, 0, (n >> 21) as u8 & 0x7F, (n >> 14) as u8 & 0x7F, (n >> 7) as u8 & 0x7F, n as u8 & 0x7F];
    out.extend(body);
    out
}

/// What was written: the rate and the size in bytes of the file at `dst`.
pub struct Exported {
    pub rate: u32,
    pub bytes: u64,
}

/// Writes `src` as 16-bit PCM to `dst`. `tags`: ID3 text frames for AIFF (ignored for WAV).
/// Errors with "too long" when the PCM would pass 4 GB (the caller then exports the original).
pub fn export(src: &Path, dst: &Path, format: Format, tags: &[(&str, String)]) -> Result<Exported> {
    let audio = clubcraft_audio::decode::decode_native(src).with_context(|| format!("decoding {}", src.display()))?;
    let rate = target_rate(audio.sample_rate);
    let depth = lofty::read_from_path(src).ok().and_then(|f| lofty::prelude::AudioFile::properties(&f).bit_depth());
    let exact = rate == audio.sample_rate && depth.is_some_and(|d| d <= 16);
    let audio = if rate == audio.sample_rate { audio } else { clubcraft_audio::resample::resample(&audio, rate) };
    if audio.left.len() as u64 * 4 + 44 > MAX_BYTES {
        return Err(anyhow!("too long for a WAV or AIFF file (over 4 GB)"));
    }
    let pcm = to_i16(&audio.left, &audio.right, exact);
    drop(audio);
    let bytes = match format {
        Format::Wav => wav_bytes(&pcm, rate),
        Format::Aiff => aiff_bytes(&pcm, rate, &id3_tag(tags)),
    };
    std::fs::create_dir_all(dst.parent().unwrap())?;
    let tmp = dst.with_extension("part");
    std::fs::write(&tmp, &bytes).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, dst)?;
    Ok(Exported { rate, bytes: bytes.len() as u64 })
}

/// The rate of a WAV or AIFF file this module wrote (None for anything else): for an export that finds the file
/// already on the drive.
pub fn rate_of(path: &Path) -> Option<u32> {
    use std::io::Read;
    let mut head = [0u8; 44];
    std::fs::File::open(path).ok()?.read_exact(&mut head).ok()?;
    if &head[..4] == b"RIFF" && &head[8..16] == b"WAVEfmt " {
        return Some(u32::from_le_bytes(head[24..28].try_into().unwrap()));
    }
    if &head[..4] == b"FORM" && &head[8..16] == b"AIFFCOMM" {
        let exp = u16::from_be_bytes([head[28], head[29]]) as i32 - 16383;
        let mant = u64::from_be_bytes(head[30..38].try_into().unwrap());
        return (0..=31).contains(&exp).then(|| (mant >> (63 - exp)) as u32);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the FLAC copies were (the old `convert::flac_bytes`): kept to show the PCM export carries the same samples.
    fn flac_copy(left: &[f32], right: &[f32], rate: usize) -> Vec<i32> {
        let pcm: Vec<i32> = to_i16(left, right, false).iter().map(|s| *s as i32).collect();
        let mut config = flacenc::config::Encoder::default();
        config.block_size = 4096;
        let config = flacenc::error::Verify::into_verified(config).unwrap();
        let stream = flacenc::encode_with_fixed_block_size(&config, flacenc::source::MemSource::from_samples(&pcm, 2, 16, rate), 4096).unwrap();
        let mut sink = flacenc::bitsink::ByteSink::new();
        flacenc::component::BitRepr::write(&stream, &mut sink).unwrap();
        let mut r = claxon::FlacReader::new(std::io::Cursor::new(sink.into_inner())).unwrap();
        r.samples().map(|s| s.unwrap()).collect()
    }

    fn tone(rate: u32, secs: f32) -> (Vec<f32>, Vec<f32>) {
        let n = (rate as f32 * secs) as usize;
        let l: Vec<f32> = (0..n).map(|i| 0.5 * (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin()).collect();
        let r = l.iter().map(|v| -v * 0.37).collect();
        (l, r)
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("dkprp_pcm_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d.join(name)
    }

    /// A 32-bit float WAV: a source that is not 16 bit, as an MP3 or a 24-bit file is after decoding.
    fn float_wav(l: &[f32], r: &[f32], rate: u32) -> Vec<u8> {
        let data = (l.len() * 8) as u32;
        let mut out = vec![];
        out.extend(b"RIFF");
        out.extend((36 + data).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(3u16.to_le_bytes());
        out.extend(2u16.to_le_bytes());
        out.extend(rate.to_le_bytes());
        out.extend((rate * 8).to_le_bytes());
        out.extend(8u16.to_le_bytes());
        out.extend(32u16.to_le_bytes());
        out.extend(b"data");
        out.extend(data.to_le_bytes());
        l.iter().zip(r).for_each(|(a, b)| { out.extend(a.to_le_bytes()); out.extend(b.to_le_bytes()); });
        out
    }

    fn read_i16(path: &Path) -> (u32, Vec<i16>) {
        let a = clubcraft_audio::decode::decode_native(path).unwrap();
        (a.sample_rate, to_i16(&a.left, &a.right, true))
    }

    #[test]
    fn rates() {
        assert_eq!([44_100, 48_000, 88_200, 176_400, 22_050, 11_025, 96_000, 192_000, 32_000, 8_000].map(target_rate),
                   [44_100, 48_000, 44_100, 44_100, 44_100, 44_100, 48_000, 48_000, 48_000, 48_000]);
        assert_eq!(extended(44_100), [0x40, 0x0E, 0xAC, 0x44, 0, 0, 0, 0, 0, 0]);
        assert_eq!(extended(48_000), [0x40, 0x0E, 0xBB, 0x80, 0, 0, 0, 0, 0, 0]);
    }

    /// A source that isn't 16 bit: the WAV and the AIFF hold exactly the samples the 16-bit FLAC copy held, at the
    /// same positions, and both read back through the decoder the analysis uses.
    #[test]
    fn same_samples_as_the_flac_copy() {
        let (l, r) = tone(48_000, 1.5);
        let src = tmp("float.wav");
        std::fs::write(&src, float_wav(&l, &r, 48_000)).unwrap();
        let decoded = clubcraft_audio::decode::decode_native(&src).unwrap();
        let flac: Vec<i16> = flac_copy(&decoded.left, &decoded.right, 48_000).iter().map(|s| *s as i16).collect();
        for format in [Format::Wav, Format::Aiff] {
            let dst = tmp(&format!("float_out.{}", format.ext()));
            let e = export(&src, &dst, format, &[("TIT2", "Tïtle".into()), ("TPE1", "Artist".into())]).unwrap();
            assert_eq!((e.rate, e.bytes), (48_000, std::fs::metadata(&dst).unwrap().len()));
            assert_eq!(rate_of(&dst), Some(48_000));
            let (rate, pcm) = read_i16(&dst);
            assert_eq!(rate, 48_000);
            assert!(pcm == flac, "{format:?}: not the FLAC copy's samples");
        }
        // The WAV is the 44-byte header and the samples, nothing else; the AIFF carries its tags after the audio.
        assert_eq!(std::fs::metadata(tmp("float_out.wav")).unwrap().len(), 44 + flac.len() as u64 * 2);
        let tags = crate::library::read_tags(&tmp("float_out.aiff"));
        assert_eq!((tags.title.as_str(), tags.artist.as_deref()), ("Tïtle", Some("Artist")));
    }

    /// A 16-bit source is written bit for bit (no second dither).
    #[test]
    fn sixteen_bit_sources_are_exact() {
        let (l, r) = tone(44_100, 1.0);
        let pcm = to_i16(&l, &r, false);
        let src = tmp("sixteen.wav");
        std::fs::write(&src, wav_bytes(&pcm, 44_100)).unwrap();
        for format in [Format::Wav, Format::Aiff] {
            let dst = tmp(&format!("sixteen_out.{}", format.ext()));
            export(&src, &dst, format, &[]).unwrap();
            assert!(read_i16(&dst) == (44_100, pcm.clone()), "{format:?}");
        }
        assert_eq!(std::fs::read(tmp("sixteen_out.wav")).unwrap(), std::fs::read(&src).unwrap());
    }

    /// (frames, how many frames later than in `src16.wav` the audio sits) for one of the deck's MP3 fixtures
    /// (DECK001 patch "pcmload", tests/fixtures/pcm): the lag with the smallest difference to the source.
    fn against_source(name: &str) -> (usize, i64) {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pcm");
        let src = clubcraft_audio::decode::decode_native(&dir.join("src16.wav")).unwrap();
        let got = clubcraft_audio::decode::decode_native(&dir.join(name)).unwrap();
        assert_eq!((src.sample_rate, got.sample_rate), (44_100, 44_100));
        let err = |lag: i64| -> f64 {
            (4_000..40_000i64).map(|i| (got.left[(i + lag) as usize] - src.left[i as usize]) as f64).map(|d| d * d).sum()
        };
        let lag = (-2_000..=2_000i64).min_by(|a, b| err(*a).total_cmp(&err(*b))).unwrap();
        eprintln!("{name}: {} frames (source {}), audio {lag} frames late", got.left.len(), src.left.len());
        (got.left.len(), lag)
    }

    /// The deck decodes MP3s itself with dr_mp3 (unprepared sticks, tracks over 4 GB). For a grid made here to sit on
    /// the same samples there, both decodes must start at the same sample. With a LAME tag both cut the encoder delay
    /// and the decoder's 529 frames: 88200 frames, offset 0, on both sides. Without a tag neither cuts anything.
    #[test]
    fn mp3_decode_starts_where_the_decks_does() {
        assert_eq!(against_source("lame.mp3"), (88_200, 0), "LAME-tagged MP3: the deck has 88200 frames at offset 0");
        let (frames, lag) = against_source("notag.mp3");
        assert_eq!(lag, 1105, "untagged MP3: the deck's audio starts 1105 frames late");
        assert!(frames > 88_200, "{frames}");
    }

    /// Other rates are resampled without moving anything in time: a click at 1.000 s stays at 1.000 s.
    #[test]
    fn resampling_keeps_time() {
        for (from, to) in [(96_000u32, 48_000u32), (88_200, 44_100), (32_000, 48_000), (22_050, 44_100)] {
            let n = from as usize * 2;
            let mut l = vec![0f32; n];
            l[from as usize] = 0.9;
            let src = tmp(&format!("click_{from}.wav"));
            std::fs::write(&src, float_wav(&l, &l, from)).unwrap();
            let dst = tmp(&format!("click_{from}_out.wav"));
            let e = export(&src, &dst, Format::Wav, &[]).unwrap();
            let (rate, pcm) = read_i16(&dst);
            assert_eq!((e.rate, rate, pcm.len() / 2), (to, to, to as usize * 2), "{from}");
            let peak = (0..pcm.len() / 2).max_by_key(|i| (pcm[2 * i] as i32).abs()).unwrap();
            assert_eq!(peak, to as usize, "{from} Hz: the click moved");
        }
    }
}
