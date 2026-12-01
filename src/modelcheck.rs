//! Model diagnostics (Settings > Models): every model the app uses, whether its file is whole and whether it runs.
//!
//! A file that exists is not a model that works: an ONNX file can be cut short, DirectML can fail to start, a GPU
//! can refuse a buffer. `check()` therefore runs each model on 20 s of generated music through the same code a
//! real job uses (no fallback to another engine) and keeps what happened, error text included, until the next check.

use anyhow::{anyhow, Result};
use clubcraft_audio::AudioBuffer;
use serde_json::{json, Value};
use std::sync::Mutex;
use std::time::Instant;

use crate::{embed, jobs, models, mood, needle, pulse, pulse_map, roformer, stems, suggest, testaudio};

/// The results of the last check, by model id (`{ok, backend, ms, detail | error, sha256, at}`).
static LAST: Mutex<Option<Value>> = Mutex::new(None);

const TEST_BPM: f64 = 124.0;

fn test_audio() -> AudioBuffer {
    let y = testaudio::music(44100, 20.0, TEST_BPM, 0.1, testaudio::A_MINOR);
    AudioBuffer::new(44100, y.clone(), y)
}

fn size(path: &std::path::Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|m| m.len()).filter(|n| *n > 0)
}

/// One row per model: the cheap facts (read on every call) joined with the last check.
pub fn diagnostics() -> Value {
    let d = models::dir();
    let m = models::manifest();
    let last = LAST.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or(json!({}));
    let job = jobs::listing().into_iter().find(|j| j.kind == "models_check" && matches!(j.status.as_str(), "queued" | "running"))
        .map(|j| json!({"id": j.id, "progress": j.progress, "message": j.message}));
    let demucs = size(&d.join(models::STEMS_MODEL));
    let coreml = d.join("htdemucs.mlmodelc").is_dir();
    let mood_file = size(&d.join("htdemucs_mood.onnx"));
    let rf = roformer::status();
    let row = |id: &str, name: &str, used_for: &str, source: &str, version: &str, installed: bool, bytes: Option<u64>, pinned: Option<&str>| {
        json!({"id": id, "name": name, "used_for": used_for, "source": source, "version": version, "installed": installed,
               "bytes": bytes, "pinned_sha256": pinned, "check": last[id]})
    };
    json!({"dir": d, "job": job, "models": [
        row("htdemucs", "htdemucs", "Stems (default engine)", "download", "htdemucs, ONNX", demucs.is_some() || coreml,
            demucs.or(m[models::STEMS_MODEL]["bytes"].as_u64()), m[models::STEMS_MODEL]["sha256"].as_str()),
        row("mood", "Mood embedding", "Mood per track", "in the app", "htdemucs encoders, ONNX", mood_file.is_some() && embed::available(), mood_file, None),
        row("needle", needle::MODEL, "Stems (built in), drum-stem grid fallback, vocal activity", "in the app", needle::MODEL, true, None, None),
        row("pulse", pulse::MODEL, "Beat grid and bar line", "in the app", &format!("{}, ABI {}", pulse::MODEL, pulse::abi_version()), true, None, None),
        row("map", "MAP001", "Phrases", "in the app", "MAP001", true, None, None),
        row("roformer", rf["name"].as_str().unwrap_or("BS-RoFormer SW"), "Stems (optional engine, GPU)",
            if rf["built"] == true { "download" } else { "not in this build" }, "BS-RoFormer SW",
            rf["present"] == true, rf["bytes"].as_u64(), None),
    ]})
}

/// Four stems of the test audio from one engine: as long as the input, all finite, not silent.
fn stems_run(engine: stems::Engine, audio: &AudioBuffer, cancel: &(dyn Fn() -> bool + Sync)) -> Result<(String, String)> {
    let (out, backend) = stems::self_test(engine, audio, cancel)?;
    let mut peak = 0f32;
    for (l, r) in &out {
        if l.len() != audio.left.len() || r.len() != audio.left.len() { return Err(anyhow!("a stem has {} samples, the input {}", l.len(), audio.left.len())); }
        for v in l.iter().chain(r) {
            if !v.is_finite() { return Err(anyhow!("the output has values that are not numbers")); }
            peak = peak.max(v.abs());
        }
    }
    if peak < 1e-4 { return Err(anyhow!("the output is silent")); }
    // The kick is the loudest part of the test audio: it belongs in the drums stem.
    let level = |i: usize| out[i].0.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
    Ok((backend, format!("4 stems; drums {:.0} % of the stems' level", 100.0 * level(0) / (0..4).map(level).sum::<f64>().max(1e-9))))
}

/// Run one model's test; a panic (GPU failures arrive as panics) is a failed check, not a crashed app.
fn run(id: &str, audio: &AudioBuffer, cancel: &(dyn Fn() -> bool + Sync)) -> Value {
    let t0 = Instant::now();
    let work = || -> Result<(String, String)> {
        match id {
            "htdemucs" => {
                if !models::stems_ready() { return Err(anyhow!("Not installed: htdemucs.onnx is not in {}", models::dir().display())); }
                stems_run(stems::Engine::Demucs, audio, cancel)
            }
            "needle" => stems_run(stems::Engine::Needle, audio, cancel),
            "roformer" => {
                if !roformer::built() { return Err(anyhow!("This build doesn't include the RoFormer engine")); }
                if !roformer::installed() { return Err(anyhow!("Not installed")); }
                stems_run(stems::Engine::Roformer, audio, cancel)
            }
            "mood" => {
                let e = embed::embedding(audio, &mut |_| !cancel())?;
                if e.len() != mood::EMB_LEN || e.iter().any(|v| !v.is_finite()) { return Err(anyhow!("the embedding has {} values, expected {}", e.len(), mood::EMB_LEN)); }
                Ok(("CPU".into(), format!("{} values", e.len())))
            }
            "pulse" => {
                let g = pulse::analyse(&audio.left, &audio.right, audio.sample_rate, 0).ok_or_else(|| anyhow!("no steady grid on a {TEST_BPM} BPM test signal"))?;
                if (g.bpm - TEST_BPM).abs() > 0.5 { return Err(anyhow!("{:.2} BPM on a {TEST_BPM} BPM test signal", g.bpm)); }
                Ok(("CPU".into(), format!("{:.2} BPM on a {TEST_BPM} BPM test signal", g.bpm)))
            }
            "map" => {
                let grid = pulse::grid_v2(&audio.left, &audio.right, audio.sample_rate, 0).ok_or_else(|| anyhow!("no grid to place phrases on"))?;
                let mut pcm = Vec::with_capacity(audio.left.len() * 2);
                for (l, r) in audio.left.iter().zip(&audio.right) { pcm.push(*l); pcm.push(*r); }
                let out = pulse_map::analyze(&grid.to_string(), &pcm, 2, audio.sample_rate, &suggest::map_weights()?, 1)
                    .ok_or_else(|| anyhow!("MAP001 gave no result (weights unreadable, or the grid was refused)"))?;
                let n = serde_json::from_str::<Value>(&out)?["phrases"].as_array().map(|a| a.len()).unwrap_or(0);
                Ok(("CPU".into(), format!("{n} phrases on the test signal")))
            }
            _ => Err(anyhow!("unknown model")),
        }
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|p| {
        Err(anyhow!("the model crashed: {}", p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or("no message".into())))
    });
    let ms = t0.elapsed().as_millis() as u64;
    match res {
        Ok((backend, detail)) => json!({"ok": true, "backend": backend, "ms": ms, "detail": detail, "at": crate::db::now()}),
        Err(e) => json!({"ok": false, "ms": ms, "error": format!("{e:#}"), "at": crate::db::now()}),
    }
}

const IDS: [&str; 6] = ["pulse", "map", "mood", "needle", "htdemucs", "roformer"];

/// Check every model as a job. The gpu lane: the stems jobs' lane, so a check waits for a running separation
/// instead of loading a second copy of a model beside it.
pub fn check() -> Result<i64> {
    if diagnostics()["job"].is_object() { return Err(anyhow!("Already checking")); }
    Ok(jobs::submit("models_check", "Check the models", "gpu", None, |h| {
        let audio = test_audio();
        let mut all = serde_json::Map::new();
        let mut failed = vec![];
        for (i, id) in IDS.iter().enumerate() {
            if h.cancelled() { return Err(anyhow!("Cancelled")); }
            h.progress(i as f64 / IDS.len() as f64, id);
            let mut r = run(id, &audio, &|| h.cancelled());
            if *id == "htdemucs" {
                // The file against the hash the build pinned (none in a development checkout).
                let file = models::dir().join(models::STEMS_MODEL);
                if file.exists() { r["sha256"] = json!(models::sha256_file(&file)?); }
            }
            // A model that is simply not installed is not a fault of the check.
            if r["ok"] == false && !r["error"].as_str().unwrap_or("").starts_with("Not installed") && !r["error"].as_str().unwrap_or("").starts_with("This build") {
                failed.push(*id);
            }
            all.insert(id.to_string(), r);
            *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(Value::Object(all.clone()));
        }
        if !failed.is_empty() { return Err(anyhow!("Failed: {}. Settings > Models has the details.", failed.join(", "))); }
        Ok(Some(json!({"checked": IDS.len()})))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The models that are compiled into the app must pass on any machine.
    #[test]
    fn built_in_models_run_on_the_test_audio() {
        let audio = test_audio();
        for id in ["pulse", "map", "needle"] {
            let r = run(id, &audio, &|| false);
            assert_eq!(r["ok"], true, "{id}: {r}");
        }
    }

    /// A missing download is reported with its reason, never as a pass.
    #[test]
    fn a_missing_model_fails_with_a_reason() {
        let r = run("no-such-model", &test_audio(), &|| false);
        assert_eq!(r["ok"], false);
        assert!(r["error"].as_str().unwrap().contains("unknown model"));
        assert_eq!(diagnostics()["models"].as_array().unwrap().len(), IDS.len());
    }
}
