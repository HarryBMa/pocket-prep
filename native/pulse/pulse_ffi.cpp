// C ABI around PulseBeat::analyze, so Rust (DKPRP) can call it without C++ types crossing the boundary.
//
// ABI 2 (14 Nov 2026, Pulse PULSE001): pulse_analyze2 takes the options and returns every number Pulse measures,
// including the two that predict faults (grid_activation -> wrong tempo, bar_vote_margin -> wrong bar line) and
// the phase stage's result. pulse_analyze (ABI 1, DKPRP branch pulse-grid) is kept unchanged for old callers.
// Both return 1 when Pulse found a steady grid (>= 60 % of beat peaks on one tempo line), else 0.
//
// ABI 3 (16 Nov 2026, contract 0.1 agreed): the grid sidecar v2 functions (pulse_grid_*), JSON in / JSON out and
// plain arrays (R4). Every string these functions return, the JSON results AND the *error string of
// pulse_grid_check, is freed with pulse_grid_free and only with it. pulse_grid_free(NULL) does nothing.
// ABI 1 and 2 functions are unchanged.
#include "pulse_beat.h"
#include "pulse_grid.h"
#include "pulse_map.h"
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>

namespace {
char* dup(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}
}  // namespace

extern "C" {

// ── ABI 1 (unchanged) ───────────────────────────────────────────────────────
struct PulseGridC {
    int ok, steady, integer_tempo, beat_peaks;
    double bpm, raw_bpm, first_downbeat_s, bar_share, on_grid, analysed_s;
};

int pulse_analyze(const float* interleaved, std::size_t frames, int channels, int rate, double snap_bpm,
                  int threads, PulseGridC* out) {
    if (!out) return 0;
    *out = PulseGridC{};
    try {
        PulseBeat::Options opt;
        opt.threads = threads;
        PulseBeat::Result r = PulseBeat::analyze(interleaved, frames, channels, rate, snap_bpm, opt);
        out->ok = r.ok ? 1 : 0;
        out->steady = r.steady ? 1 : 0;
        out->integer_tempo = r.integerTempo ? 1 : 0;
        out->beat_peaks = r.beatPeaks;
        out->bpm = r.bpm;
        out->raw_bpm = r.rawBpm;
        out->first_downbeat_s = r.firstBeatSeconds;
        out->bar_share = r.barPhaseShare;
        out->on_grid = r.onGridShare;
        out->analysed_s = r.analysedSeconds;
        return (r.ok && r.steady) ? 1 : 0;
    } catch (...) {
        *out = PulseGridC{};
        return 0;
    }
}

// ── ABI 2 ───────────────────────────────────────────────────────────────────
int pulse_abi_version(void) { return 5; }   // 5 since 23 Nov 2026 (one-press choices); 4 = pulse_map_*; 3 = pulse_grid_*; 2 and 1 still work

struct PulseOptionsC {
    int threads;            // 0 = cores - 1, at most 3; pass 1 when several analyses run at once
    int double_time_rule;   // 1 (default, as on the deck): halve a grid whose every other beat is weak
    int refine_phase;       // 0 (default, as on the deck): 1 moves the grid onto the drum hits (phase stage)
    int reserved;           // keep 0
    double snap_bpm;        // 0.02 as on the deck: a tempo that close to a whole BPM becomes it; 0 = off
    double max_seconds;     // 0 = whole track (as the deck)
};

struct PulseGridC2 {
    int ok, steady, integer_tempo, beat_peaks;
    int halved;             // the double-time rule halved this grid
    int phase_beats;        // beats the phase stage measured (0 when refine_phase was off)
    int phase_moved;        // the phase stage moved the grid
    int reserved;
    double bpm, raw_bpm, first_downbeat_s, bar_share, on_grid, analysed_s;
    double beat_parity;     // weaker half of the grid beats / stronger half (the double-time rule's number)
    double grid_activation; // mean beat activation at the grid beats, 0..1: LOW = tempo may be wrong
    double bar_vote_margin; // (votes for the bar position - runner-up) / all votes: LOW = bar line may be wrong
    double phase_offset_s, phase_spread_s, phase_shift_s;
};

int pulse_analyze2(const float* interleaved, std::size_t frames, int channels, int rate,
                   const PulseOptionsC* options, PulseGridC2* out) {
    if (!out) return 0;
    *out = PulseGridC2{};
    try {
        PulseBeat::Options opt;
        double snap = 0.02;
        if (options) {
            opt.threads = options->threads;
            opt.doubleTimeRule = options->double_time_rule != 0;
            opt.refinePhase = options->refine_phase != 0;
            opt.maxSeconds = options->max_seconds;
            snap = options->snap_bpm;
        }
        PulseBeat::Result r = PulseBeat::analyze(interleaved, frames, channels, rate, snap, opt);
        out->ok = r.ok ? 1 : 0;
        out->steady = r.steady ? 1 : 0;
        out->integer_tempo = r.integerTempo ? 1 : 0;
        out->beat_peaks = r.beatPeaks;
        out->halved = r.halved ? 1 : 0;
        out->phase_beats = r.phaseBeats;
        out->phase_moved = r.phaseShift != 0.0 ? 1 : 0;
        out->bpm = r.bpm;
        out->raw_bpm = r.rawBpm;
        out->first_downbeat_s = r.firstBeatSeconds;
        out->bar_share = r.barPhaseShare;
        out->on_grid = r.onGridShare;
        out->analysed_s = r.analysedSeconds;
        out->beat_parity = r.beatParity;
        out->grid_activation = r.gridActivation;
        out->bar_vote_margin = r.barVoteMargin;
        out->phase_offset_s = r.phaseOffset;
        out->phase_spread_s = r.phaseSpread;
        out->phase_shift_s = r.phaseShift;
        return (r.ok && r.steady) ? 1 : 0;
    } catch (...) {
        *out = PulseGridC2{};
        return 0;
    }
}

// ── ABI 3: grid sidecar v2 (contract 0.1 §8) ────────────────────────────────────────────────────────────
// Normalised JSON (§4.6 checked, §6 field order, compact, unknown fields kept) or NULL with *error set to the
// reason (error may be NULL). Free both with pulse_grid_free. File fields may be null (DKPRP's own copy).
char* pulse_grid_check(const char* json, char** error) {
    if (error) *error = nullptr;
    try {
        PulseGrid::File f;
        std::string why;
        if (!json || !PulseGrid::parse(json, f, &why)) {
            if (error) *error = dup(json ? why : "no JSON");
            return nullptr;
        }
        return dup(PulseGrid::write(f));
    } catch (...) {
        if (error) *error = dup("internal error");
        return nullptr;
    }
}

// t(i) in seconds for i < n into out; returns the beats written. out NULL or n 0: returns beat_count.
// -1 when the JSON is not a valid grid.
int pulse_grid_beat_times(const char* json, double* out, int n) {
    try {
        PulseGrid::File f;
        if (!json || !PulseGrid::parse(json, f, nullptr)) return -1;
        if (!out || n <= 0) return f.grid.beatCount;
        const int m = std::min(n, f.grid.beatCount);
        for (int i = 0; i < m; ++i) out[i] = PulseGrid::beatTime(f.grid, i);
        return m;
    } catch (...) { return -1; }
}

// CLAMP001's anchors (§4.5): n triples {source_frame, beat, hard (0 / 1)} into out; returns the anchors written.
// out NULL or n 0: returns how many there are. -1 when the JSON is not a valid grid.
int pulse_grid_warp_anchors(const char* json, double sample_rate, double* out, int n) {
    try {
        PulseGrid::File f;
        if (!json || !PulseGrid::parse(json, f, nullptr) || !(sample_rate > 0)) return -1;
        const auto a = PulseGrid::warpAnchors(f.grid, sample_rate);
        if (!out || n <= 0) return int(a.size());
        const int m = std::min(n, int(a.size()));
        for (int i = 0; i < m; ++i) {
            out[3 * i] = a[std::size_t(i)].sourceFrame;
            out[3 * i + 1] = a[std::size_t(i)].beat;
            out[3 * i + 2] = a[std::size_t(i)].hard ? 1.0 : 0.0;
        }
        return m;
    } catch (...) { return -1; }
}

// The file with the current grid pushed onto its history (§7.1; call before changing the grid). NULL when the
// JSON is not a valid grid or by / what are not one of the contract's words.
char* pulse_grid_push_history(const char* json, const char* by, const char* what) {
    try {
        PulseGrid::File f;
        if (!json || !by || !what || !PulseGrid::parse(json, f, nullptr) || !PulseGrid::pushHistory(f, by, what)) return nullptr;
        return dup(PulseGrid::write(f));
    } catch (...) { return nullptr; }
}

// The file with history[0] made current (§7.1). NULL when there is nothing to undo or the JSON is not valid.
char* pulse_grid_undo(const char* json) {
    try {
        PulseGrid::File f;
        if (!json || !PulseGrid::parse(json, f, nullptr) || !PulseGrid::undo(f)) return nullptr;
        return dup(PulseGrid::write(f));
    } catch (...) { return nullptr; }
}

// The one-press choices (0.1 §6 addition of 23 Nov 2026). Never applied automatically: call them on a user's press.
// The other tempo octave for the grid: 2 (x2), 0.5 (/2) or 0 (none); -1 = not a valid grid.
double pulse_grid_other_octave(const char* json) {
    try {
        PulseGrid::File f;
        if (!json || !PulseGrid::parse(json, f, nullptr)) return -1;
        return PulseGrid::otherOctave(f.grid);
    } catch (...) { return -1; }
}
// Taking the bar-line alternative (history entry, swap, gap negated). NULL: not a valid grid, no usable alternative,
// its gap is null, or `by` is not a history writer. Free with pulse_grid_free.
char* pulse_grid_take_downbeat_alt(const char* json, const char* by) {
    try {
        PulseGrid::File f;
        if (!json || !by || !PulseGrid::parse(json, f, nullptr) || !PulseGrid::takeDownbeatAlt(f, by)) return nullptr;
        return dup(PulseGrid::write(f));
    } catch (...) { return nullptr; }
}
// Any downbeat_beat edit, with the alternative's rules (PulseGrid::setDownbeat). NULL: invalid grid or value, or bad `by`.
char* pulse_grid_set_downbeat(const char* json, int downbeat_beat, const char* by) {
    try {
        PulseGrid::File f;
        if (!json || !by || !PulseGrid::parse(json, f, nullptr) || !PulseGrid::setDownbeat(f, downbeat_beat, by)) return nullptr;
        return dup(PulseGrid::write(f));
    } catch (...) { return nullptr; }
}

// The old reader's grid for a tempo-map grid (§8, D1: what to play with the warp off). Constant grids come back
// unchanged. NULL when no straight section holds >= 60 % of the beats (analyse the track as before).
char* pulse_grid_fallback(const char* json) {
    try {
        PulseGrid::File f, o;
        if (!json || !PulseGrid::parse(json, f, nullptr) || !PulseGrid::fallbackGrid(f.grid, o.grid)) return nullptr;
        o.hasPhrases = f.hasPhrases;
        o.phrases = f.phrases;
        o.phrasesSource = f.phrasesSource;
        return dup(PulseGrid::write(o));
    } catch (...) { return nullptr; }
}

// Pulse on the audio, then the v2 grid (task 1.1): a constant grid, or a tempo map for a drifting track. The
// result is a sidecar with file_path / file_size null, made_by / made_at unset (0 / null) and no history: the
// caller fills them. NULL when there is no steady grid. tempo_maps 0: constant grids only (as before 1.1).
char* pulse_grid_analyze(const float* interleaved, std::size_t frames, int channels, int rate,
                         const PulseOptionsC* options, int tempo_maps) {
    try {
        PulseBeat::Options opt;
        double snap = 0.02;
        if (options) {
            opt.threads = options->threads;
            opt.doubleTimeRule = options->double_time_rule != 0;
            opt.refinePhase = options->refine_phase != 0;
            opt.maxSeconds = options->max_seconds;
            snap = options->snap_bpm;
        }
        const PulseBeat::Result r = PulseBeat::analyze(interleaved, frames, channels, rate, snap, opt);
        PulseGrid::MapOptions mo;
        mo.tempoMaps = tempo_maps != 0 && !(opt.maxSeconds > 0);   // a map needs the whole track's beats
        mo.integerSnapBpm = snap;
        PulseGrid::File f;
        if (rate <= 0 || !PulseGrid::makeGrid(r, double(frames) / rate, f.grid, mo)) return nullptr;
        return dup(PulseGrid::write(f));
    } catch (...) { return nullptr; }
}

// MAP001 (task 1.2): the grid JSON with `phrases` from the phrase model and `phrases_source` "pulse" (whatever
// phrases it had are replaced). weights_path: the MAP weights file (map001.pmw). NULL: not a valid grid, the
// weights cannot be read, or the track has fewer than 2 bars. Free with pulse_grid_free. Not on an audio thread.
char* pulse_map_analyze(const char* grid_json, const float* interleaved, std::size_t frames, int channels, int rate,
                        const char* weights_path, int threads) {
    try {
        PulseGrid::File f;
        PulseMap::Model m;
        if (!grid_json || !weights_path || !PulseGrid::parse(grid_json, f, nullptr) || !PulseMap::load(weights_path, m)) return nullptr;
        std::vector<PulseGrid::Phrase> ph = PulseMap::phrasesFromAudio(m, interleaved, frames, channels, rate, f.grid, std::max(1, threads));
        if (ph.empty()) return nullptr;
        f.hasPhrases = true;
        f.phrases = std::move(ph);
        f.phrasesSource = "pulse";
        return dup(PulseGrid::write(f));
    } catch (...) { return nullptr; }
}

// The label a use site shows: the label if it is a known one, "other" if not, and "other" when confidence is
// known (not NaN) and below threshold (threshold < 0: PulseMap::kShowConfidence). The result is a constant: do
// NOT free it.
const char* pulse_map_shown_label(const char* label, double confidence, double threshold) {
    return PulseMap::shownLabel(label ? label : "", confidence, threshold < 0 ? PulseMap::kShowConfidence : threshold);
}

void pulse_grid_free(char* s) { std::free(s); }

}  // extern "C"
