// C ABI around PulseBeat::analyze, so Rust (DKPRP) can call it without C++ types crossing the boundary.
//
// ABI 2 (14 Nov 2026, Pulse PULSE001): pulse_analyze2 takes the options and returns every number Pulse measures,
// including the two that predict faults (grid_activation -> wrong tempo, bar_vote_margin -> wrong bar line) and
// the phase stage's result. pulse_analyze (ABI 1, DKPRP branch pulse-grid) is kept unchanged for old callers.
// Both return 1 when Pulse found a steady grid (>= 60 % of beat peaks on one tempo line), else 0.
#include "pulse_beat.h"
#include <cstddef>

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
int pulse_abi_version(void) { return 2; }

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

}  // extern "C"
