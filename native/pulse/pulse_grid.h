#pragma once
// PulseGrid: the grid sidecar v2 (contract 0.1 in DECK001_contracts_v2.md, agreed 16 Nov 2026) and the tempo-map
// fit (task 1.1). One implementation for both targets: compiled into the firmware, and into DKPRP through the C
// ABI in pulse_ffi.cpp (ABI 3). C++17, no libraries; the JSON reader / writer covers this schema only.
//
//   Grid maths (§4.2):   beatTime, beatAt, tempoAt, maxStretch, warpAnchors (CLAMP001's input, §4.5)
//   File (§3, §6, §7):   parse (with the §4.6 validity rules), write (compact, 64 KB cap), matchesPqtz (§5)
//   History (§7.1, 1.3): pushHistory, undo
//   Fit (§4.4, 1.1):     makeGrid: constant grid from PulseBeat's straight fit, or a tempo map when the straight
//                        fit fails and the map passes the limits in MapOptions (§9)
//   Fallback (§8, D1):   fallbackGrid: the old reader's constant grid for a tempo-map track (warp off)
//
// Nothing here runs on an audio thread: parse / write / makeGrid allocate. beatTime / beatAt / tempoAt do not.
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace PulseBeat { struct Result; }

namespace PulseGrid {

constexpr int kVersion = 2;                 // the layout this code writes and reads (min_reader <= 2 accepted)
constexpr std::size_t kMaxBytes = 65536;    // §3
constexpr std::size_t kMaxHistory = 16;     // §7.1

struct Segment { int beat = 0; double t = 0, bpm0 = 0, bpm1 = 0; };
struct Phrase  { int beat = 0, bars = 0; std::string label; double confidence = 0; };   // NaN = null (R2)
struct Confidence {                                                                    // NaN / -1 = null
    double tempoDoubt, barDoubt, fitRmsMs, maxStretch;
    // the bar-line alternative (0.1 §6 addition of 23 Nov 2026): the second-best downbeat_beat, beat 1's downbeat
    // evidence minus the alternative's (-1..1), and the [beat_count, beats_per_bar] it was made for
    int downbeatAlt = -1;
    double downbeatAltGap = std::numeric_limits<double>::quiet_NaN();
    int altForBeatCount = -1, altForBeatsPerBar = -1;
};
Confidence unknownConfidence();             // all NaN

struct Grid {                                // §6 without phrases and history
    std::string filePath;                    // empty + hasFile = false: null (off the stick, R1)
    bool hasFile = false;
    std::int64_t fileSize = 0;
    std::string source = "pulse", model, madeBy, kind = "constant", targetSetBy = "auto";   // model "" = null
    std::int64_t madeAt = 0;
    double targetBpm = 0;
    int beatsPerBar = 4, downbeatBeat = 0, beatCount = 0;
    std::vector<Segment> segments;
    Confidence confidence = unknownConfidence();
};
struct HistoryEntry { std::int64_t at = 0; std::string by, what; Grid grid; };   // grid = before the change
struct File {
    Grid grid;
    bool hasPhrases = false;                 // false: "phrases": null
    std::vector<Phrase> phrases;
    std::string phrasesSource;               // "" = null
    std::vector<HistoryEntry> history;       // newest first
    std::vector<std::pair<std::string, std::string>> extra;   // unknown top-level fields, raw JSON, kept on rewrite
};
struct Anchor { double sourceFrame, beat; bool hard; };   // = 0.3 dsw_anchor

// ── §4.2 maths ─────────────────────────────────────────────────────────────────────────────────────────────
double beatTime(const Grid&, double beat);          // seconds; constant extrapolation outside the segments
double beatAt(const Grid&, double seconds);         // inverse of beatTime
double tempoAt(const Grid&, double beat);           // bpm(x); stretch needed = targetBpm / tempoAt
double maxStretch(const Grid&);                     // max over beats 0..beatCount-1 of |bpm / target - 1|
std::vector<double> beatTimes(const Grid&);         // t(i), i = 0 .. beatCount-1
std::vector<Anchor> warpAnchors(const Grid&, double sampleRate);   // §4.5

// ── File ───────────────────────────────────────────────────────────────────────────────────────────────────
// false = ignore the sidecar (why says which rule). onStick: file_path / file_size required (§4.6, R1).
bool parse(const std::string& json, File&, std::string* why, bool onStick = false);
bool valid(const Grid&, std::string* why, bool onStick = false);   // §4.6 for one grid
std::string write(const File&);                     // compact, §6 order; drops oldest history above 64 KB

struct PqtzBeat { int beatNumber; int tempo100; std::uint32_t ms; };   // one PQTZ entry (1-4, BPM x 100, ms)
// §5 without the file_path / file_size check (the caller has the PDB): count, times (+-1 ms), beat numbers.
bool matchesPqtz(const Grid&, const std::vector<PqtzBeat>&, std::string* why);
std::vector<PqtzBeat> pqtz(const Grid&);            // what a writer puts in PQTZ for this grid (R3)

// ── §7.1 history (task 1.3) ────────────────────────────────────────────────────────────────────────────────
// Call before changing f.grid. by: pulse / dkprp / deck / user; what: analysed / reanalysed / nudge / bpm /
// downbeat / beats_per_bar / reset / imported. at = Unix seconds (0: now). Keeps at most 16 entries.
// Phrase labels (draft 3 + R7): parse / write keep any label as written (non-empty, at most 32 bytes); use this
// where the label is acted on: the label if it is one of intro, build, drop, breakdown, bridge, cooldown, outro,
// other; else "other".
const char* phraseLabel(const std::string& label);
bool pushHistory(File& f, const std::string& by, const std::string& what, std::int64_t at = 0);
bool undo(File& f);                                 // history[0].grid becomes current; false when none

// ── §8 / D1: the old reader's grid ─────────────────────────────────────────────────────────────────────────
// Constant grid through the longest straight run of the grid's PQTZ beats (every beat of the run within 2 ms
// of one line) when it holds >= 60 % of the beats; else ok = false (the deck analyses the track as today).
bool fallbackGrid(const Grid& in, Grid& out);

// ── §4.4 / task 1.1: making the grid ───────────────────────────────────────────────────────────────────────
struct MapOptions {
    double straightRmsMs = 15.0;   // straight fit good enough below this (and >= 60 % on the line): constant
    double fitRmsMs = 13.0;        // tempo map only below this residual (§9, set by 1.1)
    double minShare = 0.85;        // and with at least this share of its beat peaks within 35 ms (§9, 1.1)
    double maxStretch = 0.08;      // §9 (CLAMP001 §14)
    double tempoDoubt = 0.35;      // §9
    int minSegmentBeats = 32;      // §9
    double minDriftIfSteady = 0.01;   // a track with a steady straight grid keeps it unless the map really drifts
                                      // (max_stretch at least this): steady tracks don't change (rule 3)
    double constantBelow = 0.002;     // a map that stretches less than this is written as a constant grid
    double tempoTolerance = 0.003; // a straight tempo line within this share of the local tempo needs no knot
    double doubleTimeParity = 0.75;   // halve the map when every other beat is this much weaker (as fitGrid)
    double integerSnapBpm = 0.02;  // target BPM snapped to a whole BPM this close (as kPreferIntegerTempo)
    bool tempoMaps = true;         // false: constant grids only (as before 1.1)
};
struct MapReport {                 // what the fit measured (tests, the 1.1 tables)
    bool tried = false;            // a tempo map was fitted
    double straightRmsMs = 0, straightShare = 0;   // residual / share of the straight fit on the peaks
    double mapRmsMs = 0, mapShare = 0;             // the same for the tempo map
    double mapMaxStretch = 0, mapTempoDoubt = 1;
    int segments = 0, beats = 0;
    bool halved = false;
    double parity = 1;             // weaker / stronger half of the map's beats (the double-time rule's number)
    std::string why;               // why the map was not used ("" when it was)
    double barMargin = 0, barGap = 0, barPeak = 0;   // the bar-line evidence behind the grid's bar_doubt (BarEvidence)
};
// The grid for a track from PulseBeat's result (r.beatLogit / r.downLogit must be filled, as analyze() does).
// false: no steady grid (no sidecar). durationSeconds: the audio's length (beat_count stops there).
bool makeGrid(const PulseBeat::Result& r, double durationSeconds, Grid& out, const MapOptions& = MapOptions(),
              MapReport* report = nullptr);

// PULSE001's calibrated doubts (MANIFEST): tempo from grid_activation; bar line from BarEvidence.
double tempoDoubt(double gridActivation);
// Bar-line evidence on a finished grid. For each bar phase p (beat i is in phase (i - downbeat_beat) mod
// beats_per_bar; phase 0 = beat 1) the mean downbeat activation (0..1) at the grid's beats. gap = phase 0's mean
// minus the highest other phase's mean (-1..1; > 0 when beat 1 has the strongest downbeat evidence); peak = the
// highest phase mean (0..1). margin = the bar vote margin of the fit (0..1), as before.
// altPhase: the best other phase, 1 .. beats_per_bar - 1 beats after beat 1 (-1: none); gap = beat 1's mean minus its mean
struct BarEvidence { double margin = 0, gap = 0, peak = 0; int altPhase = -1; };
BarEvidence barEvidence(const Grid& g, const std::vector<float>& downLogit, double barVoteMargin);
// bar_doubt as written since 23 Nov 2026: a number from 0 to 1 that ranks how likely the bar line is wrong; see the
// MANIFEST for what it means as a probability on which music.
double barDoubt(const BarEvidence& e);
double barDoubtV1(double barVoteMargin);   // bar_doubt as written before 23 Nov 2026 (old sidecars; comparisons)

// ── the two one-press choices (0.1 §6 addition of 23 Nov 2026): explicit user edits, never automatic ──────────
// The other tempo octave: 2 (x2) when target_bpm x 2 <= 200 and target_bpm < 110; else 0.5 (/2) when target_bpm / 2
// >= 60; else 0 (none). Applying it is the caller's "bpm" edit (pushHistory first); that edit voids the alternative.
double otherOctave(const Grid& g);
// The bar-line alternative, when usable: set, valid, made for this grid's beat_count / beats_per_bar.
bool hasDownbeatAlt(const Grid& g);
// Taking the alternative: pushHistory(by, "downbeat"), then swap downbeat_beat and downbeat_alt and negate the gap,
// so a second call swaps back. Refused (false, nothing changed) when there is no usable alternative or its gap is
// null (after a hand-made step the alternative is a passed-through phase, not evidence).
bool takeDownbeatAlt(File& f, const std::string& by = "user", std::int64_t at = 0);
// Any downbeat_beat edit: pushHistory(by, "downbeat"), then: landing on the alternative with the gap known = taking
// it; landing there with the gap null nulls the three keys; any other value keeps downbeat_alt and nulls the gap.
// false (nothing changed) for a value outside 0 .. beats_per_bar - 1 or a bad `by`.
bool setDownbeat(File& f, int downbeatBeat, const std::string& by = "user", std::int64_t at = 0);

}  // namespace PulseGrid
