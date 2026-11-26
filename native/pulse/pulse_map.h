#pragma once
// MAP001: phrase labels (intro, build, drop, breakdown, bridge, cooldown, outro, other) for a track with a grid.
// PULSE001's phrase model (task 1.2), one implementation for both targets: compiled into the firmware, and into
// DKPRP through the C ABI in pulse_ffi.cpp (pulse_map_analyze). C++17, no libraries.
//
//   log-mel (PulseBeat::logMel: 128 bands, 50 frames/s) + grid (PulseGrid::Grid)
//   -> per bar: 4 equal slices x 24 pooled mel bands (track mean removed) + the bar's position in the track
//   -> small 1-D conv net over the bars -> label per bar -> runs shorter than 4 bars join a neighbour
//   -> PulseGrid::Phrase list in contract 0.1's format (beat, bars, label, confidence)
//
// THREADS: everything here allocates, and load() reads a file. Call it on the track-analysis thread only, never
// on an audio callback. A Model is read-only after load(), so one Model may be shared by analysis threads.
//
// The weights come from a file (map001_export.py writes it), so a later model with the same architecture is a
// file swap: no rebuild. The file carries the labels, the feature normalisation and the model's name.
#include "pulse_grid.h"

#include <cstddef>
#include <string>
#include <vector>

namespace PulseMap {

constexpr int kBands = 24;                  // pooled mel bands
constexpr int kSlices = 4;                  // equal time slices per bar
constexpr int kFeatures = kBands * kSlices + 1;
constexpr int kMinPhraseBars = 4;           // shorter runs join a neighbour
constexpr double kShowConfidence = 0.5;     // shownLabel's default; picked on MAP001's check tracks (MANIFEST)

struct Model {
    std::string name;                       // "MAP001"
    std::vector<std::string> labels;        // index -> contract label
    int width = 0;
    std::vector<int> dilations;             // one k=3 residual conv layer each
    std::vector<float> mean, scale;         // kFeatures each; x -> (x - mean) / scale
    std::vector<float> inW, inB;            // [width][kFeatures], [width]
    std::vector<std::vector<float>> convW, convB;   // per layer [width][width][3], [width]
    std::vector<float> outW, outB;          // [labels][width], [labels]
    bool ok() const { return width > 0; }
};

// false + why: not a MAP weights file, or cut off. File I/O: not on the audio thread.
bool load(const std::string& path, Model& out, std::string* why = nullptr);
bool loadMemory(const unsigned char* data, std::size_t size, Model& out, std::string* why = nullptr);

struct Bars {                               // what the model saw (tests, diagnostics)
    int firstBeat = 0, beatsPerBar = 4, count = 0;   // bar k starts on grid beat firstBeat + k * beatsPerBar
    std::vector<int> label;                 // per bar, after smoothing: index into Model::labels
    std::vector<float> prob;                // [count][labels], the network's probabilities
};

// mel: [128][frames] row-major, as PulseBeat::logMel returns it. Bars run from the grid's first beat 1 to its last.
// Returns the phrases (sorted by beat, covering every bar; empty when the track has fewer than 2 bars or the
// model is not loaded). confidence = the mean probability of the phrase's label over its bars.
std::vector<PulseGrid::Phrase> phrases(const Model&, const float* mel, int frames, const PulseGrid::Grid& grid,
                                       Bars* bars = nullptr);

// The same from audio (interleaved float; channels 1 or 2): resample + log-mel (PulseBeat's front end) + phrases().
// Costs one more log-mel pass than the beat analysis already did; see the MANIFEST for the measured time.
std::vector<PulseGrid::Phrase> phrasesFromAudio(const Model&, const float* pcm, std::size_t frames, int channels,
                                                int sampleRate, const PulseGrid::Grid& grid, int threads = 1,
                                                Bars* bars = nullptr);

// What a use site shows for a phrase: PulseGrid::phraseLabel(label), or "other" when the confidence is known
// (not NaN / null) and below the threshold. The file keeps the model's label and confidence as they are.
const char* shownLabel(const std::string& label, double confidence, double threshold = kShowConfidence);

}  // namespace PulseMap
