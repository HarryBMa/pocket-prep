// Needle vocal activity (task 1.5, contract 0.2 section 4): where the voice is, from a vocal stem and its mix.
// Works on the stems of any engine (the thresholds differ per stems model). Plain C++17, no libraries; offline
// (it allocates and makes two passes over the track), never for the audio thread.
//
// Everything is measured relative to the track itself (stem against mix, mix against the track's own loud level),
// so the result does not change with the track's loudness or the stem's gain (0.2 N1).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace needle {

constexpr int kVadHop = 1024;                 // samples per frame at 44.1 kHz (23.2 ms): the engine's frame rate
constexpr int kVadBase = 5;                   // features measured per frame
constexpr int kVadInputs = 9;                 // inputs of the detector: the five and four running means

// The per-frame measurements, frames x kVadBase, all in dB:
//   0  stem energy / mix energy in the frame
//   1  stem energy / the track's loud level (95th percentile of the mix's frame energies)
//   2  share of the stem's energy between 200 and 4000 Hz
//   3  spectral flatness of the stem between 300 and 3400 Hz (voice is peaky, leaked hats and noise are flat)
//   4  mix energy / the track's loud level
// Frame k stands for the samples [k * kVadHop, (k + 1) * kVadHop); there are ceil(n / kVadHop) frames.
// step: distance between a channel's samples (1 = one array per channel; 2 = interleaved stereo, with stemR = stemL + 1).
std::vector<float> vocalFeatures(const float* stemL, const float* stemR, const float* mixL, const float* mixR, std::size_t n,
                                 std::size_t step = 1);

struct VocalRegion { int inMs = 0, outMs = 0; float confidence = 0; };     // 0.2 `regions` (N5)

struct VocalActivity {
    std::string stemsModel, method;           // 0.2 `stems_model`, `method`
    std::vector<float> p;                     // voice probability per frame (kVadHop)
    std::vector<std::uint8_t> activity;       // 0.2 `activity`: round(255 p) per 100 ms from 0 ms (N1)
    std::vector<VocalRegion> regions;
    float sungFraction = 0;                   // 0.2 `sung_fraction`: time in regions / duration
    const char* tag = "instrumental";         // 0.2 `tag`
};

// stemsModel: "NEEDLE001", "htdemucs" or "roformer" (DKPRP's BS-RoFormer SW; measured 21 Nov 2026). Throws
// std::invalid_argument for a model it has no numbers for.
VocalActivity vocalActivity(const float* stemL, const float* stemR, const float* mixL, const float* mixR, std::size_t n,
                            const std::string& stemsModel);
// The same from features already measured (vocalFeatures of n samples).
VocalActivity vocalActivity(const std::vector<float>& features, std::size_t n, const std::string& stemsModel);

// "Vocals start after a gap" (Harry, 20 Nov 2026): regions closer than gapMs joined into one. The inMs of what is
// left are the vocal entries after a gap, the outMs the ends before one; confidence is the time-weighted mean.
// gapMs is the caller's (auto-cue rule): two bars of the track's tempo is the length the stage was tuned for.
std::vector<VocalRegion> vocalEntries(const std::vector<VocalRegion>& regions, int gapMs);

// Share of [startMs, endMs) that lies in regions, and the tag for a share: for 0.2 `sections`.
float sungFraction(const std::vector<VocalRegion>& regions, int startMs, int endMs);
const char* vocalTag(float sungFraction);

}  // namespace needle
