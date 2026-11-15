// Needle: the DECK001 stem separator (drums, bass, other, vocals). Model NEEDLE001.
//
// Self-contained C++17 (no libraries): the network (an interpreter of the op list in the .nwt weights file), the
// STFT (4096 / hop 1024, Hann), the deep-filter output stage and the inverse STFT, with the deck's chunking
// (128-frame chunks = 2.97 s, 8 frames of crossfade). The same files run in the firmware and in DKPRP, so a prepared
// stick and the deck make the same stems. See MANIFEST.md.
//
// Memory is bounded whatever the length of the audio (well under 100 MB for NEEDLE001): the STFT, the network and
// the inverse STFT stream through the track chunk by chunk. Only the caller's output buffers grow with the length.
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace needle {

struct Info {
    std::string model;          // "NEEDLE001"
    int sampleRate = 0;         // 44100: the audio must be at this rate
    int nFft = 0, hop = 0, bins = 0, frames = 0, overlap = 0, taps = 0;
    int sources = 0;            // 4: drums, bass, other, vocals (this order)
    int channels = 0;           // 2
    int inChannels = 0, rows = 0, outChannels = 0;
    std::size_t params = 0;
};

// One output stem = two planar channels; out[2 * s + c] for source s (0 drums, 1 bass, 2 other, 3 vocals), channel c.
constexpr int kOutputs = 8;

class Separator {
public:
    // From a .nwt file, or from its bytes in memory (copied). Throws std::runtime_error on a bad file.
    explicit Separator(const std::string& path);
    Separator(const void* data, std::size_t bytes);
    ~Separator();
    Separator(const Separator&) = delete;
    Separator& operator=(const Separator&) = delete;

    const Info& info() const;

    // Separates n samples of planar stereo at info().sampleRate. out: kOutputs arrays of n floats each, written
    // (not added to). The four stems add up to the input (within float rounding): "other" is the residual.
    // threads: 0 = hardware threads - 1 (at least 1). progress(fraction 0..1) is called after every chunk; return
    // false from it to cancel, and separate() returns false (the outputs are then incomplete).
    // A Separator is not re-entrant: use one per thread.
    bool separate(const float* left, const float* right, std::size_t n, float* const out[kOutputs], int threads = 0,
                  const std::function<bool(double)>& progress = nullptr);

    // The network alone, for tests: in (inChannels, bins, frames) -> out (outChannels, rows, frames), float32 planar.
    void runNetwork(const float* in, float* out, int threads = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace needle
