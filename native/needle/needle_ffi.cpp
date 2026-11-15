// C ABI around needle::Separator, so Rust (DKPRP) can call it without C++ types crossing the boundary.
// ABI 1 (15 Nov 2026, model NEEDLE001).
#include "needle.h"

#include <cstddef>
#include <cstring>
#include <exception>

extern "C" {

int needle_abi_version(void) { return 1; }

struct NeedleInfoC {
    char model[16];                 // "NEEDLE001", zero-terminated
    int sample_rate, n_fft, hop, bins, frames, overlap, taps, sources, channels;
    int reserved[3];
    double params;
};

static void put_error(char* err, std::size_t len, const char* msg) {
    if (!err || !len) return;
    std::strncpy(err, msg, len - 1);
    err[len - 1] = 0;
}

// Opens a model from the bytes of a .nwt file (copied; the caller may free them). Returns null on failure and puts
// the reason into err (if given). Close with needle_close.
void* needle_open_memory(const void* data, std::size_t bytes, char* err, std::size_t err_len) {
    try { return new needle::Separator(data, bytes); }
    catch (const std::exception& e) { put_error(err, err_len, e.what()); }
    catch (...) { put_error(err, err_len, "needle: unknown error"); }
    return nullptr;
}

void* needle_open_file(const char* path, char* err, std::size_t err_len) {
    try { return new needle::Separator(std::string(path)); }
    catch (const std::exception& e) { put_error(err, err_len, e.what()); }
    catch (...) { put_error(err, err_len, "needle: unknown error"); }
    return nullptr;
}

void needle_close(void* h) { delete static_cast<needle::Separator*>(h); }

int needle_info(void* h, NeedleInfoC* out) {
    if (!h || !out) return 0;
    const needle::Info& i = static_cast<needle::Separator*>(h)->info();
    std::memset(out, 0, sizeof(*out));
    std::strncpy(out->model, i.model.c_str(), sizeof(out->model) - 1);
    out->sample_rate = i.sampleRate; out->n_fft = i.nFft; out->hop = i.hop; out->bins = i.bins; out->frames = i.frames;
    out->overlap = i.overlap; out->taps = i.taps; out->sources = i.sources; out->channels = i.channels;
    out->params = double(i.params);
    return 1;
}

// Separates n samples of planar stereo at the model's rate (44100). out: 8 * n floats, planar in the order
// drums L, drums R, bass L, bass R, other L, other R, vocals L, vocals R (stem s channel c at out + (2 s + c) n).
// progress (may be null) gets the fraction done after every chunk; returning 0 from it cancels.
// Returns 1 when done, 0 when cancelled or on an error (message in err).
int needle_separate(void* h, const float* left, const float* right, std::size_t n, float* out, int threads,
                    int (*progress)(double fraction, void* user), void* user, char* err, std::size_t err_len) {
    if (!h || !left || !right || !out) { put_error(err, err_len, "needle: null argument"); return 0; }
    try {
        float* outs[needle::kOutputs];
        for (int o = 0; o < needle::kOutputs; ++o) outs[o] = out + std::size_t(o) * n;
        std::function<bool(double)> cb;
        if (progress) cb = [progress, user](double f) { return progress(f, user) != 0; };
        return static_cast<needle::Separator*>(h)->separate(left, right, n, outs, threads, cb) ? 1 : 0;
    } catch (const std::exception& e) { put_error(err, err_len, e.what()); }
    catch (...) { put_error(err, err_len, "needle: unknown error"); }
    return 0;
}

}  // extern "C"
