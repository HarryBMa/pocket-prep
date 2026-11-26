// Needle vocal activity: see needle_vad.h. The detector's numbers are in needle_vad_params.h (written by the
// training script tools/vad_train.py, one set per stems model).
#include "needle_vad.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace needle {
namespace {

struct VadParams {
    const char* model;                        // stems model
    const char* method;                       // 0.2 `method`: changes whenever a number below changes
    float mean[kVadInputs], scale[kVadInputs], weight[kVadInputs], bias;   // p = sigmoid(bias + sum w (x - mean) / scale)
    float on, off;                            // a region starts at p >= on and ends at p < off
    int bridgeMs, minMs;                      // gaps shorter than bridgeMs are closed, then regions shorter than minMs dropped
};

#include "needle_vad_params.h"

constexpr int kWin = 2048;                    // analysis window: the frame's hop and half a hop on each side
constexpr double kRate = 44100.0;
constexpr float kAudibleDb = -60.f;           // mix below this (against the track's loud level) is not "audible time"
constexpr int kShort = 10, kLong = 43;        // running means over +-10 frames (0.23 s) and +-43 frames (1 s)

// In-place radix-2 FFT of kWin points.
void fft(std::vector<float>& re, std::vector<float>& im, const std::vector<float>& cs, const std::vector<float>& sn) {
    const int n = kWin;
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len / 2, step = n / len;
        for (int i = 0; i < n; i += len)
            for (int j = 0; j < half; ++j) {
                const float wr = cs[j * step], wi = -sn[j * step];
                const float tr = re[i + j + half] * wr - im[i + j + half] * wi, ti = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j + half] = re[i + j] - tr; im[i + j + half] = im[i + j] - ti;
                re[i + j] += tr; im[i + j] += ti;
            }
    }
}

float db(double num, double den) { return float(10.0 * std::log10((num + 1e-20) / (den + 1e-20))); }
float clampf(float v, float lo, float hi) { return std::min(hi, std::max(lo, v)); }
int frameMs(std::size_t frame) { return int(std::lround(double(frame) * kVadHop * 1000.0 / kRate)); }

// Mean of column `col` over the frames within +-half of each frame (fewer at the ends).
void runningMean(const std::vector<float>& f, std::size_t frames, int col, int half, std::vector<float>& out) {
    std::vector<double> sum(frames + 1, 0.0);
    for (std::size_t k = 0; k < frames; ++k) sum[k + 1] = sum[k] + f[k * kVadBase + col];
    out.resize(frames);
    for (std::size_t k = 0; k < frames; ++k) {
        const std::size_t a = k >= std::size_t(half) ? k - half : 0, b = std::min(frames, k + half + 1);
        out[k] = float((sum[b] - sum[a]) / double(b - a));
    }
}

}  // namespace

std::vector<float> vocalFeatures(const float* stemL, const float* stemR, const float* mixL, const float* mixR, std::size_t n, std::size_t step) {
    const std::size_t frames = (n + kVadHop - 1) / kVadHop;
    std::vector<float> f(frames * kVadBase, 0.f);
    if (frames == 0) return f;
    std::vector<float> window(kWin), cs(kWin / 2), sn(kWin / 2), re(kWin), im(kWin);
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < kWin; ++i) window[i] = float(0.5 - 0.5 * std::cos(2.0 * pi * i / kWin));
    for (int i = 0; i < kWin / 2; ++i) { cs[i] = float(std::cos(2.0 * pi * i / kWin)); sn[i] = float(std::sin(2.0 * pi * i / kWin)); }
    const int b200 = int(200.0 * kWin / kRate + 0.5), b300 = int(300.0 * kWin / kRate + 0.5);
    const int b3400 = int(3400.0 * kWin / kRate + 0.5), b4000 = int(4000.0 * kWin / kRate + 0.5);
    std::vector<double> stemE(frames), mixE(frames);
    for (std::size_t k = 0; k < frames; ++k) {
        const long long s0 = (long long)(k * kVadHop) - kVadHop / 2;
        double es = 0, em = 0;
        for (int i = 0; i < kWin; ++i) {
            const long long p = s0 + i;
            float sl = 0, sr = 0, ml = 0, mr = 0;
            if (p >= 0 && p < (long long)n) { sl = stemL[p * step]; sr = stemR[p * step]; ml = mixL[p * step]; mr = mixR[p * step]; }
            es += double(sl) * sl + double(sr) * sr; em += double(ml) * ml + double(mr) * mr;
            re[i] = 0.5f * (sl + sr) * window[i]; im[i] = 0.f;      // the spectrum of the stem's mid signal
        }
        stemE[k] = es / (2.0 * kWin); mixE[k] = em / (2.0 * kWin);
        fft(re, im, cs, sn);
        double total = 0, mid = 0, logSum = 0, lin = 0;
        for (int b = 1; b < kWin / 2; ++b) {
            const double pw = double(re[b]) * re[b] + double(im[b]) * im[b];
            total += pw;
            if (b >= b200 && b < b4000) mid += pw;
            if (b >= b300 && b < b3400) { logSum += std::log(pw + 1e-20); lin += pw; }
        }
        const int nb = b3400 - b300;
        f[k * kVadBase + 2] = clampf(db(mid, total), -40.f, 0.f);
        f[k * kVadBase + 3] = total > 1e-14 ? clampf(float(10.0 / std::log(10.0) * (logSum / nb - std::log(lin / nb + 1e-20))), -60.f, 0.f) : 0.f;
    }
    // The track's loud level: the 95th percentile of the mix's frame energies.
    std::vector<double> sorted(mixE);
    const std::size_t at = std::min(frames - 1, std::size_t(0.95 * double(frames)));
    std::nth_element(sorted.begin(), sorted.begin() + at, sorted.end());
    const double ref = std::max(sorted[at], 1e-12);
    for (std::size_t k = 0; k < frames; ++k) {
        f[k * kVadBase + 0] = stemE[k] > 1e-12 ? clampf(db(stemE[k], mixE[k]), -80.f, 10.f) : -80.f;
        f[k * kVadBase + 1] = clampf(db(stemE[k], ref), -100.f, 20.f);
        f[k * kVadBase + 4] = clampf(db(mixE[k], ref), -100.f, 20.f);
    }
    return f;
}

std::vector<VocalRegion> vocalEntries(const std::vector<VocalRegion>& regions, int gapMs) {
    std::vector<VocalRegion> out;
    double sung = 0;                                              // sung time inside the entry being built
    for (const VocalRegion& r : regions) {
        const double len = std::max(1, r.outMs - r.inMs);
        if (!out.empty() && r.inMs - out.back().outMs < gapMs) {
            out.back().confidence = float((out.back().confidence * sung + r.confidence * len) / (sung + len));
            out.back().outMs = std::max(out.back().outMs, r.outMs);
            sung += len;
        } else { out.push_back(r); sung = len; }
    }
    return out;
}

float sungFraction(const std::vector<VocalRegion>& regions, int startMs, int endMs) {
    if (endMs <= startMs) return 0.f;
    long long sung = 0;
    for (const VocalRegion& r : regions) sung += std::max(0, std::min(endMs, r.outMs) - std::max(startMs, r.inMs));
    return float(double(sung) / double(endMs - startMs));
}

const char* vocalTag(float fraction) { return fraction < kTagInstrumentalBelow ? "instrumental" : fraction < kTagSparseBelow ? "sparse" : "vocal"; }

VocalActivity vocalActivity(const float* stemL, const float* stemR, const float* mixL, const float* mixR, std::size_t n,
                            const std::string& stemsModel) {
    return vocalActivity(vocalFeatures(stemL, stemR, mixL, mixR, n), n, stemsModel);
}

VocalActivity vocalActivity(const std::vector<float>& f, std::size_t n, const std::string& stemsModel) {
    const VadParams* prm = nullptr;
    const std::string& key = stemsModel;                          // a row per stems model (roformer has its own since 21 Nov 2026)
    for (const VadParams& q : kVadParams) if (key == q.model) prm = &q;
    if (!prm) throw std::invalid_argument("needle: no vocal-activity numbers for stems model " + stemsModel);
    VocalActivity out;
    out.stemsModel = stemsModel; out.method = prm->method;
    const std::size_t frames = f.size() / kVadBase;
    if (frames != (n + kVadHop - 1) / kVadHop) throw std::invalid_argument("needle: features do not match the length");
    const int durationMs = int(std::lround(double(n) * 1000.0 / kRate));
    std::vector<float> m[4];
    runningMean(f, frames, 0, kShort, m[0]); runningMean(f, frames, 1, kShort, m[1]);
    runningMean(f, frames, 0, kLong, m[2]); runningMean(f, frames, 1, kLong, m[3]);
    out.p.resize(frames);
    for (std::size_t k = 0; k < frames; ++k) {
        float x[kVadInputs];
        for (int i = 0; i < kVadBase; ++i) x[i] = f[k * kVadBase + i];
        for (int i = 0; i < 4; ++i) x[kVadBase + i] = m[i][k];
        double z = prm->bias;
        for (int i = 0; i < kVadInputs; ++i) z += double(prm->weight[i]) * (x[i] - prm->mean[i]) / prm->scale[i];
        out.p[k] = float(1.0 / (1.0 + std::exp(-z)));
    }
    // Regions: hysteresis, then close short gaps, then drop short regions (frames [a, b)).
    std::vector<std::pair<std::size_t, std::size_t>> runs;
    bool open = false;
    std::size_t start = 0;
    for (std::size_t k = 0; k < frames; ++k) {
        if (!open && out.p[k] >= prm->on) { open = true; start = k; }
        else if (open && out.p[k] < prm->off) { open = false; runs.emplace_back(start, k); }
    }
    if (open) runs.emplace_back(start, frames);
    std::vector<std::pair<std::size_t, std::size_t>> merged;
    for (const auto& r : runs) {
        if (!merged.empty() && frameMs(r.first) - frameMs(merged.back().second) < prm->bridgeMs) merged.back().second = r.second;
        else merged.push_back(r);
    }
    long long sungMs = 0;
    for (const auto& r : merged) {
        VocalRegion v;
        v.inMs = frameMs(r.first); v.outMs = std::min(durationMs, frameMs(r.second));
        if (v.outMs - v.inMs < prm->minMs) continue;
        double sum = 0;
        for (std::size_t k = r.first; k < r.second; ++k) sum += out.p[k];
        v.confidence = float(sum / double(r.second - r.first));          // N5: the mean p over the region
        out.regions.push_back(v);
        sungMs += v.outMs - v.inMs;
    }
    // Audible time: frames whose mix is not silence.
    std::size_t audible = 0;
    for (std::size_t k = 0; k < frames; ++k) audible += f[k * kVadBase + 4] > kAudibleDb;
    const double audibleMs = double(audible) * kVadHop * 1000.0 / kRate;
    out.sungFraction = audibleMs > 0 ? float(std::min(1.0, double(sungMs) / audibleMs)) : 0.f;
    out.tag = vocalTag(out.sungFraction);
    // activity (N1): per 100 ms from 0 ms, the largest p of the frames that reach into the step.
    const std::size_t steps = std::size_t((durationMs + 99) / 100);
    out.activity.assign(steps, 0);
    for (std::size_t k = 0; k < frames; ++k) {
        const double t0 = double(k) * kVadHop * 1000.0 / kRate, t1 = double(k + 1) * kVadHop * 1000.0 / kRate;
        const std::uint8_t v = std::uint8_t(std::lround(255.0 * out.p[k]));
        for (std::size_t s = std::size_t(t0 / 100.0); s < steps && double(s) * 100.0 < t1; ++s) out.activity[s] = std::max(out.activity[s], v);
    }
    return out;
}

}  // namespace needle
