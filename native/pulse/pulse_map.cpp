// MAP001 runtime: see pulse_map.h. Mirrors tools/needle/map001_ref.py + map001_prep.py step for step.
#include "pulse_map.h"

#include "pulse_beat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>

namespace PulseMap {
namespace {

struct Reader {
    const unsigned char* p;
    std::size_t n, at = 0;
    bool bad = false;
    bool take(void* out, std::size_t k) {
        if (bad || k > n - at) return bad = true, false;
        std::memcpy(out, p + at, k);
        at += k;
        return true;
    }
    std::uint32_t u32() { std::uint32_t v = 0; take(&v, 4); return v; }     // little-endian hosts only (Pi, PC, Mac)
    float f32() { float v = 0; take(&v, 4); return v; }
    std::string str(std::size_t max) {
        const std::uint32_t k = u32();
        if (bad || k > max || k > n - at) return bad = true, std::string();
        std::string s(reinterpret_cast<const char*>(p + at), k);
        at += k;
        return s;
    }
    bool floats(std::vector<float>& v, std::size_t k) {
        if (bad || k > (n - at) / 4) return bad = true, false;
        v.resize(k);
        return take(v.data(), k * 4);
    }
};

bool fail(std::string* why, const char* w) {
    if (why) *why = w;
    return false;
}

// numpy's round(): half to even. Not std::nearbyint, whose rounding mode -ffast-math builds may assume.
long roundEven(double x) {
    const double f = std::floor(x), d = x - f;
    if (d > 0.5) return long(f) + 1;
    if (d < 0.5) return long(f);
    return (long(f) % 2 == 0) ? long(f) : long(f) + 1;
}

}  // namespace

bool loadMemory(const unsigned char* data, std::size_t size, Model& out, std::string* why) {
    Model m;
    Reader r{data, size};
    char magic[4] = {};
    if (!r.take(magic, 4) || std::memcmp(magic, "PMAP", 4) != 0) return fail(why, "not a MAP weights file");
    if (r.u32() != 1) return fail(why, "unknown MAP weights version");
    const std::uint32_t nf = r.u32(), nc = r.u32(), w = r.u32(), nl = r.u32();
    if (r.bad || nf != std::uint32_t(kFeatures) || nc < 2 || nc > 64 || w < 1 || w > 1024 || nl < 1 || nl > 32)
        return fail(why, "MAP weights: sizes do not fit this code");
    for (std::uint32_t i = 0; i < nl; ++i) {
        const std::uint32_t d = r.u32();
        if (r.bad || d < 1 || d > 4096) return fail(why, "MAP weights: bad dilation");
        m.dilations.push_back(int(d));
    }
    m.name = r.str(64);
    for (std::uint32_t i = 0; i < nc; ++i) m.labels.push_back(r.str(32));
    r.floats(m.mean, nf);
    r.floats(m.scale, nf);
    r.floats(m.inW, std::size_t(w) * nf);
    r.floats(m.inB, w);
    m.convW.resize(nl);
    m.convB.resize(nl);
    for (std::uint32_t i = 0; i < nl; ++i) {
        r.floats(m.convW[i], std::size_t(w) * w * 3);
        r.floats(m.convB[i], w);
    }
    r.floats(m.outW, std::size_t(nc) * w);
    r.floats(m.outB, nc);
    if (r.bad || r.at != size) return fail(why, "MAP weights: cut off or too long");
    for (const std::string& l : m.labels)
        if (l.empty()) return fail(why, "MAP weights: empty label");
    for (float s : m.scale)
        if (!(s > 0)) return fail(why, "MAP weights: bad scale");
    m.width = int(w);
    out = std::move(m);
    return true;
}

bool load(const std::string& path, Model& out, std::string* why) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail(why, "cannot open the MAP weights file");
    const std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    return loadMemory(reinterpret_cast<const unsigned char*>(b.data()), b.size(), out, why);
}

std::vector<PulseGrid::Phrase> phrases(const Model& m, const float* mel, int frames, const PulseGrid::Grid& grid, Bars* info) {
    std::vector<PulseGrid::Phrase> out;
    if (info) *info = Bars();
    const int bpb = grid.beatsPerBar, first = grid.downbeatBeat;
    if (!m.ok() || !mel || frames < 1 || bpb < 1 || first < 0 || grid.beatCount < 2 || grid.segments.empty()) return out;
    const int downbeats = first <= grid.beatCount - 1 ? (grid.beatCount - 1 - first) / bpb + 1 : 0;
    const int K = downbeats - 1;                                            // bars = spans between downbeats
    if (K < 2) return out;
    const int nc = int(m.labels.size()), W = m.width, n = frames;

    // pooled mel bands, track mean removed; prefix sums over time for the slice means
    std::vector<std::vector<double>> cum(kBands, std::vector<double>(std::size_t(n) + 1, 0.0));
    std::vector<float> row(n);
    for (int b = 0; b < kBands; ++b) {
        const int e0 = int(double(PulseBeat::kMels) * b / kBands), e1 = int(double(PulseBeat::kMels) * (b + 1) / kBands);
        double total = 0;
        for (int t = 0; t < n; ++t) {
            float s = 0;
            for (int j = e0; j < e1; ++j) s += mel[std::size_t(j) * n + t];
            row[t] = s / float(e1 - e0);
            total += row[t];
        }
        const float mean = float(total / n);
        for (int t = 0; t < n; ++t) cum[b][t + 1] = cum[b][t] + double(row[t] - mean);
    }

    // features [K][kFeatures], normalised
    std::vector<float> x(std::size_t(K) * kFeatures, 0.f);
    for (int k = 0; k < K; ++k) {
        const double a = PulseGrid::beatTime(grid, first + k * bpb), b = PulseGrid::beatTime(grid, first + (k + 1) * bpb);
        long e[kSlices + 1];
        const double step = (b - a) / kSlices;
        for (int s = 0; s <= kSlices; ++s)
            e[s] = std::min(long(n), std::max(0L, roundEven((s == kSlices ? b : a + s * step) * PulseBeat::kFps)));
        float* f = &x[std::size_t(k) * kFeatures];
        if (e[kSlices] - e[0] >= 8)
            for (int s = 0; s < kSlices; ++s) {
                const long lo = e[s], hi = std::min(long(n), std::max(e[s + 1], e[s] + 1));
                if (hi <= lo) continue;                                      // past the audio's end: zeros
                for (int bnd = 0; bnd < kBands; ++bnd) f[s * kBands + bnd] = float((cum[bnd][hi] - cum[bnd][lo]) / double(hi - lo));
            }
        f[kFeatures - 1] = float(k) / float(std::max(K - 1, 1));
        for (int j = 0; j < kFeatures; ++j) f[j] = (f[j] - m.mean[j]) / m.scale[j];
    }

    // network: h = relu(in(x)); h += relu(conv_d(h)) per layer; logits = out(h). Layout [channel][bar].
    std::vector<float> h(std::size_t(W) * K), y(std::size_t(W) * K);
    for (int o = 0; o < W; ++o) {
        const float* w = &m.inW[std::size_t(o) * kFeatures];
        for (int k = 0; k < K; ++k) {
            float s = m.inB[o];
            const float* f = &x[std::size_t(k) * kFeatures];
            for (int j = 0; j < kFeatures; ++j) s += w[j] * f[j];
            h[std::size_t(o) * K + k] = s > 0 ? s : 0;
        }
    }
    for (std::size_t l = 0; l < m.dilations.size(); ++l) {
        const int d = m.dilations[l];
        const std::vector<float>& cw = m.convW[l];
        for (int o = 0; o < W; ++o) {
            float* yo = &y[std::size_t(o) * K];
            std::fill(yo, yo + K, m.convB[l][o]);
            for (int i = 0; i < W; ++i) {
                const float* hi = &h[std::size_t(i) * K];
                const float* w3 = &cw[(std::size_t(o) * W + i) * 3];
                for (int tap = 0; tap < 3; ++tap) {
                    const int sh = (tap - 1) * d;                            // zero padding outside 0..K-1
                    const int k0 = std::max(0, -sh), k1 = std::min(K, K - sh);
                    const float wv = w3[tap];
                    for (int k = k0; k < k1; ++k) yo[k] += wv * hi[k + sh];
                }
            }
        }
        for (std::size_t j = 0; j < h.size(); ++j) h[j] += y[j] > 0 ? y[j] : 0;
    }
    std::vector<float> prob(std::size_t(K) * nc);
    std::vector<int> lab(K);
    for (int k = 0; k < K; ++k) {
        float* p = &prob[std::size_t(k) * nc];
        float mx = -1e30f;
        for (int c = 0; c < nc; ++c) {
            float s = m.outB[c];
            const float* w = &m.outW[std::size_t(c) * W];
            for (int i = 0; i < W; ++i) s += w[i] * h[std::size_t(i) * K + k];
            p[c] = s;
            if (s > mx) mx = s, lab[k] = c;                                 // the first maximum, as numpy's argmax
        }
        double sum = 0;
        for (int c = 0; c < nc; ++c) sum += std::exp(double(p[c] - mx));
        for (int c = 0; c < nc; ++c) p[c] = float(std::exp(double(p[c] - mx)) / sum);
    }

    // runs shorter than kMinPhraseBars join the bar before them (the first run: the bar after); three passes
    for (int pass = 0; pass < 3; ++pass)
        for (int i = 0; i < K;) {
            int j = i;
            while (j < K && lab[j] == lab[i]) ++j;
            if (j - i < kMinPhraseBars && (i > 0 || j < K)) std::fill(lab.begin() + i, lab.begin() + j, i > 0 ? lab[i - 1] : lab[j]);
            i = j;
        }
    for (int i = 0; i < K;) {
        int j = i;
        double c = 0;
        while (j < K && lab[j] == lab[i]) c += prob[std::size_t(j) * nc + lab[i]], ++j;
        out.push_back({first + i * bpb, j - i, m.labels[lab[i]], c / (j - i)});
        i = j;
    }
    if (info) {
        info->firstBeat = first;
        info->beatsPerBar = bpb;
        info->count = K;
        info->label = std::move(lab);
        info->prob = std::move(prob);
    }
    return out;
}

std::vector<PulseGrid::Phrase> phrasesFromAudio(const Model& m, const float* pcm, std::size_t frames, int channels,
                                                int sampleRate, const PulseGrid::Grid& grid, int threads, Bars* info) {
    if (info) *info = Bars();
    if (!m.ok() || !pcm || frames == 0 || channels < 1 || sampleRate <= 0) return {};
    std::vector<float> mono(frames);
    for (std::size_t i = 0; i < frames; ++i) {
        float s = 0;
        for (int c = 0; c < channels; ++c) s += pcm[i * channels + c];
        mono[i] = s / float(channels);
    }
    if (sampleRate != PulseBeat::kSampleRate) mono = PulseBeat::resampleTo22050(mono, sampleRate, threads);
    int melFrames = 0;
    const std::vector<float> mel = PulseBeat::logMel(mono, melFrames, threads);
    return phrases(m, mel.data(), melFrames, grid, info);
}

const char* shownLabel(const std::string& label, double confidence, double threshold) {
    std::uint64_t bits;                                                     // NaN by bits (-ffast-math), as pulse_grid
    std::memcpy(&bits, &confidence, 8);
    const bool nan = (bits & 0x7ff0000000000000ull) == 0x7ff0000000000000ull && (bits & 0x000fffffffffffffull) != 0;
    if (!nan && confidence < threshold) return "other";
    return PulseGrid::phraseLabel(label);
}

}  // namespace PulseMap
