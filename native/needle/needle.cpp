// Needle stem separator: see needle.h. The reference is tools/needle in the Needle repo (needle.py, needle2.py,
// chunked.py; export_needle_c.py writes the .nwt file and the fixtures this code is tested against).
#include "needle.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace needle {
namespace {

constexpr double kPi = 3.14159265358979323846;

// ── Small helpers ────────────────────────────────────────────────────────────

float halfToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {                                                      // subnormal: normalise
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            bits = sign | (exp << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    void need(std::size_t n) const { if (std::size_t(end - p) < n) throw std::runtime_error("needle: weights file is truncated"); }
    uint32_t u32() { need(4); uint32_t v = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; p += 4; return v; }
    void f16(std::vector<float>& out, std::size_t n) { need(2 * n); out.resize(n); for (std::size_t i = 0; i < n; ++i) out[i] = halfToFloat(uint16_t(p[2 * i] | p[2 * i + 1] << 8)); p += 2 * n; }
    void f32(std::vector<float>& out, std::size_t n) { need(4 * n); out.resize(n); std::memcpy(out.data(), p, 4 * n); p += 4 * n; }
};

int resolveThreads(int threads) {
    if (threads > 0) return threads;
    int hw = int(std::thread::hardware_concurrency());
    return std::max(1, hw - 1);
}

// Runs fn(i) for i in [0, n) on up to `threads` threads (the calling thread is one of them).
template <class Fn> void parallelFor(int n, int threads, Fn fn) {
    if (n <= 0) return;
    int t = std::min(threads, n);
    if (t <= 1) { for (int i = 0; i < n; ++i) fn(i); return; }
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next.fetch_add(1)) < n;) fn(i); };
    std::vector<std::thread> pool;
    pool.reserve(t - 1);
    for (int k = 1; k < t; ++k) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();
}

// C[m][j] = bias[m] + sum_k A[m][k] * B[k][j] for m < M, j < N; A row-major (lda), B row-major (ldb), C (ldc).
// Four rows of C at a time so each loaded row of B is used four times; the inner loop vectorises.
void gemm(int M, int N, int K, const float* A, int lda, const float* B, int ldb, const float* bias, float* C, int ldc, bool relu) {
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        float* c0 = C + std::size_t(m) * ldc; float* c1 = c0 + ldc; float* c2 = c1 + ldc; float* c3 = c2 + ldc;
        const float b0 = bias ? bias[m] : 0.f, b1 = bias ? bias[m + 1] : 0.f, b2 = bias ? bias[m + 2] : 0.f, b3 = bias ? bias[m + 3] : 0.f;
        for (int j = 0; j < N; ++j) { c0[j] = b0; c1[j] = b1; c2[j] = b2; c3[j] = b3; }
        const float* a0 = A + std::size_t(m) * lda; const float* a1 = a0 + lda; const float* a2 = a1 + lda; const float* a3 = a2 + lda;
        for (int k = 0; k < K; ++k) {
            const float* b = B + std::size_t(k) * ldb;
            const float w0 = a0[k], w1 = a1[k], w2 = a2[k], w3 = a3[k];
            for (int j = 0; j < N; ++j) { const float v = b[j]; c0[j] += w0 * v; c1[j] += w1 * v; c2[j] += w2 * v; c3[j] += w3 * v; }
        }
        if (relu) for (int j = 0; j < N; ++j) { c0[j] = std::max(c0[j], 0.f); c1[j] = std::max(c1[j], 0.f); c2[j] = std::max(c2[j], 0.f); c3[j] = std::max(c3[j], 0.f); }
    }
    for (; m < M; ++m) {
        float* c = C + std::size_t(m) * ldc;
        const float bm = bias ? bias[m] : 0.f;
        for (int j = 0; j < N; ++j) c[j] = bm;
        const float* a = A + std::size_t(m) * lda;
        for (int k = 0; k < K; ++k) { const float* b = B + std::size_t(k) * ldb; const float w = a[k]; for (int j = 0; j < N; ++j) c[j] += w * b[j]; }
        if (relu) for (int j = 0; j < N; ++j) c[j] = std::max(c[j], 0.f);
    }
}

// ── Tensors and the op list ──────────────────────────────────────────────────

struct Tensor {                                                  // channels x rows (frequency) x frames, row-major
    int c = 0, h = 0, w = 0;
    std::vector<float> d;
    void resize(int c_, int h_, int w_) { c = c_; h = h_; w = w_; d.assign(std::size_t(c) * h * w, 0.f); }
    float* ch(int i) { return d.data() + std::size_t(i) * h * w; }
    const float* ch(int i) const { return d.data() + std::size_t(i) * h * w; }
};

enum Op : uint32_t { CONV = 1, TDF = 2, PUSH = 3, UPCAT = 4, UPADD = 5, TANH = 6, BAND = 7, JOIN = 8 };

struct Layer {
    Op op;
    int k = 0, sf = 1, st = 1, cin = 0, cout = 0, relu = 0, band = -1, rows = 0, hidden = 0;
    std::vector<float> w, b, w2, b2;                             // CONV: w [cout][cin*k*k]; TDF: w = W1, b = b1, w2 = W2, b2
};

// 3x3 (pad 1) or 1x1 convolution, as im2col + gemm over blocks of output rows; blocks and output-channel groups
// run in parallel.
void conv(const Layer& L, const Tensor& x, Tensor& y, int threads) {
    const int k = L.k, pad = k / 2;
    const int ho = (x.h + 2 * pad - k) / L.sf + 1, wo = (x.w + 2 * pad - k) / L.st + 1;
    y.resize(L.cout, ho, wo);
    const int K = L.cin * k * k;
    const int target = K > 1024 ? 256 : 512;                     // positions per block: keeps the im2col block in cache
    const int rowsPer = std::max(1, target / std::max(1, wo));
    const int blocks = (ho + rowsPer - 1) / rowsPer;
    int groups = 1;                                              // split output channels too when there are few blocks
    while (blocks * groups < 2 * threads && L.cout / (groups * 2) >= 16) groups *= 2;
    const int perGroup = (L.cout + groups - 1) / groups;
    parallelFor(blocks * groups, threads, [&](int task) {
        const int blk = task / groups, g = task % groups;
        const int h0 = blk * rowsPer, h1 = std::min(ho, h0 + rowsPer), n = (h1 - h0) * wo;
        const int m0 = g * perGroup, m1 = std::min(L.cout, m0 + perGroup);
        if (m1 <= m0) return;
        std::vector<float> col(std::size_t(K) * n);
        for (int ci = 0; ci < L.cin; ++ci) {
            const float* src = x.ch(ci);
            for (int dy = 0; dy < k; ++dy)
                for (int dx = 0; dx < k; ++dx) {
                    float* dst = col.data() + std::size_t((ci * k + dy) * k + dx) * n;
                    for (int oy = h0; oy < h1; ++oy) {
                        const int iy = oy * L.sf + dy - pad;
                        float* row = dst + std::size_t(oy - h0) * wo;
                        if (iy < 0 || iy >= x.h) { std::fill(row, row + wo, 0.f); continue; }
                        const float* s = src + std::size_t(iy) * x.w;
                        for (int ox = 0; ox < wo; ++ox) {
                            const int ix = ox * L.st + dx - pad;
                            row[ox] = (ix >= 0 && ix < x.w) ? s[ix] : 0.f;
                        }
                    }
                }
        }
        // Output channel m, rows h0..h1: contiguous in y at y.ch(m) + h0 * wo, so ldc = ho * wo.
        gemm(m1 - m0, n, K, L.w.data() + std::size_t(m0) * K, K, col.data(), n, L.b.data() + m0,
             y.ch(m0) + std::size_t(h0) * wo, ho * wo, L.relu != 0);
    });
}

// x[c, :, t] += W2 relu(W1 x[c, :, t] + b1) + b2: a fully connected layer along frequency, per channel and frame.
void tdf(const Layer& L, Tensor& x, int threads) {
    parallelFor(x.c, threads, [&](int c) {
        std::vector<float> hid(std::size_t(L.hidden) * x.w), out(std::size_t(L.rows) * x.w);
        gemm(L.hidden, x.w, L.rows, L.w.data(), L.rows, x.ch(c), x.w, L.b.data(), hid.data(), x.w, true);
        gemm(L.rows, x.w, L.hidden, L.w2.data(), L.hidden, hid.data(), x.w, L.b2.data(), out.data(), x.w, false);
        float* d = x.ch(c);
        for (std::size_t i = 0; i < out.size(); ++i) d[i] += out[i];
    });
}

void upsample(const Tensor& x, int sf, int st, Tensor& y) {
    y.resize(x.c, x.h * sf, x.w * st);
    for (int c = 0; c < x.c; ++c)
        for (int r = 0; r < y.h; ++r) {
            const float* s = x.ch(c) + std::size_t(r / sf) * x.w;
            float* d = y.ch(c) + std::size_t(r) * y.w;
            for (int t = 0; t < y.w; ++t) d[t] = s[t / st];
        }
}

// ── FFT (radix 2, size n = power of two) ─────────────────────────────────────

struct Fft {
    int n = 0;
    std::vector<int> rev;
    std::vector<float> cs, sn;                                   // cos / sin(2 pi k / n), k < n / 2
    explicit Fft(int n_) : n(n_), rev(n_), cs(n_ / 2), sn(n_ / 2) {
        int bits = 0;
        while ((1 << bits) < n) ++bits;
        if ((1 << bits) != n) throw std::runtime_error("needle: n_fft must be a power of two");
        for (int i = 0; i < n; ++i) { int r = 0; for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
        for (int k = 0; k < n / 2; ++k) { const double a = 2.0 * kPi * k / n; cs[k] = float(std::cos(a)); sn[k] = float(std::sin(a)); }
    }
    // In place; sign -1 forward (e^{-i...}), +1 inverse (no 1/n scaling).
    void run(float* re, float* im, int sign) const {
        for (int i = 0; i < n; ++i) if (i < rev[i]) { std::swap(re[i], re[rev[i]]); std::swap(im[i], im[rev[i]]); }
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len / 2, step = n / len;
            for (int i = 0; i < n; i += len)
                for (int j = 0; j < half; ++j) {
                    const float wr = cs[j * step], wi = sign * sn[j * step];
                    float& ar = re[i + j]; float& ai = im[i + j];
                    float& br = re[i + j + half]; float& bi = im[i + j + half];
                    const float tr = br * wr - bi * wi, ti = br * wi + bi * wr;
                    br = ar - tr; bi = ai - ti; ar += tr; ai += ti;
                }
        }
    }
};

}  // namespace

// ── The separator ────────────────────────────────────────────────────────────

struct Separator::Impl {
    Info info;
    std::vector<std::pair<int, int>> bands;                      // (bins, bins per row)
    std::vector<int> rowOfBin;
    std::vector<Layer> layers;
    std::vector<float> window;

    void load(const uint8_t* data, std::size_t bytes) {
        Reader r{data, data + bytes};
        r.need(4);
        if (std::memcmp(r.p, "NDL1", 4) != 0) throw std::runtime_error("needle: not a .nwt weights file");
        r.p += 4;
        const uint32_t format = r.u32();
        if (format != 1) throw std::runtime_error("needle: unsupported weights format " + std::to_string(format));
        info.sampleRate = int(r.u32()); info.nFft = int(r.u32()); info.hop = int(r.u32()); info.bins = int(r.u32());
        info.frames = int(r.u32()); info.overlap = int(r.u32()); info.taps = int(r.u32()); info.sources = int(r.u32());
        info.channels = int(r.u32()); info.inChannels = int(r.u32()); info.rows = int(r.u32()); info.outChannels = int(r.u32());
        const uint32_t nBands = r.u32();
        r.need(16);
        std::size_t len = 0;
        while (len < 16 && r.p[len]) ++len;
        info.model.assign(reinterpret_cast<const char*>(r.p), len);
        r.p += 16;
        for (uint32_t i = 0; i < nBands; ++i) { int b = int(r.u32()), s = int(r.u32()); bands.emplace_back(b, s); }
        if (info.sources != 4 || info.channels != 2 || info.taps < 1 || info.taps % 2 == 0 || info.bins > info.nFft / 2 ||
            info.outChannels != (info.sources - 1) * info.channels * 2 * info.taps || info.inChannels != 3 * info.channels)
            throw std::runtime_error("needle: weights file describes a model this engine cannot run");
        int row = 0, bin = 0;
        for (auto [b, s] : bands) { for (int i = 0; i < b; ++i) rowOfBin.push_back(row + i / s); row += b / s; bin += b; }
        if (bin != info.bins || row != info.rows) throw std::runtime_error("needle: band grid does not add up");
        const uint32_t nOps = r.u32();
        int pendingBand = -1;
        for (uint32_t i = 0; i < nOps; ++i) {
            Layer L;
            L.op = Op(r.u32());
            switch (L.op) {
                case CONV:
                    L.k = int(r.u32()); L.sf = int(r.u32()); L.st = int(r.u32()); L.cin = int(r.u32()); L.cout = int(r.u32()); L.relu = int(r.u32());
                    r.f16(L.w, std::size_t(L.cout) * L.cin * L.k * L.k);
                    r.f32(L.b, std::size_t(L.cout));
                    L.band = pendingBand; pendingBand = -1;
                    info.params += L.w.size() + L.b.size();
                    break;
                case TDF:
                    L.rows = int(r.u32()); L.hidden = int(r.u32());
                    r.f16(L.w, std::size_t(L.hidden) * L.rows); r.f32(L.b, std::size_t(L.hidden));
                    r.f16(L.w2, std::size_t(L.rows) * L.hidden); r.f32(L.b2, std::size_t(L.rows));
                    info.params += L.w.size() + L.b.size() + L.w2.size() + L.b2.size();
                    break;
                case UPCAT: case UPADD: L.sf = int(r.u32()); L.st = int(r.u32()); break;
                case BAND: pendingBand = int(r.u32()); continue;   // belongs to the next CONV
                case PUSH: case TANH: case JOIN: break;
                default: throw std::runtime_error("needle: unknown operation in weights file");
            }
            layers.push_back(std::move(L));
        }
        window.resize(info.nFft);
        for (int i = 0; i < info.nFft; ++i) window[i] = float(0.5 - 0.5 * std::cos(2.0 * kPi * i / info.nFft));   // periodic Hann (torch default)
    }

    // in: (inChannels, bins, frames) -> out (outChannels, rows, frames)
    void network(const float* in, float* out, int threads) {
        const int T = info.frames, C = info.inChannels;
        std::vector<Tensor> bandIn(bands.size());
        int k0 = 0;
        for (std::size_t b = 0; b < bands.size(); ++b) {               // the band grid: a row's bins become channels
            const int nb = bands[b].first, s = bands[b].second, rows = nb / s;
            bandIn[b].resize(C * s, rows, T);
            for (int c = 0; c < C; ++c)
                for (int r = 0; r < rows; ++r)
                    for (int pos = 0; pos < s; ++pos)
                        std::memcpy(bandIn[b].ch(c * s + pos) + std::size_t(r) * T, in + (std::size_t(c) * info.bins + k0 + r * s + pos) * T, sizeof(float) * T);
            k0 += nb;
        }
        Tensor cur, tmp;
        std::vector<Tensor> bandOut, skips;
        for (const Layer& L : layers) {
            switch (L.op) {
                case CONV:
                    if (L.band >= 0) { bandOut.emplace_back(); conv(L, bandIn[L.band], bandOut.back(), threads); }
                    else { conv(L, cur, tmp, threads); std::swap(cur, tmp); }
                    break;
                case JOIN: {
                    int rows = 0;
                    for (auto& t : bandOut) rows += t.h;
                    cur.resize(bandOut[0].c, rows, T);
                    for (int c = 0; c < cur.c; ++c) {
                        float* d = cur.ch(c);
                        for (auto& t : bandOut) { std::memcpy(d, t.ch(c), sizeof(float) * t.h * T); d += std::size_t(t.h) * T; }
                    }
                    bandOut.clear();
                    break;
                }
                case TDF: tdf(L, cur, threads); break;
                case PUSH: skips.push_back(cur); break;
                case UPCAT: case UPADD: {
                    upsample(cur, L.sf, L.st, tmp);
                    Tensor s = std::move(skips.back());
                    skips.pop_back();
                    if (L.op == UPADD) { for (std::size_t i = 0; i < tmp.d.size(); ++i) tmp.d[i] += s.d[i]; std::swap(cur, tmp); }
                    else {
                        cur.resize(tmp.c + s.c, tmp.h, tmp.w);
                        std::memcpy(cur.d.data(), tmp.d.data(), sizeof(float) * tmp.d.size());
                        std::memcpy(cur.d.data() + tmp.d.size(), s.d.data(), sizeof(float) * s.d.size());
                    }
                    break;
                }
                case TANH: for (float& v : cur.d) v = std::tanh(v); break;
                default: break;
            }
        }
        std::memcpy(out, cur.d.data(), sizeof(float) * cur.d.size());
    }

    bool separate(const float* left, const float* right, std::size_t n, float* const out[kOutputs], int threads,
                  const std::function<bool(double)>& progress) {
        const int N = info.nFft, H = info.hop, F = N / 2 + 1, B = info.bins, FR = info.frames, OV = info.overlap;
        const int taps = info.taps, ctx = taps / 2, K = info.outChannels, R = info.rows, C = info.channels;
        for (int o = 0; o < kOutputs; ++o) std::fill(out[o], out[o] + n, 0.f);
        if (n == 0) return true;
        const long long T = 1 + (long long)(n / H);                      // STFT frames (torch.stft, center=True)
        const int step = FR - OV;
        const long long chunks = std::max<long long>(1, (T - OV + step - 1) / step);
        Fft fft(N);
        const float* in[2] = {left, right};

        // Spectrum cache: frames [specBase, specBase + spec.size()), each (C, F) complex as re / im planes.
        struct Frame { std::vector<float> re, im; };
        std::deque<Frame> spec;                                          // a deque: references stay valid as it grows
        long long specBase = 0;
        std::vector<float> fre(N), fim(N);
        auto sample = [&](int c, long long i) -> float {                  // reflect padding, as torch.stft
            const long long m = (long long)n;
            if (m == 1) return in[c][0];
            const long long period = 2 * (m - 1);
            i %= period; if (i < 0) i += period;
            if (i >= m) i = period - i;
            return in[c][i];
        };
        auto computeFrame = [&](long long t, Frame& f) {
            f.re.assign(std::size_t(C) * F, 0.f); f.im.assign(std::size_t(C) * F, 0.f);
            if (t < 0 || t >= T) return;                                   // zeros outside the track (pad_time)
            const long long s0 = t * H - N / 2;
            for (int i = 0; i < N; ++i) { fre[i] = sample(0, s0 + i) * window[i]; fim[i] = sample(1, s0 + i) * window[i]; }
            fft.run(fre.data(), fim.data(), -1);                           // L + iR in one transform
            for (int k = 0; k < F; ++k) {
                const int j = (N - k) % N;
                const float zr = fre[k], zi = fim[k], cr = fre[j], ci = -fim[j];          // Z[k], conj(Z[N-k])
                f.re[k] = 0.5f * (zr + cr);          f.im[k] = 0.5f * (zi + ci);          // L = (Z + conj Z') / 2
                f.re[F + k] = 0.5f * (zi - ci);      f.im[F + k] = -0.5f * (zr - cr);     // R = (Z - conj Z') / 2i
            }
        };
        auto frameAt = [&](long long t) -> const Frame& {                  // t in [specBase - ctx, ...): computed on demand
            while (specBase + (long long)spec.size() <= t) { spec.emplace_back(); computeFrame(specBase + (long long)spec.size() - 1, spec.back()); }
            return spec[std::size_t(t - specBase)];
        };
        auto dropBefore = [&](long long t) {
            while (specBase < t && !spec.empty()) { spec.pop_front(); ++specBase; }
        };
        specBase = -ctx;

        std::vector<float> fade(FR, 1.f);                                 // crossfade weights (chunked.crossfade_weights)
        for (int i = 0; i < OV; ++i) { const float r = (i + 0.5f) / OV; fade[i] = r; fade[FR - 1 - i] = r; }

        // Accumulated, crossfaded network output on the band grid for frames [accBase, accBase + accLen).
        std::vector<float> acc, wsum;
        long long accBase = 0;
        int accLen = 0;
        std::vector<float> netIn(std::size_t(info.inChannels) * B * FR), netOut(std::size_t(K) * R * FR);
        std::vector<float> ore(N), oim(N);
        std::vector<float> stemRe(std::size_t(4) * C * F), stemIm(std::size_t(4) * C * F);
        static const int outIndex[3] = {0, 1, 3};                         // network sources drums, bass, vocals -> outputs

        auto finishFrame = [&](long long t, const float* coef) {           // coef: (K, R) for frame t
            const Frame& prev = frameAt(t - 1); const Frame& mid = frameAt(t); const Frame& next = frameAt(t + 1);
            const Frame* nb[3] = {&prev, &mid, &next};
            std::fill(stemRe.begin(), stemRe.end(), 0.f); std::fill(stemIm.begin(), stemIm.end(), 0.f);
            for (int s = 0; s < 3; ++s)
                for (int c = 0; c < C; ++c) {
                    float* yr = stemRe.data() + (std::size_t(outIndex[s]) * C + c) * F;
                    float* yi = stemIm.data() + (std::size_t(outIndex[s]) * C + c) * F;
                    for (int j = 0; j < taps; ++j) {
                        const Frame& x = *nb[j + 1 - ctx];
                        const float* xr = x.re.data() + std::size_t(c) * F; const float* xi = x.im.data() + std::size_t(c) * F;
                        const float* hr = coef + std::size_t(((s * C + c) * taps + j) * 2) * R;
                        const float* hi = hr + R;
                        for (int k = 0; k < B; ++k) {
                            const int r = rowOfBin[k];
                            yr[k] += hr[r] * xr[k] - hi[r] * xi[k];
                            yi[k] += hr[r] * xi[k] + hi[r] * xr[k];
                        }
                    }
                }
            for (int c = 0; c < C; ++c) {                                  // "other" = mixture - the three stems
                float* orr = stemRe.data() + (std::size_t(2) * C + c) * F; float* oii = stemIm.data() + (std::size_t(2) * C + c) * F;
                for (int k = 0; k < F; ++k) {
                    float r = mid.re[std::size_t(c) * F + k], i = mid.im[std::size_t(c) * F + k];
                    for (int s : {0, 1, 3}) { r -= stemRe[(std::size_t(s) * C + c) * F + k]; i -= stemIm[(std::size_t(s) * C + c) * F + k]; }
                    orr[k] = r; oii[k] = i;
                }
            }
            // Inverse STFT of this frame for every stem, L + iR in one transform, overlap-added into the outputs.
            const long long s0 = t * H - N / 2;
            for (int s = 0; s < 4; ++s) {
                const float* lr = stemRe.data() + (std::size_t(s) * C) * F; const float* li = stemIm.data() + (std::size_t(s) * C) * F;
                const float* rr = lr + F; const float* ri = li + F;
                for (int k = 0; k < F; ++k) {
                    float a = lr[k], b = (k == 0 || k == N / 2) ? 0.f : li[k];  // irfft ignores the imaginary DC / Nyquist parts
                    float c2 = rr[k], d = (k == 0 || k == N / 2) ? 0.f : ri[k];
                    ore[k] = a - d; oim[k] = b + c2;                              // L + iR
                    if (k > 0 && k < N / 2) { ore[N - k] = a + d; oim[N - k] = c2 - b; }   // conj(L) + i conj(R)
                }
                fft.run(ore.data(), oim.data(), +1);
                for (int i = 0; i < N; ++i) {
                    const long long p = s0 + i;
                    if (p < 0 || p >= (long long)n) continue;
                    out[2 * s][p] += ore[i] * window[i] / N;
                    out[2 * s + 1][p] += oim[i] * window[i] / N;
                }
            }
        };

        for (long long ch = 0; ch < chunks; ++ch) {
            const long long a = ch * step;
            // Network input for frames a .. a + FR - 1 (zero beyond the track): log1p|X|, then exp(i phase) log1p|X|.
            std::fill(netIn.begin(), netIn.end(), 0.f);
            for (int f = 0; f < FR; ++f) {
                const long long t = a + f;
                if (t >= T) break;
                const Frame& x = frameAt(t);
                for (int c = 0; c < C; ++c)
                    for (int k = 0; k < B; ++k) {
                        const float re = x.re[std::size_t(c) * F + k], im = x.im[std::size_t(c) * F + k];
                        const float m = std::sqrt(re * re + im * im), l = std::log1p(m), g = l / std::max(m, 1e-8f);
                        netIn[(std::size_t(c) * B + k) * FR + f] = l;
                        netIn[(std::size_t(C + 2 * c) * B + k) * FR + f] = re * g;
                        netIn[(std::size_t(C + 2 * c + 1) * B + k) * FR + f] = im * g;
                    }
            }
            network(netIn.data(), netOut.data(), threads);
            // Crossfade into the accumulator.
            const int need = int(a + FR - accBase);
            if (need > accLen) { acc.resize(std::size_t(need) * K * R, 0.f); wsum.resize(need, 0.f); accLen = need; }
            for (int f = 0; f < FR; ++f) {
                const int i = int(a + f - accBase);
                float* dst = acc.data() + std::size_t(i) * K * R;
                for (int kk = 0; kk < K; ++kk) {
                    const float* src = netOut.data() + (std::size_t(kk) * R) * FR + f;
                    for (int r = 0; r < R; ++r) dst[std::size_t(kk) * R + r] += src[std::size_t(r) * FR] * fade[f];
                }
                wsum[i] += fade[f];
            }
            // Frames below the next chunk's start are final: apply their filters, then drop them.
            const long long cut = (ch + 1 < chunks) ? a + step : accBase + accLen;
            std::vector<float> coef(std::size_t(K) * R);
            for (long long t = accBase; t < cut; ++t) {
                const int i = int(t - accBase);
                if (t < T) {
                    const float inv = 1.f / wsum[i];
                    const float* src = acc.data() + std::size_t(i) * K * R;
                    for (std::size_t q = 0; q < coef.size(); ++q) coef[q] = src[q] * inv;
                    finishFrame(t, coef.data());
                }
            }
            const int done = int(cut - accBase);
            acc.erase(acc.begin(), acc.begin() + std::size_t(done) * K * R);
            wsum.erase(wsum.begin(), wsum.begin() + done);
            accBase = cut; accLen -= done;
            dropBefore(cut - ctx - 1);
            if (progress && !progress(double(ch + 1) / double(chunks))) return false;
        }
        // Divide by the summed squared window (torch.istft's normalisation).
        const long long padded0 = N / 2;
        for (std::size_t i = 0; i < n; ++i) {
            const long long p = (long long)i + padded0;                     // position in the centre-padded signal
            long long t1 = p / H, t0 = (p - N + 1 + H - 1) / H; if (p - N + 1 < 0) t0 = 0;
            t1 = std::min(t1, T - 1);
            double env = 0;
            for (long long t = t0; t <= t1; ++t) { const float w = window[std::size_t(p - t * H)]; env += double(w) * w; }
            const float g = env > 1e-11 ? float(1.0 / env) : 0.f;
            for (int o = 0; o < kOutputs; ++o) out[o][i] *= g;
        }
        return true;
    }
};

Separator::Separator(const std::string& path) : p_(new Impl) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("needle: cannot open " + path);
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    p_->load(data.data(), data.size());
}

Separator::Separator(const void* data, std::size_t bytes) : p_(new Impl) {
    p_->load(static_cast<const uint8_t*>(data), bytes);
}

Separator::~Separator() = default;

const Info& Separator::info() const { return p_->info; }

bool Separator::separate(const float* left, const float* right, std::size_t n, float* const out[kOutputs], int threads,
                         const std::function<bool(double)>& progress) {
    return p_->separate(left, right, n, out, resolveThreads(threads), progress);
}

void Separator::runNetwork(const float* in, float* out, int threads) { p_->network(in, out, resolveThreads(threads)); }

}  // namespace needle
