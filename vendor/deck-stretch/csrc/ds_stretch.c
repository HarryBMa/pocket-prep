/* C port of Signalsmith Stretch 1.3.2 (MIT): time-stretch path, split computation. See ds_stretch.h. */
#include "ds_stretch.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "arm_math.h"
#include "ds_prof.h" /* step kinds; the counters exist only with -DDS_PROF */

/* Vector paths for the complex per-band loops: GCC vectorises only plain float loops, so these use intrinsics.
 * Two flavours of the same code: Helium (MVE, Cortex-M85) and NEON (AArch64, Raspberry Pi). Two interleaved complex
 * numbers per 128-bit vector, or four bands as separate re/im vectors (VLD2/VST2). Only MVE has gathers, so the
 * key-shift paths that read the band map stay scalar on NEON. The scalar code is the reference and the PC build.
 * -DDS_NO_MVE / -DDS_NO_NEON force scalar on the target. */
#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 2) && !defined(DS_NO_MVE)
#define DS_MVE 1
#define DS_NEON 0
#include <arm_mve.h>
/* a * b for the two complex numbers in each vector */
static inline float32x4_t vcmul2(float32x4_t a, float32x4_t b) { return vcmlaq_rot90_f32(vcmulq_f32(a, b), a, b); }
/* a * conj(b) */
static inline float32x4_t vcmulc2(float32x4_t a, float32x4_t b) { return vcmlaq_rot270_f32(vcmulq_f32(b, a), b, a); }
/* the mirrored pair (z[c], z[c-1]) at pc = &z[c-1], as one vector, and back */
static const uint32x4_t mirror_off = {2, 3, 0, 1};
static inline float32x4_t mirror_load(const float *pc) { return vldrwq_gather_shifted_offset_f32(pc, mirror_off); }
static inline void mirror_store(float *pc, float32x4_t v) { vstrwq_scatter_shifted_offset_f32(pc, mirror_off, v); }
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(DS_NO_NEON)
#define DS_MVE 0
#define DS_NEON 1
#include <arm_neon.h>
#define vaddq_n_f32(a, n) vaddq_f32((a), vdupq_n_f32(n))
/* the Cortex-A72 has no VCMUL: re = ar br - ai bi, im = ar bi + ai br from the even/odd duplicates of b */
static inline float32x4_t vcmul2(float32x4_t a, float32x4_t b) {
    const float32x4_t sign = {-1.0f, 1.0f, -1.0f, 1.0f};
    float32x4_t t = vmulq_f32(a, vtrn1q_f32(b, b));                         /* ar br, ai br */
    return vfmaq_f32(t, vmulq_f32(vrev64q_f32(a), vtrn2q_f32(b, b)), sign); /* -ai bi, +ar bi */
}
static inline float32x4_t vcmulc2(float32x4_t a, float32x4_t b) { /* a conj(b): re = ar br + ai bi, im = ai br - ar bi */
    const float32x4_t sign = {1.0f, -1.0f, 1.0f, -1.0f};
    float32x4_t t = vmulq_f32(a, vtrn1q_f32(b, b));
    return vfmaq_f32(t, vmulq_f32(vrev64q_f32(a), vtrn2q_f32(b, b)), sign);
}
static inline float32x4_t mirror_load(const float *pc) { float32x4_t v = vld1q_f32(pc); return vextq_f32(v, v, 2); }
static inline void mirror_store(float *pc, float32x4_t v) { vst1q_f32(pc, vextq_f32(v, v, 2)); }
#else
#define DS_MVE 0
#define DS_NEON 0
#endif
#define DS_VEC (DS_MVE || DS_NEON)
#if DS_VEC
/* 1/x per lane for normal x > 0: bit-level estimate and three Newton steps (no vector divide on MVE; the NEON divide
 * is slow), relative error < 1e-6 */
static inline float32x4_t vrecip(float32x4_t x) {
    float32x4_t y = vreinterpretq_f32_u32(vsubq_u32(vdupq_n_u32(0x7EF311C7u), vreinterpretq_u32_f32(x)));
    y = vmulq_f32(y, vfmsq_f32(vdupq_n_f32(2.0f), x, y));
    y = vmulq_f32(y, vfmsq_f32(vdupq_n_f32(2.0f), x, y));
    return vmulq_f32(y, vfmsq_f32(vdupq_n_f32(2.0f), x, y));
}
#if DS_IN16
/* four int16 widened to float lanes: MVE loads and sign-extends in one go, NEON widens a d-register */
static inline float32x4_t load4_s16(const int16_t *p) {
#if DS_MVE
    return vcvtq_f32_s32(vldrhq_s32(p));
#else
    return vcvtq_f32_s32(vmovl_s16(vld1_s16(p)));
#endif
}
#endif
#endif

#ifdef DS_PROF
ds_prof_t ds_prof;
#define PROF_T0() uint32_t prof_t0 = bench_cycles()
#define PROF_ADD(k) ds_prof_add(k, bench_cycles() - prof_t0)
#else
#define PROF_T0() (void)0
#define PROF_ADD(k) (void)0
#endif

#define HALF (DS_FFT / 2)
#define NOISE_FLOOR 1e-15f
#define ALMOST_ZERO 1e-30f
#define LONG_STEP ((DS_FFT + DS_INTERVAL / 2) / DS_INTERVAL) /* round(fftSamples/interval) */
#define PI_D 3.14159265358979323846
#define COVER ((DS_BLOCK + DS_INTERVAL - 1) / DS_INTERVAL) /* blocks overlapping one output sample */

#if DS_FFT < DS_BLOCK || (DS_FFT & (DS_FFT - 1)) || HALF > 4096
#error "DS_FFT must be a power of two >= DS_BLOCK, at most 8192"
#endif
#if DS_STARTS < COVER + 1
#error "DS_STARTS must exceed DS_BLOCK / DS_INTERVAL"
#endif

#define TURN_STEPS 4096 /* directions around the circle in the Helium key shift's rotation table (16 KB) */

/* Tables shared by all instances, filled once by ds_init. */
static struct {
    int ready;
    float window[DS_BLOCK]; /* analysis == synthesis window */
    int offset;             /* window peak = analysis/synthesis centre */
    ds_cpx twist[HALF];     /* half-bin shift: e^{-2 pi i n / N} */
    ds_cpx twiddle[HALF / 2]; /* e^{i((k + 0.5)(-2 pi / N) - pi/2)} */
#if DS_PITCH && DS_MVE
    int16_t turn[2 * TURN_STEPS]; /* key shift: e^{2 pi i k / TURN_STEPS} as Q15 re, im (vquarter_turns) */
#endif
    arm_cfft_instance_f32 cfft;
} T;

/* FFT scratch shared by all instances on a thread: every step that uses it finishes with it. One spectrum: the
 * re-analysed previous block, an inverse FFT, the key shift peaks, the main-step tables. On the M85 all instances run
 * on the audio thread; a host that spreads players over cores (Raspberry Pi) builds with DS_THREAD_LOCAL so each
 * thread gets its own (the tables T are read-only after ds_init, which must run before any thread starts). */
#if DS_THREAD_LOCAL
static __thread ds_cpx scratch[DS_BANDS] __attribute__((aligned(32)));
#else
static ds_cpx scratch[DS_BANDS] __attribute__((aligned(32)));
#endif

static double bessel0(double x) {
    double result = 0, term = 1, m = 0;
    while (term > 1e-4) {
        result += term;
        ++m;
        term *= (x * x) / (4 * m * m);
    }
    return result;
}

static void init_tables(void) {
    if (T.ready) return;
    /* Kaiser window, Signalsmith's heuristic-optimal bandwidth, forced to perfect reconstruction */
    double bw = (double)DS_BLOCK / DS_INTERVAL;
    bw = bw + 8 / ((bw + 3) * (bw + 3)) + 0.25 * (3 - bw > 0 ? 3 - bw : 0);
    if (bw < 2) bw = 2;
    double beta = sqrt(bw * bw * 0.25 - 1) * PI_D, inv_b0 = 1 / bessel0(beta);
    static double w[DS_BLOCK];
    for (int i = 0; i < DS_BLOCK; ++i) {
        double r = (2.0 * i + ((DS_BLOCK & 1) ? 1 : 0)) / DS_BLOCK - 1;
        w[i] = bessel0(beta * sqrt(1 - r * r)) * inv_b0;
    }
    for (int i = 0; i < DS_INTERVAL; ++i) {
        double sum2 = 0;
        for (int j = i; j < DS_BLOCK; j += DS_INTERVAL) sum2 += w[j] * w[j];
        double f = 1 / sqrt(sum2);
        for (int j = i; j < DS_BLOCK; j += DS_INTERVAL) w[j] *= f;
    }
    for (int i = 0; i < DS_BLOCK; ++i) T.window[i] = (float)w[i];
    T.offset = DS_BLOCK / 2;
    for (int i = 0; i < DS_BLOCK; ++i)
        if (T.window[i] > T.window[T.offset]) T.offset = i;

    for (int i = 0; i < HALF; ++i) {
        double p = -2 * PI_D * i / DS_FFT;
        T.twist[i] = (ds_cpx){(float)cos(p), (float)sin(p)};
    }
    for (int i = 0; i < HALF / 2; ++i) {
        double p = (i + 0.5) * (-2 * PI_D / DS_FFT) - PI_D / 2;
        T.twiddle[i] = (ds_cpx){(float)cos(p), (float)sin(p)};
    }
#if DS_PITCH && DS_MVE
    for (int k = 0; k < TURN_STEPS; ++k) {
        double p = 2 * PI_D * k / TURN_STEPS;
        T.turn[2 * k] = (int16_t)lrint(32767 * cos(p));
        T.turn[2 * k + 1] = (int16_t)lrint(32767 * sin(p));
    }
#endif
    arm_cfft_init_f32(&T.cfft, HALF);
    T.ready = 1;
}

static inline ds_cpx cmul(ds_cpx a, ds_cpx b) { return (ds_cpx){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
static inline ds_cpx cmulc(ds_cpx a, ds_cpx b) { return (ds_cpx){a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im}; } /* a*conj(b) */
static inline float cnorm(ds_cpx a) { return a.re * a.re + a.im * a.im; }
static inline ds_cpx band(const ds_cpx *x, int i) { return (i < 0 || i >= DS_BANDS) ? (ds_cpx){0, 0} : x[i]; }
static inline int ifloor(float x) { /* floorf without a library call on x86-64 baseline */
    int i = (int)x;
    return i - (x < (float)i);
}
static inline ds_cpx lerp(ds_cpx a, ds_cpx b, float f) { return (ds_cpx){a.re + (b.re - a.re) * f, a.im + (b.im - a.im) * f}; }
static inline ds_cpx band_frac(const ds_cpx *x, float idx) {
    int lo = ifloor(idx);
    return lerp(band(x, lo), band(x, lo + 1), idx - lo);
}
static inline int wrap(int i, int len) { return i >= len ? i - len : (i < 0 ? i + len : i); }

#if DS_VEC
static const float32x4_t conj_sign = {1.0f, -1.0f, 1.0f, -1.0f};
#endif

/* Half-bin-shifted real FFT, in place: z holds DS_FFT real samples on entry and DS_BANDS bins on return. */
static void fft_forward(ds_cpx *z) {
#if DS_VEC
    float *zf = (float *)z;
    for (int i = 0; i < HALF; i += 2) {
        float32x4_t a = vld1q_f32(zf + 2 * i), w = vld1q_f32((const float *)(T.twist + i));
        vst1q_f32(zf + 2 * i, vcmul2(a, w));
    }
#else
    const float *t = (const float *)z;
    for (int i = 0; i < HALF; ++i) {
        float tr = t[2 * i], ti = t[2 * i + 1];
        ds_cpx w = T.twist[i];
        z[i] = (ds_cpx){tr * w.re - ti * w.im, ti * w.re + tr * w.im};
    }
#endif
    PROF_T0();
    arm_cfft_f32(&T.cfft, (float *)z, 0, 1);
    PROF_ADD(DS_K_FFT_FWD);
#if DS_VEC
    /* odd = (zi + conj(zc)) / 2, ev = (zi - conj(zc)) / 2; z[i] = odd + ev w, z[c] = conj(odd - ev w) */
    for (int i = 0; i < HALF / 2; i += 2) {
        float *pc = zf + 2 * (HALF - 2 - i);
        float32x4_t zi = vld1q_f32(zf + 2 * i), zc = mirror_load(pc);
        float32x4_t w = vld1q_f32((const float *)(T.twiddle + i)), czc = vmulq_f32(zc, conj_sign);
        float32x4_t odd = vmulq_n_f32(vaddq_f32(zi, czc), 0.5f), ev = vmulq_n_f32(vsubq_f32(zi, czc), 0.5f);
        float32x4_t m = vcmul2(ev, w);
        vst1q_f32(zf + 2 * i, vaddq_f32(odd, m));
        mirror_store(pc, vmulq_f32(vsubq_f32(odd, m), conj_sign));
    }
#else
    for (int i = 0; i < HALF / 2; ++i) {
        int c = HALF - 1 - i;
        ds_cpx w = T.twiddle[i], zi = z[i], zc = z[c];
        float odd_r = (zi.re + zc.re) * 0.5f, odd_i = (zi.im - zc.im) * 0.5f;
        float ev_r = (zi.re - zc.re) * 0.5f, ev_i = (zi.im + zc.im) * 0.5f;
        float rr = ev_r * w.re - ev_i * w.im, ri = ev_i * w.re + ev_r * w.im;
        z[i] = (ds_cpx){odd_r + rr, odd_i + ri};
        z[c] = (ds_cpx){odd_r - rr, ri - odd_i};
    }
#endif
}

/* Inverse of fft_forward from src into z (DS_FFT real samples); the round trip gains 2 (folded into the
 * output normalisation). */
static void fft_inverse(const ds_cpx *src, ds_cpx *z) {
#if DS_VEC
    /* odd = xi + conj(xc), e = xi - conj(xc), ev = e conj(w); z[i] = odd + ev, z[c] = conj(odd - ev) */
    const float *sf = (const float *)src;
    float *zf = (float *)z;
    for (int i = 0; i < HALF / 2; i += 2) {
        int c1 = 2 * (HALF - 2 - i);
        float32x4_t xi = vld1q_f32(sf + 2 * i), xc = mirror_load(sf + c1);
        float32x4_t w = vld1q_f32((const float *)(T.twiddle + i)), cxc = vmulq_f32(xc, conj_sign);
        float32x4_t odd = vaddq_f32(xi, cxc), ev = vcmulc2(vsubq_f32(xi, cxc), w);
        vst1q_f32(zf + 2 * i, vaddq_f32(odd, ev));
        mirror_store(zf + c1, vmulq_f32(vsubq_f32(odd, ev), conj_sign));
    }
#else
    for (int i = 0; i < HALF / 2; ++i) {
        int c = HALF - 1 - i;
        ds_cpx w = T.twiddle[i], xi = src[i], xc = src[c];
        float odd_r = xi.re + xc.re, odd_i = xi.im - xc.im;
        float e_r = xi.re - xc.re, e_i = xi.im + xc.im;
        float ev_r = e_r * w.re + e_i * w.im, ev_i = e_i * w.re - e_r * w.im;
        z[i] = (ds_cpx){odd_r + ev_r, odd_i + ev_i};
        z[c] = (ds_cpx){odd_r - ev_r, ev_i - odd_i};
    }
#endif
    PROF_T0();
    arm_cfft_f32(&T.cfft, (float *)z, 1, 1);
    PROF_ADD(DS_K_FFT_INV);
#if DS_VEC
    for (int i = 0; i < HALF; i += 2) {
        float32x4_t v = vld1q_f32(zf + 2 * i), w = vld1q_f32((const float *)(T.twist + i));
        vst1q_f32(zf + 2 * i, vcmulc2(v, w));
    }
#else
    float *t = (float *)z;
    for (int i = 0; i < HALF; ++i) {
        ds_cpx v = z[i], w = T.twist[i];
        t[2 * i] = v.re * w.re + v.im * w.im;
        t[2 * i + 1] = v.im * w.re - v.re * w.im;
    }
#endif
}

/* Runs of window indices [i, end) contiguous both in a ring buffer (from ring index start) and in the FFT frame,
 * where the frame holds the window rotated so its centre is index 0, negated where it wraps (half-bin shift
 * makes the frame anti-periodic). fo: frame index - window index; sign: +-1. */
typedef struct { int i, end, p, fo; float sign; } win_run;
static inline int next_run(win_run *r, int start, int len) {
    const int off = T.offset;
    r->i = r->end;
    if (r->i >= DS_BLOCK) return 0;
    int p = start + r->i;
    if (p >= len) p -= len;
    int end = r->i < off ? off : DS_BLOCK;
    if (end - r->i > len - p) end = r->i + len - p;
    r->end = end;
    r->p = p;
    r->fo = r->i < off ? DS_FFT - off : -off;
    r->sign = r->i < off ? -1.0f : 1.0f;
    return 1;
}

/* Spectrum of channel c's block ending `past` samples before the stashed input position, into dst. */
static void analyse(ds_stretch *s, int c, int past, ds_cpx *dst) {
    const ds_in_t *buf = s->in[c];
    int start = wrap(s->stash_pos - DS_BLOCK - past, DS_IN_LEN);
    if (start < 0) start += DS_IN_LEN;
    float *frame = (float *)dst;
    for (win_run r = {0}; next_run(&r, start, DS_IN_LEN);) {
        const ds_in_t *src = buf + r.p;
        const float *w = T.window + r.i;
        float *d = frame + r.i + r.fo;
        const float sg = r.sign;
#if DS_IN16
        const float sg16 = sg * DS_IN16_FROM;
        int k = 0, n = r.end - r.i;
#if DS_VEC
        for (; k + 4 <= n; k += 4)
            vst1q_f32(d + k, vmulq_n_f32(vmulq_f32(load4_s16(src + k), vld1q_f32(w + k)), sg16));
#endif
        for (; k < n; ++k) d[k] = sg16 * (float)src[k] * w[k];
#else
        for (int k = 0, n = r.end - r.i; k < n; ++k) d[k] = sg * src[k] * w[k];
#endif
    }
    for (int i = DS_BLOCK - T.offset; i < DS_FFT - T.offset; ++i) frame[i] = 0;
    fft_forward(dst);
}

static void synthesise(ds_stretch *s, int c) {
    fft_inverse(s->output[c], scratch);
    const float *frame = (const float *)scratch;
    for (win_run r = {0}; next_run(&r, s->synth_pos, DS_OUT_LEN);) {
        float *d = s->out[c] + r.p;
        const float *src = frame + r.i + r.fo, *w = T.window + r.i;
        const float sg = r.sign;
        for (int k = 0, n = r.end - r.i; k < n; ++k) d[k] += sg * src[k] * w[k];
    }
}

/* Scalar normalisation uses the FPU's VSQRT/VDIV (one instruction each, -fno-math-errno): fewer instructions and a
 * shorter dependent chain than a software reciprocal square root on the M85 [INFERENCE]. The vector paths have no
 * sqrt/divide (MVE) and use the bit-level estimate with Newton steps instead. */

/* phase scaled to the amplitude (amp / |phase|), or the input's phase if phase is ~0 */
static inline ds_cpx make_output(ds_cpx phase, float amp, ds_cpx input) {
    float n = cnorm(phase);
    if (n <= NOISE_FLOOR) {
        phase = input;
        n = cnorm(input) + NOISE_FLOOR;
    }
    float g = amp / sqrtf(n);
    return (ds_cpx){phase.re * g, phase.im * g};
}

#if DS_MVE
/* Gathers (MVE only). Fractional band positions x for four bands: lo = floor(x), f = x - lo, and the predicates for lo
 * and lo + 1 lying inside the spectrum (unsigned compare: negative indices are large). */
typedef struct { uint32x4_t lo, hi; float32x4_t f; mve_pred16_t plo, phi; } vband_pos;
static inline vband_pos vband_split(float32x4_t x) {
    int32x4_t lo = vcvtq_s32_f32(x); /* toward zero */
    lo = vsubq_m_n_s32(lo, lo, 1, vcmpltq_f32(x, vcvtq_f32_s32(lo)));
    vband_pos r;
    r.f = vsubq_f32(x, vcvtq_f32_s32(lo));
    r.lo = vreinterpretq_u32_s32(lo);
    r.hi = vaddq_n_u32(r.lo, 1);
    r.plo = vcmphiq_u32(vdupq_n_u32(DS_BANDS), r.lo);
    r.phi = vcmphiq_u32(vdupq_n_u32(DS_BANDS), r.hi);
    return r;
}
/* x[idx] for four bands as re/im vectors; lanes outside the predicate read 0 */
static inline float32x4x2_t vgather_cpx(const ds_cpx *x, uint32x4_t idx, mve_pred16_t p) {
    uint32x4_t off = vshlq_n_u32(idx, 1);
    float32x4x2_t r;
    r.val[0] = vldrwq_gather_shifted_offset_z_f32((const float *)x, off, p);
    r.val[1] = vldrwq_gather_shifted_offset_z_f32((const float *)x + 1, off, p);
    return r;
}
/* x(pos) by linear interpolation, four bands */
static inline float32x4x2_t vband_frac(const ds_cpx *x, vband_pos v) {
    float32x4x2_t a = vgather_cpx(x, v.lo, v.plo), b = vgather_cpx(x, v.hi, v.phi);
    a.val[0] = vfmaq_f32(a.val[0], vsubq_f32(b.val[0], a.val[0]), v.f);
    a.val[1] = vfmaq_f32(a.val[1], vsubq_f32(b.val[1], a.val[1]), v.f);
    return a;
}
#endif
#if DS_VEC
/* a * b and a * conj(b) on re/im vectors */
static inline float32x4x2_t vcmul_soa(float32x4x2_t a, float32x4x2_t b) {
    float32x4x2_t r;
    r.val[0] = vfmsq_f32(vmulq_f32(a.val[0], b.val[0]), a.val[1], b.val[1]);
    r.val[1] = vfmaq_f32(vmulq_f32(a.val[0], b.val[1]), a.val[1], b.val[0]);
    return r;
}
static inline float32x4x2_t vcmulc_soa(float32x4x2_t a, float32x4x2_t b) {
    float32x4x2_t r;
    r.val[0] = vfmaq_f32(vmulq_f32(a.val[0], b.val[0]), a.val[1], b.val[1]);
    r.val[1] = vfmsq_f32(vmulq_f32(a.val[1], b.val[0]), a.val[0], b.val[1]);
    return r;
}
#endif
/* Spectrum the phase prediction advances from: the block one interval before the current one, re-analysed (exact at
 * any rate), or with DS_STORED_PREV the previously analysed spectrum (Signalsmith's choice: its input hop is the
 * output interval times the rate, which the main step's neighbour terms correct). Without new input it is the
 * current input, so the prediction keeps the phases. */
static const ds_cpx *previous_spectrum(ds_stretch *s, int c) {
    if (!s->new_spectrum) return s->input[c];
#if DS_STORED_PREV
    return s->prev_input[c];
#else
    analyse(s, c, DS_INTERVAL, scratch);
    return scratch;
#endif
}

#if DS_STORED_PREV
/* The stored spectrum was analysed in_hop input samples before the current one, the output moves on by DS_INTERVAL:
 * the prediction output * input * conj(previous) advances by the input hop, so it is turned by the bin-centre phase
 * of the difference, tab[b] = exp(i 2 pi (b + 0.5) (DS_INTERVAL - in_hop) / DS_FFT) (the deviation from the bin centre
 * is what the main step refines). Recurrence in float, renormalised every 64 bands. */
static void hop_rotation(const ds_stretch *s, ds_cpx *tab) {
    const double dphi = 2 * PI_D * (DS_INTERVAL - s->in_hop) / DS_FFT;
#if DS_VEC
    /* four bands per vector: lanes b..b+3, stepping by four bands */
    float32x4x2_t r, st;
    for (int k = 0; k < 4; ++k) {
        r.val[0][k] = (float)cos((k + 0.5) * dphi); r.val[1][k] = (float)sin((k + 0.5) * dphi);
        st.val[0][k] = (float)cos(4 * dphi);        st.val[1][k] = (float)sin(4 * dphi);
    }
    for (int b = 0; b < DS_BANDS; b += 4) {
        vst2q_f32((float *)(tab + b), r);
        r = vcmul_soa(r, st);
        if ((b & 63) == 60) { /* renormalise: |r| = 1 */
            float32x4_t g = vfmsq_f32(vdupq_n_f32(1.5f), vdupq_n_f32(0.5f), vfmaq_f32(vmulq_f32(r.val[0], r.val[0]), r.val[1], r.val[1]));
            r.val[0] = vmulq_f32(r.val[0], g); r.val[1] = vmulq_f32(r.val[1], g);
        }
    }
#else
    const ds_cpx step = {(float)cos(dphi), (float)sin(dphi)};
    ds_cpx r = {(float)cos(0.5 * dphi), (float)sin(0.5 * dphi)};
    for (int b = 0; b < DS_BANDS; ++b) {
        tab[b] = r;
        r = cmul(r, step);
        if ((b & 63) == 63) { float g = 1.5f - 0.5f * cnorm(r); r.re *= g; r.im *= g; }
    }
#endif
}
#endif

/* Preliminary phase-vocoder prediction for channel c: advance each band's output phase by the input's phase
 * change over one interval. (Signalsmith first rotates the output and the previous input by one interval's
 * bin-centre phase; in output * input * conj(previous) the two rotations cancel.) */
static void predict_prelim(ds_stretch *s, int c) {
    const ds_cpx *prev = previous_spectrum(s, c);
    ds_cpx *out = s->output[c];
    const ds_cpx *in = s->input[c];
    float *energy = s->energy[c];
#if DS_PITCH
    float *pred_energy = s->pred_energy[c];
#endif
#if DS_STORED_PREV
    const int turn = s->new_spectrum && s->in_hop != DS_INTERVAL;
    const ds_cpx *rot = scratch;
    if (turn) hop_rotation(s, scratch);
#endif
#if DS_VEC
    for (int b = 0; b < DS_BANDS; b += 4) { /* four bands as re/im vectors */
        float32x4x2_t vi = vld2q_f32((const float *)(in + b)), vp = vld2q_f32((const float *)(prev + b));
        float32x4x2_t vo = vld2q_f32((const float *)(out + b));
        float32x4_t prev_e = vld1q_f32(energy + b);
        float32x4_t e = vfmaq_f32(vmulq_f32(vi.val[0], vi.val[0]), vi.val[1], vi.val[1]);
        vst1q_f32(energy + b, e);
#if DS_PITCH
        vst1q_f32(pred_energy + b, e);
#endif
        float32x4x2_t ph = vcmul_soa(vo, vcmulc_soa(vi, vp)); /* out * in * conj(prev) */
#if DS_STORED_PREV
        if (turn) ph = vcmul_soa(ph, vld2q_f32((const float *)(rot + b)));
#endif
        float32x4_t g = vrecip(vaddq_n_f32(vmaxnmq_f32(prev_e, e), NOISE_FLOOR));
        vo.val[0] = vmulq_f32(ph.val[0], g);
        vo.val[1] = vmulq_f32(ph.val[1], g);
        vst2q_f32((float *)(out + b), vo);
    }
#else
    for (int b = 0; b < DS_BANDS; ++b) {
        float prev_e = energy[b], e = cnorm(in[b]);
        energy[b] = e;
#if DS_PITCH
        pred_energy[b] = e; /* keeps the prediction state valid if key shift starts with the next block */
#endif
        ds_cpx ph = cmul(out[b], cmulc(in[b], prev[b]));
#if DS_STORED_PREV
        if (turn) ph = cmul(ph, rot[b]);
#endif
        float g = 1.0f / ((prev_e > e ? prev_e : e) + NOISE_FLOOR);
        out[b] = (ds_cpx){ph.re * g, ph.im * g};
    }
#endif
}

#if DS_PITCH
static inline float band_to_freq(float b) { return (b + 0.5f) / DS_FFT; }
static inline float freq_to_band(float f) { return f * DS_FFT - 0.5f; }

/* Smoothed sum of the input energy over channels, in three steps (sum, then two passes down and up). */
static void smooth_energy(ds_stretch *s, int step) {
    float *sm = s->smooth;
    const float slew = 1.0f / (1.0f + (float)DS_FFT / DS_INTERVAL * 0.5f);
    if (step == 0) {
        for (int b = 0; b < DS_BANDS; ++b) sm[b] = 0;
        for (int c = 0; c < s->channels; ++c)
            for (int b = 0; b < DS_BANDS; ++b) {
                float e = cnorm(s->input[c][b]);
                s->energy[c][b] = e;
                sm[b] += e;
            }
        s->smooth_state = 0;
        return;
    }
    float e = s->smooth_state;
    for (int b = DS_BANDS - 1; b >= 0; --b) { e += (sm[b] - e) * slew; sm[b] = e; }
    for (int b = 0; b < DS_BANDS; ++b) { e += (sm[b] - e) * slew; sm[b] = e; }
    s->smooth_state = e;
}

static inline float energy_sum(const ds_stretch *s, int b, int ch) {
    float e = 0;
    for (int c = 0; c < ch; ++c) e += s->energy[c][b];
    return e;
}

/* Key shift differs from Signalsmith in four places. The first three are for pitch accuracy: with Signalsmith's
 * arithmetic a pure tone comes out up to a quarter band (2.9 Hz) wrong at any frequency, which is 13 cents at
 * 440 Hz and 89 cents for 55 Hz shifted down an octave. Here it is within 0.3 cents from 55 Hz up (pc/pitch_test.c).
 * 1. the phase of a band move is exact (quarter_turns in predict_prelim_mapped) instead of an interpolation
 *    between the two neighbouring bands' rotations;
 * 2. a prominent peak's frequency comes from its phase advance since the previous analysis (peak_frequency), not
 *    from the energy centroid of its bands (up to 0.07 band off);
 * 3. a prominent peak moves rigidly over its main lobe and the smooth step runs between the lobes (find_peaks,
 *    update_map), so the lobe's skirt gets the same move as its top;
 * 4. frequency zero stays where it is (find_peaks, predict_chunk): a DC offset keeps its value and its phase
 *    instead of fading or being moved. */

/* atan2(y, x) in turns, (-0.5, 0.5]: Abramowitz & Stegun 4.4.47 on the smaller ratio, error below 2e-6 turn */
static inline float atan2_turns(float y, float x) {
    float ax = fabsf(x), ay = fabsf(y), mx = ax > ay ? ax : ay, mn = ax > ay ? ay : ax;
    float r = mn / (mx + ALMOST_ZERO), v = r * r;
    float a = r * (0.9998660f + v * (-0.3302995f + v * (0.1801410f + v * (-0.0851330f + v * 0.0208351f))));
    a *= 0.15915494f; /* rad -> turns */
    if (ay > ax) a = 0.25f - a;
    if (x < 0) a = 0.5f - a;
    return y < 0 ? -a : a;
}

/* The previous spectrum's lowest quarter (up to 6 kHz), kept for the peak frequencies; above it the energy centroid
 * is within a fraction of a cent. It lives in the band map's memory, which is free from the end of one block's
 * prediction until the next map is built: the analysis step parks it there before it overwrites the spectrum
 * (keep_old_spectrum), update_map reads it before it writes the map. */
#define IF_BANDS (DS_BANDS / (DS_CHANNELS > 4 ? DS_CHANNELS : 4))
#define OLD_SPECTRUM(s, c) ((ds_cpx *)(s)->map + (c) * IF_BANDS)
typedef char old_spectrum_fits_map[sizeof(ds_cpx) * IF_BANDS * DS_CHANNELS <= sizeof(ds_map) * DS_BANDS ? 1 : -1];
static void keep_old_spectrum(ds_stretch *s, int c) {
    const float *src = (const float *)s->input[c];
    float *dst = (float *)OLD_SPECTRUM(s, c);
    int i = 0;
#if DS_VEC /* a plain loop becomes a memcpy call, which costs three times this on the M85 */
    for (; i + 4 <= 2 * IF_BANDS; i += 4) vst1q_f32(dst + i, vld1q_f32(src + i));
#endif
    for (; i < 2 * IF_BANDS; ++i) dst[i] = src[i];
}

/* Frequency (band position) of the peak in bands [b0, b1) from the phase advance since the previous analysis, `hop`
 * input samples back: over that hop a partial at band position x turns by (x + 0.5) hop / DS_FFT. Summed over the
 * peak's bands and the channels; the whole turns come from band `top`. Returns the energy centroid `pos` instead
 * when the advance says little about a frequency: the level changed by more than 6 dB over the hop (an onset or the
 * end of a note), or the result lies more than half a band from the centroid. */
static __attribute__((noinline)) float peak_frequency(const ds_stretch *s, int b0, int b1, int top, float pos, float esum) {
    ds_cpx tw = {0, 0};
    for (int c = 0; c < s->channels; ++c) {
        const ds_cpx *in = s->input[c], *old = OLD_SPECTRUM(s, c);
        for (int b = b0; b < b1; ++b) {
            ds_cpx t = cmulc(in[b], old[b]);
            tw.re += t.re; tw.im += t.im;
        }
    }
    const float m2 = cnorm(tw), e2 = esum * esum;
    if (!(m2 >= 0.25f * e2 && m2 <= 4.0f * e2)) return pos;
    const unsigned hop = (unsigned)s->mapped;
    const float centre = (float)(((2u * (unsigned)top + 1u) * hop) & (2u * DS_FFT - 1u)) * (0.5f / DS_FFT); /* turns, exact */
    float d = atan2_turns(tw.im, tw.re) - centre;
    d -= (float)ifloor(d + 0.5f);
    const float x = (float)top + d * ((float)DS_FFT / (float)hop);
    return fabsf(x - pos) <= 0.5f ? x : pos;
}

#define PEAK_PROMINENCE 3.0f                 /* a peak this far above the smoothed energy is taken for a partial */
#define LOBE (0.5f * DS_FFT / DS_INTERVAL)   /* half the main lobe of the window, in bands (2 at four-fold overlap) */

/* Spectral peaks are the runs where the energy is above its smoothed version; each is moved by the pitch factor.
 * find_peaks lists them as {input band, output band, rigid half width} and returns their number. A prominent peak
 * is a partial: its frequency is measured and its main lobe moves in one piece. The other peaks (most of them
 * noise) keep Signalsmith's map, a smooth step from one peak's move to the next.
 * Frequency zero (band position -0.5) is the first entry and stays where it is, and so does a peak below band 1
 * (18 Hz): down there a peak lies on top of its own mirror image, and bands that turn at different rates would
 * tear it apart. Going up, the move then grows to its full size at band 2 (29 Hz); going down, nothing above band 1
 * is moved to below it (the map stays rising: 10 % of the input spacing is kept).
 * `ch` is a constant at each call, so the sum over channels is unrolled. */
static inline __attribute__((always_inline)) int find_peaks(const ds_stretch *s, float *pk, const int ch) {
    const float *sm = s->smooth;
    const float pitch = s->block_pitch;
    int n = 1, start = 0;
    pk[0] = pk[1] = -0.5f;
    pk[2] = LOBE;
    while (start < DS_BANDS) {
        float e = energy_sum(s, start, ch);
        if (e > sm[start]) {
            int end = start, top = start;
            float band = (float)start, bsum = 0, esum = 0, emax = 0;
            do {
                bsum += band * e; esum += e;
                if (e > emax) { emax = e; top = end; }
                ++end; band += 1.0f;
            } while (end < DS_BANDS && (e = energy_sum(s, end, ch)) > sm[end]);
            float pos = bsum / esum;
            const int partial = emax > PEAK_PROMINENCE * sm[top];
            if (partial && s->mapped > 0 && end <= IF_BANDS) pos = peak_frequency(s, start, end, top, pos, esum);
            float out = freq_to_band(pitch * band_to_freq(pos));
            if (pitch > 1.0f) {
                if (pos < 2.0f) out = pos > 1.0f ? pos + (pos - 1.0f) * (out - pos) : pos;
            } else {
                const float least = pos > 1.0f ? 1.0f + 0.1f * (pos - 1.0f) : pos;
                if (out < least) out = least;
            }
            pk[3 * n] = pos;
            pk[3 * n + 1] = out;
            pk[3 * n + 2] = partial ? LOBE : 0;
            ++n;
            start = end;
        }
        ++start;
    }
    return n;
}

/* One stretch of the band map, output bands [b0, b1): input band = b + off + h scale and its gradient, with the
 * smooth step h = r r (3 - 2 r) over r = (b - a) range, held to 0..1 (below a the map moves by off, above the end of
 * the step by off + scale). */
static inline void map_step(ds_map *map, int b0, int b1, float a, float range, float off, float scale, float gscale) {
#if DS_MVE
    static const uint32x4_t bin_at = {0, 2, 4, 6}, grad_at = {1, 3, 5, 7};
    float *dst = (float *)(map + b0);
    float32x4_t vb = vaddq_n_f32((float32x4_t){0.0f, 1.0f, 2.0f, 3.0f}, (float)b0);
    for (int n = b1 - b0; n > 0; n -= 4, dst += 8) {
        const mve_pred16_t p = vctp32q((uint32_t)n); /* the last vector stores only the bands below b1 */
        float32x4_t r = vmulq_n_f32(vsubq_n_f32(vb, a), range);
        r = vminnmq_f32(vmaxnmq_f32(r, vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f));
        const float32x4_t h = vmulq_f32(vfmsq_f32(vdupq_n_f32(3.0f), r, vdupq_n_f32(2.0f)), vmulq_f32(r, r));
        const float32x4_t g = vmulq_f32(vmulq_n_f32(r, 6.0f), vsubq_f32(vdupq_n_f32(1.0f), r));
        vstrwq_scatter_shifted_offset_p_f32(dst, bin_at, vfmaq_n_f32(vaddq_n_f32(vb, off), h, scale), p);
        vstrwq_scatter_shifted_offset_p_f32(dst, grad_at, vfmaq_n_f32(vdupq_n_f32(1.0f), g, gscale), p);
        vb = vaddq_n_f32(vb, 4.0f);
    }
#else
    for (int b = b0; b < b1; ++b) {
        float r = (b - a) * range;
        r = r > 0 ? (r < 1 ? r : 1) : 0;
        const float h = r * r * (3 - 2 * r);
        map[b] = (ds_map){b + off + h * scale, 1 + 6 * r * (1 - r) * gscale};
    }
#endif
}

/* The band map (output band -> input band) from the peaks, which are in the scratch. */
static void update_map(ds_stretch *s) {
    float *pk = (float *)scratch;
    const int n = s->channels == 2 ? find_peaks(s, pk, 2) : find_peaks(s, pk, s->channels);
    int b1 = 0;
    for (int p = 1; p < n; ++p) {
        /* Between two peaks: the lower peak's move up to its rigid width above it, the upper peak's from its rigid
         * width below it, a smooth step in between. The step keeps at least one band, and where the upper peak
         * moves up further than the lower one (scale < 0) enough bands for its flattest gradient,
         * 1 + 1.5 scale / step, to stay at 0.25 (Signalsmith's own minimum, an octave up). Peaks too close for
         * that give up width in proportion. */
        float pin = pk[3 * p - 3], pout = pk[3 * p - 2], wl = pk[3 * p - 1], nin = pk[3 * p], nout = pk[3 * p + 1], wh = pk[3 * p + 2];
        const float gap = nout - pout, off = pin - pout, scale = nin - nout - pin + pout;
        if (wl + wh > 0) {
            float room = gap - 1.0f;
            if (scale < 0 && room > gap + 2.0f * scale) room = gap + 2.0f * scale;
            if (wl + wh > room) {
                const float k = room > 0 ? room / (wl + wh) : 0;
                wl *= k; wh *= k;
            }
        }
        const float a = pout + wl, range = 1 / (nout - wh - a);
        const int b0 = b1; /* ceil(pout): the first band at or above the lower peak */
        b1 = (int)ceilf(nout);
        if (b1 > DS_BANDS) b1 = DS_BANDS;
        map_step(s->map, b0, b1, a, range, off, scale, scale * range);
    }
    /* from the last peak up: its move */
    const float top = pk[3 * n - 3] - pk[3 * n - 2];
    map_step(s->map, (int)pk[3 * n - 2] > 0 ? (int)pk[3 * n - 2] : 0, DS_BANDS, 0, 0, top, 0, 0);
}

/* e^(i pi t / 2) for t in quarter turns: the nearest quarter exactly, the rest (|u| <= 0.5, an eighth of a turn) by
 * the Taylor polynomials of cos and sin in (pi/2) u, error below 4e-6 */
#define QT_C1 -1.2337005501f
#define QT_C2 0.2536695079f
#define QT_C3 -0.0208634807f
#define QT_S0 1.5707963268f
#define QT_S1 -0.6459640975f
#define QT_S2 0.0796926262f
#define QT_S3 -0.0046817541f
static inline ds_cpx quarter_turns(float t) {
    const int q = ifloor(t + 0.5f);
    const float u = t - (float)q, v = u * u;
    const float c = 1.0f + v * (QT_C1 + v * (QT_C2 + v * QT_C3)), sn = u * (QT_S0 + v * (QT_S1 + v * (QT_S2 + v * QT_S3)));
    switch (q & 3) {
    case 0: return (ds_cpx){c, sn};
    case 1: return (ds_cpx){-sn, c};
    case 2: return (ds_cpx){-c, -sn};
    default: return (ds_cpx){sn, -c};
    }
}
#if DS_MVE
/* The same for four lanes from a table: the nearest of TURN_STEPS directions, at most pi / TURN_STEPS = 0.8 mrad
 * off. A partial keeps its move from block to block, so that error repeats: at most 0.006 Hz of pitch (0.2 cent at
 * 55 Hz), against 20 instructions per vector for the polynomial with its quarter-turn selects. */
static inline float32x4x2_t vquarter_turns(float32x4_t t) {
    uint32x4_t k = vreinterpretq_u32_s32(vcvtnq_s32_f32(vmulq_n_f32(t, TURN_STEPS / 4)));
    k = vshlq_n_u32(vandq_u32(k, vdupq_n_u32(TURN_STEPS - 1)), 1);
    float32x4x2_t r;
    r.val[0] = vcvtq_n_f32_s32(vldrhq_gather_shifted_offset_s32(T.turn, k), 15);
    r.val[1] = vcvtq_n_f32_s32(vldrhq_gather_shifted_offset_s32(T.turn + 1, k), 15);
    return r;
}
/* a + (b - a) f on re/im vectors */
static inline float32x4x2_t vlerp_soa(float32x4x2_t a, float32x4x2_t b, float32x4_t f) {
    a.val[0] = vfmaq_f32(a.val[0], vsubq_f32(b.val[0], a.val[0]), f);
    a.val[1] = vfmaq_f32(a.val[1], vsubq_f32(b.val[1], a.val[1]), f);
    return a;
}
#endif
#define QUARTERS_PER_BAND (4.0f * DS_INTERVAL / DS_FFT) /* a band's centre phase over one interval, per band number */

/* Preliminary prediction with the band map: the predicted input and energy at each mapped input band, and the
 * output phase advanced by the input's phase change at that band position and by the phase of the move from there
 * to the output band, a rotation by (output band - input band) intervals of one band's centre phase.
 * The input's phase change at a position between two bands is the two bands' changes (input * conj(previous))
 * interpolated. That is exact for a partial (both bands turn by its frequency) and within 4 degrees for a click
 * (each band turns by its own centre frequency, a quarter turn apart). Signalsmith first turns the previous
 * spectrum by each band's centre phase and interpolates the spectra instead, which is exact for the click but puts
 * a partial up to a quarter band (2.9 Hz) away from where the map sent it. */
static void predict_prelim_mapped(ds_stretch *s, int c) {
    const ds_cpx *prev = previous_spectrum(s, c);
    const float *energy = s->energy[c];
    const ds_cpx *input = s->input[c];
    /* without a new spectrum the previous one is the input itself and the phases stay: no turn */
    const float qo = s->new_spectrum ? QUARTERS_PER_BAND : 0;
#if DS_STORED_PREV
    /* the stored spectrum is in_hop samples old, the output moves on by one interval */
    const float qi = s->new_spectrum ? 4.0f * (float)s->in_hop / DS_FFT : 0;
#endif
#if DS_MVE
    float *pred_energy = s->pred_energy[c];
    ds_cpx *output = s->output[c];
#if !DS_PRED_RECOMPUTE
    ds_cpx *pred_input = s->pred_input[c];
#endif
    float32x4_t vb = {0.0f, 1.0f, 2.0f, 3.0f}; /* the output bands of this vector */
    for (int b = 0; b < DS_BANDS; b += 4) {
        float32x4x2_t m = vld2q_f32((const float *)(s->map + b)); /* bin, grad */
        vband_pos v = vband_split(m.val[0]);
        float32x4_t ea = vldrwq_gather_shifted_offset_z_f32(energy, v.lo, v.plo);
        float32x4_t eb = vldrwq_gather_shifted_offset_z_f32(energy, v.hi, v.phi);
        float32x4_t prev_e = vld1q_f32(pred_energy + b);
        float32x4_t e = vmulq_f32(vfmaq_f32(ea, vsubq_f32(eb, ea), v.f), vmaxnmq_f32(m.val[1], vdupq_n_f32(0)));
        vst1q_f32(pred_energy + b, e);
        float32x4x2_t ia = vgather_cpx(input, v.lo, v.plo), ib = vgather_cpx(input, v.hi, v.phi);
#if !DS_PRED_RECOMPUTE
        vst2q_f32((float *)(pred_input + b), vlerp_soa(ia, ib, v.f));
#endif
        float32x4x2_t tw = vlerp_soa(vcmulc_soa(ia, vgather_cpx(prev, v.lo, v.plo)), vcmulc_soa(ib, vgather_cpx(prev, v.hi, v.phi)), v.f);
#if DS_STORED_PREV
        float32x4_t t = vfmsq_f32(vmulq_n_f32(vaddq_n_f32(vb, 0.5f), qo), vaddq_n_f32(m.val[0], 0.5f), vdupq_n_f32(qi));
#else
        float32x4_t t = vmulq_n_f32(vsubq_f32(vb, m.val[0]), qo);
#endif
        float32x4x2_t ph = vcmul_soa(vcmul_soa(vld2q_f32((const float *)(output + b)), tw), vquarter_turns(t));
        float32x4_t g = vrecip(vaddq_n_f32(vmaxnmq_f32(prev_e, e), NOISE_FLOOR));
        ph.val[0] = vmulq_f32(ph.val[0], g);
        ph.val[1] = vmulq_f32(ph.val[1], g);
        vst2q_f32((float *)(output + b), ph);
        vb = vaddq_n_f32(vb, 4.0f);
    }
#else
    for (int b = 0; b < DS_BANDS; ++b) {
        ds_map m = s->map[b];
        int lo = ifloor(m.bin);
        float f = m.bin - lo, ea, eb;
        ds_cpx ia, ib, pa, pb;
        if (lo >= 0 && lo + 1 < DS_BANDS) {
            ea = energy[lo]; eb = energy[lo + 1];
            ia = input[lo]; ib = input[lo + 1];
            pa = prev[lo]; pb = prev[lo + 1];
        } else {
            ea = (lo < 0 || lo >= DS_BANDS) ? 0 : energy[lo];
            eb = (lo + 1 < 0 || lo + 1 >= DS_BANDS) ? 0 : energy[lo + 1];
            ia = band(input, lo); ib = band(input, lo + 1);
            pa = band(prev, lo); pb = band(prev, lo + 1);
        }
        float prev_e = s->pred_energy[c][b];
        float e = (ea + (eb - ea) * f) * (m.grad > 0 ? m.grad : 0);
        s->pred_energy[c][b] = e;
#if !DS_PRED_RECOMPUTE
        s->pred_input[c][b] = lerp(ia, ib, f);
#endif
        ds_cpx ph = cmul(s->output[c][b], lerp(cmulc(ia, pa), cmulc(ib, pb), f));
#if DS_STORED_PREV
        ph = cmul(ph, quarter_turns((b + 0.5f) * qo - (m.bin + 0.5f) * qi));
#else
        ph = cmul(ph, quarter_turns((b - m.bin) * qo));
#endif
        float g = 1.0f / ((prev_e > e ? prev_e : e) + NOISE_FLOOR);
        s->output[c][b] = (ds_cpx){ph.re * g, ph.im * g};
    }
#endif
}

#endif

/* Main phase prediction, one chunk of CHUNK bands. For each band the phase is predicted from four neighbours:
 *   phase = out[b-1] t1[b] + out[b-L] t2[b] + out[b+1] conj(t1[b+1]) + out[b+L] conj(t2[b+L]),  L = LONG_STEP,
 * with t1[b] = in[b] conj(in(b - tf)) and t2[b] = in[b] conj(in(b - L tf)) (in(x): linear interpolation; with key
 * shift in[b] is the predicted input and the interpolation points follow the band map). t1, t2, the output
 * amplitudes and the cross-channel terms depend on the input only, so they are computed for the whole chunk first
 * (vectorised); the recurrence over bands then runs on those. The chunk tables live in the shared scratch. */
#define CHUNK (DS_BANDS / DS_MAIN_CHUNKS)
#if DS_BANDS % DS_MAIN_CHUNKS || (DS_BANDS / DS_MAIN_CHUNKS) % 4
#error "DS_MAIN_CHUNKS must divide DS_BANDS into chunks of a multiple of 4 bands"
#endif
typedef struct {
    ds_cpx t1[DS_CHANNELS][CHUNK + LONG_STEP], t2[DS_CHANNELS][CHUNK + LONG_STEP];
    ds_cpx back[DS_CHANNELS][CHUNK]; /* the two upper-neighbour terms */
    float amp[DS_CHANNELS][CHUNK];   /* sqrt of the band energy */
    ds_cpx cross[CHUNK];             /* in[1] conj(in[0]) (two channels) */
#if DS_PITCH && DS_PRED_RECOMPUTE
    ds_cpx pin[DS_CHANNELS][CHUNK + LONG_STEP]; /* the mapped input, rebuilt per chunk instead of stored */
#endif
} main_tables;
typedef char main_tables_fit_scratch[sizeof(main_tables) <= sizeof scratch ? 1 : -1];

/* Interpolation at a constant offset below a band: x(j - shift) = x[j + lo] + (x[j + lo + 1] - x[j + lo]) * f. */
typedef struct { int lo; float f; } frac_off;
static inline frac_off make_off(float shift) {
    int lo = ifloor(-shift);
    return (frac_off){lo, -shift - lo};
}

#if DS_PITCH && DS_PRED_RECOMPUTE
/* Rebuild the mapped input for bands [b0, b0+n): the same lerp through s->map that predict_prelim_mapped stores
 * in pred_input when DS_PRED_RECOMPUTE is off. Costs the overlap (LONG_STEP bands) twice, saves 32 KB per
 * instance. dst is indexed from b0, so callers keep using absolute band numbers. */
static void rebuild_pin(const ds_cpx *input, const ds_map *map, ds_cpx *dst, int b0, int n) {
    for (int k = 0; k < n; ++k) {
        ds_map m = map[b0 + k];
        int lo = ifloor(m.bin);
        float f = m.bin - lo;
        ds_cpx ia, ib;
        if (lo >= 0 && lo + 1 < DS_BANDS) {
            ia = input[lo]; ib = input[lo + 1];
        } else {
            ia = band(input, lo); ib = band(input, lo + 1);
        }
        dst[k] = lerp(ia, ib, f);
    }
}
#endif

/* amp[k] = sqrt(e[k]) for n bands (n a multiple of 4) */
static void amp_table(float *amp, const float *e, int n) {
#if DS_VEC
    for (int k = 0; k < n; k += 4) {
        float32x4_t x = vld1q_f32(e + k), y = vreinterpretq_f32_u32(vsubq_u32(vdupq_n_u32(0x5f375a86u), vshrq_n_u32(vreinterpretq_u32_f32(x), 1)));
        float32x4_t hx = vmulq_n_f32(x, 0.5f);
        y = vmulq_f32(y, vfmsq_f32(vdupq_n_f32(1.5f), vmulq_f32(hx, y), y));
        y = vmulq_f32(y, vfmsq_f32(vdupq_n_f32(1.5f), vmulq_f32(hx, y), y));
        vst1q_f32(amp + k, vmulq_f32(x, y));
    }
#else
    for (int k = 0; k < n; ++k) amp[k] = sqrtf(e[k]);
#endif
}

/* t[k] = in[b0 + k] conj(in(b0 + k - shift)) for n bands at a constant offset; bands outside the spectrum read 0 */
static void term_table(ds_cpx *t, const ds_cpx *in, int b0, int n, frac_off o) {
    int k = 0;
    for (; k < n && b0 + k + o.lo < 0; ++k) { /* below the spectrum (first chunk only) */
        int i = b0 + k + o.lo;
        t[k] = cmulc(in[b0 + k], lerp(band(in, i), band(in, i + 1), o.f));
    }
    /* o.lo <= -1, so i + 1 <= b0 + k < DS_BANDS: no check at the top */
#if DS_VEC
    for (; k + 2 <= n; k += 2) {
        const float *p = (const float *)(in + b0 + k + o.lo);
        float32x4_t a = vld1q_f32(p), d = vsubq_f32(vld1q_f32(p + 2), a);
        vst1q_f32((float *)(t + k), vcmulc2(vld1q_f32((const float *)(in + b0 + k)), vfmaq_n_f32(a, d, o.f)));
    }
#endif
    for (; k < n; ++k) {
        int i = b0 + k + o.lo;
        t[k] = cmulc(in[b0 + k], lerp(in[i], in[i + 1], o.f));
    }
}

#if DS_PITCH
/* With key shift: t[k] = pin[b0 + k] conj(in(map[b0 + k] - shift)) */
static void term_table_mapped(ds_cpx *t, const ds_cpx *pin, const ds_cpx *in, const ds_map *map, int b0, int n, float shift) {
    int k = 0;
#if DS_MVE
    for (; k + 4 <= n; k += 4) {
        float32x4x2_t m = vld2q_f32((const float *)(map + b0 + k));
        float32x4x2_t p = vld2q_f32((const float *)(pin + b0 + k));
        vst2q_f32((float *)(t + k), vcmulc_soa(p, vband_frac(in, vband_split(vsubq_n_f32(m.val[0], shift)))));
    }
#endif
    for (; k < n; ++k) t[k] = cmulc(pin[b0 + k], band_frac(in, map[b0 + k].bin - shift));
}
#endif

/* back[k] = out[b+1] conj(t1[b+1]) + out[b+L] conj(t2[b+L]) for the chunk's bands (b = b0 + k): these read outputs
 * the recurrence has not touched yet, so they are summed before it. Bands without those neighbours get the terms
 * that exist. */
static void back_table(ds_cpx *back, const ds_cpx *out, const ds_cpx *t1, const ds_cpx *t2, int b0) {
    const int n = b0 + CHUNK + LONG_STEP <= DS_BANDS ? CHUNK : CHUNK - LONG_STEP; /* bands with both neighbours */
    int k = 0;
#if DS_VEC
    for (; k < n; k += 4) {
        float32x4x2_t a = vcmulc_soa(vld2q_f32((const float *)(out + b0 + k + 1)), vld2q_f32((const float *)(t1 + k + 1)));
        float32x4x2_t b = vcmulc_soa(vld2q_f32((const float *)(out + b0 + k + LONG_STEP)), vld2q_f32((const float *)(t2 + k + LONG_STEP)));
        a.val[0] = vaddq_f32(a.val[0], b.val[0]);
        a.val[1] = vaddq_f32(a.val[1], b.val[1]);
        vst2q_f32((float *)(back + k), a);
    }
#else
    for (; k < n; ++k) {
        ds_cpx a = cmulc(out[b0 + k + 1], t1[k + 1]), b = cmulc(out[b0 + k + LONG_STEP], t2[k + LONG_STEP]);
        back[k] = (ds_cpx){a.re + b.re, a.im + b.im};
    }
#endif
    for (; k < CHUNK; ++k) { /* top of the spectrum */
        int b = b0 + k;
        back[k] = b < DS_BANDS - 1 ? cmulc(out[b + 1], t1[k + 1]) : (ds_cpx){0, 0};
        if (b < DS_BANDS - LONG_STEP) {
            ds_cpx q = cmulc(out[b + LONG_STEP], t2[k + LONG_STEP]);
            back[k].re += q.re; back[k].im += q.im;
        }
    }
}

/* edge = 0: both lower neighbours of band b exist; ch: channel count. Both constant-folded. */
static inline __attribute__((always_inline)) void predict_band(ds_stretch *s, const main_tables *M, const ds_cpx *const *pin, const float *const *pe, int b, int k, int edge, int ch) {
    int mc = 0;
    for (int c = 1; c < ch; ++c)
        if (pe[c][b] > pe[mc][b]) mc = c;
    ds_cpx *out = s->output[mc];
    ds_cpx phase = M->back[mc][k], p;
    if (!edge || b > 0) {
        p = cmul(out[b - 1], M->t1[mc][k]);
        phase.re += p.re; phase.im += p.im;
        if (!edge || b >= LONG_STEP) {
            p = cmul(out[b - LONG_STEP], M->t2[mc][k]);
            phase.re += p.re; phase.im += p.im;
        }
    }
    out[b] = make_output(phase, M->amp[mc][k], pin[mc][b]);
    for (int c = 0; c < ch; ++c) {
        if (c == mc) continue;
        ds_cpx x = ch == 2 ? (mc ? (ds_cpx){M->cross[k].re, -M->cross[k].im} : M->cross[k]) : cmulc(pin[c][b], pin[mc][b]);
        s->output[c][b] = make_output(cmul(out[b], x), M->amp[c][k], pin[c][b]);
    }
}

/* Stereo bands from LONG_STEP up, with everything in locals (the generic loop keeps its pointer tables on the stack). */
static void predict_bands_stereo(ds_stretch *s, const main_tables *M, const ds_cpx *const *pin, const float *const *pe, int b0, int b1, int k0) {
    const ds_cpx *in0 = pin[0], *in1 = pin[1], *t10 = M->t1[0], *t11 = M->t1[1], *t20 = M->t2[0], *t21 = M->t2[1];
    const ds_cpx *bk0 = M->back[0], *bk1 = M->back[1];
    const float *e0 = pe[0], *e1 = pe[1], *a0 = M->amp[0], *a1 = M->amp[1];
    const ds_cpx *cross = M->cross;
    ds_cpx *o0 = s->output[0], *o1 = s->output[1];
    for (int b = b0, k = k0; b < b1; ++b, ++k) {
        const int m = e1[b] > e0[b];
        const ds_cpx *t1 = m ? t11 : t10, *t2 = m ? t21 : t20, *bk = m ? bk1 : bk0, *inm = m ? in1 : in0, *ino = m ? in0 : in1;
        ds_cpx *out = m ? o1 : o0, *oo = m ? o0 : o1;
        ds_cpx p = cmul(out[b - 1], t1[k]), q = cmul(out[b - LONG_STEP], t2[k]);
        ds_cpx phase = {bk[k].re + p.re + q.re, bk[k].im + p.im + q.im};
        ds_cpx y = make_output(phase, (m ? a1 : a0)[k], inm[b]);
        out[b] = y;
        ds_cpx x = m ? (ds_cpx){cross[k].re, -cross[k].im} : cross[k];
        oo[b] = make_output(cmul(y, x), (m ? a0 : a1)[k], ino[b]);
    }
}

static inline __attribute__((always_inline)) void predict_bands(ds_stretch *s, const main_tables *M, const ds_cpx *const *pin, const float *const *pe, int b0, int b1, int ch, int kept) {
    int b = b0;
    for (; b < kept; ++b) /* key shift, first chunk: the bands at frequency zero keep the input's phases (predict_chunk) */
        for (int c = 0; c < ch; ++c) s->output[c][b] = pin[c][b];
    for (; b < b1 && b < LONG_STEP; ++b) predict_band(s, M, pin, pe, b, b - b0, 1, ch); /* first chunk only */
    if (ch == 2) predict_bands_stereo(s, M, pin, pe, b, b1, b - b0);
    else for (; b < b1; ++b) predict_band(s, M, pin, pe, b, b - b0, 0, ch);
}

static void predict_chunk(ds_stretch *s, int chunk) {
    main_tables *M = (main_tables *)scratch;
    const int ch = s->channels, b0 = chunk * CHUNK, b1 = b0 + CHUNK;
    const int n = b1 + LONG_STEP <= DS_BANDS ? CHUNK + LONG_STEP : DS_BANDS - b0; /* bands with t1/t2 */
    const float tf = s->time_factor;
    const ds_cpx *pin[DS_CHANNELS] = {0};
    const float *pe[DS_CHANNELS] = {0};
    for (int c = 0; c < ch; ++c) {
#if DS_PITCH
        if (s->mapped) {
#if DS_PRED_RECOMPUTE
            rebuild_pin(s->input[c], s->map, M->pin[c], b0, n);
            pin[c] = M->pin[c] - b0; /* keep absolute band indexing */
#else
            pin[c] = s->pred_input[c];
#endif
            pe[c] = s->pred_energy[c];
            term_table_mapped(M->t1[c], pin[c], s->input[c], s->map, b0, n, tf);
            term_table_mapped(M->t2[c], pin[c], s->input[c], s->map, b0, n, LONG_STEP * tf);
        } else
#endif
        {
            pin[c] = s->input[c];
            pe[c] = s->energy[c];
            term_table(M->t1[c], pin[c], b0, n, make_off(tf));
            term_table(M->t2[c], pin[c], b0, n, make_off(LONG_STEP * tf));
        }
        amp_table(M->amp[c], pe[c] + b0, CHUNK);
        back_table(M->back[c], s->output[c], M->t1[c], M->t2[c], b0);
    }
    if (ch == 2) {
#if DS_VEC
        for (int k = 0; k < CHUNK; k += 2)
            vst1q_f32((float *)(M->cross + k), vcmulc2(vld1q_f32((const float *)(pin[1] + b0 + k)), vld1q_f32((const float *)(pin[0] + b0 + k))));
#else
        for (int k = 0; k < CHUNK; ++k) M->cross[k] = cmulc(pin[1][b0 + k], pin[0][b0 + k]);
#endif
    }
    int kept = 0;
#if DS_PITCH
    /* Key shift leaves frequency zero and the bands on its lobe in place (update_map). Where it does, the input's
     * own phases are the right ones: a DC offset has to stay real, and a predicted phase lets it drift and fade. */
    if (s->mapped && chunk == 0)
        while (kept < (int)(LOBE + 0.5f) && s->map[kept].bin == (float)kept) ++kept;
#endif
    if (ch == 2) predict_bands(s, M, pin, pe, b0, b1, 2, kept);
    else predict_bands(s, M, pin, pe, b0, b1, ch, kept);
}

/* Relative cost of each step kind (Cortex-M55 instructions / 1000 from bench_prof_qemu; recalibrate with DWT cycles on
 * the board). The scheduler spreads a block's steps over its interval by cost, so each 64-frame call does a similar
 * amount. */
static const uint8_t step_cost[DS_K_STEPS] = {
    [DS_K_ANALYSE] = 67, [DS_K_SMOOTH] = 18, [DS_K_MAP] = 99,
#if DS_STORED_PREV
    [DS_K_PRELIM] = 21, [DS_K_PRELIM_MAPPED] = 81, /* no re-analysis */
#else
    [DS_K_PRELIM] = 88, [DS_K_PRELIM_MAPPED] = 146,
#endif
    [DS_K_MAIN] = 20, [DS_K_MAIN_MAPPED] = 21, [DS_K_SYNTH] = 73,
};

/* Steps of one block, in order: [analyse x ch] [key shift: smooth x3, band map] [prelim x ch (re-analyses the
 * previous block)] [main x DS_MAIN_CHUNKS] [synth x ch]. */
static void plan_block(ds_stretch *s) {
    const int ch = s->channels;
    int n = 0;
    uint32_t cost = 0;
#define ADD_STEP(kind, arg) \
    do { \
        s->plan[n] = (ds_step){kind, arg}; \
        s->plan_mid[n] = (uint16_t)(cost + step_cost[kind] / 2); \
        cost += step_cost[kind]; \
        ++n; \
    } while (0)
    if (s->new_spectrum)
        for (int c = 0; c < ch; ++c) ADD_STEP(DS_K_ANALYSE, c);
    int mapped = 0;
#if DS_PITCH
    mapped = s->mapped;
    if (mapped) {
        for (int i = 0; i < 3; ++i) ADD_STEP(DS_K_SMOOTH, i);
        ADD_STEP(DS_K_MAP, 0);
    }
#endif
    for (int c = 0; c < ch; ++c) ADD_STEP(mapped ? DS_K_PRELIM_MAPPED : DS_K_PRELIM, c);
    for (int i = 0; i < DS_MAIN_CHUNKS; ++i) ADD_STEP(mapped ? DS_K_MAIN_MAPPED : DS_K_MAIN, i);
    for (int c = 0; c < ch; ++c) ADD_STEP(DS_K_SYNTH, c);
#undef ADD_STEP
    s->steps = n;
    s->plan_cost = cost;
}

static void run_step(ds_stretch *s, ds_step st) {
    switch (st.kind) {
    case DS_K_ANALYSE:
#if DS_STORED_PREV
        memcpy(s->prev_input[st.arg], s->input[st.arg], sizeof s->input[st.arg]);
#endif
#if DS_PITCH
        if (s->mapped > 0) keep_old_spectrum(s, st.arg); /* key shift measures the peak frequencies against it */
#endif
        analyse(s, st.arg, 0, s->input[st.arg]);
        break;
    case DS_K_PRELIM: predict_prelim(s, st.arg); break;
#if DS_PITCH
    case DS_K_SMOOTH: smooth_energy(s, st.arg); break;
    case DS_K_MAP: update_map(s); break;
    case DS_K_PRELIM_MAPPED: predict_prelim_mapped(s, st.arg); break;
#endif
    case DS_K_MAIN:
    case DS_K_MAIN_MAPPED: predict_chunk(s, st.arg); break;
    case DS_K_SYNTH: synthesise(s, st.arg); break;
    }
}

/* Output normalisation: the sum of squared windows over the blocks that overlap an output sample, which is 2 in
 * steady state (the window is normalised and the inverse FFT gains 2). After a reset, a seek or silence it is
 * computed per sample from the recent block starts, as Signalsmith's window-product buffer would hold it,
 * including its 10 % prime of the steady-state overlap that is read once after a reset. */
static float norm_denominator(const ds_stretch *s) {
    const uint32_t r = s->reads;
    float d = ALMOST_ZERO;
    if (s->prime_left > 0) {
        float p = 0;
        for (int i = DS_BLOCK - s->prime_left; i < DS_BLOCK; i += DS_INTERVAL) p += T.window[i] * T.window[i] * 2.0f;
        d += p * 0.1f;
    }
    for (int k = 0; k < s->nstarts; ++k) {
        uint32_t i = r - s->starts[k] - DS_INTERVAL; /* this sample's index in block k's window (wraps if before) */
        if (i < DS_BLOCK) d += T.window[i] * T.window[i] * 2.0f;
    }
    return d;
}

static void note_block_start(ds_stretch *s) {
    for (int k = DS_STARTS - 1; k > 0; --k) s->starts[k] = s->starts[k - 1];
    s->starts[0] = s->reads;
    if (s->nstarts < DS_STARTS) ++s->nstarts;
    /* steady: the COVER blocks before this one started exactly one interval apart, any older ones no later */
    int steady = s->prime_left == 0;
    for (int k = 1; k < DS_STARTS && steady; ++k) {
        int32_t late = (int32_t)(s->starts[k] - (s->reads - (uint32_t)k * DS_INTERVAL));
        if (k <= COVER) steady = k < s->nstarts && late == 0;
        else if (k < s->nstarts) steady = late <= 0;
    }
    s->steady = steady;
}

void ds_reset(ds_stretch *s) {
    int ch = s->channels;
#if DS_PITCH
    float pitch = s->pitch;
#endif
    memset(s, 0, sizeof *s);
    s->channels = ch;
#if DS_PITCH
    s->pitch = pitch;
#endif
    s->in_pos = DS_BLOCK;
    s->out_pos = DS_INTERVAL;
    s->prime_left = DS_BLOCK - DS_INTERVAL;
    s->since_last = 1 << 30;
    s->prev_input_offset = -1;
    s->silence_first = 1;
}

void ds_init(ds_stretch *s, int channels) {
    init_tables();
    s->channels = channels < 1 ? 1 : (channels > DS_CHANNELS ? DS_CHANNELS : channels);
#if DS_PITCH
    s->pitch = 1.0f;
#endif
    ds_reset(s);
}

void ds_set_pitch(ds_stretch *s, float factor) {
#if DS_PITCH
    if (!(factor > 0.25f)) factor = 0.25f; /* also catches NaN */
    if (factor > 4.0f) factor = 4.0f;
    s->pitch = fabsf(factor - 1.0f) < 1e-4f ? 1.0f : factor;
#else
    (void)s; (void)factor;
#endif
}

int ds_input_latency(void) { init_tables(); return DS_BLOCK - T.offset; }
int ds_output_latency(void) { init_tables(); return T.offset + DS_INTERVAL; }
int ds_seek_length(void) { return DS_BLOCK + DS_INTERVAL; }

static void write_input(ds_stretch *s, const float *const *in, int from, int to) {
    int len = to - from;
    if (len > DS_BLOCK + DS_INTERVAL) len = DS_BLOCK + DS_INTERVAL;
    if (len <= 0) return;
    for (int c = 0; c < s->channels; ++c) {
        const float *src = in[c] + to - len;
        int p = s->in_pos, n1 = len < DS_IN_LEN - p ? len : DS_IN_LEN - p;
#if DS_IN16
        for (int i = 0; i < n1; ++i) s->in[c][p + i] = ds_in_store(src[i]);
        for (int i = n1; i < len; ++i) s->in[c][i - n1] = ds_in_store(src[i]);
#else
        memcpy(s->in[c] + p, src, (size_t)n1 * sizeof(float));
        memcpy(s->in[c], src + n1, (size_t)(len - n1) * sizeof(float));
#endif
    }
    s->in_pos = (s->in_pos + len) % DS_IN_LEN;
}

void ds_stagger(ds_stretch *s, int frames) { s->since_last = DS_INTERVAL - (frames % DS_INTERVAL); }

void ds_seek(ds_stretch *s, const float *const *in, int frames, float rate) {
    int start = frames > DS_BLOCK + DS_INTERVAL ? frames - (DS_BLOCK + DS_INTERVAL) : 0;
    float energy = 0;
    for (int c = 0; c < s->channels; ++c) {
        int p = s->in_pos;
        for (int i = start; i < frames; ++i) {
            float v = in[c][i];
            energy += v * v;
            s->in[c][p] = ds_in_store(v);
            if (++p == DS_IN_LEN) p = 0;
        }
    }
    s->in_pos = (s->in_pos + frames - start) % DS_IN_LEN;
    if (energy >= NOISE_FLOOR) { s->silence = 0; s->silence_first = 1; }
    s->did_seek = 1;
    s->seek_time_factor = (rate * DS_INTERVAL > 1) ? 1 / rate : (float)DS_INTERVAL;
}

void ds_process(ds_stretch *s, const float *const *in, int in_frames, float *const *out, int out_frames) {
#ifdef DS_PROF
    uint32_t prof_t0 = bench_cycles(), prof_steps = 0;
#endif
    const int ch = s->channels;
    int copied = 0;
    float energy = 0;
    for (int c = 0; c < ch; ++c)
        for (int i = 0; i < in_frames; ++i) energy += in[c][i] * in[c][i];

    if (energy < NOISE_FLOOR) {
        if (s->silence >= 2u * DS_BLOCK) {
            if (s->silence_first) {
                s->silence_first = 0;
                s->since_last = 1 << 30;
                s->step = s->steps = 0;
                memset(s->input, 0, sizeof s->input);
                memset(s->output, 0, sizeof s->output);
                memset(s->energy, 0, sizeof s->energy);
#if DS_STORED_PREV
                memset(s->prev_input, 0, sizeof s->prev_input);
#endif
#if DS_PITCH
                memset(s->pred_energy, 0, sizeof s->pred_energy);
#endif
            }
            for (int i = 0; i < out_frames; ++i)
                for (int c = 0; c < ch; ++c) out[c][i] = in_frames > 0 ? in[c][i % in_frames] : 0;
            write_input(s, in, 0, in_frames);
            return;
        }
        s->silence += in_frames;
    } else {
        s->silence = 0;
        s->silence_first = 1;
    }

    for (int o = 0; o < out_frames;) {
        if (s->since_last >= DS_INTERVAL) { /* start a new block */
            s->step = 0;
            s->since_last = 0;
            int in_off = (int)lroundf(o * (float)in_frames / out_frames);
            int in_interval = in_off - s->prev_input_offset;
            s->prev_input_offset = in_off;
            write_input(s, in, copied, in_off);
            copied = in_off;
            s->stash_pos = s->in_pos;
            s->synth_pos = wrap(s->out_pos + DS_INTERVAL, DS_OUT_LEN);
            s->new_spectrum = s->did_seek || in_interval > 0;
            float tf = s->did_seek ? s->seek_time_factor : (float)DS_INTERVAL / (in_interval > 1 ? in_interval : 1);
#if DS_STORED_PREV
            s->in_hop = s->did_seek ? (int)lroundf(DS_INTERVAL / s->seek_time_factor) : in_interval;
#endif
            /* shortcut: Signalsmith randomises phases beyond 2x stretch; keylock range is +-16 %, so clamp instead */
            s->time_factor = tf < 0.5f ? 0.5f : (tf > 2.0f ? 2.0f : tf);
#if DS_PITCH
            s->block_pitch = s->pitch;
            /* key shift on: the input hop since the previous analysis, for the peak frequencies. -1 where that
             * analysis is not this far behind (after a seek), there is no new one, or the hop is too long to tell
             * which band a phase advance belongs to (beyond rate 3) */
            s->mapped = s->pitch == 1.0f ? 0 : (!s->did_seek && in_interval > 0 && in_interval <= 3 * DS_FFT / 4 ? in_interval : -1);
#endif
            s->did_seek = 0;
            plan_block(s);
            note_block_start(s);
        }
        int n = DS_INTERVAL - s->since_last;
        if (n > out_frames - o) n = out_frames - o;
        s->since_last += n;
        /* run the steps whose cost midpoint falls within the share of the interval elapsed (all by its end) */
        const uint32_t budget = (uint32_t)((uint64_t)s->plan_cost * s->since_last / DS_INTERVAL);
        const int last = s->since_last >= DS_INTERVAL;
        while (s->step < s->steps && (last || s->plan_mid[s->step] <= budget)) {
#ifdef DS_PROF
            uint32_t t = bench_cycles();
            ds_step st = s->plan[s->step++];
            run_step(s, st);
            uint32_t d = bench_cycles() - t;
            ds_prof_add(st.kind, d);
            prof_steps += d;
#else
            run_step(s, s->plan[s->step++]);
#endif
        }
        if (s->steady) {
            for (int c = 0; c < ch; ++c) { /* two contiguous runs of the ring (plain loops: the compiler vectorises) */
                float *src = s->out[c], *dst = out[c] + o;
                int p = s->out_pos, n1 = n < DS_OUT_LEN - p ? n : DS_OUT_LEN - p;
                for (int i = 0; i < n1; ++i) { dst[i] = src[p + i] * 0.5f; src[p + i] = 0; }
                for (int i = n1; i < n; ++i) { dst[i] = src[i - n1] * 0.5f; src[i - n1] = 0; }
            }
            s->out_pos = (s->out_pos + n) % DS_OUT_LEN;
            s->reads += (uint32_t)n;
            o += n;
        } else {
            for (int i = 0; i < n; ++i, ++o) {
                int p = s->out_pos;
                float inv = 1.0f / norm_denominator(s);
                for (int c = 0; c < ch; ++c) {
                    out[c][o] = s->out[c][p] * inv;
                    s->out[c][p] = 0;
                }
                if (++s->out_pos == DS_OUT_LEN) s->out_pos = 0;
                ++s->reads;
                if (s->prime_left > 0) --s->prime_left;
            }
        }
    }
    write_input(s, in, copied, in_frames);
    s->prev_input_offset -= in_frames;
#ifdef DS_PROF
    ds_prof_add(DS_K_IO, bench_cycles() - prof_t0 - prof_steps);
#endif
}
