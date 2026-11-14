/* deck-stretch: real-time time-stretch (keylock) for DECK001.
 * C port of Signalsmith Stretch 1.3.2 (MIT, Geraint Luff / Signalsmith Audio Ltd): time-stretch and pitch shift
 * (key shift), no formant processing. Static memory only; the same code builds on PC and Cortex-M85 (CMSIS-DSP FFT).
 * Computation is split across each analysis interval, so every 64-frame call does a similar amount of work.
 * The time-stretch is Signalsmith's arithmetic. The key shift keeps its structure (spectral peaks, a band map
 * between them) but measures each partial's frequency and moves it exactly, see ds_stretch.c. */
#ifndef DS_STRETCH_H
#define DS_STRETCH_H

#include <stdint.h>

#ifndef DS_CHANNELS
#define DS_CHANNELS 2     /* channels per instance (one stereo stem) */
#endif
#ifndef DS_BLOCK
#define DS_BLOCK 4096     /* analysis/synthesis window length, samples */
#endif
#ifndef DS_INTERVAL
#define DS_INTERVAL 1024  /* hop between spectra, output samples */
#endif
#ifndef DS_FFT
#define DS_FFT 4096       /* power of two >= DS_BLOCK (CMSIS-DSP complex FFT of DS_FFT/2 points, max 4096) */
#endif
#ifndef DS_PITCH
#define DS_PITCH 1        /* 1 = key shift supported (+0.4 MB per 8 instances); 0 = time-stretch only */
#endif
#ifndef DS_MAIN_CHUNKS
#define DS_MAIN_CHUNKS 16 /* the main phase prediction is split into this many steps */
#endif
#ifndef DS_STORED_PREV
#define DS_STORED_PREV 0  /* 0 = re-analyse the block one interval back for the phase prediction (exact at any rate,
                             one extra FFT per channel and block); 1 = keep the previously analysed spectrum instead,
                             as Signalsmith does (+32 KB per instance, about 30 % less CPU, Signalsmith's quality) */
#endif
#ifndef DS_IN16
#define DS_IN16 0         /* 1 = keep the input history as int16 with 6 dB of headroom (−32 KB per instance,
                             −256 KB for two players; input quantised at −84 dBFS, see README) */
#endif
#ifndef DS_PRED_RECOMPUTE
#define DS_PRED_RECOMPUTE 0 /* 1 = rebuild the mapped input per chunk from `input` and the map instead of storing
                               it (−32 KB per instance when DS_PITCH=1; the chunk overlap is computed twice) */
#endif
#if DS_IN16
typedef int16_t ds_in_t;
#define DS_IN16_TO 16384.0f                  /* ±2.0 full scale: 6 dB of headroom over a 0 dBFS stem */
#define DS_IN16_FROM (1.0f / DS_IN16_TO)
static inline ds_in_t ds_in_store(float v) { /* round to nearest, saturate */
    float x = v * DS_IN16_TO;
    if (x > 32767.0f) x = 32767.0f;
    if (x < -32768.0f) x = -32768.0f;
    return (ds_in_t)(x < 0 ? x - 0.5f : x + 0.5f);
}
#else
typedef float ds_in_t;
#define ds_in_store(v) (v)
#endif
#define DS_BANDS (DS_FFT / 2)
#ifndef DS_IN_SPARE
#define DS_IN_SPARE 4     /* intervals of input history beyond the block: 4 covers rates up to 2x */
#endif
#define DS_IN_LEN (DS_BLOCK + DS_IN_SPARE * DS_INTERVAL) /* input history while a block is pending */
#define DS_OUT_LEN (DS_BLOCK + DS_INTERVAL)
#define DS_STARTS ((DS_BLOCK + DS_INTERVAL - 1) / DS_INTERVAL + 2) /* block starts kept for output normalisation */
#define DS_MAX_STEPS (3 * DS_CHANNELS + 4 + DS_MAIN_CHUNKS)

typedef struct { float re, im; } ds_cpx; /* same layout as CMSIS-DSP interleaved complex */
typedef struct { float bin, grad; } ds_map; /* output band -> input band (fractional) and local frequency gradient */
typedef struct { uint8_t kind, arg; } ds_step;

typedef struct ds_stretch {
    int channels;
    /* input ring: logical write position in_pos, the position a pending block analyses is stash_pos */
    ds_in_t in[DS_CHANNELS][DS_IN_LEN]; /* with DS_IN16 this is int16 and half the size */
    int in_pos, stash_pos;
    /* output ring: read at out_pos; a pending block is synthesised at synth_pos (one interval ahead) */
    float out[DS_CHANNELS][DS_OUT_LEN];
    int out_pos, synth_pos;
    /* output normalisation: frames read since reset, `reads` at the latest block starts (newest first) */
    uint32_t reads, starts[DS_STARTS];
    int nstarts, prime_left, steady;
    /* phase vocoder state per band */
    ds_cpx input[DS_CHANNELS][DS_BANDS], output[DS_CHANNELS][DS_BANDS];
    float energy[DS_CHANNELS][DS_BANDS];
#if DS_STORED_PREV
    ds_cpx prev_input[DS_CHANNELS][DS_BANDS]; /* the spectrum analysed for the previous block */
    int in_hop;                               /* input samples between that analysis and the current one */
#endif
#if DS_PITCH
    /* key shift: output-band prediction (input value and energy at the mapped input band), the band map, and the
     * smoothed input energy the peaks are found against. From the end of one block's prediction until the next
     * map is built, the map's memory holds the low bands of the previous spectrum (ds_stretch.c, OLD_SPECTRUM). */
    float pred_energy[DS_CHANNELS][DS_BANDS];
#if !DS_PRED_RECOMPUTE
    ds_cpx pred_input[DS_CHANNELS][DS_BANDS];
#endif
    ds_map map[DS_BANDS];
    float smooth[DS_BANDS];
    float pitch, block_pitch, smooth_state; /* frequency factor requested / latched for this block */
    int mapped; /* 0: no key shift in this block. Otherwise the band map is in use: > 0 is the input hop since the
                   previous analysis in samples (the peak frequencies are measured over it), -1 says there is none */
#endif
    /* block scheduler: this block's steps, each run once the share of the interval elapsed reaches its cost midpoint */
    ds_step plan[DS_MAX_STEPS];
    uint16_t plan_mid[DS_MAX_STEPS];
    uint32_t plan_cost;
    int since_last, step, steps;
    int new_spectrum;
    float time_factor;
    int prev_input_offset, did_seek;
    float seek_time_factor;
    uint32_t silence;
    int silence_first;
} ds_stretch;

void ds_init(ds_stretch *s, int channels);
void ds_reset(ds_stretch *s);
/* Internal position (centre of the analysed block) is this many samples behind the last input supplied. */
int ds_input_latency(void);
/* Output is delayed by this many output samples. */
int ds_output_latency(void);
/* Preload input history (ideally ds_seek_length() frames ending at the new position) without producing output.
 * Appends to the history, so it can be fed in pieces (consecutive calls); after ds_reset the history before the
 * first piece is silence. */
void ds_seek(ds_stretch *s, const float *const *in, int frames, float rate);
int ds_seek_length(void);
/* Delay the next block by `frames` output frames (< DS_INTERVAL). Staggers instances so their heavy steps
 * land in different calls; output timing is unchanged. Call after ds_reset/ds_seek. */
void ds_stagger(ds_stretch *s, int frames);
/* Key shift: output frequencies = input frequencies * factor (2^(semitones/12)), tempo unchanged. Takes effect from
 * the next block (every DS_INTERVAL output frames); the factor is clamped to [0.25, 4]. 1 = off (no extra work).
 * Survives ds_reset. Quality is best within about +-7 semitones. A steady partial from 55 Hz up lands within
 * 1 cent (pc/pitch_test.c). Frequency zero stays put: content below 18 Hz is not shifted, going up the shift
 * reaches its full size at 29 Hz, and going down nothing ends up below 18 Hz. No-op when built with DS_PITCH 0. */
void ds_set_pitch(ds_stretch *s, float factor);
/* Consume in_frames of input, produce out_frames of output. Rate = in_frames/out_frames, clamped to [0.5, 2]. */
void ds_process(ds_stretch *s, const float *const *in, int in_frames, float *const *out, int out_frames);

#endif
