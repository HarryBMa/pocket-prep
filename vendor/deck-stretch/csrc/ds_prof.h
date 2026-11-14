/* Step kinds of ds_stretch, and its optional step profiler (build with -DDS_PROF; bench_prof uses it). Cycles
 * come from bench_cycles() (x86 TSC on PC, DWT CYCCNT on Cortex-M). Without DS_PROF: no code, no memory. */
#ifndef DS_PROF_H
#define DS_PROF_H

#include <stdint.h>

enum {
    DS_K_ANALYSE,        /* window + forward FFT of the new block, one channel */
    DS_K_SMOOTH,         /* key shift: energy sum and smoothing passes */
    DS_K_MAP,            /* key shift: spectral peaks and band map */
    DS_K_PRELIM,         /* re-analyse the previous block (window + FFT) + preliminary phase prediction, one channel */
    DS_K_PRELIM_MAPPED,  /* the same with the key-shift band map */
    DS_K_MAIN,           /* phase prediction from neighbouring bands, one chunk of bands, both channels */
    DS_K_MAIN_MAPPED,    /* the same with the band map */
    DS_K_SYNTH,          /* inverse FFT + window + overlap-add, one channel */
    DS_K_STEPS,
    DS_K_FFT_FWD = DS_K_STEPS, /* nested: inside ANALYSE / PRELIM */
    DS_K_FFT_INV,        /* nested: inside SYNTH */
    DS_K_IO,             /* ds_process outside the steps: input copy, output normalisation, silence check */
    DS_K_N
};

#ifdef DS_PROF
typedef struct {
    uint64_t cycles[DS_K_N];
    uint32_t count[DS_K_N];
    uint32_t call_cycles[DS_K_N]; /* since the bench last cleared it (one player call) */
    uint16_t call_count[DS_K_N];
} ds_prof_t;

extern ds_prof_t ds_prof;
uint32_t bench_cycles(void);

static inline void ds_prof_add(int k, uint32_t dt) {
    ds_prof.cycles[k] += dt;
    ds_prof.count[k]++;
    ds_prof.call_cycles[k] += dt;
    ds_prof.call_count[k]++;
}
#endif

#endif
