/* Force-included (/FI) by build.rs when the compiler is MSVC. ds_stretch.c uses three GCC/Clang spellings:
 * __attribute__((aligned(32))) on the FFT scratch, noinline/always_inline on a few functions, and __thread for the
 * thread-local scratch (DS_THREAD_LOCAL). MSVC has no __attribute__: it is dropped (alignment only matters for the
 * Helium and NEON paths, which an x86-64 MSVC build never takes; the inline hints only affect speed), and __thread
 * becomes MSVC's thread-local storage. No arithmetic changes. */
#ifndef DS_MSVC_H
#define DS_MSVC_H
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#define __thread __declspec(thread)
#endif
#endif
