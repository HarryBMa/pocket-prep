/* Size and alignment of ds_stretch for the Rust side, which allocates the struct itself (src/lib.rs). */
#include <stddef.h>
#include "ds_stretch.h"

struct ds_ffi_align_probe { char c; ds_stretch s; };

size_t ds_ffi_sizeof(void) { return sizeof(ds_stretch); }
size_t ds_ffi_alignof(void) { return offsetof(struct ds_ffi_align_probe, s); }
