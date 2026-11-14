//! Builds the C engine (csrc/ds_stretch.c) and the six CMSIS-DSP files it uses into a static library.
//!
//! The engine is built exactly as the deck-stretch repository builds its host flavours: the default configuration
//! (Reference prediction, key shift on, float history), no fast-math, and DS_THREAD_LOCAL so that instances may run
//! on different threads. On aarch64 (Apple silicon) the engine selects its NEON paths by itself; on x86-64 it is the
//! scalar reference build.

use std::env;
use std::path::PathBuf;

const CMSIS: &[&str] = &[
    "Source/TransformFunctions/arm_cfft_f32.c",
    "Source/TransformFunctions/arm_cfft_init_f32.c",
    "Source/TransformFunctions/arm_cfft_radix8_f32.c",
    "Source/TransformFunctions/arm_bitreversal2.c",
    "Source/CommonTables/arm_common_tables.c",
    "Source/CommonTables/arm_const_structs.c",
];

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("csrc");
    let dsp = root.join("cmsis-dsp");
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");

    let mut b = cc::Build::new();
    b.file(root.join("ds_stretch.c"))
        .file(root.join("ds_ffi.c"))
        .files(CMSIS.iter().map(|f| dsp.join(f)))
        .include(&root)
        .include(dsp.join("Include"))
        .include(dsp.join("PrivateInclude"))
        // CMSIS-DSP without CMSIS-Core (host build), as in the engine's own CMakeLists.txt
        .define("__GNUC_PYTHON__", None)
        .define("DS_THREAD_LOCAL", "1")
        .opt_level(3)
        .warnings(false);
    if msvc {
        // The engine is written for GCC and Clang: ds_msvc.h maps their attributes and thread-local storage to
        // MSVC's. /Gw lets the linker drop the CMSIS tables the engine does not use.
        b.flag(format!("/FI{}", root.join("ds_msvc.h").display()))
            .flag("/std:c11")
            .flag("/Gw");
    } else {
        b.flag("-std=c11").flag("-fno-math-errno");
    }
    b.compile("deckstretch");

    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-changed=build.rs");
}
