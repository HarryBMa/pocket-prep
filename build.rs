// Compiles the Pulse beat tracker (C++17, no libraries) into the app. Same code as the DECK001 firmware.
fn main() {
    tauri_build::build();

    let files = ["native/pulse/pulse_beat.cpp", "native/pulse/pulse_grid.cpp", "native/pulse/pulse_map.cpp", "native/pulse/pulse_ffi.cpp"];
    let mut b = cc::Build::new();
    b.cpp(true).std("c++17").include("native/pulse");
    for f in files {
        b.file(f);
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-changed=native/pulse/pulse_beat.h");
    println!("cargo:rerun-if-changed=native/pulse/pulse_grid.h");
    println!("cargo:rerun-if-changed=native/pulse/pulse_map.h");
    println!("cargo:rerun-if-changed=native/pulse/map001.pmw");
    println!("cargo:rerun-if-changed=native/pulse/pulse_weights.h");
    if b.get_compiler().is_like_msvc() {
        b.flag("/O2").flag("/fp:fast");
    } else {
        // GCC and Clang (macOS and Linux): -O3 -ffast-math, as in the firmware build.
        b.opt_level(3).flag("-ffast-math");
    }
    b.compile("pulse");

    // Needle (NEEDLE001), the deck's stem separator: the same C++ as the firmware, weights compiled in
    // (src/needle.rs include_bytes!s needle001.nwt). Same flags as Pulse: without them it is several times slower.
    let mut n = cc::Build::new();
    n.cpp(true).std("c++17").include("native/needle");
    // needle_vad: NEEDLE001's vocal stage (vocal activity and entries, for suggested cues), no dependency on the separator.
    for f in ["native/needle/needle.cpp", "native/needle/needle_ffi.cpp", "native/needle/needle_vad.cpp", "native/needle/needle_vad_ffi.cpp"] {
        n.file(f);
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-changed=native/needle/needle.h");
    for h in ["needle_vad.h", "needle_vad_params.h"] { println!("cargo:rerun-if-changed=native/needle/{h}"); }
    println!("cargo:rerun-if-changed=native/needle/needle001.nwt");
    if n.get_compiler().is_like_msvc() {
        n.flag("/O2").flag("/fp:fast");
    } else {
        n.opt_level(3).flag("-ffast-math");
    }
    n.compile("needle");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=pthread");   // std::thread on older glibc
    }
}
