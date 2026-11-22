// C ABI for the vocal-activity stage (needle_vad.h), for DKPRP (Rust). Vad ABI 1 (22 Nov 2026).
//
// Ownership: every pointer passed in is the caller's and is only read during the call. A char* that
// needle_vad_analyze returns, and the message it puts in *error, belong to the library until the caller hands them
// back with needle_vad_free, and only with it (needle_vad_free(NULL) does nothing). needle_vad_entries writes into
// the caller's own arrays and allocates nothing the caller sees. Nothing here is for an audio thread.
#include "needle_vad.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace {

char* dup(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

void fail(char** error, const std::string& why) { if (error) *error = dup(why); }

// The stems model as contract 0.2 writes it ("NEEDLE001", "htdemucs", "roformer"), from that or from the engine
// names DKPRP uses ("needle001", "htdemucs_ft"); empty for a name the stage has no numbers for.
std::string stemsModel(const char* name) {
    std::string s;
    for (const char* p = name; p && *p; ++p) s += char(std::tolower(static_cast<unsigned char>(*p)));
    if (s == "needle001") return "NEEDLE001";
    if (s == "htdemucs" || s == "htdemucs_ft") return "htdemucs";
    if (s == "roformer") return "roformer";
    return "";
}

std::string base64(const std::vector<std::uint8_t>& b) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (std::size_t i = 0; i < b.size(); i += 3) {
        const unsigned v = unsigned(b[i]) << 16 | (i + 1 < b.size() ? unsigned(b[i + 1]) << 8 : 0u) | (i + 2 < b.size() ? unsigned(b[i + 2]) : 0u);
        o += t[v >> 18]; o += t[v >> 12 & 63];
        o += i + 1 < b.size() ? t[v >> 6 & 63] : '=';
        o += i + 2 < b.size() ? t[v & 63] : '=';
    }
    return o;
}

std::string num(double v, int decimals) { char b[40]; std::snprintf(b, sizeof b, "%.*f", decimals, v); return b; }

std::string regionsJson(const std::vector<needle::VocalRegion>& r) {
    std::string o = "[";
    for (std::size_t i = 0; i < r.size(); ++i)
        o += std::string(i ? "," : "") + "{\"in_ms\":" + std::to_string(r[i].inMs) + ",\"out_ms\":" + std::to_string(r[i].outMs) + ",\"confidence\":" + num(r[i].confidence, 3) + "}";
    return o + "]";
}

}  // namespace

extern "C" {

int needle_vad_abi_version(void) { return 1; }

// Runs the stage on a vocal stem and its mix and returns JSON:
//   {"vocals": <the `vocals` object of contract 0.2 section 4>, "entries": [{"in_ms","out_ms","confidence"}, ...]}
// "vocals" has stems_model, method, tag, sung_fraction, hop_ms, activity (base64), regions, sections, partial and is
// ready for POCKETDECK/analysis. "entries" is not part of that file: the vocal entries after a gap of gap_ms (the
// in_ms) and the ends before one (the out_ms), for suggested cues; empty when gap_ms <= 0.
//
// stems_model: "NEEDLE001", "htdemucs" or "roformer" (also "needle001", "htdemucs_ft"; case does not matter). Any
//   other name is an error: there is no fallback to another model's numbers.
// stem, mix: interleaved float PCM of the vocal stem and of the mix it was separated from, the same `frames` and
//   `channels` (1 or 2), sample-aligned, at 44100 Hz (the stems file's rate; rate must be 44100). The mix may be the
//   sum of the four stems.
// sections_ms: n_sections pairs (start_ms, end_ms), e.g. the phrases; NULL or 0 = "sections": null.
// partial_ms: NULL, or two ints (start_ms, end_ms) when the stems cover only that range (0.2 N4): then regions and
//   activity outside it are dropped, tag and sung_fraction describe the range, sections not inside it are left out.
// Returns NULL on an error and, when error is not NULL, puts the reason in *error (else *error is set to NULL).
// Free the result and the reason with needle_vad_free.
char* needle_vad_analyze(const char* stems_model, const float* stem, const float* mix, std::size_t frames, int channels, int rate,
                         const int* sections_ms, int n_sections, const int* partial_ms, int gap_ms, char** error) {
    if (error) *error = nullptr;
    try {
        const std::string model = stemsModel(stems_model);
        if (model.empty()) { fail(error, std::string("needle vad: unknown stems model \"") + (stems_model ? stems_model : "") + "\" (known: NEEDLE001, htdemucs, roformer)"); return nullptr; }
        if (!stem || !mix || frames == 0) { fail(error, "needle vad: no audio"); return nullptr; }
        if (channels != 1 && channels != 2) { fail(error, "needle vad: channels must be 1 or 2"); return nullptr; }
        if (rate != 44100) { fail(error, "needle vad: audio must be at 44100 Hz"); return nullptr; }
        if (n_sections < 0 || (n_sections > 0 && !sections_ms)) { fail(error, "needle vad: bad sections"); return nullptr; }
        if (partial_ms && partial_ms[1] <= partial_ms[0]) { fail(error, "needle vad: bad partial range"); return nullptr; }
        // Read in place (no copy of the audio): the right channel is one sample on, or the same for mono.
        needle::VocalActivity v = needle::vocalActivity(
            needle::vocalFeatures(stem, stem + channels - 1, mix, mix + channels - 1, frames, std::size_t(channels)), frames, model);
        const int durationMs = int(std::lround(double(frames) * 1000.0 / 44100.0));
        if (partial_ms) {                                             // keep only what lies in the covered range
            const int a = std::max(0, partial_ms[0]), b = std::min(durationMs, partial_ms[1]);
            std::vector<needle::VocalRegion> kept;
            for (needle::VocalRegion r : v.regions) {
                r.inMs = std::max(r.inMs, a); r.outMs = std::min(r.outMs, b);
                if (r.outMs > r.inMs) kept.push_back(r);
            }
            v.regions.swap(kept);
            for (std::size_t s = 0; s < v.activity.size(); ++s) if (int(s + 1) * 100 <= a || int(s) * 100 >= b) v.activity[s] = 0;
            v.sungFraction = needle::sungFraction(v.regions, a, b);
            v.tag = needle::vocalTag(v.sungFraction);
        }
        std::string o = "{\"vocals\":{\"stems_model\":\"" + model + "\",\"method\":\"" + v.method + "\",\"tag\":\"" + v.tag + "\",\"sung_fraction\":" + num(v.sungFraction, 4) +
                        ",\"hop_ms\":100,\"activity\":\"" + base64(v.activity) + "\",\"partial\":";
        o += partial_ms ? "[" + std::to_string(partial_ms[0]) + "," + std::to_string(partial_ms[1]) + "]" : "null";
        o += ",\"regions\":" + regionsJson(v.regions) + ",\"sections\":";
        if (n_sections == 0) o += "null";
        else {
            o += "[";
            bool first = true;
            for (int i = 0; i < n_sections; ++i) {
                const int a = sections_ms[2 * i], b = sections_ms[2 * i + 1];
                if (b <= a || (partial_ms && (a < partial_ms[0] || b > partial_ms[1]))) continue;      // N4: left out, not tagged
                const float f = needle::sungFraction(v.regions, a, b);
                o += std::string(first ? "" : ",") + "{\"start_ms\":" + std::to_string(a) + ",\"end_ms\":" + std::to_string(b) + ",\"tag\":\"" + needle::vocalTag(f) +
                     "\",\"sung_fraction\":" + num(f, 4) + "}";
                first = false;
            }
            o += "]";
        }
        o += "},\"entries\":" + regionsJson(gap_ms > 0 ? needle::vocalEntries(v.regions, gap_ms) : std::vector<needle::VocalRegion>()) + "}";
        char* p = dup(o);
        if (!p) fail(error, "needle vad: out of memory");
        return p;
    } catch (const std::exception& e) { fail(error, e.what()); }
    catch (...) { fail(error, "needle vad: unknown error"); }
    return nullptr;
}

// Vocal entries after a gap, from regions already known (e.g. read back from the analysis file): n regions in time
// order in the caller's in_ms / out_ms / confidence arrays; regions closer than gap_ms are joined. Writes at most
// cap entries into the caller's e_in / e_out / e_conf and returns how many there are in all (never more than n), or
// -1 for a bad argument. No allocation crosses the boundary.
int needle_vad_entries(const int* in_ms, const int* out_ms, const float* confidence, int n, int gap_ms, int* e_in, int* e_out, float* e_conf, int cap) {
    if (n < 0 || cap < 0 || (n > 0 && (!in_ms || !out_ms)) || (cap > 0 && (!e_in || !e_out))) return -1;
    try {
        std::vector<needle::VocalRegion> r(static_cast<std::size_t>(n));
        for (int i = 0; i < n; ++i) { r[i].inMs = in_ms[i]; r[i].outMs = out_ms[i]; r[i].confidence = confidence ? confidence[i] : 0.f; }
        const std::vector<needle::VocalRegion> e = needle::vocalEntries(r, gap_ms);
        for (std::size_t i = 0; i < e.size() && int(i) < cap; ++i) { e_in[i] = e[i].inMs; e_out[i] = e[i].outMs; if (e_conf) e_conf[i] = e[i].confidence; }
        return int(e.size());
    } catch (...) { return -1; }
}

void needle_vad_free(char* s) { std::free(s); }

}  // extern "C"
