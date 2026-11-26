// PulseGrid: grid sidecar v2 (contract 0.1) + the tempo-map fit (task 1.1). See pulse_grid.h.
#include "pulse_grid.h"
#include "pulse_beat.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <initializer_list>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>

namespace PulseGrid {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
// NaN / infinity by their bits, so a build with -ffast-math (as Pulse is built) still sees null as null
bool notFinite(double v) {
    std::uint64_t b;
    std::memcpy(&b, &v, sizeof b);
    return ((b >> 52) & 0x7FF) == 0x7FF;
}
void clearDownbeatAlt(Grid& g) {
    g.confidence.downbeatAlt = -1;
    g.confidence.downbeatAltGap = kNaN;
    g.confidence.altForBeatCount = g.confidence.altForBeatsPerBar = -1;
}
constexpr int kFps = 50;
constexpr double kPi = 3.14159265358979323846;

// ── segment maths (§4.2) ─────────────────────────────────────────────────────────────────────────────────
// Segment k runs from segs[k].beat to the next segment's beat (the last one to beatCount - 1).
double segEnd(const Grid& g, std::size_t k) {
    return k + 1 < g.segments.size() ? double(g.segments[k + 1].beat) : double(std::max(g.beatCount - 1, g.segments[k].beat + 1));
}
double slope(const Grid& g, std::size_t k) {
    const auto& s = g.segments[k];
    const double len = segEnd(g, k) - s.beat;
    return len > 0 ? (s.bpm1 - s.bpm0) / len : 0.0;
}
double segTime(double x, double b0, double t0, double a, double s) {
    if (std::abs(s) < 1e-9) return t0 + 60.0 * (x - b0) / a;
    return t0 + (60.0 / s) * std::log1p(s * (x - b0) / a);
}
double segBeat(double t, double b0, double t0, double a, double s) {
    if (std::abs(s) < 1e-9) return b0 + a * (t - t0) / 60.0;
    return b0 + (a / s) * std::expm1(s * (t - t0) / 60.0);
}
std::size_t segOfBeat(const Grid& g, double x) {
    std::size_t k = 0;
    while (k + 1 < g.segments.size() && g.segments[k + 1].beat <= x) ++k;   // segments are few: linear is fine
    return k;
}

// ── tiny JSON DOM for this schema ────────────────────────────────────────────────────────────────────────
struct J {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;
    std::size_t begin = 0, end = 0;          // source span (to keep unknown fields verbatim)
    const J* get(const char* k) const {
        for (const auto& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct Reader {
    const std::string& src;
    std::size_t i = 0;
    int depth = 0;
    std::string err;
    explicit Reader(const std::string& s) : src(s) {}
    void ws() { while (i < src.size() && (src[i] == ' ' || src[i] == '\t' || src[i] == '\n' || src[i] == '\r')) ++i; }
    bool fail(const char* m) { if (err.empty()) err = m; return false; }
    bool lit(const char* w) {
        const std::size_t n = std::char_traits<char>::length(w);
        if (src.compare(i, n, w) != 0) return fail("bad literal");
        i += n;
        return true;
    }
    static void utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
        else { out += char(0xF0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3F)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
    }
    bool hex4(unsigned& v) {
        if (i + 4 > src.size()) return fail("bad \\u");
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = src[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') v |= unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= unsigned(c - 'A' + 10);
            else return fail("bad \\u");
        }
        return true;
    }
    bool str(std::string& out) {
        if (i >= src.size() || src[i] != '"') return fail("expected string");
        ++i;
        while (i < src.size()) {
            const char c = src[i++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return fail("control character in string");
            if (c != '\\') { out += c; continue; }
            if (i >= src.size()) break;
            const char e = src[i++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < src.size() && src[i] == '\\' && src[i + 1] == 'u') {
                        i += 2;
                        unsigned lo;
                        if (!hex4(lo)) return false;
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else return fail("bad surrogate");
                    }
                    utf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool num(double& v) {
        const std::size_t s = i;
        if (i < src.size() && src[i] == '-') ++i;
        while (i < src.size() && (std::isdigit(static_cast<unsigned char>(src[i])) || src[i] == '.' || src[i] == 'e' ||
                                  src[i] == 'E' || src[i] == '+' || src[i] == '-')) ++i;
        std::istringstream is(src.substr(s, i - s));
        is.imbue(std::locale::classic());
        is >> v;
        if (!is || is.peek() != EOF || notFinite(v)) return fail("bad number");
        return true;
    }
    bool value(J& v) {
        if (++depth > 32) return fail("too deep");
        ws();
        v.begin = i;
        if (i >= src.size()) return fail("unexpected end");
        const char c = src[i];
        bool ok = true;
        if (c == '{') {
            v.t = J::Obj;
            ++i;
            ws();
            if (i < src.size() && src[i] == '}') ++i;
            else
                for (;;) {
                    ws();
                    std::string k;
                    J x;
                    if (!str(k)) { ok = false; break; }
                    ws();
                    if (i >= src.size() || src[i] != ':') { ok = fail("expected :"); break; }
                    ++i;
                    if (!value(x)) { ok = false; break; }
                    v.o.emplace_back(std::move(k), std::move(x));
                    ws();
                    if (i < src.size() && src[i] == ',') { ++i; continue; }
                    if (i < src.size() && src[i] == '}') { ++i; break; }
                    ok = fail("expected , or }");
                    break;
                }
        } else if (c == '[') {
            v.t = J::Arr;
            ++i;
            ws();
            if (i < src.size() && src[i] == ']') ++i;
            else
                for (;;) {
                    J x;
                    if (!value(x)) { ok = false; break; }
                    v.a.push_back(std::move(x));
                    ws();
                    if (i < src.size() && src[i] == ',') { ++i; continue; }
                    if (i < src.size() && src[i] == ']') { ++i; break; }
                    ok = fail("expected , or ]");
                    break;
                }
        } else if (c == '"') { v.t = J::Str; ok = str(v.s); }
        else if (c == 't') { v.t = J::Bool; v.b = true; ok = lit("true"); }
        else if (c == 'f') { v.t = J::Bool; ok = lit("false"); }
        else if (c == 'n') { v.t = J::Null; ok = lit("null"); }
        else { v.t = J::Num; ok = num(v.n); }
        v.end = i;
        --depth;
        return ok;
    }
};

// ── writer ───────────────────────────────────────────────────────────────────────────────────────────────
void wnum(std::string& o, double v) {
    if (notFinite(v)) { o += "null"; return; }
    if (v == std::floor(v) && std::abs(v) < 1e15) {
        char b[32];
        std::snprintf(b, sizeof b, "%lld", static_cast<long long>(v));
        o += b;
        return;
    }
    for (int p = 1; p <= 17; ++p) {                 // shortest text that reads back as the same double
        std::ostringstream os;
        os.imbue(std::locale::classic());
        os.precision(p);
        os << v;
        std::istringstream is(os.str());
        is.imbue(std::locale::classic());
        double back = 0;
        is >> back;
        if (back == v || p == 17) { o += os.str(); return; }
    }
}
void wint(std::string& o, std::int64_t v) { o += std::to_string(v); }
void wstr(std::string& o, const std::string& s) {
    o += '"';
    for (const char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", unsigned(static_cast<unsigned char>(c)));
                    o += b;
                } else o += c;
        }
    }
    o += '"';
}
void wstrOrNull(std::string& o, const std::string& s) { if (s.empty()) o += "null"; else wstr(o, s); }
void key(std::string& o, const char* k) { if (o.back() != '{') o += ','; wstr(o, k); o += ':'; }

void wsegments(std::string& o, const Grid& g) {
    o += '[';
    for (std::size_t k = 0; k < g.segments.size(); ++k) {
        if (k) o += ',';
        const auto& s = g.segments[k];
        o += "{\"beat\":"; wint(o, s.beat);
        o += ",\"t\":"; wnum(o, s.t);
        o += ",\"bpm0\":"; wnum(o, s.bpm0);
        o += ",\"bpm1\":"; wnum(o, s.bpm1);
        o += '}';
    }
    o += ']';
}
void wgridCore(std::string& o, const Grid& g) {   // the fields a history entry keeps (§7.1), in §6 order
    key(o, "source"); wstr(o, g.source);
    key(o, "model"); wstrOrNull(o, g.model);
    key(o, "kind"); wstr(o, g.kind);
    key(o, "target_bpm"); wnum(o, g.targetBpm);
    key(o, "target_set_by"); wstr(o, g.targetSetBy);
    key(o, "beats_per_bar"); wint(o, g.beatsPerBar);
    key(o, "downbeat_beat"); wint(o, g.downbeatBeat);
    key(o, "beat_count"); wint(o, g.beatCount);
    key(o, "segments"); wsegments(o, g);
}

std::string writeWith(const File& f, std::size_t nHistory) {
    const Grid& g = f.grid;
    std::string o = "{";
    key(o, "format"); wstr(o, "deck001-grid");
    key(o, "version"); wint(o, kVersion);
    key(o, "min_reader"); wint(o, kVersion);
    key(o, "file_path"); if (g.hasFile) wstr(o, g.filePath); else o += "null";
    key(o, "file_size"); if (g.hasFile) wint(o, g.fileSize); else o += "null";
    key(o, "source"); wstr(o, g.source);
    key(o, "model"); wstrOrNull(o, g.model);
    key(o, "made_by"); wstrOrNull(o, g.madeBy);
    key(o, "made_at"); wint(o, g.madeAt);
    key(o, "kind"); wstr(o, g.kind);
    key(o, "target_bpm"); wnum(o, g.targetBpm);
    key(o, "target_set_by"); wstr(o, g.targetSetBy);
    key(o, "beats_per_bar"); wint(o, g.beatsPerBar);
    key(o, "downbeat_beat"); wint(o, g.downbeatBeat);
    key(o, "beat_count"); wint(o, g.beatCount);
    key(o, "segments"); wsegments(o, g);
    key(o, "confidence");
    o += "{\"tempo_doubt\":"; wnum(o, g.confidence.tempoDoubt);
    o += ",\"bar_doubt\":"; wnum(o, g.confidence.barDoubt);
    o += ",\"fit_rms_ms\":"; wnum(o, g.confidence.fitRmsMs);
    o += ",\"max_stretch\":"; wnum(o, g.confidence.maxStretch);
    if (hasDownbeatAlt(g)) {
        o += ",\"downbeat_alt\":"; wint(o, g.confidence.downbeatAlt);
        o += ",\"downbeat_alt_gap\":"; wnum(o, g.confidence.downbeatAltGap);
        o += ",\"downbeat_alt_for\":["; wint(o, g.confidence.altForBeatCount); o += ','; wint(o, g.confidence.altForBeatsPerBar); o += ']';
    }
    o += '}';
    key(o, "phrases");
    if (!f.hasPhrases) o += "null";
    else {
        o += '[';
        for (std::size_t k = 0; k < f.phrases.size(); ++k) {
            if (k) o += ',';
            const auto& p = f.phrases[k];
            o += "{\"beat\":"; wint(o, p.beat);
            o += ",\"bars\":"; wint(o, p.bars);
            o += ",\"label\":"; wstr(o, p.label);
            o += ",\"confidence\":"; wnum(o, p.confidence);
            o += '}';
        }
        o += ']';
    }
    key(o, "phrases_source"); if (f.hasPhrases) wstrOrNull(o, f.phrasesSource); else o += "null";
    key(o, "history");
    o += '[';
    for (std::size_t k = 0; k < std::min(nHistory, f.history.size()); ++k) {
        if (k) o += ',';
        const auto& h = f.history[k];
        o += "{\"at\":"; wint(o, h.at);
        o += ",\"by\":"; wstr(o, h.by);
        o += ",\"what\":"; wstr(o, h.what);
        o += ",\"grid\":{";
        wgridCore(o, h.grid);
        o += "}}";
    }
    o += ']';
    for (const auto& kv : f.extra) { key(o, kv.first.c_str()); o += kv.second; }
    o += '}';
    return o;
}

// ── reading ──────────────────────────────────────────────────────────────────────────────────────────────
bool isInt(const J* v, double lo, double hi) {
    return v && v->t == J::Num && v->n == std::floor(v->n) && v->n >= lo && v->n <= hi;
}
bool numOrNull(const J* v, double& out) {
    if (!v || v->t == J::Null) { out = kNaN; return true; }
    if (v->t != J::Num) return false;
    out = v->n;
    return true;
}
bool strOrNull(const J* v, std::string& out) {
    if (!v || v->t == J::Null) { out.clear(); return true; }
    if (v->t != J::Str) return false;
    out = v->s;
    return true;
}
bool oneOf(const std::string& s, std::initializer_list<const char*> set) {
    for (const char* x : set)
        if (s == x) return true;
    return false;
}
const std::size_t kMaxLabel = 32;                    // bytes (§0a R7)

bool readCore(const J& o, Grid& g, std::string& why) {
    const J* v;
    if (!(v = o.get("source")) || v->t != J::Str || !oneOf(v->s, {"pulse", "clubcraft", "rekordbox", "user"})) return why = "source", false;
    g.source = v->s;
    if (!strOrNull(o.get("model"), g.model)) return why = "model", false;
    if (!(v = o.get("kind")) || v->t != J::Str || !oneOf(v->s, {"constant", "tempo_map"})) return why = "kind", false;
    g.kind = v->s;
    if (!(v = o.get("target_bpm")) || v->t != J::Num) return why = "target_bpm", false;
    g.targetBpm = v->n;
    g.targetSetBy = "auto";
    if ((v = o.get("target_set_by")) && v->t != J::Null) {
        if (v->t != J::Str || !oneOf(v->s, {"auto", "user"})) return why = "target_set_by", false;
        g.targetSetBy = v->s;
    }
    if (!isInt(v = o.get("beats_per_bar"), 2, 12)) return why = "beats_per_bar", false;
    g.beatsPerBar = int(v->n);
    if (!isInt(v = o.get("downbeat_beat"), 0, 11)) return why = "downbeat_beat", false;
    g.downbeatBeat = int(v->n);
    if (!isInt(v = o.get("beat_count"), 2, 1e7)) return why = "beat_count", false;
    g.beatCount = int(v->n);
    if (!(v = o.get("segments")) || v->t != J::Arr) return why = "segments", false;
    g.segments.clear();
    for (const J& s : v->a) {
        const J *b = s.get("beat"), *t = s.get("t"), *a = s.get("bpm0"), *c = s.get("bpm1");
        if (s.t != J::Obj || !isInt(b, 0, 1e7) || !t || t->t != J::Num || !a || a->t != J::Num || !c || c->t != J::Num)
            return why = "segment fields", false;
        g.segments.push_back({int(b->n), t->n, a->n, c->n});
    }
    return true;
}

}  // namespace

Confidence unknownConfidence() { return {kNaN, kNaN, kNaN, kNaN}; }

// ── §4.2 ─────────────────────────────────────────────────────────────────────────────────────────────────────
double beatTime(const Grid& g, double x) {
    if (g.segments.empty()) return kNaN;
    const auto& f = g.segments.front();
    if (x <= f.beat) return f.t + 60.0 * (x - f.beat) / f.bpm0;
    const std::size_t k = segOfBeat(g, x);
    const auto& s = g.segments[k];
    const double e = segEnd(g, k);
    if (k + 1 == g.segments.size() && x > e) return segTime(e, s.beat, s.t, s.bpm0, slope(g, k)) + 60.0 * (x - e) / s.bpm1;
    return segTime(x, s.beat, s.t, s.bpm0, slope(g, k));
}

double beatAt(const Grid& g, double t) {
    if (g.segments.empty()) return kNaN;
    const auto& f = g.segments.front();
    if (t <= f.t) return f.beat + f.bpm0 * (t - f.t) / 60.0;
    std::size_t k = 0;
    while (k + 1 < g.segments.size() && g.segments[k + 1].t <= t) ++k;
    const auto& s = g.segments[k];
    if (k + 1 == g.segments.size()) {
        const double e = segEnd(g, k), te = segTime(e, s.beat, s.t, s.bpm0, slope(g, k));
        if (t > te) return e + s.bpm1 * (t - te) / 60.0;
    }
    return segBeat(t, s.beat, s.t, s.bpm0, slope(g, k));
}

double tempoAt(const Grid& g, double x) {
    if (g.segments.empty()) return kNaN;
    if (x <= g.segments.front().beat) return g.segments.front().bpm0;
    const std::size_t k = segOfBeat(g, x);
    const auto& s = g.segments[k];
    const double e = segEnd(g, k);
    if (x >= e) return s.bpm1;
    return s.bpm0 + slope(g, k) * (x - s.beat);
}

double maxStretch(const Grid& g) {
    double m = 0;
    if (!(g.targetBpm > 0)) return kNaN;
    for (const auto& s : g.segments)   // tempo is linear inside a segment: the extremes are at its ends
        m = std::max({m, std::abs(s.bpm0 / g.targetBpm - 1), std::abs(s.bpm1 / g.targetBpm - 1)});
    return m;
}

std::vector<double> beatTimes(const Grid& g) {
    std::vector<double> t(std::size_t(std::max(0, g.beatCount)));
    for (std::size_t i = 0; i < t.size(); ++i) t[i] = beatTime(g, double(i));
    return t;
}

std::vector<Anchor> warpAnchors(const Grid& g, double sr) {
    std::vector<Anchor> a;
    if (g.segments.empty() || g.beatCount < 2) return a;
    if (g.kind == "constant") {
        for (int i : {0, g.beatCount - 1}) a.push_back({beatTime(g, i) * sr, double(i - g.downbeatBeat), false});
        return a;
    }
    std::vector<int> hard;
    for (std::size_t k = 1; k < g.segments.size(); ++k)
        if (std::abs(g.segments[k - 1].bpm1 - g.segments[k].bpm0) > 1e-6) hard.push_back(g.segments[k].beat);
    a.reserve(std::size_t(g.beatCount));
    for (int i = 0; i < g.beatCount; ++i)
        a.push_back({beatTime(g, i) * sr, double(i - g.downbeatBeat), std::find(hard.begin(), hard.end(), i) != hard.end()});
    return a;
}

// ── §4.6 ─────────────────────────────────────────────────────────────────────────────────────────────────────
bool valid(const Grid& g, std::string* why, bool onStick) {
    const auto bad = [&](const char* m) { if (why) *why = m; return false; };
    if (onStick && (!g.hasFile || g.filePath.empty() || g.fileSize <= 0)) return bad("file_path / file_size missing");
    if (g.beatCount < 2) return bad("beat_count < 2");
    if (g.beatsPerBar < 2 || g.beatsPerBar > 12) return bad("beats_per_bar");
    if (g.downbeatBeat < 0 || g.downbeatBeat >= g.beatsPerBar) return bad("downbeat_beat");
    if (g.segments.empty()) return bad("no segments");
    if (g.segments.front().beat != 0) return bad("first segment not at beat 0");
    for (std::size_t k = 0; k < g.segments.size(); ++k) {
        const auto& s = g.segments[k];
        if (!(s.bpm0 >= 20 && s.bpm0 <= 300 && s.bpm1 >= 20 && s.bpm1 <= 300)) return bad("segment tempo out of 20-300");
        if (!(s.t >= 0)) return bad("segment t < 0");
        if (s.beat >= g.beatCount - 1) return bad("segment beat >= beat_count - 1");
        if (k) {
            const auto& p = g.segments[k - 1];
            if (s.beat <= p.beat) return bad("segment beats not increasing");
            if (!(s.t > p.t)) return bad("segment t not increasing");
            const double te = segTime(s.beat, p.beat, p.t, p.bpm0, slope(g, k - 1));
            if (std::abs(te - s.t) > 1e-3) return bad("segments not continuous in time");
        }
    }
    if (g.kind == "constant") {
        if (g.segments.size() != 1 || g.segments[0].bpm0 != g.segments[0].bpm1) return bad("constant grid with a tempo change");
        if (std::abs(g.targetBpm - g.segments[0].bpm0) > 1e-6) return bad("constant grid: target_bpm != its tempo");
    } else if (g.kind == "tempo_map") {
        if (!(g.targetBpm >= 20 && g.targetBpm <= 300)) return bad("target_bpm out of 20-300");
        if (notFinite(g.confidence.maxStretch) || !(std::abs(maxStretch(g) - g.confidence.maxStretch) <= 1e-3)) return bad("max_stretch does not match the segments");
    } else return bad("kind");
    return true;
}

bool parse(const std::string& json, File& f, std::string* why, bool onStick) {
    const auto bad = [&](const std::string& m) { if (why) *why = m; return false; };
    if (json.size() > kMaxBytes) return bad("over 64 KB");
    Reader rd(json);
    J root;
    if (!rd.value(root)) return bad("not JSON: " + rd.err);
    rd.ws();
    if (rd.i != json.size()) return bad("not JSON: trailing text");
    if (root.t != J::Obj) return bad("not an object");
    f = File{};
    Grid& g = f.grid;
    const J* v;
    if (!(v = root.get("format")) || v->t != J::Str || v->s != "deck001-grid") return bad("format");
    if (!isInt(v = root.get("min_reader"), 1, 1e6)) return bad("min_reader");
    if (v->n > kVersion) return bad("needs a newer reader");
    const J *fp = root.get("file_path"), *fs = root.get("file_size");
    if (fp && fp->t == J::Str && isInt(fs, 1, 9e15)) { g.hasFile = true; g.filePath = fp->s; g.fileSize = std::int64_t(fs->n); }
    else if ((fp && fp->t != J::Null) || (fs && fs->t != J::Null)) return bad("file_path / file_size");
    std::string w;
    if (!readCore(root, g, w)) return bad(w);
    if (!strOrNull(root.get("made_by"), g.madeBy)) return bad("made_by");
    g.madeAt = isInt(v = root.get("made_at"), 0, 9e15) ? std::int64_t(v->n) : 0;
    if ((v = root.get("confidence")) && v->t == J::Obj) {
        if (!numOrNull(v->get("tempo_doubt"), g.confidence.tempoDoubt) || !numOrNull(v->get("bar_doubt"), g.confidence.barDoubt) ||
            !numOrNull(v->get("fit_rms_ms"), g.confidence.fitRmsMs) || !numOrNull(v->get("max_stretch"), g.confidence.maxStretch))
            return bad("confidence");
        const J *a = v->get("downbeat_alt"), *gp = v->get("downbeat_alt_gap"), *fr = v->get("downbeat_alt_for");
        double gap;
        if (isInt(a, 0, 11) && numOrNull(gp, gap) && (notFinite(gap) || (gap >= -1 && gap <= 1)) && fr && fr->t == J::Arr &&
            fr->a.size() == 2 && isInt(&fr->a[0], 2, 1e7) && isInt(&fr->a[1], 2, 12)) {
            g.confidence.downbeatAlt = int(a->n);
            g.confidence.downbeatAltGap = gap;
            g.confidence.altForBeatCount = int(fr->a[0].n);
            g.confidence.altForBeatsPerBar = int(fr->a[1].n);
            if (!hasDownbeatAlt(g)) clearDownbeatAlt(g);                 // out of range, equal, or another grid's
        }
    }
    if (!valid(g, &w, onStick)) return bad(w);

    // phrases: a bad list is dropped, the grid is still used (§4.6)
    if ((v = root.get("phrases")) && v->t == J::Arr) {
        bool ok = true;
        std::vector<Phrase> ps;
        int last = -1;
        for (const J& p : v->a) {
            const J *b = p.get("beat"), *n = p.get("bars"), *l = p.get("label");
            double c;
            // draft 3 + R7 (§0a): a label is kept as written (phraseLabel() maps unknown ones to "other" at use);
            // a bad label (not a string, empty, over 32 bytes) drops that phrase only, other faults drop the list
            if (p.t == J::Obj && (!l || l->t != J::Str || l->s.empty() || l->s.size() > kMaxLabel)) continue;
            if (p.t != J::Obj || !isInt(b, 0, g.beatCount - 1) || !isInt(n, 1, 1e6) ||
                !numOrNull(p.get("confidence"), c) || (!notFinite(c) && (c < 0 || c > 1)) || int(b->n) < last) { ok = false; break; }
            last = int(b->n);
            ps.push_back({int(b->n), int(n->n), l->s, c});
        }
        std::string src;
        const J* s = root.get("phrases_source");
        if (ok && strOrNull(s, src) && (src.empty() || oneOf(src, {"pulse", "clubcraft", "user"}))) {
            f.hasPhrases = true;
            f.phrases = std::move(ps);
            f.phrasesSource = src;
        }
    }
    // history: a bad entry is dropped (§4.6)
    if ((v = root.get("history")) && v->t == J::Arr)
        for (const J& h : v->a) {
            if (f.history.size() >= kMaxHistory) break;
            HistoryEntry e;
            const J *at = h.get("at"), *by = h.get("by"), *what = h.get("what"), *gr = h.get("grid");
            if (h.t != J::Obj || !isInt(at, 0, 9e15) || !by || by->t != J::Str || !oneOf(by->s, {"pulse", "dkprp", "deck", "user"}) ||
                !what || what->t != J::Str ||
                !oneOf(what->s, {"analysed", "reanalysed", "nudge", "bpm", "downbeat", "beats_per_bar", "reset", "imported"}) ||
                !gr || gr->t != J::Obj)
                continue;
            if (!readCore(*gr, e.grid, w)) continue;
            e.grid.confidence = unknownConfidence();
            e.grid.confidence.maxStretch = e.grid.kind == "constant" ? 0.0 : maxStretch(e.grid);
            if (!valid(e.grid, nullptr)) continue;
            e.at = std::int64_t(at->n);
            e.by = by->s;
            e.what = what->s;
            f.history.push_back(std::move(e));
        }
    static const char* known[] = {"format", "version", "min_reader", "file_path", "file_size", "source", "model", "made_by",
                                  "made_at", "kind", "target_bpm", "target_set_by", "beats_per_bar", "downbeat_beat",
                                  "beat_count", "segments", "confidence", "phrases", "phrases_source", "history"};
    for (const auto& kv : root.o)
        if (std::none_of(std::begin(known), std::end(known), [&](const char* k) { return kv.first == k; }))
            f.extra.emplace_back(kv.first, json.substr(kv.second.begin, kv.second.end - kv.second.begin));
    return true;
}

std::string write(const File& f) {
    std::size_t n = std::min(f.history.size(), kMaxHistory);
    std::string s = writeWith(f, n);
    while (s.size() > kMaxBytes && n > 0) s = writeWith(f, --n);   // §3: oldest history goes first
    return s;
}

// ── §5 ───────────────────────────────────────────────────────────────────────────────────────────────────────
std::vector<PqtzBeat> pqtz(const Grid& g) {
    std::vector<PqtzBeat> p;
    p.reserve(std::size_t(std::max(0, g.beatCount)));
    for (int i = 0; i < g.beatCount; ++i) {
        const double t = beatTime(g, i);
        const int n = ((i - g.downbeatBeat) % g.beatsPerBar + g.beatsPerBar) % g.beatsPerBar + 1;
        p.push_back({n, int(std::lround(100.0 * tempoAt(g, i))), std::uint32_t(std::floor(1000.0 * t + 0.5))});
    }
    return p;
}

bool matchesPqtz(const Grid& g, const std::vector<PqtzBeat>& q, std::string* why) {
    const auto bad = [&](const char* m) { if (why) *why = m; return false; };
    if (int(q.size()) != g.beatCount) return bad("beat count differs from PQTZ");
    for (int i = 0; i < g.beatCount; ++i) {
        const double want = std::floor(1000.0 * beatTime(g, i) + 0.5);
        if (std::abs(double(q[std::size_t(i)].ms) - want) > 1.0) return bad("beat time differs from PQTZ");
        const int n = ((i - g.downbeatBeat) % g.beatsPerBar + g.beatsPerBar) % g.beatsPerBar + 1;
        if (q[std::size_t(i)].beatNumber != n) return bad("bar line differs from PQTZ");
    }
    return true;
}

// ── §7.1 ─────────────────────────────────────────────────────────────────────────────────────────────────────
bool pushHistory(File& f, const std::string& by, const std::string& what, std::int64_t at) {
    if (!oneOf(by, {"pulse", "dkprp", "deck", "user"}) ||
        !oneOf(what, {"analysed", "reanalysed", "nudge", "bpm", "downbeat", "beats_per_bar", "reset", "imported"}))
        return false;
    HistoryEntry e;
    e.at = at > 0 ? at : std::int64_t(std::time(nullptr));
    e.by = by;
    e.what = what;
    e.grid = f.grid;
    e.grid.hasFile = false;
    e.grid.filePath.clear();
    e.grid.fileSize = 0;
    f.history.insert(f.history.begin(), std::move(e));
    if (f.history.size() > kMaxHistory) f.history.resize(kMaxHistory);
    return true;
}

bool undo(File& f) {
    if (f.history.empty()) return false;
    Grid g = f.history.front().grid;
    // what a history entry does not keep (§7.1): the file, provenance time, confidence (max_stretch recomputed)
    g.hasFile = f.grid.hasFile;
    g.filePath = f.grid.filePath;
    g.fileSize = f.grid.fileSize;
    g.madeBy = f.grid.madeBy;
    g.madeAt = f.grid.madeAt;
    g.confidence = unknownConfidence();
    g.confidence.maxStretch = g.kind == "constant" ? 0.0 : maxStretch(g);
    f.grid = std::move(g);
    f.history.erase(f.history.begin());
    return true;
}

// ── §8 / D1 ──────────────────────────────────────────────────────────────────────────────────────────────────
bool fallbackGrid(const Grid& in, Grid& out) {
    const auto q = pqtz(in);
    const int n = int(q.size());
    if (n < 2) return false;
    if (in.kind == "constant") { out = in; return true; }
    // longest run [i, j] whose beats all sit within 10 ms of the line through its first and last beat
    int bi = 0, bj = 0;
    for (int i = 0, j = 1; j < n; ++j) {
        for (;;) {
            const double t0 = q[std::size_t(i)].ms, t1 = q[std::size_t(j)].ms;
            bool ok = true;
            for (int k = i + 1; k < j && ok; ++k)
                ok = std::abs(double(q[std::size_t(k)].ms) - (t0 + (t1 - t0) * (k - i) / double(j - i))) <= 2.0;
            if (ok) break;
            ++i;
        }
        if (j - i > bj - bi) { bi = i; bj = j; }
    }
    if (double(bj - bi + 1) < 0.6 * n) return false;
    double sx = 0, st = 0, sxx = 0, sxt = 0;                   // least-squares line through the run's beats
    const double nn = double(bj - bi + 1);
    for (int k = bi; k <= bj; ++k) { const double tk = beatTime(in, k); sx += k; st += tk; sxx += double(k) * k; sxt += k * tk; }
    const double period = (nn * sxt - sx * st) / (nn * sxx - sx * sx);
    const double icpt = (st - period * sx) / nn;
    const double bpm = 60.0 / period;
    Grid g = in;
    g.kind = "constant";
    g.targetBpm = bpm;
    double t0 = icpt + period * bi;
    const int back = int(std::floor(t0 / period));
    t0 -= back * period;                         // first beat >= 0 s on that line
    const int shift = bi - back;                 // beat bi of the map is beat back of the new grid
    g.downbeatBeat = ((in.downbeatBeat - shift) % in.beatsPerBar + in.beatsPerBar) % in.beatsPerBar;
    const double end = beatTime(in, in.beatCount - 1);
    g.beatCount = int(std::floor((end - t0) / period + 1e-9)) + 1;
    g.segments = {{0, t0, bpm, bpm}};
    g.confidence.maxStretch = 0;
    clearDownbeatAlt(g);                       // a new constant grid: the map's alternative does not carry over
    out = std::move(g);
    return out.beatCount >= 2;
}

double tempoDoubt(double act) { return 1.0 / (1.0 + std::exp(-(7.578 - 11.368 * act))); }
double barDoubtV1(double margin) { return 1.0 / (1.0 + std::exp(-(0.757 - 3.781 * margin))); }

double otherOctave(const Grid& g) {
    const double b = g.targetBpm;
    if (!(b > 0)) return 0;
    if (b * 2 <= 200 && b < 110) return 2;
    if (b / 2 >= 60) return 0.5;
    return 0;
}
bool hasDownbeatAlt(const Grid& g) {
    const Confidence& c = g.confidence;
    return c.downbeatAlt >= 0 && c.downbeatAlt < g.beatsPerBar && c.downbeatAlt != g.downbeatBeat &&
           c.altForBeatCount == g.beatCount && c.altForBeatsPerBar == g.beatsPerBar;
}
bool takeDownbeatAlt(File& f, const std::string& by, std::int64_t at) {
    Grid& g = f.grid;
    if (!hasDownbeatAlt(g) || notFinite(g.confidence.downbeatAltGap) || !pushHistory(f, by, "downbeat", at)) return false;
    std::swap(g.downbeatBeat, g.confidence.downbeatAlt);
    g.confidence.downbeatAltGap = -g.confidence.downbeatAltGap;
    return true;
}
bool setDownbeat(File& f, int d, const std::string& by, std::int64_t at) {
    Grid& g = f.grid;
    if (d < 0 || d >= g.beatsPerBar) return false;
    if (hasDownbeatAlt(g) && d == g.confidence.downbeatAlt && !notFinite(g.confidence.downbeatAltGap)) return takeDownbeatAlt(f, by, at);
    if (!pushHistory(f, by, "downbeat", at)) return false;
    if (hasDownbeatAlt(g) && d == g.confidence.downbeatAlt) clearDownbeatAlt(g);    // a passed-through phase: no alternative
    else if (hasDownbeatAlt(g)) g.confidence.downbeatAltGap = kNaN;               // the gap described the old beat 1
    g.downbeatBeat = d;
    return true;
}
// fitted 23 Nov 2026 (tools/needle/bar_doubt_fit.py): see the MANIFEST for the data and what the number means
constexpr double kBarDoubtBias = 3.3789, kBarDoubtMargin = 0.1061, kBarDoubtGap = -5.1486, kBarDoubtPeak = -5.6548;
double barDoubt(const BarEvidence& e) {
    return 1.0 / (1.0 + std::exp(-(kBarDoubtBias + kBarDoubtMargin * e.margin + kBarDoubtGap * e.gap + kBarDoubtPeak * e.peak)));
}
BarEvidence barEvidence(const Grid& g, const std::vector<float>& downLogit, double margin) {
    BarEvidence e;
    e.margin = margin;
    const int bpb = g.beatsPerBar;
    if (bpb < 2 || downLogit.empty()) return e;
    double sum[12] = {}, cnt[12] = {};
    const std::vector<double> t = beatTimes(g);
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (!(t[i] >= 0)) continue;
        const long f = std::lround(t[i] * 50.0);
        if (f >= long(downLogit.size())) break;
        const int p = ((int(i) - g.downbeatBeat) % bpb + bpb) % bpb;
        sum[p] += 1.0 / (1.0 + std::exp(-double(downLogit[std::size_t(f)])));
        cnt[p] += 1;
    }
    if (cnt[0] == 0) return e;
    double other = -1, peak = 0;
    for (int p = 0; p < bpb; ++p) {
        if (cnt[p] == 0) continue;
        const double m = sum[p] / cnt[p];
        peak = std::max(peak, m);
        if (p && m > other) { other = m; e.altPhase = p; }
    }
    e.gap = other < 0 ? 0.0 : sum[0] / cnt[0] - other;
    e.peak = peak;
    return e;
}

// ── task 1.1: the fit ────────────────────────────────────────────────────────────────────────────────────────
namespace {

double sigm(double v) { return 1.0 / (1.0 + std::exp(-v)); }

struct Peaks { std::vector<double> t, w; };
// PulseBeat's beat peaks (logit > 0, local maximum, >= 70 ms apart), placed between frames by a parabola
Peaks peaksOf(const std::vector<float>& l) {
    Peaks p;
    long last = -1000000;
    for (std::size_t i = 1; i + 1 < l.size(); ++i)
        if (l[i] > 0 && l[i] >= l[i - 1] && l[i] >= l[i + 1] && double(long(i) - last) / kFps >= 0.07) {
            const double a = l[i - 1], b = l[i], c = l[i + 1], den = a - 2 * b + c;
            const double d = den < 0 ? std::clamp(0.5 * (a - c) / den, -0.5, 0.5) : 0.0;
            p.t.push_back((double(i) + d) / kFps);
            const double s = sigm(b);
            p.w.push_back(s * s);
            last = long(i);
        }
    return p;
}

// the straight fit of PulseBeat::fitGrid (tempo hint, phasor search, line fit), used to seed the tempo map
bool straightSeed(const Peaks& p, double& period, double& phase) {
    const auto& pk = p.t;
    if (pk.size() < 16) return false;
    std::vector<double> iv(pk.size() - 1);
    for (std::size_t i = 1; i < pk.size(); ++i) iv[i - 1] = pk[i] - pk[i - 1];
    std::sort(iv.begin(), iv.end());
    const double med = iv.size() % 2 ? iv[iv.size() / 2] : 0.5 * (iv[iv.size() / 2] + iv[iv.size() / 2 - 1]);
    const double hint = 60.0 / med;
    double best = -1, bpm = hint, ang = 0;
    for (double b = hint * 0.96; b < hint * 1.04; b += 0.005) {
        double re = 0, im = 0;
        for (std::size_t i = 0; i < pk.size(); ++i) {
            const double a = 2 * kPi * pk[i] * b / 60.0;
            re += p.w[i] * std::cos(a);
            im += p.w[i] * std::sin(a);
        }
        const double m = std::hypot(re, im);
        if (m > best) { best = m; bpm = b; ang = std::atan2(im, re); }
    }
    period = 60.0 / bpm;
    phase = std::fmod(ang / (2 * kPi) * period, period);
    if (phase < 0) phase += period;
    for (int it = 0; it < 3; ++it) {
        double sk = 0, st = 0, skk = 0, skt = 0, n = 0;
        for (double t : pk) {
            const double k = std::round((t - phase) / period);
            if (std::abs(t - (phase + k * period)) < 0.035) { sk += k; st += t; skk += k * k; skt += k * t; ++n; }
        }
        if (n < 16) break;
        const double den = n * skk - sk * sk;
        if (!(den > 0)) break;
        period = (n * skt - sk * st) / den;
        phase = (st - period * sk) / n;
    }
    return period > 0;
}

struct Pts { std::vector<double> x, t, w; };

// Beat number per peak: a phase-locked loop run out both ways from the most regular stretch of the straight line.
Pts assign(const Peaks& p, double period, double phase) {
    const auto& pk = p.t;
    std::vector<double> ks;
    for (double t : pk) {
        const double k = std::round((t - phase) / period);
        if (std::abs(t - (phase + k * period)) < 0.035) ks.push_back(k);
    }
    Pts out;
    if (ks.empty()) return out;
    double k0 = ks[0];
    std::size_t bestN = 0;
    for (std::size_t i = 0, lo = 0, hi = 0; i < ks.size(); ++i) {   // ks is sorted (peaks are in time order)
        while (ks[lo] < ks[i] - 8) ++lo;
        while (hi < ks.size() && ks[hi] <= ks[i] + 8) ++hi;
        if (hi - lo > bestN) { bestN = hi - lo; k0 = ks[i]; }
    }
    const double t0 = phase + k0 * period;
    std::vector<std::pair<long, std::size_t>> taken;
    const auto nearest = [&](double pred, double tol) -> long {
        const auto it = std::lower_bound(pk.begin(), pk.end(), pred);
        long best = -1;
        for (long c : {long(it - pk.begin()) - 1, long(it - pk.begin())})
            if (c >= 0 && c < long(pk.size()) && std::abs(pk[std::size_t(c)] - pred) < tol &&
                (best < 0 || std::abs(pk[std::size_t(c)] - pred) < std::abs(pk[std::size_t(best)] - pred)))
                best = c;
        return best;
    };
    const long j0 = nearest(t0, 0.035);
    if (j0 >= 0) taken.push_back({0, std::size_t(j0)});
    for (int dir : {1, -1}) {
        double t = t0, P = period;
        long x = 0;
        for (;;) {
            const double pred = t + dir * P;
            x += dir;
            if (pred < pk.front() - P || pred > pk.back() + P) break;
            const long c = nearest(pred, 0.2 * P);
            if (c < 0) { t = pred; continue; }
            const double e = pk[std::size_t(c)] - pred;
            t = pred + 0.35 * e;
            P += dir * 0.06 * e;
            taken.push_back({x, std::size_t(c)});
        }
    }
    std::sort(taken.begin(), taken.end());
    for (std::size_t i = 0; i < taken.size(); ++i) {
        if (i && taken[i].second == taken[i - 1].second) continue;   // one peak, one beat
        out.x.push_back(double(taken[i].first));
        out.t.push_back(pk[taken[i].second]);
        out.w.push_back(p.w[taken[i].second]);
    }
    return out;
}

// The model being fitted: knots k_0 < ... < k_m (beat numbers), tempo v_j at knot j (linear in between,
// constant outside), time t0 at k_0.
struct Model {
    std::vector<double> k, v;
    double t0 = 0;
    std::vector<double> tk;                       // time at each knot
    void times() {
        tk.assign(k.size(), t0);
        for (std::size_t j = 1; j < k.size(); ++j)
            tk[j] = segTime(k[j], k[j - 1], tk[j - 1], v[j - 1], (v[j] - v[j - 1]) / (k[j] - k[j - 1]));
    }
    double at(double x) const {
        if (x <= k.front() || k.size() == 1) return t0 + 60.0 * (x - k.front()) / v.front();
        if (x >= k.back()) return tk.back() + 60.0 * (x - k.back()) / v.back();
        const std::size_t j = std::size_t(std::upper_bound(k.begin(), k.end(), x) - k.begin()) - 1;
        return segTime(x, k[j], tk[j], v[j], (v[j + 1] - v[j]) / (k[j + 1] - k[j]));
    }
    double bpm(double x) const {
        if (x <= k.front() || k.size() == 1) return v.front();
        if (x >= k.back()) return v.back();
        const std::size_t j = std::size_t(std::upper_bound(k.begin(), k.end(), x) - k.begin()) - 1;
        return v[j] + (v[j + 1] - v[j]) * (x - k[j]) / (k[j + 1] - k[j]);
    }
};

// Levenberg-Marquardt on (t0, v_0..v_m), numeric Jacobian (m stays small)
void fitModel(Model& m, const Pts& p, const std::vector<char>& keep, int iters = 12) {
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < keep.size(); ++i) if (keep[i]) idx.push_back(i);
    const std::size_t np = m.v.size() + 1, nr = idx.size();
    if (nr < np) return;
    auto params = [&]() { std::vector<double> q(np); q[0] = m.t0; for (std::size_t j = 0; j < m.v.size(); ++j) q[j + 1] = m.v[j]; return q; };
    auto setp = [&](const std::vector<double>& q) { m.t0 = q[0]; for (std::size_t j = 0; j < m.v.size(); ++j) m.v[j] = q[j + 1]; m.times(); };
    auto resid = [&](std::vector<double>& r) {
        r.resize(nr);
        for (std::size_t i = 0; i < nr; ++i) r[i] = std::sqrt(p.w[idx[i]]) * (m.at(p.x[idx[i]]) - p.t[idx[i]]);
    };
    std::vector<double> q = params(), r, r2, J(nr * np);
    setp(q);
    resid(r);
    double cost = std::inner_product(r.begin(), r.end(), r.begin(), 0.0), lam = 1e-3;
    for (int it = 0; it < iters; ++it) {
        for (std::size_t j = 0; j < np; ++j) {
            auto q2 = q;
            const double h = j == 0 ? 1e-6 : 1e-4;
            q2[j] += h;
            setp(q2);
            resid(r2);
            for (std::size_t i = 0; i < nr; ++i) J[i * np + j] = (r2[i] - r[i]) / h;
        }
        std::vector<double> A(np * np, 0.0), g(np, 0.0);
        for (std::size_t i = 0; i < nr; ++i)
            for (std::size_t a = 0; a < np; ++a) {
                const double ja = J[i * np + a];
                if (ja == 0) continue;
                g[a] += ja * r[i];
                for (std::size_t b = 0; b < np; ++b) A[a * np + b] += ja * J[i * np + b];
            }
        bool stepped = false;
        std::vector<double> d(np);
        while (lam < 1e8) {
            // solve (A + lam diag A) d = -g by Gaussian elimination
            std::vector<double> M = A, y(np);
            for (std::size_t a = 0; a < np; ++a) { M[a * np + a] += lam * (A[a * np + a] + 1e-12); y[a] = -g[a]; }
            bool sing = false;
            for (std::size_t c = 0; c < np && !sing; ++c) {
                std::size_t piv = c;
                for (std::size_t rr = c + 1; rr < np; ++rr) if (std::abs(M[rr * np + c]) > std::abs(M[piv * np + c])) piv = rr;
                if (std::abs(M[piv * np + c]) < 1e-300) { sing = true; break; }
                if (piv != c) { for (std::size_t b = 0; b < np; ++b) std::swap(M[c * np + b], M[piv * np + b]); std::swap(y[c], y[piv]); }
                for (std::size_t rr = c + 1; rr < np; ++rr) {
                    const double f = M[rr * np + c] / M[c * np + c];
                    if (f == 0) continue;
                    for (std::size_t b = c; b < np; ++b) M[rr * np + b] -= f * M[c * np + b];
                    y[rr] -= f * y[c];
                }
            }
            if (!sing) {
                for (std::size_t c = np; c-- > 0;) {
                    double s = y[c];
                    for (std::size_t b = c + 1; b < np; ++b) s -= M[c * np + b] * d[b];
                    d[c] = s / M[c * np + c];
                }
                auto q2 = q;
                bool okv = true;
                for (std::size_t a = 0; a < np; ++a) { q2[a] += d[a]; if (a && !(q2[a] > 20 && q2[a] < 600)) okv = false; }
                if (okv) {
                    setp(q2);
                    resid(r2);
                    const double c2 = std::inner_product(r2.begin(), r2.end(), r2.begin(), 0.0);
                    if (c2 <= cost) { q = q2; r.swap(r2); cost = c2; lam *= 0.3; stepped = true; break; }
                }
            }
            lam *= 10;
        }
        setp(q);
        if (!stepped) break;
        double big = std::abs(d[0]) / 1e-7;
        for (std::size_t a = 1; a < np; ++a) big = std::max(big, std::abs(d[a]) / 1e-5);
        if (big < 1) break;
    }
    setp(q);
}

// knots where the local tempo leaves a straight tempo line (Douglas-Peucker on the local tempo curve)
std::vector<double> knotsFor(const Pts& p, const std::vector<char>& keep, double tolRel, int minSeg) {
    std::vector<double> xb, bb;
    std::vector<double> kx, kt, kw;
    for (std::size_t i = 0; i < p.x.size(); ++i) if (keep[i]) { kx.push_back(p.x[i]); kt.push_back(p.t[i]); kw.push_back(p.w[i]); }
    for (std::size_t i = 0, lo = 0, hi = 0; i < kx.size(); ++i) {   // weighted line through the beats within +-16
        while (kx[lo] < kx[i] - 16) ++lo;
        while (hi < kx.size() && kx[hi] <= kx[i] + 16) ++hi;
        if (hi - lo < 8) continue;
        double sw = 0, sx = 0, st = 0;
        for (std::size_t j = lo; j < hi; ++j) { const double w = std::sqrt(kw[j]); sw += w; sx += w * kx[j]; st += w * kt[j]; }
        const double mx = sx / sw, mt = st / sw;
        double sxy = 0, sxx = 0;
        for (std::size_t j = lo; j < hi; ++j) { const double w = std::sqrt(kw[j]); sxy += w * (kx[j] - mx) * (kt[j] - mt); sxx += w * (kx[j] - mx) * (kx[j] - mx); }
        if (sxx > 0 && sxy > 0) { xb.push_back(kx[i]); bb.push_back(60.0 * sxx / sxy); }
    }
    if (xb.size() < 2) return {};
    std::vector<double> sorted = bb;
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
    const double tol = tolRel * sorted[sorted.size() / 2];
    std::vector<std::size_t> kn = {0, xb.size() - 1};
    std::vector<std::pair<std::size_t, std::size_t>> stack = {{0, xb.size() - 1}};
    while (!stack.empty()) {
        const auto [i, j] = stack.back();
        stack.pop_back();
        if (xb[j] - xb[i] < 2 * minSeg) continue;
        double worst = -1;
        std::size_t at = i;
        for (std::size_t c = i + 1; c < j; ++c) {
            if (xb[c] - xb[i] < minSeg || xb[j] - xb[c] < minSeg) continue;
            const double line = bb[i] + (bb[j] - bb[i]) * (xb[c] - xb[i]) / (xb[j] - xb[i]);
            const double d = std::abs(bb[c] - line);
            if (d > worst) { worst = d; at = c; }
        }
        if (worst > tol) { kn.push_back(at); stack.push_back({i, at}); stack.push_back({at, j}); }
    }
    std::sort(kn.begin(), kn.end());
    std::vector<double> k;
    for (std::size_t c : kn) k.push_back(xb[c]);
    return k;
}

// fit a continuous piecewise-linear tempo to the points: knots, then three robust rounds (drop > 35 ms off)
bool fitMap(const Pts& p, const MapOptions& o, Model& m, std::vector<char>& keep) {
    keep.assign(p.x.size(), 1);
    bool any = false;
    for (int round = 0; round < 3; ++round) {
        auto k = knotsFor(p, keep, o.tempoTolerance, o.minSegmentBeats);
        if (k.size() < 2) return any;
        double lo = 1e18, hi = -1e18;
        for (std::size_t i = 0; i < p.x.size(); ++i) if (keep[i]) { lo = std::min(lo, p.x[i]); hi = std::max(hi, p.x[i]); }
        k.front() = lo;
        k.back() = hi;
        // first guess: the straight line through the kept points
        double sx = 0, st = 0, sxx = 0, sxt = 0, n = 0;
        for (std::size_t i = 0; i < p.x.size(); ++i) if (keep[i]) { sx += p.x[i]; st += p.t[i]; sxx += p.x[i] * p.x[i]; sxt += p.x[i] * p.t[i]; ++n; }
        const double per = (n * sxt - sx * st) / (n * sxx - sx * sx);
        if (!(per > 0)) return any;
        m.k = k;
        m.v.assign(k.size(), 60.0 / per);
        m.t0 = (st - per * sx) / n + per * k.front();
        m.times();
        fitModel(m, p, keep);
        any = true;
        for (std::size_t i = 0; i < p.x.size(); ++i) keep[i] = std::abs(m.at(p.x[i]) - p.t[i]) < 0.035;
    }
    return any;
}

// beat number of every peak again from the fitted map (fixes slips after breaks), then refit
Pts reassign(const Peaks& pk, const Model& m) {
    Pts out;
    double lastX = -1e18;
    // invert the map numerically: beats are increasing in time, so walk both together
    const double x0 = m.k.front() - 4096, x1 = m.k.back() + 4096;
    (void)x0; (void)x1;
    for (std::size_t i = 0; i < pk.t.size(); ++i) {
        // bisection for x with m.at(x) = t
        double lo = m.k.front() - 100000, hi = m.k.back() + 100000;
        for (int it = 0; it < 60; ++it) { const double mid = 0.5 * (lo + hi); (m.at(mid) < pk.t[i] ? lo : hi) = mid; }
        const double x = std::round(0.5 * (lo + hi));
        const double per = 60.0 / m.bpm(x);
        if (std::abs(m.at(x) - pk.t[i]) < std::min(0.035, 0.2 * per) && x > lastX) {
            out.x.push_back(x); out.t.push_back(pk.t[i]); out.w.push_back(pk.w[i]);
            lastX = x;
        }
    }
    return out;
}

double frameAct(const std::vector<float>& l, double t) {
    const long n = long(l.size()), f = std::lround(t * kFps);
    float top = -100.f;
    for (long k = std::max(0L, f - 1); k <= std::min(n - 1, f + 1); ++k) top = std::max(top, l[std::size_t(k)]);
    return sigm(top);
}

}  // namespace

bool makeGrid(const PulseBeat::Result& r, double duration, Grid& out, const MapOptions& o, MapReport* rep) {
    MapReport local;
    MapReport& R = rep ? *rep : local;
    R = MapReport{};
    out = Grid{};
    out.source = "pulse";
    out.model = "PULSE001";
    const Peaks pk = peaksOf(r.beatLogit);
    const double end = duration > 0 ? duration : double(r.beatLogit.size()) / kFps;

    // 1. the straight grid (PulseBeat::fitGrid) and how well it fits the peaks
    bool straightOk = r.ok && r.steady && r.bpm > 0;
    if (straightOk) {
        const double P = 60.0 / r.bpm;
        double s = 0, sw = 0;
        std::size_t on = 0;
        for (std::size_t i = 0; i < pk.t.size(); ++i) {
            const double k = std::round((pk.t[i] - r.firstBeatSeconds) / P), e = pk.t[i] - (r.firstBeatSeconds + k * P);
            if (std::abs(e) < 0.035) { s += pk.w[i] * e * e; sw += pk.w[i]; ++on; }
        }
        R.straightRmsMs = sw > 0 ? 1000.0 * std::sqrt(s / sw) : 0;
        R.straightShare = pk.t.empty() ? 0 : double(on) / double(pk.t.size());
    }
    // bar_doubt from the finished grid (constant or map), the same way for every path
    const auto finish = [&](Grid& gr) {
        const BarEvidence e = barEvidence(gr, r.downLogit, R.barMargin);
        R.barGap = e.gap;
        R.barPeak = e.peak;
        gr.confidence.barDoubt = barDoubt(e);
        clearDownbeatAlt(gr);
        if (e.altPhase > 0) {
            gr.confidence.downbeatAlt = (gr.downbeatBeat + e.altPhase) % gr.beatsPerBar;
            gr.confidence.downbeatAltGap = e.gap;
            gr.confidence.altForBeatCount = gr.beatCount;
            gr.confidence.altForBeatsPerBar = gr.beatsPerBar;
        }
        return gr.beatCount >= 2;
    };
    const auto constantGrid = [&]() {
        const double P = 60.0 / r.bpm, anchor = r.firstBeatSeconds;
        const double t0 = anchor - std::floor(anchor / P) * P;
        out.kind = "constant";
        out.targetBpm = r.bpm;
        out.beatsPerBar = 4;
        out.downbeatBeat = int(std::lround((anchor - t0) / P)) % 4;
        out.beatCount = int(std::floor((end - t0) / P - 1e-9)) + 1;
        out.segments = {{0, t0, r.bpm, r.bpm}};
        out.confidence = {tempoDoubt(r.gridActivation), 0.0, R.straightRmsMs, 0.0};
        R.barMargin = r.barVoteMargin;
        return finish(out);
    };
    if (straightOk && (R.straightRmsMs <= o.straightRmsMs || !o.tempoMaps)) return constantGrid();
    if (!o.tempoMaps) return false;

    // 2. tempo map: seed, beat numbers, fit, beat numbers again from the fit, fit again
    double period, phase;
    const auto fallback = [&](const char* why) { R.why = why; return straightOk ? constantGrid() : false; };
    if (!straightSeed(pk, period, phase)) return fallback("too few beat peaks");
    Pts pts = assign(pk, period, phase);
    if (pts.x.size() < std::size_t(2 * o.minSegmentBeats)) return fallback("too few beats for a tempo map");
    Model m;
    std::vector<char> keep;
    if (!fitMap(pts, o, m, keep)) return fallback("tempo map fit failed");
    for (int again = 0; again < 2; ++again) {
        Pts p2 = reassign(pk, m);
        if (p2.x.size() < std::size_t(2 * o.minSegmentBeats)) break;
        Model m2;
        std::vector<char> k2;
        if (!fitMap(p2, o, m2, k2)) break;
        pts = std::move(p2); m = std::move(m2); keep = std::move(k2);
    }
    R.tried = true;

    // 3. double time on the map's beats (as fitGrid): every other beat weak -> keep the strong half, refit
    const double xa = m.k.front(), xb = m.k.back();
    {
        double sum[2] = {0, 0};
        int cnt[2] = {0, 0};
        for (double x = xa; x <= xb; x += 1) { const int par = int(std::lround(x - xa)) % 2; sum[par] += frameAct(r.beatLogit, m.at(x)); ++cnt[par]; }
        const double even = sum[0] / std::max(1, cnt[0]), odd = sum[1] / std::max(1, cnt[1]);
        const double parity = std::max(even, odd) > 0 ? std::min(even, odd) / std::max(even, odd) : 1.0;
        R.parity = parity;
        if (parity < o.doubleTimeParity && cnt[0] + cnt[1] >= 32) {
            Pts h;
            for (double x = xa + (even >= odd ? 0 : 1); x <= xb; x += 2) {
                const double t = m.at(x);
                h.x.push_back((x - xa) / 2); h.t.push_back(t);
                const double a = frameAct(r.beatLogit, t);
                h.w.push_back(a * a);
            }
            Model mh;
            std::vector<char> kh;
            MapOptions oh = o;
            if (h.x.size() >= std::size_t(2 * o.minSegmentBeats) && fitMap(h, oh, mh, kh)) {
                // the half-time map's residual is against the full map's beats; keep the full map's numbers
                m = std::move(mh);
                R.halved = true;
            }
        }
    }

    // 4. renumber: beat 0 = the first beat at or after 0 s; the last beat before the end of the audio
    const auto timeOf = [&](double x) { return m.at(x); };
    double xFirst = m.k.front();
    while (timeOf(xFirst) >= 0) xFirst -= 1;
    xFirst += 1;
    double xLast = m.k.back();
    while (timeOf(xLast) < end) xLast += 1;
    xLast -= 1;
    while (timeOf(xLast) >= end) xLast -= 1;
    const int count = int(xLast - xFirst) + 1;
    if (count < 2) return fallback("no beats");
    std::vector<double> bps = {0};
    for (double k : m.k) { const double b = k - xFirst; if (b > 0 && b < count - 1) bps.push_back(b); }
    Grid g;
    g.source = "pulse";
    g.model = "PULSE001";
    g.kind = "tempo_map";
    g.beatCount = count;
    double t = timeOf(xFirst);
    for (std::size_t j = 0; j < bps.size(); ++j) {
        const double b0 = bps[j], b1 = j + 1 < bps.size() ? bps[j + 1] : double(count - 1);
        Segment s{int(b0), t, m.bpm(b0 + xFirst + 1e-9), m.bpm(b1 + xFirst - 1e-9)};
        if (j == 0) s.bpm0 = m.bpm(xFirst);
        g.segments.push_back(s);
        t = segTime(b1, b0, t, s.bpm0, (s.bpm1 - s.bpm0) / (b1 - b0));   // the next segment starts exactly here
    }
    // merge neighbours that are one straight tempo line (e.g. the constant run-out before / after the fit)
    for (std::size_t j = 1; j < g.segments.size();) {
        auto& a = g.segments[j - 1];
        const auto& b = g.segments[j];
        const double e = j + 1 < g.segments.size() ? g.segments[j + 1].beat : double(count - 1);
        const double sa = (a.bpm1 - a.bpm0) / (b.beat - a.beat), sb = (b.bpm1 - b.bpm0) / (e - b.beat);
        if (std::abs(sa - sb) < 1e-9 && std::abs(a.bpm1 - b.bpm0) < 1e-9) { a.bpm1 = b.bpm1; g.segments.erase(g.segments.begin() + long(j)); }
        else ++j;
    }

    // 5. fit quality, measured on the peaks against the final beats
    {
        double s = 0, sw = 0;
        std::size_t on = 0;
        for (std::size_t i = 0; i < pts.x.size(); ++i) {
            const double bt = beatAt(g, pts.t[i]);
            const double e = pts.t[i] - beatTime(g, std::round(bt));
            if (std::abs(e) < 0.035) { s += pts.w[i] * e * e; sw += pts.w[i]; ++on; }
        }
        R.mapRmsMs = sw > 0 ? 1000.0 * std::sqrt(s / sw) : 1e9;
        // share of the peaks the straight seed called beats; with double time, of those on the kept beats
        R.mapShare = pts.x.empty() ? 0 : double(on) / double(pts.x.size());
        if (R.halved) R.mapShare = std::min(1.0, 2.0 * R.mapShare);
    }

    // 6. bar line on the map's beats (fitGrid's vote, 32 bars either side)
    std::vector<double> gt = beatTimes(g);
    {
        std::vector<double> a(gt.size()), s(gt.size(), 0.0);
        for (std::size_t i = 0; i < gt.size(); ++i) {
            const auto f = std::min<std::size_t>(std::size_t(std::max(0L, std::lround(gt[i] * kFps))), r.downLogit.size() - 1);
            a[i] = sigm(r.downLogit[f]);
        }
        for (long i = 0; i < long(gt.size()); ++i)
            for (int k = -32; k <= 32; ++k) {
                const long j = i + 4L * k;
                if (j >= 0 && j < long(gt.size())) s[std::size_t(i)] += a[std::size_t(j)];
            }
        int votes[4] = {0, 0, 0, 0}, total = 0;
        for (long i = 0; i < long(gt.size()); ++i) {
            bool best = true;
            for (int d = -3; d <= 3 && best; ++d)
                if (d && i + d >= 0 && i + d < long(gt.size()) && !(s[std::size_t(i)] > s[std::size_t(i + d)])) best = false;
            if (best) { ++votes[i % 4]; ++total; }
        }
        const int barPos = int(std::max_element(votes, votes + 4) - votes);
        int runnerUp = 0;
        for (int i = 0; i < 4; ++i) if (i != barPos) runnerUp = std::max(runnerUp, votes[i]);
        g.beatsPerBar = 4;
        g.downbeatBeat = barPos;
        R.barMargin = total ? double(votes[barPos] - runnerUp) / total : 0.0;
    }

    // 7. target BPM: the time-weighted median beat interval, snapped to a whole BPM when close
    {
        std::vector<std::pair<double, double>> iv;
        for (std::size_t i = 1; i < gt.size(); ++i) iv.push_back({gt[i] - gt[i - 1], gt[i] - gt[i - 1]});
        std::sort(iv.begin(), iv.end());
        const double half = 0.5 * (gt.back() - gt.front());
        double acc = 0, med = iv.empty() ? 0.5 : iv.back().first;
        for (const auto& d : iv) { acc += d.second; if (acc >= half) { med = d.first; break; } }
        double bpm = 60.0 / med;
        if (o.integerSnapBpm > 0 && std::abs(bpm - std::round(bpm)) <= o.integerSnapBpm) bpm = std::round(bpm);
        g.targetBpm = bpm;
    }
    double act = 0;
    for (double tt : gt) act += frameAct(r.beatLogit, tt);
    act /= std::max<std::size_t>(1, gt.size());
    g.confidence.tempoDoubt = tempoDoubt(act);
    g.confidence.fitRmsMs = R.mapRmsMs;
    g.confidence.maxStretch = maxStretch(g);
    R.mapMaxStretch = g.confidence.maxStretch;
    R.mapTempoDoubt = g.confidence.tempoDoubt;
    R.segments = int(g.segments.size());
    R.beats = g.beatCount;

    // 8. the limits (§4.4 / §9)
    if (R.mapShare < o.minShare) return fallback("tempo map: too few peaks on it");
    if (R.mapRmsMs > o.fitRmsMs) return fallback("tempo map: residual over the limit");
    if (R.mapMaxStretch > o.maxStretch) return fallback("tempo map: stretch over the limit");
    if (R.mapTempoDoubt > o.tempoDoubt) return fallback("tempo map: tempo doubt over the limit");
    if (straightOk && R.mapMaxStretch < o.minDriftIfSteady) return fallback("tempo map: drift too small to replace a steady grid");
    if (R.mapMaxStretch < o.constantBelow) {
        // a straight track whose straight fit failed: one line through the map's beats, as a constant grid
        const double n = double(gt.size());
        double sx = 0, st = 0, sxx = 0, sxt = 0;
        for (std::size_t i = 0; i < gt.size(); ++i) { sx += double(i); st += gt[i]; sxx += double(i) * i; sxt += double(i) * gt[i]; }
        double P = (n * sxt - sx * st) / (n * sxx - sx * sx);
        if (!(P > 0)) return fallback("tempo map: no line");
        double bpm = 60.0 / P;
        if (o.integerSnapBpm > 0 && std::abs(bpm - std::round(bpm)) <= o.integerSnapBpm) { bpm = std::round(bpm); P = 60.0 / bpm; }
        double t0 = (st - P * sx) / n;                     // phase for that period (mean offset)
        const int back = int(std::floor(t0 / P));
        t0 -= back * P;
        Grid c = g;
        c.kind = "constant";
        c.targetBpm = bpm;
        c.downbeatBeat = ((g.downbeatBeat - back) % 4 + 4) % 4;
        c.beatCount = int(std::floor((end - t0) / P - 1e-9)) + 1;
        c.segments = {{0, t0, bpm, bpm}};
        double s = 0, sw = 0;
        for (std::size_t i = 0; i < pts.x.size(); ++i) {
            const double e = pts.t[i] - (t0 + std::round((pts.t[i] - t0) / P) * P);
            if (std::abs(e) < 0.035) { s += pts.w[i] * e * e; sw += pts.w[i]; }
        }
        c.confidence.fitRmsMs = sw > 0 ? 1000.0 * std::sqrt(s / sw) : R.mapRmsMs;
        c.confidence.maxStretch = 0;
        g = std::move(c);
        R.segments = 1;
        R.beats = g.beatCount;
    }
    std::string why;
    if (!valid(g, &why)) return fallback("tempo map: invalid");
    out = std::move(g);
    return finish(out);
}

const char* phraseLabel(const std::string& label) {
    for (const char* x : {"intro", "build", "drop", "breakdown", "bridge", "cooldown", "outro", "other"})
        if (label == x) return x;
    return "other";
}

}  // namespace PulseGrid
