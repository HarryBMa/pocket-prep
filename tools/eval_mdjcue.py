#!/usr/bin/env python3
"""Scores mix-in / mix-out candidates against the M-DJCUE cue-point annotations (target for task 2.2).

    python tools/eval_mdjcue.py <M-DJCUE folder> <analysis folder>

<M-DJCUE folder> holds `M-DJCUE-master/annotations/*.jams`; <analysis folder> holds DKPRP's analysis of the
aligned audio, one `<track>.m4a.json` per track (cargo test --release -- --ignored analyse_folder).

Reference (the dataset's own rules): three annotators per track; marks within 0.5 s are one position; a
position counts when at least two of the three marked it. Cue-ins exist only in the intro (up to the first
beat of the main section), cue-outs only after the main section starts, so candidates are scored only inside
those zones. A cue-out may carry a fade region (time .. time + duration): a candidate inside any annotator's
region also counts.

Reported per candidate rule: tracks, hit rate (tracks whose single candidate hits), and for rules with several
candidates per track: recall (agreed positions that have a candidate within the tolerance), precision
(candidates in the zone that hit) and tracks with at least one hit. Tolerances: 0.5 s and one beat.
Also checks the audio against the annotation: how far the marked cues are from DKPRP's beats and bar starts.
"""
import glob
import json
import os
import statistics
import sys

TOL = 0.5


def positions(jam, label):
    """Merged positions: [(time, annotators)], and fade regions [(start, end)]."""
    marks, regions = [], []
    for i, a in enumerate(jam["annotations"]):
        for d in a["data"]:
            if d["value"]["label"] == label:
                marks.append((d["time"], i))
                if d.get("duration"):
                    regions.append((d["time"], d["time"] + d["duration"]))
    marks.sort()
    groups = []
    for t, who in marks:
        if groups and t - groups[-1][-1][0] <= TOL:
            groups[-1].append((t, who))
        else:
            groups.append([(t, who)])
    n = len(jam["annotations"])
    return [(statistics.mean(t for t, _ in g), len({w for _, w in g}) / n) for g in groups], regions


def grid(a):
    beat = a["period_ms"] / 1000.0
    first = a["first_beat_ms"] / 1000.0
    bar0 = a["phrases"]["first_downbeat_ms"] / 1000.0
    return beat, first, bar0, a.get("beats_per_bar", 4)


def nearest(t, anchor, step):
    return abs((t - anchor + step / 2) % step - step / 2)


def lines(a, bars, start=None, end=None):
    """Every `bars`-bar line of the grid between start and end (seconds)."""
    beat, _, bar0, bpb = grid(a)
    step, dur = bars * bpb * beat, a["duration_ms"] / 1000.0
    t, out = bar0, []
    while t < dur:
        if (start is None or t >= start - 1e-6) and (end is None or t <= end + 1e-6):
            out.append(t)
        t += step
    return out


def section_starts(a, kinds=None):
    return [s["start_ms"] / 1000.0 for s in a.get("sections", []) if kinds is None or s["kind"] in kinds]


def first_core(a):
    """Start of the first section that is not an intro (the end of the mix-in zone as DKPRP sees it)."""
    for s in a.get("sections", []):
        if s["kind"].lower() != "intro":
            return s["start_ms"] / 1000.0
    return 0.0


def phr(a, shown=True):
    """MAP001's phrases (the suggest_folder tool): start times in s; `shown`: only those whose label is shown."""
    return [p for p in a.get("_suggest", {}).get("phrases", []) if not shown or p["shown"] == p["label"]]


def starts(ps):
    return [p["start_ms"] / 1000.0 for p in ps]


def sug(a, rules):
    return [x["start_ms"] / 1000.0 for x in a.get("_suggest", {}).get("suggestions", []) if x["rule"] in rules or (rules == "phrase" and x["rule"].startswith("phrase:"))]


def confirm_all(a):
    """What "Confirm all" gives with the default rules (no stems here, so no vocal cues): the shown drop and
    breakdown starts, and the analysis' own points where no phrase suggestion sits within half a beat."""
    out = [p["start_ms"] / 1000.0 for p in phr(a) if p["label"] in ("drop", "breakdown")]
    half = a["period_ms"] / 2000.0
    for c in a.get("auto_cues", []):
        t = c["start_ms"] / 1000.0
        if all(abs(t - x) > half for x in out):
            out.append(t)
    return sorted(out)


def automatic(a):
    """What is placed without asking: a shown drop or breakdown start of MAP001 with a ClubCraft section start
    within half a beat (suggest.rs, mark_sure)."""
    half = a["period_ms"] / 2000.0
    secs = [s["start_ms"] / 1000.0 for s in a.get("sections", [])]
    return [p["start_ms"] / 1000.0 for p in phr(a) if p["label"] in ("drop", "breakdown") and any(abs(s - p["start_ms"] / 1000.0) <= half for s in secs)]


def start_cue(a):
    """(seconds, how): the start cue as suggest.rs places it (`start` in the suggest file: the first bar line, or the
    bar line where the kick comes in after a beatless intro); the first bar line for files made before that rule."""
    st = a.get("_suggest", {}).get("start")
    return (st["ms"] / 1000.0, st["how"]) if st else (a["phrases"]["first_downbeat_ms"] / 1000.0, "bar")


def automatic2(a, start_on_bar=False):
    """As placed since 23 Nov (Harry): the agreed drops and breakdowns, a start cue, and the analysis' outro start;
    one per position (half a beat). `start_on_bar`: the start cue on the grid's first bar line, as before the
    beatless-intro rule."""
    half = a["period_ms"] / 2000.0
    out = [a["phrases"]["first_downbeat_ms"] / 1000.0 if start_on_bar else start_cue(a)[0]]
    for t in automatic(a) + [c["start_ms"] / 1000.0 for c in a.get("auto_cues", []) if c["label"] == "Outro"]:
        if all(abs(t - x) > half for x in out):
            out.append(t)
    return sorted(out)


RULES_IN = {
    "2.2 automatic now: start on the first bar line": automatic2,
    "2.2 automatic at ac22940 (same rule)": lambda a: automatic2(a, True),
    "2.2 automatic, no action (both analyses agree)": automatic,
    "2.2 Confirm all, default rules": confirm_all,
    "2.2 mix_in rule (off by default)": lambda a: sug(a, {"mix_in"}),
    "2.2 default suggestions (drop, breakdown)": lambda a: [p["start_ms"] / 1000.0 for p in phr(a) if p["label"] in ("drop", "breakdown")],
    "MAP001: first phrase start after the first": lambda a: starts(phr(a, False))[1:2],
    "MAP001: first two phrase starts": lambda a: starts(phr(a, False))[:2],
    "MAP001: second and third phrase start": lambda a: starts(phr(a, False))[1:3],
    "MAP001: first two shown phrase starts": lambda a: starts(phr(a))[:2],
    "MAP001: every phrase start": lambda a: starts(phr(a, False)),
    "MAP001: where the intro ends (first non-intro)": lambda a: [p["start_ms"] / 1000.0 for p in phr(a, False) if p["label"] != "intro"][:1],
    "MAP001: first downbeat + where the intro ends": lambda a: [a["phrases"]["first_downbeat_ms"] / 1000.0] + [p["start_ms"] / 1000.0 for p in phr(a, False) if p["label"] != "intro"][:1],
    "DKPRP mix_in_ms (ClubCraft planner)": lambda a: [a["mix_in_ms"] / 1000.0] if a.get("mix_in_ms") is not None else [],
    "today: the analysis' own cues, placed unasked": lambda a: [c["start_ms"] / 1000.0 for c in a.get("auto_cues", [])],
    "baseline: first downbeat": lambda a: [a["phrases"]["first_downbeat_ms"] / 1000.0],
    "baseline: every section start": lambda a: section_starts(a),
    "baseline: every 8-bar line, first 64 bars": lambda a: lines(a, 8)[:9],
    "baseline: every 16-bar line, first 64 bars": lambda a: lines(a, 16)[:5],
}
RULES_OUT = {
    "2.2 automatic now: start on the first bar line": automatic2,
    "2.2 automatic at ac22940 (same rule)": lambda a: automatic2(a, True),
    "2.2 automatic, no action (both analyses agree)": automatic,
    "2.2 Confirm all, default rules": confirm_all,
    "2.2 mix_out rule (off by default)": lambda a: sug(a, {"mix_out"}),
    "2.2 default suggestions (drop, breakdown)": lambda a: [p["start_ms"] / 1000.0 for p in phr(a) if p["label"] in ("drop", "breakdown")],
    "MAP001: outro start (any confidence)": lambda a: [p["start_ms"] / 1000.0 for p in phr(a, False) if p["label"] == "outro"][-1:],
    "MAP001: last phrase start": lambda a: starts(phr(a, False))[-1:],
    "MAP001: last two phrase starts": lambda a: starts(phr(a, False))[-2:],
    "MAP001: every phrase start after the intro": lambda a: [t for t in starts(phr(a, False)) if t > first_core(a) + 1e-6],
    "DKPRP mix_out_ms (ClubCraft planner)": lambda a: [a["mix_out_ms"] / 1000.0] if a.get("mix_out_ms") is not None else [],
    "today: the analysis' own cues, placed unasked": lambda a: [c["start_ms"] / 1000.0 for c in a.get("auto_cues", [])],
    "baseline: outro start": lambda a: [a["phrases"]["outro_start_ms"] / 1000.0] if a["phrases"].get("outro_start_ms") is not None else [],
    "baseline: every section start after the intro": lambda a: [t for t in section_starts(a) if t > first_core(a) + 1e-6],
    "baseline: every 16-bar line after the intro": lambda a: lines(a, 16, start=first_core(a) + 1.0),
    "baseline: 32 bars before the end": lambda a: lines(a, 8)[-5:-4],
}


def score(rules, label, tracks, tol_beats=None):
    out = []
    for name, rule in rules.items():
        n = have = one_hit = cands = cand_hits = refs = ref_hits = 0
        for jam, a in tracks:
            pos, regions = positions(jam, label)
            agreed = [t for t, share in pos if share >= 0.66]
            anyone = [t for t, _ in pos]
            if not agreed:
                continue
            n += 1
            tol = TOL if tol_beats is None else tol_beats * a["period_ms"] / 1000.0
            # The zone the annotators covered: cue-ins up to their last mark, cue-outs from their first.
            lo, hi = (0.0, max(anyone) + tol) if label == "IN" else (min(anyone) - tol, 1e9)
            c = [t for t in rule(a) if lo <= t <= hi]
            hit = lambda t: any(abs(t - r) <= tol for r in agreed) or any(s - tol <= t <= e + tol for s, e in regions)
            hits = [t for t in c if hit(t)]
            have += 1 if c else 0
            one_hit += 1 if hits else 0
            cands += len(c)
            cand_hits += len(hits)
            refs += len(agreed)
            ref_hits += sum(1 for r in agreed if any(abs(t - r) <= tol for t in c))
        pct = lambda x, y: "%5.1f %%" % (100.0 * x / y) if y else "   -   "
        out.append("  %-46s tracks %3d  with a candidate %3d  per track %4.1f  >=1 hit %s  precision %s (%d/%d)  recall %s (%d/%d)"
                   % (name, n, have, cands / n if n else 0, pct(one_hit, n), pct(cand_hits, cands), cand_hits, cands, pct(ref_hits, refs), ref_hits, refs))
    return out


def main():
    data, analysis = sys.argv[1], sys.argv[2]
    tracks, problems = [], []
    for f in sorted(glob.glob(os.path.join(data, "M-DJCUE-master", "annotations", "*.jams"))):
        name = os.path.basename(f)[:-5]
        af = os.path.join(analysis, name + ".m4a.json")
        if os.path.exists(af):
            a = json.load(open(af, encoding="utf-8"))
            sf = os.path.join(analysis, name + ".m4a.suggest.json")
            a["_suggest"] = json.load(open(sf, encoding="utf-8")) if os.path.exists(sf) else {}
            tracks.append((name, json.load(open(f, encoding="utf-8")), a))
    print("%d tracks with audio and analysis" % len(tracks))

    # 1. Does the audio match the annotation? Marked cues should sit on beats, and mostly on bar starts.
    print("\nAudio check (marked cues against DKPRP's grid; marks are precise to 0.1 s):")
    good, bar_agree = [], 0
    for name, jam, a in tracks:
        beat, first, bar0, bpb = grid(a)
        marks = [d["time"] for an in jam["annotations"] for d in an["data"]]
        d_beat = statistics.median(nearest(t, first, beat) for t in marks)
        on_bar = sum(nearest(t, bar0, beat * bpb) <= 0.12 for t in marks) / len(marks)
        dur = a["duration_ms"] / 1000.0 - jam["file_metadata"]["duration"]
        ok = d_beat <= 0.08
        # Which beat of DKPRP's bar most marks sit on (0 = the annotators' bar starts are DKPRP's bar starts).
        phase = max(range(bpb), key=lambda k: sum(round((t - bar0) / beat) % bpb == k for t in marks))
        if ok:
            good.append((jam, a))
            bar_agree += phase == 0
        else:
            problems.append(name)
        print("  %s  median off-beat %.3f s  on a bar start %3.0f %%  duration %+6.2f s  %5.1f BPM (%s)  %s"
              % ("ok  " if ok else "FAIL", d_beat, 100 * on_bar, dur, a["bpm"], a["grid_source"], name))
    print("  %d of %d pass (median distance to a beat <= 0.08 s). Failing tracks are left out below: either the audio is"
          " another version, or DKPRP's grid is wrong for it (old vinyl with drifting tempo)." % (len(good), len(tracks)))
    print("  On %d of the %d passing tracks the marks sit on DKPRP's bar starts; on the other %d they sit on another beat of"
          " the bar (DKPRP's bar line and the annotators' differ). All passing tracks are scored below."
          % (bar_agree, len(good), len(good) - bar_agree))

    auto = [len(automatic(a)) for _, a in good]
    if auto:
        print()
        print("Placed without asking, over the whole track: %.1f per track, median %d, most %d; %d of %d tracks get none, %d get one, %d get two or more"
              % (sum(auto) / len(auto), statistics.median(auto), max(auto), sum(n == 0 for n in auto), len(auto), sum(n == 1 for n in auto), sum(n >= 2 for n in auto)))
    # The start cue: where it went, on every track with audio (not only the ones that pass the check above).
    how = {"bar": 0, "kick": 0, "unclear": 0}
    moved = []
    for name, _, a in tracks:
        t, h = start_cue(a)
        bar = a["phrases"]["first_downbeat_ms"] / 1000.0
        if h == "kick" and t - bar < 0.01:
            h = "bar"
        how[h] += 1
        km = a.get("_suggest", {}).get("kick_marker_ms")
        if km is not None:
            ticks = a.get("_suggest", {}).get("kick_in", {}).get("ticks_before", 0)
            sure = a.get("_suggest", {}).get("kick_sure")
            conf = a.get("_suggest", {}).get("kick_confidence")
            moved.append((km / 1000.0 - bar, bar, km / 1000.0, round((km / 1000.0 - bar) * 1000.0 / a["period_ms"]), ticks, name, sure, conf))
    print()
    print("Start cue on %d tracks: %d on the grid's first bar line, %d elsewhere" % (len(tracks), how["bar"], how["kick"] + how["unclear"]))
    print("First-kick marker (memory cue on the kick beat): %d of %d tracks get one placed without asking, %d a suggestion only, %d none"
          % (sum(1 for m in moved if m[6]), len(tracks), sum(1 for m in moved if not m[6]), len(tracks) - len(moved)))
    for d, bar, t, beats, ticks, name, sure, conf in sorted(moved, key=lambda m: (not m[6], m[0])):
        print("  %-10s kick %6.2f s (%3d beats after the start cue at %5.2f s), confidence %s, %s  %s"
              % ("PLACED" if sure else "suggestion", t, beats, bar, "%.2f" % conf if conf is not None else "-",
                 "percussion before" if ticks >= 0.25 else "no beat before  ", name))
    auto2 = [len(automatic2(a)) for _, a in good]
    if auto2:
        print("Placed without asking now (+ start cue, + outro): %.1f per track, median %d, most %d; %d of %d tracks get none, %d get one, %d get two, %d get three or more"
              % (sum(auto2) / len(auto2), statistics.median(auto2), max(auto2), sum(n == 0 for n in auto2), len(auto2), sum(n == 1 for n in auto2), sum(n == 2 for n in auto2), sum(n >= 3 for n in auto2)))
    per = [len(confirm_all(a)) for _, a in good]
    old = [len(a.get("auto_cues", [])) for _, a in good]
    if per:
        print()
        print("Cues per track over the whole track. Today (placed unasked): %.1f, most %d. 2.2 after Confirm all with the default "
              "rules (no stems here, so no vocal cues): %.1f, median %d, most %d; %d of %d tracks have more than 8 (the rest become memory cues)"
              % (sum(old) / len(old), max(old), sum(per) / len(per), statistics.median(per), max(per), sum(n > 8 for n in per), len(per)))
    for title, beats in (("0.5 s", None), ("one beat", 1.0)):
        print("\nCue-in (mix in), tolerance %s:" % title)
        print("\n".join(score(RULES_IN, "IN", good, beats)))
        print("Cue-out (mix out), tolerance %s:" % title)
        print("\n".join(score(RULES_OUT, "OUT", good, beats)))


if __name__ == "__main__":
    main()
