#!/usr/bin/env python3
"""Writes synthetic Serato and rekordbox libraries for the import tests (task 1.8).

    python gen.py <output folder> [--bulk N]

Everything is written from the public format documentation listed in README.md, with no code shared with
DKPRP's importer (src/import), so a test that reads these files is not checking the importer against itself.
`expected.json` in the output folder says what was written, in the source programs' own terms (Serato cue
index / ms, rekordbox Num / Type / Start), for the test to compare with.

Python 3.8+, standard library only. The output folder must be new or one this script made before
(it holds a `.dkprp-synthetic` marker): it never writes into a real Serato or rekordbox folder.
"""
import base64
import json
import os
import shutil
import struct
import sys
import unicodedata
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

HERE = os.path.dirname(os.path.abspath(__file__))
MARKER = ".dkprp-synthetic"


def fs(path):
    """Windows: the \\\\?\\ form, so paths over 260 characters can be written."""
    path = os.path.abspath(path)
    return "\\\\?\\" + path if os.name == "nt" and not path.startswith("\\\\") else path


def write(path, data):
    os.makedirs(fs(os.path.dirname(path)), exist_ok=True)
    with open(fs(path), "wb") as f:
        f.write(data)
    return len(data)


# ── Audio: silence, written by hand (the audio is not what is tested) ───────────────────────────

def mp3_audio(seconds):
    """MPEG-2 Layer III, 22.05 kHz mono, 8 kbit/s: 26-byte frames of digital silence (576 samples each)."""
    frame = b"\xff\xf3\x10\xc0" + bytes(22)
    return frame * (int(seconds * 22050 / 576) + 1)


def syncsafe(n):
    return bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F])


def id3v24(frames):
    """ID3v2.4 tag from (frame id, body) pairs (id3.org, id3v2.4.0-structure / -frames)."""
    body = b"".join(fid.encode() + syncsafe(len(b)) + b"\0\0" + b for fid, b in frames)
    return b"ID3\x04\x00\x00" + syncsafe(len(body)) + body


def id3_text(s):
    return b"\x03" + s.encode("utf-8")           # encoding 3 = UTF-8


def geob(description, data):
    """GEOB: encoding, MIME type, file name, description, object (id3v2.4.0-frames 4.15)."""
    return b"\x00application/octet-stream\x00" + b"\x00" + description.encode("latin-1") + b"\x00" + data


def crc(data, poly, bits):
    c, top, mask = 0, 1 << (bits - 1), (1 << bits) - 1
    for byte in data:
        c ^= byte << (bits - 8)
        for _ in range(8):
            c = ((c << 1) ^ poly) & mask if c & top else (c << 1) & mask
    return c


def flac_file(seconds, comments):
    """FLAC, 44.1 kHz mono 16 bit, CONSTANT subframes of 0 (xiph.org/flac/format.html)."""
    block = 4096
    nframes = int(seconds * 44100 / block) + 1
    total = nframes * block
    streaminfo = struct.pack(">HH", block, block) + bytes(6) + struct.pack(">Q", (44100 << 44) | (0 << 41) | (15 << 36) | total) + bytes(16)
    vendor = b"reference libFLAC 1.3.2 20170101"
    vc = struct.pack("<I", len(vendor)) + vendor + struct.pack("<I", len(comments))
    for k, v in comments:
        entry = k.encode("ascii") + b"=" + (v if isinstance(v, bytes) else v.encode("utf-8"))
        vc += struct.pack("<I", len(entry)) + entry
    out = [b"fLaC", b"\x00" + struct.pack(">I", len(streaminfo))[1:], streaminfo, b"\x84" + struct.pack(">I", len(vc))[1:], vc]
    for n in range(nframes):
        utf8 = chr(n).encode("utf-8")           # the frame number is "UTF-8 coded"
        head = b"\xff\xf8\xc9\x08" + utf8        # fixed block size 4096, 44.1 kHz, mono, 16 bit
        head += bytes([crc(head, 0x07, 8)])
        frame = head + b"\x00" + b"\x00\x00"     # subframe: CONSTANT, value 0
        out.append(frame + struct.pack(">H", crc(frame, 0x8005, 16)))
    return b"".join(out)


def aiff_file(seconds, id3):
    """AIFF, 8 kHz mono 8 bit, with the tag in an "ID3 " chunk."""
    n = int(seconds * 8000)
    comm = struct.pack(">hIh", 1, n, 8) + b"\x40\x0b\xfa\x00\x00\x00\x00\x00\x00\x00"   # 8000.0 as 80-bit extended
    ssnd = bytes(8) + bytes(n)
    chunks = b"COMM" + struct.pack(">I", len(comm)) + comm + b"SSND" + struct.pack(">I", len(ssnd)) + ssnd + (b"\0" if len(ssnd) % 2 else b"")
    if id3:
        chunks += b"ID3 " + struct.pack(">I", len(id3)) + id3 + (b"\0" if len(id3) % 2 else b"")
    return b"FORM" + struct.pack(">I", 4 + len(chunks)) + b"AIFF" + chunks


def box(kind, payload):
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def m4a_file(text_atoms, freeform):
    """base_silence.m4a (120 s of AAC silence, made once with ffmpeg) with a new moov.udta.meta.ilst.
    text_atoms: (atom, text); freeform: (name, text) written as ----:com.serato.dj:<name>."""
    base = open(os.path.join(HERE, "base_silence.m4a"), "rb").read()
    top, i = [], 0
    while i < len(base):
        size, kind = struct.unpack(">I4s", base[i:i + 8])
        top.append((kind, base[i + 8:i + size]))
        i += size
    assert top[-1][0] == b"moov", "base_silence.m4a must end with moov (no sample offsets to fix)"
    moov, kids, i = top[-1][1], [], 0
    while i < len(moov):
        size, kind = struct.unpack(">I4s", moov[i:i + 8])
        if kind != b"udta":
            kids.append(moov[i:i + size])
        i += size
    data = lambda text: box(b"data", struct.pack(">II", 1, 0) + text)          # type 1 = UTF-8 text
    ilst = b"".join(box(a, data(t.encode("utf-8"))) for a, t in text_atoms)
    for name, text in freeform:
        ilst += box(b"----", box(b"mean", bytes(4) + b"com.serato.dj") + box(b"name", bytes(4) + name.encode()) + data(text))
    hdlr = box(b"hdlr", bytes(4) + bytes(4) + b"mdir" + b"appl" + bytes(8) + b"\0")
    udta = box(b"udta", box(b"meta", bytes(4) + hdlr + box(b"ilst", ilst)))
    return b"".join(box(k, p) for k, p in top[:-1]) + box(b"moov", b"".join(kids) + udta)


# ── Serato tags (serato-tags docs: serato_markers2.md, serato_beatgrid.md, serato_autotags.md) ──

def b64_serato(raw, linefeeds=True):
    """Base64 without padding; a linefeed after every 72 characters."""
    s = base64.b64encode(raw).rstrip(b"=")
    return b"\n".join(s[i:i + 72] for i in range(0, len(s), 72)) if linefeeds else s


def entry(kind, data):
    return kind + b"\0" + struct.pack(">I", len(data)) + data


def rgb(hex6):
    return bytes.fromhex(hex6)


def markers2(t):
    """The `Serato Markers2` tag content for track spec t."""
    e = []
    flip = entry(b"FLIP", b"\x00\x00\x01" + b"Flip 1\0" + b"\x01" + struct.pack(">I", 2)
                 + b"\x00" + struct.pack(">I", 16) + struct.pack(">dd", 21.1875, 54.635)        # jump
                 + b"\x00" + struct.pack(">I", 16) + struct.pack(">dd", 60.0, 21.1875))          # last jump (loop)
    if t.get("flip") == "first":
        e.append(flip)
    e.append(entry(b"COLOR", b"\x00" + rgb(t.get("color", "ffffff"))))
    for c in t.get("cues", []):
        e.append(entry(b"CUE", b"\x00" + bytes([c["index"]]) + struct.pack(">I", c["ms"]) + b"\x00" + rgb(c["color"])
                       + b"\x00\x00" + c["name"].encode("utf-8") + b"\0"))
    for l in t.get("loops", []):
        e.append(entry(b"LOOP", b"\x00" + bytes([l["index"]]) + struct.pack(">II", l["start"], l["end"]) + b"\xff\xff\xff\xff"
                       + b"\x00\x27\xaa\xe1" + b"\x00" + bytes([1 if l.get("locked") else 0]) + l["name"].encode("utf-8") + b"\0"))
    if t.get("flip") == "last":
        e.append(flip)
    e.append(entry(b"BPMLOCK", b"\x01" if t.get("bpmlock") else b"\x00"))
    out = b"\x01\x01" + b64_serato(b"\x01\x01" + b"".join(e) + b"\x00")
    return out + bytes(max(0, 470 - len(out)))


def beatgrid(t):
    """Two markers when the track has a tempo change, else one; the footer byte is "apparently random"."""
    bpm = t["bpm"]
    if t.get("bpm2"):
        return b"\x01\x00" + struct.pack(">I", 2) + struct.pack(">fI", 0.25, 64) + struct.pack(">ff", 0.25 + 64 * 60 / bpm, t["bpm2"]) + b"\x00"
    return b"\x01\x00" + struct.pack(">I", 1) + struct.pack(">ff", 0.25, bpm) + b"\x00"


def autotags(t):
    return b"\x01\x01" + ("%.2f" % t["bpm"]).encode() + b"\0" + b"-3.257\0" + b"0.000\0"


def serato_tags(t):
    """(tag name, content) for every Serato tag this track carries."""
    if not t.get("tags", True):
        return []
    return [("Serato Analysis", b"\x02\x01"), ("Serato Autotags", autotags(t)), ("Serato Markers2", markers2(t)),
            ("Serato BeatGrid", beatgrid(t))]


def field_text(name, data, linefeeds=True):
    """FLAC / MP4 field: base64 of MIME type, NUL, NUL, tag name, NUL, content (fileformats.md)."""
    return b64_serato(b"application/octet-stream\0" + b"\0" + name.encode() + b"\0" + data, linefeeds)


def audio_file(t):
    """The bytes of track t's audio file with its common tags and Serato tags."""
    ext = t["rel"].rsplit(".", 1)[1].lower()
    tags = serato_tags(t)
    title, artist, secs = t["title"], t["artist"], t["seconds"]
    if ext in ("mp3", "aiff", "aif"):
        frames = [("TIT2", id3_text(title)), ("TPE1", id3_text(artist))] + [("GEOB", geob(n, d)) for n, d in tags]
        tag = id3v24(frames)
        return tag + mp3_audio(secs) if ext == "mp3" else aiff_file(secs, tag)
    if ext == "flac":
        names = {"Serato Analysis": "SERATO_ANALYSIS", "Serato Autotags": "SERATO_AUTOGAIN", "Serato Markers2": "SERATO_MARKERS_V2",
                 "Serato BeatGrid": "SERATO_BEATGRID"}
        return flac_file(secs, [("TITLE", title), ("ARTIST", artist)] + [(names[n], field_text(n, d)) for n, d in tags])
    if ext == "m4a":
        names = {"Serato Analysis": "analysisVersion", "Serato Autotags": "autgain", "Serato Markers2": "markersv2", "Serato BeatGrid": "beatgrid"}
        return m4a_file([(b"\xa9nam", title), (b"\xa9ART", artist)],
                        [(names[n], field_text(n, d, linefeeds=(n == "Serato Markers2"))) for n, d in tags])
    raise ValueError(ext)


# ── Serato library (database V2 and crates; field list from triseratops and serato-tags' database_v2.py) ──

def rec(name, data):
    return name.encode("ascii") + struct.pack(">I", len(data)) + data


def u16(s):
    return s.encode("utf-16-be")


def database_v2(tracks):
    out = rec("vrsn", u16("2.0/Serato Scratch LIVE Database"))
    for t in tracks:
        secs = t["seconds"]
        f = rec("ttyp", u16(t["rel"].rsplit(".", 1)[1].lower())) + rec("pfil", u16(t.get("db_path", t["rel"])))
        f += rec("tsng", u16(t["title"]))
        if t.get("artist"):
            f += rec("tart", u16(t["artist"]))
        if t.get("genre"):
            f += rec("tgen", u16(t["genre"]))
        f += rec("tlen", u16("%02d:%05.2f" % (secs // 60, secs % 60))) + rec("tsiz", u16("%.1fMB" % (t["size"] / 1048576)))
        f += rec("tbit", u16("8.0kbps")) + rec("tsmp", u16("22.1k")) + rec("tbpm", u16("%.2f" % t["bpm"]))
        f += rec("tadd", u16("1794700000")) + rec("tkey", u16(t.get("key", "Am")))
        f += rec("uadd", struct.pack(">I", 1794700000)) + rec("ulbl", b"\x00" + rgb(t.get("color", "ffffff")))
        f += rec("utme", struct.pack(">I", 1794600000)) + rec("ufsb", struct.pack(">I", t["size"])) + rec("sbav", b"\x02\x01")
        for flag, on in [("bhrt", 1), ("bmis", 0 if t["on_disk"] else 1), ("bply", 0), ("blop", 0), ("bitu", 0), ("bovc", 1), ("bcrt", 0),
                         ("biro", 0), ("bwlb", 0), ("bwll", 0), ("buns", 0), ("bbgl", 1 if t.get("bpmlock") else 0), ("bkrk", 0)]:
            f += rec(flag, bytes([on]))
        out += rec("otrk", f)
    return out


def crate(paths):
    out = rec("vrsn", u16("1.0/Serato ScratchLive Crate")) + rec("osrt", rec("tvcn", u16("#")) + rec("brev", b"\x00"))
    for col, width in [("song", "450"), ("artist", "0"), ("bpm", "0"), ("key", "0"), ("album", "0"), ("length", "0"), ("comment", "0")]:
        out += rec("ovct", rec("tvcn", u16(col)) + rec("tvcw", u16(width)))
    for p in paths:
        out += rec("otrk", rec("ptrk", u16(p)))
    return out


ARTISTS = ["Åsa Lind", "DJ Krüsh", "The Night Shift", "Moodymann Jr", "Señor Coconut", "Björk & Co", "A/B Test", "Guy Called Gérald"]
WORDS = ["Midnight", "Velvet", "Concrete", "Summer", "Static", "Paper", "Golden", "Hollow", "Neon", "Quiet"]
NOUNS = ["Groove", "Signal", "Garden", "Machine", "Letter", "Avenue", "Dream", "Engine", "River", "Room"]


def long_folder(root, target=300):
    """Folders that make the file's full path about `target` characters long (over Windows' old 260 limit)."""
    parts, base = [], len(os.path.abspath(root)) + len("/Music/Long/") + 40
    while base + sum(len(p) + 1 for p in parts) < target:
        parts.append("A folder name that is fairly long %02d" % len(parts))
    return "Music/Long/" + "/".join(parts)


def serato_library(out, bulk):
    root = os.path.join(out, "serato_drive")
    cue = lambda i, ms, name="", color="cc0000": {"index": i, "ms": ms, "name": name, "color": color}
    loop = lambda i, a, b, name="", locked=False: {"index": i, "start": a, "end": b, "name": name, "locked": locked}
    T = []

    def track(rel, title, artist, seconds=240, bpm=124.0, role=None, **kw):
        t = dict(rel=rel, title=title, artist=artist, seconds=seconds, bpm=bpm, role=role, on_disk=True, in_database=True, **kw)
        t.setdefault("cues", [])
        t.setdefault("loops", [])
        T.append(t)
        return t

    track("Music/House/01 Solid Groove.mp3", "Solid Groove", "Åsa Lind", color="ff9999", bpmlock=True, genre="House", cues=[
        cue(0, 250, "Start"), cue(1, 31218, "Vocal in", "cc8800"), cue(2, 62186, "Drop", "0000cc"), cue(4, 124122, "Break", "cc00cc")],
        loops=[loop(0, 62186, 66057, "Drop loop"), loop(1, 124122, 131864)])
    track("Music/House/Ünïcödé – Sång №1 ☆ (日本語).mp3", "Sång №1 ☆ 日本語", "Ünïcödé", bpm=126.0, cues=[
        cue(0, 1015, "äöüß"), cue(1, 60004, "Près du début"), cue(7, 200000, "終わり", "00cc00")], loops=[loop(3, 90000, 97619, "Ré-entrée")])
    track("Music/Flac/Deep Cut.flac", "Deep Cut", "DJ Krüsh", seconds=180, bpm=120.0, cues=[cue(0, 108, "In"), cue(3, 96000, "Out", "cccc00")],
          loops=[loop(0, 32000, 36000, "Four bars")])
    track("Music/M4A/Vocal Dub.m4a", "Vocal Dub", "The Night Shift", seconds=120, bpm=122.0, cues=[cue(0, 2000, "A"), cue(1, 33475, "B", "0000cc")],
          loops=[loop(0, 64950, 72819, "Hook")])
    track("Music/Aiff/Old Disco.aiff", "Old Disco", "Señor Coconut", seconds=120, bpm=112.0, bpm2=114.0, cues=[cue(0, 536, "Intro"), cue(2, 68000, "Strings")],
          loops=[loop(2, 92080, 100428, "Electric Guitar")])
    track(long_folder(root) + "/A track far down in folders.mp3", "Far Down", "A/B Test", seconds=60, cues=[cue(0, 5000, "Deep")], role="long_path")
    track("Music/House/All Eight.mp3", "All Eight", "Moodymann Jr", cues=[cue(i, 10000 + 20000 * i, "Cue %d" % (i + 1), "%02x00cc" % (30 * i)) for i in range(8)],
          loops=[loop(i, 12000 + 20000 * i, 15871 + 20000 * i, "") for i in range(8)], role="all_eight")
    track("Music/House/With A Flip.mp3", "With A Flip", "Björk & Co", flip="last", cues=[cue(0, 4000, "One"), cue(1, 36000, "Two")],
          loops=[loop(0, 36000, 39871, "L")], role="flip")
    track("Music/House/Flip First.mp3", "Flip First", "Björk & Co", flip="first", cues=[cue(0, 4000, "One")], role="flip_first")
    track("Music/House/Short With Late Cue.mp3", "Short With Late Cue", "Guy Called Gérald", seconds=60, cues=[cue(0, 1000, "Ok"), cue(1, 600000, "Past the end")],
          loops=[loop(0, 700000, 704000, "Past too")], role="past_end")
    track("Music/House/Never Analysed.mp3", "Never Analysed", "A/B Test", seconds=60, tags=False, role="no_tags")
    track("Music/House/Mine Already.mp3", "Mine Already", "Åsa Lind", cues=[cue(0, 9000, "Serato A"), cue(1, 41000, "Serato B")],
          loops=[loop(0, 73000, 76871, "Serato loop")], role="mine")
    track("Music/Gone/Deleted From Disk.mp3", "Deleted From Disk", "DJ Krüsh", cues=[cue(0, 1000, "x")], role="missing").update(on_disk=False)
    # database V2 and the crate name this one with backslashes (which separator Serato writes on Windows is not documented)
    track("Music/House/Backslash Path.mp3", "Backslash Path", "A/B Test", seconds=60, cues=[cue(0, 3000, "bs")], role="backslash")
    T[-1]["db_path"] = T[-1]["rel"].replace("/", "\\")
    track("Music/House/Only In A Crate.mp3", "Only In A Crate", "A/B Test", seconds=60, cues=[cue(0, 2500, "crate only")], role="crate_only").update(in_database=False)
    for i in range(bulk):
        a, w, n = ARTISTS[i % len(ARTISTS)], WORDS[(i // 8) % len(WORDS)], NOUNS[(i // 80) % len(NOUNS)]
        track("Music/Bulk/%04d %s - %s %s.mp3" % (i, a.replace("/", "-"), w, n), "%s %s %d" % (w, n, i), a, seconds=20, bpm=118.0 + i % 12, role="bulk",
              cues=[cue(0, 500 + i, "In"), cue(1, 8000 + i, "Mid", "0000cc")], loops=[loop(0, 8000 + i, 11871 + i, "")] if i % 3 == 0 else [])

    for t in T:
        t["abs"] = os.path.join(root, *t["rel"].split("/"))
        if t["on_disk"]:
            t["size"] = write(t["abs"], audio_file(t))
        else:
            t["size"] = 6220800
    by_role = lambda r: [t["rel"] for t in T if t["role"] == r]
    named = [t["rel"] for t in T if t["role"] != "bulk"]
    bulk_rels = by_role("bulk")
    crates = [
        (["House"], named[:2] + by_role("all_eight")),
        (["House", "Deep"], [named[2], named[3], named[0]]),                       # a track that is also in House
        (["House", "Deep", "Late Night ☾"], [named[4], named[4], named[1]]),     # the same track twice
        (["Empty"], []),
        (["Ünïcödé & Co. (日本語)"], [named[1]] + by_role("long_path")),
        (["Weekend 2026-11 (120-128 BPM, no vocals)"], by_role("flip") + by_role("flip_first") + by_role("past_end") + by_role("no_tags") + by_role("mine")),
        (["Edge cases"], by_role("missing") + [t["db_path"] for t in T if t["role"] == "backslash"] + by_role("crate_only") + ["Music/Nowhere/Not In Database And Gone.mp3"]),
        (["Big"], bulk_rels),
        (["Big", "First hundred"], bulk_rels[:100]),
    ]
    sdir = os.path.join(root, "_Serato_")
    write(os.path.join(sdir, "database V2"), database_v2([t for t in T if t["in_database"]]))
    for path, rels in crates:
        write(os.path.join(sdir, "Subcrates", "%%".join(path) + ".crate"), crate(rels))
    write(os.path.join(sdir, "Subcrates", "Broken.crate"), b"this is not a crate file")
    write(os.path.join(sdir, "Subcrates", ".DS_Store"), bytes(16))
    write(os.path.join(sdir, "neworder.pref"), "[begin record]\n[crate]House\n[end record]\n".encode("utf-16"))
    return {"root": root, "serato_dir": sdir, "tracks": T,
            "crates": [{"path": p, "tracks": r} for p, r in crates], "broken_crates": ["Broken"],
            "not_in_database_and_gone": ["Music/Nowhere/Not In Database And Gone.mp3"]}


# ── rekordbox collection XML (rekordbox "xml_format_list.pdf") ──────────────────────────────────

def location(path, style="strict"):
    """file://localhost/ + the path, percent-encoded. strict: everything but unreserved characters and "/";
    loose: also leaves "&'()!,+:;=@$" as they are (the format list does not say which rekordbox encodes)."""
    p = path.replace("\\", "/")
    if not p.startswith("/"):
        p = "/" + p
    return "file://localhost" + quote(p, safe="/:" if style == "strict" else "/:&'()!,+;=@$")


def attrs(pairs):
    return " ".join("%s=%s" % (k, quoteattr(str(v))) for k, v in pairs)


def rekordbox_library(out, serato):
    root = os.path.join(out, "rekordbox")
    music = os.path.join(root, "music")
    mark = lambda num, kind, start, end=None, name="", rgb3=None: {"num": num, "type": kind, "start": start, "end": end, "name": name, "rgb": rgb3}
    T = []

    def track(rel, name, artist, seconds=240, bpm=124.0, role=None, loc=None, style="strict", marks=(), **kw):
        t = dict(id=1000 + len(T) * 7, rel=rel, name=name, artist=artist, seconds=seconds, bpm=bpm, role=role, marks=list(marks), title=name, **kw)
        t["abs"] = os.path.join(music, *rel.split("/")) if rel else None
        t["size"] = write(t["abs"], audio_file(dict(t, tags=False))) if rel else 7654321
        t["location"] = location(loc if loc else t["abs"], style)
        T.append(t)
        return t

    track("main/Hot Cues & Loops (Mix).mp3",'Hot Cues & Loops <"Mix"> \'24', "Åsa Lind & Friends", bpm=124.0, bpm2=126.0, marks=[
        mark(0, 0, 0.25, name="Start", rgb3=(40, 226, 20)), mark(1, 0, 31.218, name="Vocal <in>", rgb3=(230, 40, 40)), mark(2, 0, 62.186, name="Drop & roll", rgb3=(48, 90, 255)),
        mark(3, 0, 93.154, rgb3=(224, 100, 27)), mark(4, 0, 124.122, name='Say "hi"', rgb3=(170, 114, 255)), mark(5, 0, 155.09, rgb3=(16, 177, 118)),
        mark(6, 4, 186.058, 193.8, name="Hot loop", rgb3=(255, 140, 0)), mark(7, 0, 217.026, name="Out", rgb3=(180, 50, 255)),
        mark(-1, 0, 0.25, name="Memory 1"), mark(-1, 0, 62.186), mark(-1, 0, 124.122, name="Mémoire"), mark(-1, 4, 31.218, 38.96, name="Memory loop"),
        mark(-1, 1, 0.0, 4.0, name="Fade in"), mark(-1, 2, 230.0, 236.0, name="Fade out"), mark(-1, 3, 0.25, name="Load")], role="main")
    track("main/Ünï #1 & 50% + más; 'q' (réédit) [日本語].mp3", "Ünï #1 & 50% + más (réédit) 日本語", "Señor Coconut", bpm=128.0,
          marks=[mark(-1, 0, 1.5, name="äöüß"), mark(0, 0, 15.5, name="終わり", rgb3=(40, 226, 20))], role="odd_chars")
    track("main/Loose Encoding & 'Quotes' (v2).mp3", "Loose Encoding", "A/B Test", style="loose", marks=[mark(0, 0, 8.0, name="L")], role="loose")
    track("mac/Mac Träck é.mp3", "Mac Träck é", "DJ Krüsh", loc=unicodedata.normalize("NFD", "/Users/dj/Music/rekordbox/Mac Träck é.mp3"),
          marks=[mark(0, 0, 12.0, name="Mac A", rgb3=(40, 226, 20)), mark(-1, 4, 20.0, 24.0, name="Mac loop")], role="mac_path")
    track("win/Win Track.flac", "Win Track", "The Night Shift", seconds=180, loc="Q:/DJ/Sets 2026/Win Track.flac",
          marks=[mark(1, 0, 16.0, name="Win B"), mark(-1, 0, 48.0)], role="win_path")
    track(None, "Gone From Disk", "DJ Krüsh", loc="Q:/DJ/Gone/Gone From Disk.mp3", marks=[mark(0, 0, 1.0)], role="missing")
    track("main/Mine Already.mp3", "Mine Already", "Åsa Lind", loc="Q:/DJ/Other Computer/Mine Already.mp3",
          marks=[mark(0, 0, 9.0, name="rekordbox A"), mark(1, 0, 41.0, name="rekordbox B"), mark(-1, 0, 73.0, name="rekordbox memory")], role="mine")
    track("main/Short With Late Cue.mp3", "Short With Late Cue", "Guy Called Gérald", seconds=60, marks=[mark(0, 0, 1.0, name="Ok"), mark(1, 0, 600.0, name="Past the end")], role="past_end")
    track("main/Odd Marks.mp3", "Odd Marks", "A/B Test", seconds=60, marks=[mark(0, 0, 2.0, name="Fine"), mark(1, 4, 9.0, None, name="Loop without End"),
                                                                              mark(8, 0, 12.0, name="Hot cue I"), mark(-1, 0, 30.0)], role="odd_marks")
    track("main/Disco Aiff.aiff", "Disco Aiff", "Señor Coconut", seconds=120, bpm=112.0, marks=[mark(0, 0, 0.536, name="Intro"), mark(-1, 4, 92.08, 100.428)], role="aiff")
    track("main/Vocal Dub.m4a", "Vocal Dub", "The Night Shift", seconds=120, bpm=122.0, marks=[mark(2, 0, 33.475, name="C")], role="m4a")
    track("main/No Marks.mp3", "No Marks", "A/B Test", seconds=60, role="no_marks")
    named = len(T)
    for s in [t for t in serato["tracks"] if t["role"] == "bulk"]:
        i = len(T) - named
        T.append(dict(id=5000 + i, rel=None, abs=s["abs"], size=s["size"], name=s["title"], title=s["title"], artist=s["artist"], seconds=20, bpm=s["bpm"],
                      role="bulk", location=location(s["abs"]),
                      marks=[mark(0, 0, 0.5 + i / 1000.0, name="In", rgb3=(40, 226, 20)), mark(-1, 0, 8.0 + i / 1000.0)]))
    ids = {t["role"]: t["id"] for t in T if t["role"] != "bulk"}
    bulk_ids = [t["id"] for t in T if t["role"] == "bulk"]
    pl = lambda name, keys, key_type=0: {"type": "playlist", "name": name, "key_type": key_type, "keys": keys}
    folder = lambda name, children: {"type": "folder", "name": name, "children": children}
    loc_of = {t["id"]: t["location"] for t in T}
    tree = [
        folder("Sets", [
            folder("2026", [pl("Friday ☾ <late>", [ids["main"], ids["odd_chars"], ids["mac_path"], ids["win_path"], ids["missing"]]),
                            pl("Warmup", [ids["mine"], ids["past_end"]])]),
            pl("Empty", []),
        ]),
        folder("Empty Folder", []),
        pl("Warmup", [ids["aiff"], ids["m4a"], ids["loose"]]),                        # same name as Sets/2026/Warmup
        pl("By Location", [loc_of[ids["main"]], loc_of[ids["odd_marks"]]], key_type=1),
        pl("Dupes & unknown", [ids["main"], ids["main"], ids["odd_marks"], 999999, ids["no_marks"]]),
        pl("All bulk", bulk_ids),
    ]

    x = ['<?xml version="1.0" encoding="UTF-8"?>', '', '<DJ_PLAYLISTS Version="1.0.0">',
         '  <PRODUCT Name="rekordbox" Version="6.8.5" Company="AlphaTheta"/>', '  <COLLECTION Entries="%d">' % (len(T) + 1)]
    for t in T:
        kind = {"mp3": "MP3 File", "flac": "FLAC File", "aiff": "AIFF File", "m4a": "M4A File"}[t["location"].rsplit(".", 1)[1].lower()]
        a = [("TrackID", t["id"]), ("Name", t["name"]), ("Artist", t["artist"]), ("Composer", ""), ("Album", "Synthetic"), ("Grouping", ""),
             ("Genre", "House"), ("Kind", kind), ("Size", t["size"]), ("TotalTime", int(t["seconds"])), ("DiscNumber", 0), ("TrackNumber", 0),
             ("Year", 2026), ("AverageBpm", "%.2f" % t["bpm"]), ("DateAdded", "2026-11-16"), ("BitRate", 8), ("SampleRate", 22050),
             ("Comments", ""), ("PlayCount", 0), ("Rating", 0), ("Location", t["location"]), ("Remixer", ""), ("Tonality", "Am"), ("Label", ""), ("Mix", "")]
        x.append("    <TRACK %s>" % attrs(a))
        x.append('      <TEMPO Inizio="0.250" Bpm="%.2f" Metro="4/4" Battito="1"/>' % t["bpm"])
        if t.get("bpm2"):
            x.append('      <TEMPO Inizio="%.3f" Bpm="%.2f" Metro="4/4" Battito="1"/>' % (0.25 + 64 * 60 / t["bpm"], t["bpm2"]))
        for m in t["marks"]:
            a = [("Name", m["name"]), ("Type", m["type"]), ("Start", "%.3f" % m["start"])]
            if m["end"] is not None:
                a.append(("End", "%.3f" % m["end"]))
            a.append(("Num", m["num"]))
            if m["rgb"]:
                a += zip(("Red", "Green", "Blue"), m["rgb"])
            x.append("      <POSITION_MARK %s/>" % attrs(a))
        x.append("    </TRACK>")
    x.append('    <TRACK TrackID="424242" Name="No Location" Artist="A/B Test" Kind="MP3 File" Size="1" TotalTime="1"/>')
    x.append("  </COLLECTION>")

    def nodes(ns, depth):
        pad = "  " * depth
        for n in ns:
            if n["type"] == "folder":
                x.append('%s<NODE %s>' % (pad, attrs([("Name", n["name"]), ("Type", 0), ("Count", len(n["children"]))])))
                nodes(n["children"], depth + 1)
                x.append("%s</NODE>" % pad)
            else:
                x.append('%s<NODE %s>' % (pad, attrs([("Name", n["name"]), ("Type", 1), ("KeyType", n["key_type"]), ("Entries", len(n["keys"]))])))
                x.extend('%s  <TRACK %s/>' % (pad, attrs([("Key", k)])) for k in n["keys"])
                x.append("%s</NODE>" % pad)

    x.append("  <PLAYLISTS>")
    x.append('    <NODE Type="0" Name="ROOT" Count="%d">' % len(tree))
    nodes(tree, 3)
    x += ["    </NODE>", "  </PLAYLISTS>", "</DJ_PLAYLISTS>", ""]
    xml = os.path.join(root, "collection.xml")
    write(xml, "\n".join(x).encode("utf-8"))
    return {"xml": xml, "search": [music], "tracks": T, "playlists": tree, "tracks_without_location": 1, "unknown_keys": [999999]}


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    out = os.path.abspath(argv[1])
    bulk = int(argv[argv.index("--bulk") + 1]) if "--bulk" in argv else 1200
    if os.path.isdir(out) and os.listdir(out):
        if not os.path.exists(os.path.join(out, MARKER)):
            sys.exit("%s is not empty and was not made by this script: not touching it" % out)
        shutil.rmtree(fs(out))
    write(os.path.join(out, MARKER), b"made by tests/import_libraries/gen.py\n")
    serato = serato_library(out, bulk)
    rekordbox = rekordbox_library(out, serato)
    write(os.path.join(out, "expected.json"), json.dumps({"serato": serato, "rekordbox": rekordbox}, ensure_ascii=False, indent=1).encode("utf-8"))
    print("wrote %d Serato and %d rekordbox tracks to %s" % (len(serato["tracks"]), len(rekordbox["tracks"]), out))


if __name__ == "__main__":
    main(sys.argv)
