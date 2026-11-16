# Synthetic Serato and rekordbox libraries (task 1.8)

`gen.py` writes a Serato drive and a rekordbox collection XML for testing the importer in `src/import`.
The files are written from the public documentation below, by a script that shares no code with the
importer, so the test is not the importer checking its own reading of the formats.

**What this is not:** a test on a real library. It shows the importer agrees with the documentation. It cannot
show what a Serato or rekordbox version writes that the documentation does not describe. "Tested on real
libraries" stays open until the import has run on copies of a DJ's own libraries.

## Use

    python tests/import_libraries/gen.py <output folder> [--bulk N]

Python 3.8+, standard library only. The output folder must be new, or one the script made before (it holds
a `.dkprp-synthetic` marker); anything else is refused, so it cannot write into a real `_Serato_` folder.
`cargo test full_export_reads_back` runs it into the test's temp folder (`src/import/synthetic_test.rs`):
read, preview, import, undo, with the times printed. `DKPRP_PYTHON` names the Python to use,
`DKPRP_SYNTH_BULK` the number of bulk tracks (default 1200).

Output:

| Path | What |
|---|---|
| `serato_drive/_Serato_/database V2`, `Subcrates/*.crate` | The Serato library |
| `serato_drive/Music/...` | Audio with Serato's tags (MP3, FLAC, M4A, AIFF) |
| `rekordbox/collection.xml` | The rekordbox export |
| `rekordbox/music/...` | Audio the XML points at (some only reachable through a search folder) |
| `expected.json` | What was written, in the programs' own terms (Serato cue index and ms, rekordbox `Num` / `Type` / `Start`) |

The audio is silence written by hand (MPEG-2 Layer III frames, FLAC constant subframes, 8-bit AIFF);
`base_silence.m4a` is 120 s of AAC silence made once with `ffmpeg -f lavfi -i anullsrc=r=44100:cl=mono -t 120
-c:a aac -b:a 8k`. The audio is not what is tested.

## Sources

| Format | Source |
|---|---|
| `Serato Markers2` (cues, loops, flips, colour, BPM lock) | Jan Holthuis, serato-tags, [`docs/serato_markers2.md`](https://github.com/Holzhaus/serato-tags/blob/main/docs/serato_markers2.md) |
| `Serato BeatGrid`, `Serato Autotags`, `Serato Analysis` | serato-tags [`serato_beatgrid.md`](https://github.com/Holzhaus/serato-tags/blob/main/docs/serato_beatgrid.md), [`serato_autotags.md`](https://github.com/Holzhaus/serato-tags/blob/main/docs/serato_autotags.md), [`serato_analysis.md`](https://github.com/Holzhaus/serato-tags/blob/main/docs/serato_analysis.md) |
| Where the tags sit in MP3, AIFF, FLAC and MP4 files | serato-tags [`docs/fileformats.md`](https://github.com/Holzhaus/serato-tags/blob/main/docs/fileformats.md) |
| `database V2` and `.crate` records | serato-tags [`scripts/database_v2.py`](https://github.com/Holzhaus/serato-tags/blob/main/scripts/database_v2.py); [triseratops](https://github.com/Holzhaus/triseratops) `src/library/database.rs` (field names and types); field order and the two version strings as in triseratops' sample `usb_drive` library |
| ID3v2.4 tag and `GEOB` frame | id3.org, id3v2.4.0-structure and id3v2.4.0-frames (4.15) |
| FLAC stream and `VORBIS_COMMENT` | xiph.org, FLAC format |
| MP4 `----` freeform atoms | the iTunes metadata layout (`mean` / `name` / `data` inside `moov.udta.meta.ilst`) |
| rekordbox collection XML | Pioneer DJ / AlphaTheta, "XML file format for playlists sharing" ([xml_format_list.pdf](https://cdn.rekordbox.com/files/20200410160904/xml_format_list.pdf)) |

## What is in the libraries

Serato (15 named tracks, one more path that is in a crate only, plus the bulk tracks):
hot cues with colours and names (also non-Latin), saved loops, all eight cues and eight loops on one track, a
`FLIP` entry (after the loops, and once as the first entry), `BPMLOCK`, track colour, a beat grid with one and
with two markers, MP3 / FLAC / M4A / AIFF variants, a track that was never analysed (no Serato tags), a cue and
a loop past the end of a short file, a file missing from disk, a path of about 300 characters, a path written
with backslashes, a track that is in a crate but not in the database, a crate entry for a file that is nowhere;
crates nested three deep, an empty crate, a crate naming a track twice, tracks in several crates, long and
non-Latin crate names, a file that is not a crate (`Broken.crate`), 1200 bulk tracks in one crate.

rekordbox (12 named tracks, a `TRACK` without `Location`, plus the same bulk files):
hot cues A-H with colours, memory cues, a hot loop and memory loops, fade-in / fade-out / load marks, a loop
without `End`, a hot cue number beyond H, two `TEMPO` entries, names with `& < > " '`, file names with
`# & % + ; '` and non-Latin characters, a Mac path with decomposed accents (as macOS writes file names), a
Windows path on a drive that does not exist, a missing file, a cue past the end; nested folders, an empty
folder, an empty playlist, two playlists of the same name in different folders, a playlist keyed by
`Location`, a track twice in a playlist, a key no track has.

In both, the test first gives one track ("Mine Already") cues set in DKPRP: they must survive the import.

## Where the documentation is unclear (what the generator does, so nothing is guessed silently)

Serato:
- **`LOOP` entry, bytes `12`-`13`.** The table gives offset `12` a length of 3 but puts "Locked" at `13` and the
  name at `14`. Written as: one zero byte at `12`, locked at `13`, name from `14` (the offsets, not the length).
- **`BeatGrid` footer byte** is "apparently random": written as `00`.
- **Order of entries in `Markers2`.** Not stated. Written as COLOR, CUE.., LOOP.., FLIP, BPMLOCK (the order in
  the documentation's examples, with FLIP placed before BPMLOCK). One track has FLIP first, to check that an
  entry the importer skips does not hide the ones after it.
- **Minimum length 470.** Stated for the ID3 tag ("seems to be"). The same padded content is used inside the
  FLAC and MP4 fields; whether Serato pads there is not stated.
- **FLAC `SERATO_AUTOGAIN` / MP4 `autgain`.** The field names are documented, the tag name inside the field is
  not. Written as `Serato Autotags`, the ID3 name. The importer does not read this field.
- **`Serato Markers_`** (the older tag with the first five cues, which Serato prefers when present) and, for
  MP4, the `markers` field Serato wants alongside `markersv2`: **not written.** A real Serato file has both.
  The importer reads `Markers2` only, so a file whose `Markers_` and `Markers2` disagree is not covered here.
- **`Serato Overview`, `Serato Offsets_`, `SERATO_RELVOL`, `SERATO_VIDEO_ASSOC`**: not written.
- **`database V2` `ufsb`.** triseratops lists it as unknown; in its sample library the value matches the file
  size in bytes (0x00E9C104 for a "14.6MB" file), so it is written as the file size. `ulbl`, `sbav` and most of
  the boolean fields have no documented meaning: written with the values seen in that sample.
- **Paths in `pfil` / `ptrk`.** Documented as relative to the drive root; the sample has files at the root
  only, so the separator for sub-folders is not shown. Written with `/`; one track is written with `\` in both
  the database and a crate. Whether Serato on macOS writes decomposed (NFD) characters there is not documented:
  not covered.
- **Smart crates** (`SmartCrates/*.scrate`), `History/`, `neworder.pref` contents: no documentation found; no
  smart crates are written. Crate names here only look like rules.
- **Ogg Vorbis**: the documentation says the layout differs "significantly" and does not give it. No Ogg file is
  written (the importer is tested on Serato's own Ogg tag dump in `tests/fixtures/import`). **WAV**: not in the
  documentation's tag section; not written.

rekordbox:
- **`POSITION_MARK` colours.** `Red` / `Green` / `Blue` are not in the format list; rekordbox 6 exports carry
  them on hot cues. Written on hot cues only.
- **Which characters `Location` percent-encodes.** The list says "URI formatted" and no more. Most tracks are
  written with everything but unreserved characters encoded; one track leaves `& ' ( )` and similar as they are.
- **Hot cue `Num` above 2.** The list's example stops at "A, B, C = 0, 1, 2"; D-H are written as 3-7.
- **Memory loops** are written as `Type="4"` with `Num="-1"`; the list does not show the combination.
- **`Entries` / `Count`** are written as the true counts (`Entries` of `COLLECTION` includes the track without
  a location).
- Only the XML export is covered. rekordbox's own database (`master.db`, encrypted) is not read by DKPRP.
