# OSC: show automation and DECK001 control

Two things use OSC (Open Sound Control, UDP):

1. **Show automation.** In DKPRP each track can carry OSC lanes: envelopes (a value that moves with
   the music, for example light intensity) and timed messages (a scene change on the drop). DKPRP can
   draft them from the analysis (phrases, drops, energy). The export writes them to the card and
   DECK001 sends them while the track plays, so lights and visuals follow the set without anyone
   at a desk. This is the "attached OSC" idea from Syndicate (formerly AUTO/PILOT), done at prep time.
2. **Control.** DECK001 listens for OSC so a touch surface (OSC/PILOT, TouchOSC, a lighting desk)
   can drive it, and sends its state back so the surface shows it. DKPRP can write a ready-made
   OSC/PILOT layout for it.

Version 1 of everything below. Readers ignore fields they don't know.

## 1. Lanes on the card

```
POCKETDECK/osc.json              index: which lane file belongs to which audio file, and the targets
POCKETDECK/osc/xxxxxxxx.json     lanes for one track (xxxxxxxx = the track id, 8 hex digits, as in analysis/)
```

Only tracks that have at least one lane get a file. The deck matches by audio path, the same path
written in `export.pdb` and `stems.json` (`/Contents/<Artist>/<Album>/<file>`).

### osc.json

```json
{
  "version": 1,
  "targets": [
    { "name": "A", "host": "192.168.1.50", "port": 7000, "enabled": true },
    { "name": "B", "host": "192.168.1.51", "port": 8000, "enabled": false }
  ],
  "tracks": { "/Contents/Artist/Album/file.mp3": "/POCKETDECK/osc/0000002A.json" }
}
```

- `targets`: up to five, named `A`…`E` (like OSC/PILOT and Syndicate). `host` is an IPv4 address
  or a hostname; `port` 1…65535. A target that is not `enabled`, or is unreadable, receives nothing.
  Set in DKPRP Settings → OSC; the export writes them so the deck needs no setup of its own.

### osc/xxxxxxxx.json

```json
{
  "version": 1,
  "file_path": "/Contents/Artist/Album/file.mp3",
  "duration_ms": 312000,
  "lanes": [
    {
      "kind": "envelope", "name": "Intensity", "address": "/lights/intensity",
      "type": "float", "min": 0.0, "max": 1.0, "targets": ["A"], "muted": false,
      "points": [ { "t_ms": 0, "v": 0.2, "curve": "linear" }, { "t_ms": 64000, "v": 1.0, "curve": "step" } ]
    },
    {
      "kind": "message", "name": "Scenes", "targets": ["A"], "muted": false,
      "messages": [ { "t_ms": 64000, "address": "/scene/drop", "args": [1] } ]
    }
  ]
}
```

Times are **milliseconds of the audio file** (track time), so tempo changes, keylock and key shift
don't move them. Envelope rules:

- `points` are sorted by `t_ms`; `v` is normalised 0…1. The value sent is `min + v × (max − min)`;
  `type` `"int"` rounds to the nearest integer and sends an OSC `i`, `"float"` sends an `f`.
- `curve` is how the value travels from this point to the next: `linear` or `step` (hold this value
  until the next point). Before the first point the first value holds; after the last, the last.
- `address` starts with `/` and contains no spaces, `#`, `*`, `,`, `?`, `[`, `]`, `{`, `}`.

Message rules:

- `args` are numbers or strings: an integer sends `i`, any other number `f`, a string `s`.
- A message fires when playback **crosses** `t_ms` going forward in normal play (the previous
  position < `t_ms` ≤ the new position, with less than one second between the two). Seeks, cue
  jumps and loop wraps don't fire the messages they skip over; a loop wrap re-arms the messages
  inside the loop, so a message inside a playing loop fires on every pass.

A lane with `"muted": true` sends nothing. A lane with no enabled target sends nothing.

### What the deck does with lanes

1. On track load, look the path up in `osc.json`, read the lane file. Anything missing or
   unreadable means no lanes; never refuse or delay a track because of it.
2. While the track plays and OSC output is on (deck setting, default on when the card has
   targets), evaluate each envelope at the audible position and send it when the value changes,
   at most 50 times a second per lane; send every envelope once when playback starts. Fire
   messages as above. All of this happens on the UI/control thread, never the audio thread.
3. Paused: send nothing. A track unloaded or replaced: its lanes stop.

## 2. DECK001 control API

The deck listens on UDP **port 9000** (deck setting) once OSC CONTROL is switched on; it is off by default,
because OSC has no password. Every address starts with `/deck001`.
A **trigger** acts on an argument ≥ 0.5, or no argument; 0 (a button release) is ignored, so
momentary buttons work. **Steps** take one int or float argument, rounded, −64…64.

| Address | Argument | Does |
| --- | --- | --- |
| `/deck001/play` | trigger | play / pause |
| `/deck001/cue/1` … `/deck001/cue/8` | trigger | jump to hot cue A…H (sets it at the playhead if empty, like the pad) |
| `/deck001/loop` | trigger | loop on / off |
| `/deck001/loop/size` | steps | halve (−1) / double (+1) the loop |
| `/deck001/loop/move` | steps | move the loop by its own length |
| `/deck001/beatjump` | steps | jump by beats (the deck's beat-jump size) |
| `/deck001/tempo/coarse` | steps | tempo, coarse steps |
| `/deck001/tempo/fine` | steps | tempo, fine steps |
| `/deck001/tempo/reset` | trigger | tempo back to 0 % |
| `/deck001/quantize` | trigger | quantize on / off |
| `/deck001/keylock` | trigger | next keylock mode |
| `/deck001/browse` | trigger | open / close the browser |
| `/deck001/browse/select` | steps | move the browser selection |
| `/deck001/browse/load` | trigger | load the selected track |
| `/deck001/autopilot` | trigger | engage / disengage AUTO PILOT (as the on-screen key) |
| `/deck001/lanes` | 0 or 1 | show automation (lane output) off / on |
| `/deck001/refresh` | trigger | send every state value now |

Unknown addresses and malformed packets are ignored. Bundles (`#bundle`) are unpacked.

### State the deck sends back

To the address and port the last control message came from, and to the feedback target in the
deck settings if one is set. On change, and all of it on `/deck001/refresh` and every 5 s.

| Address | Type | Value |
| --- | --- | --- |
| `/deck001/state/playing` | i | 1 playing, 0 paused |
| `/deck001/state/loop` | i | 1 / 0 |
| `/deck001/state/quantize` | i | 1 / 0 |
| `/deck001/state/lanes` | i | 1 / 0 |
| `/deck001/state/autopilot` | i | 1 engaged (any state but Disabled), 0 off |
| `/deck001/state/bpm` | f | the playing tempo |
| `/deck001/state/tempo` | f | tempo change in percent |
| `/deck001/state/keylock` | s | the keylock mode as the deck shows it |
| `/deck001/state/title` | s | title of the loaded track |
| `/deck001/state/artist` | s | artist |
| `/deck001/state/time` | s | elapsed `m:ss` |
| `/deck001/state/remain` | s | remaining `-m:ss` |
| `/deck001/state/position` | f | 0…1 through the track, at most 10 times a second |
| `/deck001/state/cue/1` … `/8` | i | 1 when that hot cue is set |

## 3. OSC/PILOT layout

DKPRP writes `DECK001.plt` (OSC/PILOT project, JSON) with transport, hot cue, loop, beat jump,
tempo, browser and autopilot controls bound to the addresses above, and labels and read-only
lamps bound to the state addresses. Trigger controls are momentary buttons (1 on press, 0 on
release); a lamp above each on/off control shows the deck's state. The project carries its own
OSC destination A (the deck's IP, port 9000), so nothing needs setting up in OSC/PILOT; it
receives the state on the port it sends from. Generator: `src/oscpilot.rs`; how to use it:
docs/OSCPILOT.md.
