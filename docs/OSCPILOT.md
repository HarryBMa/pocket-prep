# OSC/PILOT layout for DECK001

OSC/PILOT is deadmau5's touchscreen OSC control surface (Windows, macOS, iPad). DKPRP writes
`DECK001.plt`, a ready-made OSC/PILOT project that plays DECK001 from a tablet and shows what the
deck is doing. The addresses it uses are the deck's control API in docs/OSC.md section 2.

## Setting it up

1. In DKPRP, Settings → OSC, type the deck's IP address under "DECK001 IP address" and save. Then
   Settings → Tablet control → "Save OSC/PILOT layout…" saves `DECK001.plt` (in the browser version it
   downloads). Without an address the file says 192.168.1.100.
2. Put the tablet and the deck on the same network.
3. Open the file in OSC/PILOT: go into edit mode (Tab, or swipe down from the top right corner)
   and press OPEN. The free trial can't open project files; you need a licence.
4. If the address is wrong: in edit mode press SETTINGS; under destination A, PROJECT SPECIFIC is
   on; change HOST to the deck's IP. SEND TO PORT stays 9000.

Nothing else needs setting up. The deck answers on the port the tablet sends from, and OSC/PILOT
listens there, so the labels fill in after the first button you press. Press REFRESH to fetch
everything at once.

The layout is 1024 × 768, a landscape tablet. On a bigger screen it sits in the top-left corner.

## What's on the screen

| Area | Controls | Sends |
| --- | --- | --- |
| Top | title, artist, BPM, tempo %, keylock mode, elapsed, remaining, position bar | (shows deck state) |
| Left | PLAY | `/deck001/play` |
| | hot cues A to H | `/deck001/cue/1` … `/8` |
| | QUANTIZE, KEYLOCK | `/deck001/quantize`, `/deck001/keylock` |
| Middle | LOOP | `/deck001/loop` |
| | LOOP SIZE: HALVE, DOUBLE | `/deck001/loop/size` −1, +1 |
| | LOOP MOVE: BACK, FORWARD | `/deck001/loop/move` −1, +1 |
| | BEAT JUMP: BACK, FORWARD | `/deck001/beatjump` −1, +1 |
| | TEMPO −, + and TEMPO FINE −, + | `/deck001/tempo/coarse`, `/deck001/tempo/fine` |
| | RESET TEMPO | `/deck001/tempo/reset` |
| Right | BROWSE, UP, DOWN, LOAD | `/deck001/browse`, `/deck001/browse/select` −1, +1, `/deck001/browse/load` |
| | AUTO PILOT | `/deck001/autopilot` |
| | LANES | `/deck001/lanes` 1 / 0 |
| | REFRESH | `/deck001/refresh` |

## How the buttons behave

- Every button sends its value when pressed and 0 when let go. The deck ignores the 0 for
  triggers and treats it as "no step" for the step buttons, so a press does one thing.
- PLAY, LOOP, QUANTIZE, AUTO PILOT and each hot cue have a coral lamp above them. The lamp shows
  what the deck reports (`/deck001/state/...`), not what the tablet thinks, so it stays right
  when something changes on the deck itself. Lamps can't be pressed.
- LANES is an on/off switch (sends 1, then 0); its lamp shows whether the deck is actually
  sending the automation lanes.
- No button sends MIDI. Everything goes to OSC destination A only.

## For whoever maintains it

The generator is `src/oscpilot.rs`; `cargo test --release oscpilot -- --ignored` also writes
`target/DECK001.plt` to try (set `DECK001_HOST` to aim it at a deck). The tests check that every
address in the file is listed in docs/OSC.md.

The `.plt` format has no public spec. It is JSON; widgets keep their settings under numeric keys
(the property id shifted left 16 bits, plus an index for properties that come in sets). We learned
the ids from OSC/PILOT 1.15.5: the bundled `default_dj.plt` / `default_dj_ipad.plt`, the demo project
inside `OSCpilot.exe`, and the widget editor in the exe, which names the property behind each field.
The ones we use:

| Key | Field |
| --- | --- |
| 65536 | value; a label's text |
| 131072 | OSC ADDRESS |
| 196608 | widget name |
| 655360 | colour (index into the project's 8-colour `palette`) |
| 1441792 | TOGGLE (false = momentary) |
| 2293760, 2359296, 2424832 | MIDI CH, MIDI CC, MIDI NOTE (empty = no MIDI) |
| 2490368 | READ ONLY |
| 3014656, 3080192, 3145728, 3735552 | font size, font colour, bold, align (0 left, 1 centre, 2 right) |
| 3932160 | button TEXT |
| 4128768, 4194304 | OSC OFF / ON (buttons), OSC LOW / HIGH (sliders) |
| 4784128 … 4784132 | OSC SOCKET A … E |
| 786432 | border |

The project's own OSC destination is stored at the top level: `project_specific_osc`,
`osc_address`, `osc_sendto_port`, `osc_recv_port` (Listen On, 8000 as in OSC/PILOT's defaults),
`osc_send_bundles`, `osc_tuio_enabled`, and the same names with `__B` … `__E` for the other
destinations. OSC/PILOT draws widgets at their pixel bounds; it doesn't scale the project to the
window. A button's lit fill isn't drawn when it is much under 24 px tall, which is why the lamps are
24 px.

## What was checked, and what wasn't

Checked on Windows with OSC/PILOT 1.15.5: the generated file loads (the free trial opens only its
built-in demo, so a copy of the app had the demo swapped for this file), all 31 buttons send the
addresses and values above as OSC integers, the lamps send nothing, and state messages sent back
to the port the app sends from update the labels, the lamps and the position bar.

Not checked: a licensed OSC/PILOT opening the file through File → OPEN, the iPad app, and a real
DECK001 on the other end.
