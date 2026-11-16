# Test data for library import (task 1.8)

Files written by rekordbox and Serato themselves, so the importers are tested on the real formats, not on
files DKPRP wrote to match its own reading of them.

| Folder | What | Made by | From | Licence |
|---|---|---|---|---|
| `rekordbox/database.xml` | Collection XML export: 6 tracks, memory cues, a folder and playlists | rekordbox 5.8.6 | [rekordcrate](https://github.com/Holzhaus/rekordcrate) `data/xml/database.xml` @ 68cd702 (the commit DKPRP already pins) | MPL-2.0 |
| `serato/usb_drive/_Serato_/` | `database V2` (4 tracks) and two crates from a USB drive | Serato DJ | [triseratops](https://github.com/Holzhaus/triseratops) `tests/data/library/usb_drive` @ 8e92aae | MPL-2.0 |
| `serato/tags/*/` | `Serato Markers2` tag contents (hot cues, names, saved loops) as Serato wrote them into MP3 (ID3 GEOB), AIFF, FLAC, MP4 and Ogg files | Serato DJ Pro | [serato-tags](https://github.com/Holzhaus/serato-tags) `data/` @ 26cbdf2, by Jan Holthuis | CC BY-SA 4.0 |

The tag folders are renamed (`<format>-<what>`), the files are unchanged. Only the `Markers2` tags are kept.
