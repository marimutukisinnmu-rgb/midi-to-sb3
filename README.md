# MIDI to SB3

Convert Standard MIDI Files to Scratch 3.0 projects using the built-in Music extension.

The generated project creates one Scratch sprite for each MIDI track. Each track sprite owns its own Stage note lists and creates a persistent voice pool at startup. Each voice clone owns a preassigned queue of note indices and is reused sequentially for all notes assigned to it; clones are not created and deleted for individual notes. The worker caches each note's fields in clone-local variables before entering timed waits or Music blocks, avoiding repeated list lookups while a timed block is being stepped. Playback uses a normal (non-warp) custom procedure because the Music note block yields while its sound plays; putting that timed block inside a warp procedure can cause the VM to retry it in a tight loop. The tempo, volume, and instrument setup blocks run synchronously immediately before the note block starts. Notes are scheduled against the shared project timer using absolute start times to avoid cumulative per-voice wait drift. Voice pools are allocated independently per track, while note trimming still enforces the project-wide Scratch Music polyphony limit.

## Requirements

- Python 3.10 or newer
- No third-party Python packages are required

## Usage

```powershell
python sb3_builder.py input.mid output.sb3
```

Limit note density and polyphony:

```powershell
python sb3_builder.py input.mid output.sb3 --sound 170
python sb3_builder.py input.mid output.sb3 --sound 170 -minvol 35
```

Add the colorful moving square characters and Pen trails from the reference project:

```powershell
python sb3_builder.py input.mid output-visual.sb3 -i
```

The optional `-i` (also `--image` or `--illustration`) mode adds the reference square-face costume at 80% size. One visible clone is created per persistent voice; each starts at a random stage position and direction, receives randomized costume and Pen colors, and draws a trail by moving 10 steps after each note and bouncing at the stage edges. The stage Pen layer is cleared at startup. This mode adds Scratch's built-in Pen extension. Without `-i`, the project remains audio-only and does not include Pen blocks or the Pen extension.

`--sound` accepts values from 1 to 300. It limits both:
- Note-on events in every trailing 0.5-second window.
- Simultaneously sounding notes, subject to Scratch Music's lower hard limit.

If the output path is omitted, a Save dialog is opened.

## MIDI support

- Standard MIDI File formats 0 and 1.
- PPQ (ticks-per-quarter-note) time division.
- Tempo changes, with BPM clamped to Scratch Music's 20–500 BPM range.
- Note On, Note Off, and Note On with velocity 0.
- Program Change, mapped through Scratch Music's built-in 128-GM-program to 21-instrument mapping.
- CC7 Channel Volume and CC11 Expression. Values are sampled when each note begins; GM defaults are CC7=100 and CC11=127. Their square-law response is combined with linear MIDI velocity to calculate an effective volume on the MIDI 0–127 scale. That result is clamped to Scratch's 0–100 range; values from 0 through 100 are kept as-is, and anything above 100 becomes 100.
- CC64 Sustain/Damper pedal. Note durations are extended until the pedal is released.
- CC120 All Sound Off, CC121 Reset All Controllers (including CC11 and sustain, but not CC7), and CC123 All Notes Off. CC124–127 also apply their All Notes Off side effect; their channel-mode behavior is not otherwise emulated.
- MIDI channel 10 (zero-based channel 9) uses Scratch Music's MIDI drum mapper instead of melodic instruments.
- Notes are paired FIFO by MIDI channel and pitch across all tracks. Channel program/controller state is shared across tracks, as in a merged MIDI stream.

For events at the same tick in different tracks, the converter uses track order and then original event order as a deterministic tie-breaker.

## Scratch Music limits and approximations

Scratch's built-in Music extension currently defines:
- 30 simultaneous sounds.
- 100 beats maximum for a play-note duration.
- MIDI note range 0–130.
- Tempo range 20–500 BPM.

Before applying density limits, the converter removes notes whose calculated per-note Scratch Vol is at or below 43 by default. Override this threshold with --min-volume VALUE (also accepted as --minvol or -minvol); valid values are 0 through 100. The value is calculated from MIDI velocity, CC7 Channel Volume, and CC11 Expression on the MIDI 0–127 scale, then clamped to Scratch's 0–100 range. Values at or below 100 are not scaled down; values above 100 become 100. The same clamped value is used for note filtering, note-priority comparisons, and the generated Stage Volume list. The existing --sound and 30-note polyphony trimming then runs on the remaining notes only. The converter applies a conservative 30-note polyphony ceiling even when --sound is higher. --sound still controls the rolling 0.5-second note-on limit. The persistent voice pool creates one clone per required voice (up to 30), and each clone processes its assigned notes sequentially. Notes longer than 100 beats are shortened to 100 beats and reported in the build warnings. A minimum 0.001-beat playback interval is accounted for during voice-capacity trimming.

Scratch Music's note block waits for the requested note duration; the audio engine's release tail can continue after that wait finishes. The voice allocator follows the block wait duration, while the extension's own concurrency guard remains the final protection against release-tail overlap. Scratch Music does not expose a MIDI velocity input, so velocity is approximated through each voice clone's volume setting. CC7 and CC11 changes during a note that has already started are not followed in real time; the values at note-on are used. Instrument sounds are approximations using Scratch's 21 built-in instruments, not a full General MIDI sound bank.

MIDI Format 2 (independent sequences) and SMPTE time division are not supported.

## Tests

Run the standard-library test suite:

```powershell
python -m unittest discover -s tests -v
```

## References

- [Reference Scratch project: Black MIDI player](https://scratch.mit.edu/projects/918600557/)

- [MIDI 1.0 Control Change Messages](https://midi.org/midi-1-0-control-change-messages)
- [Scratch VM Music extension](https://github.com/scratchfoundation/scratch-vm/blob/develop/src/extensions/scratch3_music/index.js)
- [Standard MIDI Files](https://midi.org/standard-midi-files)
