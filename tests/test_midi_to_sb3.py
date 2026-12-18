import json
import os
import struct
import tempfile
import unittest
import zipfile

from midi_parser import MIDIEvent, MIDIFile, MIDITrack, parse_midi
from sb3_builder import (
    MUSIC_CONCURRENCY_LIMIT,
    build_sb3,
    _midi_notes,
    _effective_note_volume,
)


def make_midi(events_by_track, ticks_per_beat=96, midi_format=1):
    tracks = [MIDITrack(events=list(events)) for events in events_by_track]
    return MIDIFile(
        format=midi_format,
        ticks_per_beat=ticks_per_beat,
        tracks=tracks,
    )


def encode_vlq(value):
    value = int(value)
    buffer = value & 0x7F
    result = bytearray()
    while True:
        value >>= 7
        if value:
            buffer <<= 8
            buffer |= ((value & 0x7F) | 0x80)
        else:
            break
    while True:
        result.append(buffer & 0xFF)
        if buffer & 0x80:
            buffer >>= 8
        else:
            break
    return bytes(result)


class MidiParserTests(unittest.TestCase):
    def test_cc7_cc11_and_cc64_are_parsed(self):
        track_data = b"".join([
            b"\x00\xB0\x07\x40",       # CC7 = 64
            b"\x00\xB0\x0B\x20",       # CC11 = 32
            b"\x00\xB0\x40\x7F",       # CC64 sustain on
            b"\x00\xB0\x78\x00",       # CC120 all sound off
            b"\x00\xB0\x79\x00",       # CC121 reset all controllers
            b"\x00\xB0\x7B\x00",       # CC123 all notes off
            b"\x00\xB0\x7F\x00",       # CC127 poly mode on (+ all notes off)
            b"\x00\x90\x3C\x64",       # Note On
            encode_vlq(96) + b"\x80\x3C\x00",
            b"\x00\xB0\x40\x00",       # CC64 sustain off
            b"\x00\xFF\x2F\x00",       # End of Track
        ])
        midi_bytes = (
            b"MThd"
            + struct.pack(">IHHH", 6, 0, 1, 96)
            + b"MTrk"
            + struct.pack(">I", len(track_data))
            + track_data
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "controllers.mid")
            with open(path, "wb") as midi_file:
                midi_file.write(midi_bytes)
            midi = parse_midi(path, skip_polyphony_check=True)

        event_types = [event.type for event in midi.tracks[0].events]
        self.assertEqual(
            event_types,
            ["volume", "expression", "sustain", "channel_mode",
             "channel_mode", "channel_mode", "channel_mode", "note_on",
             "note_off", "sustain"],
        )
        self.assertEqual(midi.tracks[0].events[0].value, 64)
        self.assertEqual(midi.tracks[0].events[1].value, 32)


class MidiBuilderTests(unittest.TestCase):
    def test_channel_state_and_sustain_are_shared_across_tracks(self):
        control_track = [
            MIDIEvent(0, "program_change", channel=0, program=7),
            MIDIEvent(0, "volume", channel=0, value=64),
            MIDIEvent(0, "expression", channel=0, value=32),
            MIDIEvent(0, "sustain", channel=0, value=127),
        ]
        note_track = [
            MIDIEvent(10, "note_on", channel=0, note=60, velocity=64),
            MIDIEvent(20, "note_off", channel=0, note=60, velocity=0),
            MIDIEvent(30, "sustain", channel=0, value=0),
        ]
        midi = make_midi([control_track, note_track])

        notes = _midi_notes(midi)

        self.assertEqual(len(notes), 1)
        note = notes[0]
        self.assertEqual((note.start, note.end), (10, 30))
        self.assertEqual(note.instrument, 8)  # 0-based GM program + 1
        self.assertEqual(note.volume, 64)
        self.assertEqual(note.expression, 32)
        self.assertEqual(note.velocity, 64)

    def test_note_off_can_be_in_a_different_track(self):
        midi = make_midi([
            [MIDIEvent(10, "note_on", channel=2, note=67, velocity=100)],
            [MIDIEvent(25, "note_off", channel=2, note=67, velocity=0)],
        ])

        notes = _midi_notes(midi)

        self.assertEqual(len(notes), 1)
        self.assertEqual((notes[0].start, notes[0].end), (10, 25))

    def test_vol_43_and_below_are_removed_before_legacy_trimming(self):
        midi = make_midi([[
            MIDIEvent(0, "volume", channel=0, value=127),
            MIDIEvent(0, "expression", channel=0, value=127),
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=42),
            MIDIEvent(0, "note_on", channel=0, note=61, velocity=43),
            MIDIEvent(0, "note_on", channel=0, note=62, velocity=44),
            MIDIEvent(0, "note_on", channel=0, note=63, velocity=45),
            MIDIEvent(96, "note_off", channel=0, note=60, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=61, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=62, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=63, velocity=0),
        ]], midi_format=0)

        raw_notes = _midi_notes(midi)
        self.assertEqual(
            [_effective_note_volume(note) for note in raw_notes],
            [42.0, 43.0, 44.0, 45.0],
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "volume_filter.sb3")
            result = build_sb3(midi, output_path, sound_limit=1)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        volume_values = project["targets"][0]["lists"]["list_Volume"][1]
        self.assertEqual(result["original_notes"], 4)
        self.assertEqual(result["volume_filtered_notes"], 2)
        self.assertEqual(result["notes"], 1)
        self.assertEqual(result["removed_notes"], 3)
        self.assertEqual(volume_values, [45.0])

    def test_min_volume_can_be_overridden(self):
        midi = make_midi([[
            MIDIEvent(0, "volume", channel=0, value=127),
            MIDIEvent(0, "expression", channel=0, value=127),
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=42),
            MIDIEvent(0, "note_on", channel=0, note=61, velocity=43),
            MIDIEvent(0, "note_on", channel=0, note=62, velocity=44),
            MIDIEvent(0, "note_on", channel=0, note=63, velocity=45),
            MIDIEvent(96, "note_off", channel=0, note=60, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=61, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=62, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=63, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "min_volume_override.sb3")
            result = build_sb3(midi, output_path, min_volume=42.5)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        volume_values = project["targets"][0]["lists"]["list_Volume"][1]
        self.assertEqual(result["min_volume"], 42.5)
        self.assertEqual(result["volume_filtered_notes"], 1)
        self.assertEqual(result["notes"], 3)
        self.assertEqual(volume_values, [43.0, 44.0, 45.0])

    def test_velocity_and_controllers_become_note_volume(self):
        midi = make_midi([[
            MIDIEvent(0, "volume", channel=0, value=127),
            MIDIEvent(0, "expression", channel=0, value=127),
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=64),
            MIDIEvent(96, "note_off", channel=0, note=60, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "velocity.sb3")
            result = build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        volume_values = project["targets"][0]["lists"]["list_Volume"][1]
        self.assertEqual(result["notes"], 1)
        self.assertEqual(volume_values[0], 64.0)

    def test_note_volume_above_100_is_clamped_without_scaling_lower_values(self):
        midi = make_midi([[
            MIDIEvent(0, "volume", channel=0, value=127),
            MIDIEvent(0, "expression", channel=0, value=127),
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=99),
            MIDIEvent(0, "note_on", channel=0, note=61, velocity=100),
            MIDIEvent(0, "note_on", channel=0, note=62, velocity=101),
            MIDIEvent(0, "note_on", channel=0, note=63, velocity=127),
            MIDIEvent(96, "note_off", channel=0, note=60, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=61, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=62, velocity=0),
            MIDIEvent(96, "note_off", channel=0, note=63, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "volume_clamp.sb3")
            build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        volume_values = project["targets"][0]["lists"]["list_Volume"][1]
        self.assertEqual(volume_values, [99.0, 100.0, 100.0, 100.0])


    def test_gm_volume_defaults_and_cc121_reset_behavior(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=127),
            MIDIEvent(10, "note_off", channel=0, note=60, velocity=0),
            MIDIEvent(15, "volume", channel=0, value=64),
            MIDIEvent(15, "expression", channel=0, value=32),
            MIDIEvent(20, "note_on", channel=0, note=61, velocity=127),
            MIDIEvent(25, "note_off", channel=0, note=61, velocity=0),
            MIDIEvent(30, "channel_mode", channel=0, controller=121, value=0),
            MIDIEvent(40, "note_on", channel=0, note=62, velocity=127),
            MIDIEvent(50, "note_off", channel=0, note=62, velocity=0),
        ]], midi_format=0)

        notes = {note.pitch: note for note in _midi_notes(midi)}
        self.assertEqual(notes[60].volume, 100)
        self.assertEqual(notes[60].expression, 127)
        self.assertEqual(notes[61].volume, 64)
        self.assertEqual(notes[61].expression, 32)
        self.assertEqual(notes[62].volume, 64)
        self.assertEqual(notes[62].expression, 127)

    def test_cc120_stops_active_and_sustained_notes(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=100),
            MIDIEvent(0, "note_on", channel=0, note=64, velocity=100),
            MIDIEvent(10, "sustain", channel=0, controller=64, value=127),
            MIDIEvent(20, "note_off", channel=0, note=64, velocity=0),
            MIDIEvent(30, "channel_mode", channel=0, controller=120, value=0),
            MIDIEvent(40, "note_off", channel=0, note=60, velocity=0),
        ]], midi_format=0)

        notes = _midi_notes(midi)
        ends = {note.pitch: note.end for note in notes}
        self.assertEqual(ends, {60: 30, 64: 30})

    def test_cc123_respects_sustain_and_cc121_resets_it(self):
        midi = make_midi([[
            MIDIEvent(0, "sustain", channel=0, controller=64, value=127),
            MIDIEvent(10, "note_on", channel=0, note=60, velocity=100),
            MIDIEvent(20, "channel_mode", channel=0, controller=123, value=0),
            MIDIEvent(30, "channel_mode", channel=0, controller=121, value=0),
            MIDIEvent(40, "note_on", channel=0, note=62, velocity=100),
            MIDIEvent(50, "note_off", channel=0, note=62, velocity=0),
            MIDIEvent(40, "note_on", channel=1, note=64, velocity=100),
            MIDIEvent(50, "channel_mode", channel=1, controller=127, value=0),
            MIDIEvent(60, "note_off", channel=1, note=64, velocity=0),
        ]], midi_format=0)

        notes = _midi_notes(midi)
        ends = {note.pitch: note.end for note in notes}
        self.assertEqual(ends, {60: 30, 62: 50, 64: 50})

    def test_trim_priority_uses_controller_adjusted_loudness(self):
        from sb3_builder import Note, _trim_polyphony

        notes = [
            Note(0, 96, 60, 100, 0, 1, 127, 127),
            Note(0, 96, 61, 100, 0, 1, 10, 127),
            Note(0, 96, 62, 100, 0, 1, 127, 127),
        ]
        kept, removed = _trim_polyphony(
            notes,
            sound_limit=3,
            ticks_per_beat=96,
            tick_to_seconds=lambda tick: tick / 192,
            polyphony_limit=2,
        )

        self.assertEqual(removed, 1)
        self.assertEqual({note.pitch for note in kept}, {60, 62})

    def test_scratch_concurrency_limit_is_enforced(self):
        events = []
        for pitch in range(31):
            events.append(MIDIEvent(
                0, "note_on", channel=0, note=36 + pitch, velocity=pitch + 90
            ))
        for pitch in range(31):
            events.append(MIDIEvent(
                96, "note_off", channel=0, note=36 + pitch, velocity=0
            ))
        midi = make_midi([events], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "polyphony.sb3")
            result = build_sb3(midi, output_path, sound_limit=100)

        self.assertEqual(MUSIC_CONCURRENCY_LIMIT, 30)
        self.assertEqual(result["max_polyphony"], 30)
        self.assertEqual(result["polyphony_limit"], 30)
        self.assertEqual(result["removed_notes"], 1)
        self.assertTrue(any("simultaneous sounds" in w for w in result["warnings"]))


    def test_channel_10_uses_scratch_midi_drum_block(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=9, note=36, velocity=100),
            MIDIEvent(96, "note_off", channel=9, note=36, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "drums.sb3")
            build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        stage_lists = project["targets"][0]["lists"]
        self.assertEqual(stage_lists["list_IsDrum"][1], [1])
        worker_opcodes = {
            block["opcode"]
            for block in project["targets"][1]["blocks"].values()
        }
        self.assertIn("music_midiPlayDrumForBeats", worker_opcodes)
        self.assertIn("control_if_else", worker_opcodes)

    def test_worker_variables_are_not_cloud_variables(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=100),
            MIDIEvent(96, "note_off", channel=0, note=60, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "local_variables.sb3")
            build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        worker_variables = project["targets"][1]["variables"]
        self.assertTrue(worker_variables)
        for variable_data in worker_variables.values():
            self.assertEqual(len(variable_data), 2)

    def test_note_duration_is_capped_at_scratch_maximum(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=100),
            MIDIEvent(101 * 96, "note_off", channel=0, note=60, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "long_note.sb3")
            result = build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        duration_values = project["targets"][0]["lists"]["list_DurationBeats"][1]
        self.assertEqual(duration_values, [100.0])
        self.assertEqual(result["duration_limited_notes"], 1)
        self.assertTrue(any("100-beat maximum" in w for w in result["warnings"]))


    def test_minimum_music_beat_duration_is_included_in_polyphony_limit(self):
        events = [MIDIEvent(0, "tempo", tempo=3000000)]
        for index in range(31):
            events.append(MIDIEvent(
                index, "note_on", channel=0, note=40 + index, velocity=100
            ))
            events.append(MIDIEvent(
                index + 1, "note_off", channel=0,
                note=40 + index, velocity=0
            ))
        events.sort(key=lambda event: (
            event.tick,
            0 if event.type == "note_off" else 1,
        ))
        midi = make_midi(
            [events], ticks_per_beat=96000, midi_format=0
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "minimum_beat_polyphony.sb3")
            result = build_sb3(midi, output_path, visual_mode=True)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        self.assertLessEqual(
            result["voice_pool_size"], MUSIC_CONCURRENCY_LIMIT
        )
        self.assertLessEqual(
            result["max_polyphony"], MUSIC_CONCURRENCY_LIMIT
        )
        self.assertGreater(result["removed_notes"], 0)
        self.assertEqual(project["extensions"], ["music", "pen"])

    def test_persistent_voice_pool_reuses_voices_and_preserves_tempo(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=100),
            MIDIEvent(24, "note_on", channel=0, note=64, velocity=100),
            MIDIEvent(48, "note_off", channel=0, note=60, velocity=0),
            MIDIEvent(72, "note_off", channel=0, note=64, velocity=0),
            MIDIEvent(72, "tempo", tempo=1000000),
            MIDIEvent(96, "note_on", channel=0, note=67, velocity=100),
            MIDIEvent(144, "note_off", channel=0, note=67, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "voice_pool.sb3")
            result = build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        stage_lists = project["targets"][0]["lists"]
        worker_blocks = project["targets"][1]["blocks"]
        self.assertEqual(result["notes"], 3)
        self.assertEqual(result["voice_pool_size"], 2)
        self.assertEqual(result["persistent_clones_created"], 2)
        self.assertEqual(stage_lists["list_VoiceNoteIndices"][1], [1, 3, 2])
        self.assertEqual(stage_lists["list_VoiceStartIndices"][1], [1, 3])
        self.assertEqual(stage_lists["list_VoiceEndIndices"][1], [2, 3])
        self.assertEqual(stage_lists["list_StartTempoBPM"][1], [120.0, 120.0, 60.0])
        starts = stage_lists["list_StartSeconds"][1]
        self.assertEqual(starts, [0.0, 0.125, 0.625])
        reset_ids = [
            block_id for block_id, block in worker_blocks.items()
            if block["opcode"] == "sensing_resettimer"
        ]
        self.assertEqual(len(reset_ids), 1)
        reset_block = worker_blocks[reset_ids[0]]
        self.assertEqual(
            worker_blocks[reset_block["next"]]["fields"]["VARIABLE"][0],
            "voiceSlot",
        )
        self.assertEqual(
            worker_blocks[reset_block["next"]]["parent"], reset_ids[0]
        )
        self.assertEqual(
            sum(1 for block in worker_blocks.values()
                if block["opcode"] == "sensing_timer"),
            2,
        )

        create_blocks = [
            block for block in worker_blocks.values()
            if block["opcode"] == "control_create_clone_of"
        ]
        self.assertEqual(len(create_blocks), 1)
        parent = worker_blocks[create_blocks[0]["parent"]]
        self.assertEqual(parent["opcode"], "control_repeat")
        repeat_input = parent["inputs"]["TIMES"]
        self.assertEqual(repeat_input, [1, [4, "2"]])
        self.assertIn(
            "control_start_as_clone",
            {block["opcode"] for block in worker_blocks.values()},
        )
        self.assertNotIn(
            "control_delete_this_clone",
            {block["opcode"] for block in worker_blocks.values()},
        )
        self.assertIn(
            "looks_hide",
            {block["opcode"] for block in worker_blocks.values()},
        )


    def test_each_midi_track_gets_its_own_persistent_sprite_and_voice_pool(self):
        midi = make_midi([
            [
                MIDIEvent(0, "note_on", channel=0, note=60, velocity=100),
                MIDIEvent(48, "note_off", channel=0, note=60, velocity=0),
                MIDIEvent(48, "note_on", channel=0, note=64, velocity=100),
                MIDIEvent(96, "note_off", channel=0, note=64, velocity=0),
            ],
            [
                MIDIEvent(0, "note_on", channel=1, note=48, velocity=100),
                MIDIEvent(96, "note_off", channel=1, note=48, velocity=0),
            ],
        ])
        midi.tracks[0].name = "Melody"
        midi.tracks[1].name = "Bass"

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "per_track_sprites.sb3")
            result = build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        self.assertEqual(result["track_sprite_count"], 2)
        self.assertEqual(result["track_voice_counts"], {
            "Track 0": 1,
            "Track 1": 1,
        })
        self.assertEqual([target["name"] for target in project["targets"]], [
            "Stage", "Track 0 - Melody", "Track 1 - Bass"
        ])
        self.assertIn("list_VoiceNoteIndices", project["targets"][0]["lists"])
        self.assertIn(
            "list_Track1_VoiceNoteIndices",
            project["targets"][0]["lists"],
        )
        for sprite in project["targets"][1:]:
            opcodes = {block["opcode"] for block in sprite["blocks"].values()}
            self.assertIn("control_start_as_clone", opcodes)
            self.assertNotIn("control_delete_this_clone", opcodes)
            self.assertIn("looks_hide", opcodes)

    def test_worker_caches_note_data_and_music_wait_is_not_warped(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=100),
            MIDIEvent(96, "note_off", channel=0, note=60, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "cached_note_data.sb3")
            build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        worker = project["targets"][1]
        blocks = worker["blocks"]
        variable_names = {
            value[0] for value in worker["variables"].values()
        }
        expected_variables = {
            "voiceSlot", "voiceCursor", "voiceStartIndex", "voiceEndIndex",
            "noteIndex", "noteDuration", "notePitch", "noteInstrument",
            "noteVolume", "noteIsDrum", "noteTempo", "noteStartSeconds",
        }
        self.assertEqual(variable_names, expected_variables)

        assigned_variables = {
            block["fields"]["VARIABLE"][0]
            for block in blocks.values()
            if block["opcode"] == "data_setvariableto"
        }
        self.assertEqual(assigned_variables, expected_variables)

        def procedure_warp(proccode):
            for block in blocks.values():
                if block["opcode"] != "procedures_definition":
                    continue
                prototype_id = block["inputs"]["custom_block"][1]
                mutation = blocks[prototype_id]["mutation"]
                if mutation["proccode"] == proccode:
                    return mutation["warp"]
            self.fail(f"Procedure not found: {proccode}")

        # A timed Music block must not sit inside a warp procedure. Scratch's
        # warp scheduler retries yielding blocks in a tight loop.
        self.assertEqual(
            procedure_warp("play current voice note"), "false"
        )
        # Pool creation is a short, non-timed operation and remains warp.
        self.assertEqual(
            procedure_warp("create persistent voice pool"), "true"
        )

        # The waiting logic must use cached variables rather than a Stage-list
        # reporter nested directly in the wait block's input.
        wait_blocks = [
            block for block in blocks.values()
            if block["opcode"] == "control_wait"
        ]
        self.assertEqual(len(wait_blocks), 1)
        wait_block = wait_blocks[0]
        duration_id = wait_block["inputs"]["DURATION"][1]
        duration_block = blocks[duration_id]
        self.assertEqual(duration_block["opcode"], "operator_subtract")
        start_reporter_id = duration_block["inputs"]["NUM1"][1]
        start_reporter = blocks[start_reporter_id]
        self.assertEqual(start_reporter["opcode"], "data_variable")
        self.assertEqual(
            start_reporter["fields"]["VARIABLE"][0], "noteStartSeconds"
        )

    def test_image_mode_adds_colorful_sprites_and_pen_trails(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=100),
            MIDIEvent(96, "note_off", channel=0, note=60, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "visual_mode.sb3")
            result = build_sb3(midi, output_path, visual_mode=True)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))
                files = set(archive.namelist())

        stage, worker = project["targets"]
        blocks = worker["blocks"]
        opcodes = {block["opcode"] for block in blocks.values()}

        self.assertTrue(result["visual_mode"])
        self.assertEqual(project["extensions"], ["music", "pen"])
        self.assertEqual(worker["size"], 80)
        self.assertTrue(worker["costumes"])
        self.assertEqual(
            worker["costumes"][0]["assetId"],
            "81f26205a533e64d83075c027551fc2e",
        )
        self.assertIn(worker["costumes"][0]["md5ext"], files)

        self.assertTrue({
            "looks_show", "motion_goto", "motion_pointindirection",
            "looks_seteffectto", "pen_setPenColorParamTo", "pen_penDown",
            "pen_clear", "motion_movesteps", "motion_ifonedgebounce",
            "looks_changeeffectby",
        }.issubset(opcodes))

        def one(opcode):
            found = [
                (block_id, block)
                for block_id, block in blocks.items()
                if block["opcode"] == opcode
            ]
            self.assertEqual(len(found), 1, opcode)
            return found[0]

        _, clear_pen = one("pen_clear")
        _, reset_timer = one("sensing_resettimer")
        self.assertEqual(reset_timer["parent"], next(
            block_id for block_id, block in blocks.items()
            if block is clear_pen
        ))

        _, clone_hat = one("control_start_as_clone")
        self.assertEqual(
            blocks[clone_hat["next"]]["opcode"], "looks_show"
        )
        move_id, move = one("motion_movesteps")
        self.assertEqual(move["inputs"]["STEPS"], [1, [4, "10"]])
        bounce_id, bounce = one("motion_ifonedgebounce")
        self.assertEqual(bounce["parent"], move_id)
        change_id, change = one("looks_changeeffectby")
        self.assertEqual(change["parent"], bounce_id)
        self.assertEqual(change["fields"]["EFFECT"][0], "COLOR")

        self.assertEqual(
            stage["lists"]["list_VoiceNoteIndices"][1],
            [1],
        )
        self.assertEqual(result["notes"], 1)

    def test_default_mode_does_not_add_pen_visuals(self):
        midi = make_midi([[
            MIDIEvent(0, "note_on", channel=0, note=60, velocity=100),
            MIDIEvent(96, "note_off", channel=0, note=60, velocity=0),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "default_mode.sb3")
            result = build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        worker = project["targets"][1]
        opcodes = {
            block["opcode"] for block in worker["blocks"].values()
        }
        self.assertFalse(result["visual_mode"])
        self.assertEqual(project["extensions"], ["music"])
        self.assertNotIn("pen_penDown", opcodes)
        self.assertNotIn("motion_movesteps", opcodes)
        self.assertEqual(worker["size"], 1)

    def test_voice_pool_is_empty_for_silent_midi(self):
        midi = make_midi([[
            MIDIEvent(0, "tempo", tempo=500000),
        ]], midi_format=0)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "silent.sb3")
            result = build_sb3(midi, output_path)
            with zipfile.ZipFile(output_path) as archive:
                project = json.loads(archive.read("project.json"))

        self.assertEqual(result["voice_pool_size"], 0)
        self.assertEqual(project["targets"][0]["lists"]["list_VoiceNoteIndices"][1], [])


if __name__ == "__main__":
    unittest.main()
