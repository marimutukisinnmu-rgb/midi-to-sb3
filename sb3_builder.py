"""Build data-driven Scratch 3.0 projects from MIDI files.

Architecture:
- MIDI note events are stored in Stage lists inside project.json.
- One hidden worker sprite schedules note groups by MIDI start tick.
- A warp custom block creates all note clones in the current tick group.
- Each note clone plays one note and deletes itself.
- MIDI tempo changes are replayed by changing Scratch Music tempo at each
  timeline event. Note durations are stored in beats.
- Effective tempo is clamped to the supported 20-500 BPM range before both
  timeline conversion and Scratch playback.

The builder enforces both a rolling 0.5-second note-on limit and a separate
simultaneous-note limit. The Scratch Music extension also has its own audio
concurrency limit; clones do not bypass that limit.
"""

import bisect
import hashlib
import json
import os
import heapq
import zipfile
from collections import defaultdict, deque
from dataclasses import dataclass


class SB3BuildError(Exception):
    """Raised when MIDI data cannot be represented as an SB3 project."""
    pass


SCRATCH_MAX_CLONES = 300
NPS_WINDOW_SECONDS = 0.5
MUSIC_CONCURRENCY_LIMIT = 30
DEFAULT_CHANNEL_VOLUME = 100
DEFAULT_EXPRESSION = 127
MIN_MUSIC_TEMPO = 20.0
MAX_MUSIC_TEMPO = 500.0
DEFAULT_MIDI_TEMPO = 500000
DEFAULT_SOUND_LIMIT = 30
MAX_MUSIC_BEATS = 100.0


@dataclass
class Note:
    start: int
    end: int
    pitch: int
    velocity: int
    channel: int
    instrument: int
    volume: int = DEFAULT_CHANNEL_VOLUME
    expression: int = DEFAULT_EXPRESSION


def _event_value(event, name, default=None):
    if isinstance(event, dict):
        return event.get(name, default)
    return getattr(event, name, default)


def _ordered_track_events(track_index, track):
    """Yield one track's events in stable tick order."""
    ordered = sorted(
        enumerate(track.events),
        key=lambda item: (int(_event_value(item[1], "tick", 0)), item[0])
    )
    for event_index, event in ordered:
        yield (
            int(_event_value(event, "tick", 0)),
            track_index,
            event_index,
            event,
        )


def _notes_from_events(ordered_events):
    """Pair note events while sharing controller state across MIDI tracks."""
    active = defaultdict(deque)
    sustained = defaultdict(deque)
    programs = defaultdict(int)
    volumes = defaultdict(lambda: DEFAULT_CHANNEL_VOLUME)
    expressions = defaultdict(lambda: DEFAULT_EXPRESSION)
    sustain_on = defaultdict(bool)
    notes = []
    last_tick = 0

    def close_note(channel, pitch, note_data, end_tick):
        start, velocity, program, volume, expression = note_data
        if end_tick <= start:
            return
        notes.append(Note(
            start=start,
            end=end_tick,
            pitch=max(0, min(130, pitch)),
            velocity=velocity,
            channel=channel,
            instrument=program + 1,
            volume=volume,
            expression=expression,
        ))

    def release_sustained(channel, end_tick):
        for (note_channel, pitch), queue in sustained.items():
            if note_channel != channel:
                continue
            while queue:
                close_note(channel, pitch, queue.popleft(), end_tick)

    for tick, _, _, event in ordered_events:
        last_tick = max(last_tick, tick)
        event_type = _event_value(event, "type")
        channel = int(_event_value(event, "channel", 0) or 0)

        if event_type == "program_change":
            program = int(_event_value(event, "program", 0))
            programs[channel] = max(0, min(127, program))

        elif event_type == "volume":
            volumes[channel] = max(
                0, min(127, int(_event_value(event, "value", 127)))
            )

        elif event_type == "expression":
            expressions[channel] = max(
                0, min(127, int(_event_value(event, "value", 127)))
            )

        elif event_type == "sustain":
            pedal_down = int(_event_value(event, "value", 0)) >= 64
            if sustain_on[channel] and not pedal_down:
                release_sustained(channel, tick)
            sustain_on[channel] = pedal_down

        elif event_type == "channel_mode":
            controller = int(_event_value(event, "controller", 0))

            if controller == 120:  # All Sound Off
                for (note_channel, pitch), queue in active.items():
                    if note_channel == channel:
                        while queue:
                            close_note(channel, pitch, queue.popleft(), tick)
                release_sustained(channel, tick)

            elif controller in (123, 124, 125, 126, 127):  # All Notes Off / mode switch
                for (note_channel, pitch), queue in active.items():
                    if note_channel != channel:
                        continue
                    while queue:
                        note_data = queue.popleft()
                        if sustain_on[channel]:
                            sustained[(channel, pitch)].append(note_data)
                        else:
                            close_note(channel, pitch, note_data, tick)

            elif controller == 121:  # Reset All Controllers
                release_sustained(channel, tick)
                sustain_on[channel] = False
                # RP-015 resets expression and pedals, but does not reset CC7.
                expressions[channel] = DEFAULT_EXPRESSION

        elif event_type == "note_on":
            pitch = int(_event_value(event, "note", 0))
            velocity = int(_event_value(event, "velocity", 0))
            active[(channel, pitch)].append(
                (tick, velocity, programs[channel], volumes[channel],
                 expressions[channel])
            )

        elif event_type == "note_off":
            pitch = int(_event_value(event, "note", 0))
            queue = active[(channel, pitch)]
            if queue:
                note_data = queue.popleft()
                if sustain_on[channel]:
                    sustained[(channel, pitch)].append(note_data)
                else:
                    close_note(channel, pitch, note_data, tick)

    # Close notes which never received Note Off, including notes still held
    # by the sustain pedal when the track data ends.
    for (channel, pitch), queue in active.items():
        while queue:
            close_note(channel, pitch, queue.popleft(), last_tick)

    for (channel, pitch), queue in sustained.items():
        while queue:
            close_note(channel, pitch, queue.popleft(), last_tick)

    return notes

def _track_notes(track):
    """Pair note events in one track (kept as a compatibility helper)."""
    return _notes_from_events(_ordered_track_events(0, track))


def _midi_notes(midi):
    """Merge all tracks so program and controller state is shared by MIDI channel."""
    streams = [
        _ordered_track_events(track_index, track)
        for track_index, track in enumerate(midi.tracks)
    ]
    ordered_events = heapq.merge(
        *streams,
        key=lambda item: (item[0], item[1], item[2])
    )
    return _notes_from_events(ordered_events)

def _build_tempo_map(midi):
    """Return a clamped tick->seconds converter and normalized tempo points."""
    events = []
    for track_index, track in enumerate(midi.tracks):
        for event_index, event in enumerate(track.events):
            if _event_value(event, "type") != "tempo":
                continue
            tempo = int(_event_value(event, "tempo", 0) or 0)
            if tempo > 0:
                events.append((
                    int(_event_value(event, "tick", 0)),
                    track_index,
                    event_index,
                    tempo,
                ))

    events.sort(key=lambda item: (item[0], item[1], item[2]))

    # MIDI's default tempo is 500,000 microseconds per quarter note (120 BPM).
    raw_points = [(0, DEFAULT_MIDI_TEMPO)]
    for tick, _, _, tempo in events:
        if tick == raw_points[-1][0]:
            raw_points[-1] = (tick, tempo)
        else:
            raw_points.append((tick, tempo))

    # Clamp BPM, then convert the clamped BPM back to microseconds per beat.
    tempo_points = []
    for tick, tempo_us in raw_points:
        bpm = 60_000_000.0 / tempo_us
        bpm = max(MIN_MUSIC_TEMPO, min(MAX_MUSIC_TEMPO, bpm))
        normalized_us = round(60_000_000.0 / bpm)
        if tempo_points and tempo_points[-1][0] == tick:
            tempo_points[-1] = (tick, normalized_us, bpm)
        else:
            tempo_points.append((tick, normalized_us, bpm))

    ticks = []
    seconds_at_tick = []
    tempos = []
    bpms = []
    elapsed = 0.0
    previous_tick = 0
    previous_tempo = tempo_points[0][1]

    for index, (tick, tempo_us, bpm) in enumerate(tempo_points):
        if index:
            elapsed += (
                (tick - previous_tick)
                * previous_tempo
                / 1_000_000
                / midi.ticks_per_beat
            )
        ticks.append(tick)
        seconds_at_tick.append(elapsed)
        tempos.append(tempo_us)
        bpms.append(bpm)
        previous_tick = tick
        previous_tempo = tempo_us

    def tick_to_seconds(tick):
        tick = max(0, int(tick))
        index = bisect.bisect_right(ticks, tick) - 1
        return (
            seconds_at_tick[index]
            + (tick - ticks[index])
            * tempos[index]
            / 1_000_000
            / midi.ticks_per_beat
        )

    return tick_to_seconds, [
        (tick, seconds_at_tick[index], bpms[index])
        for index, (tick, _, _) in enumerate(tempo_points)
    ]


def _max_polyphony(notes):
    """Return the exact maximum number of overlapping note intervals."""
    events = []
    for note in notes:
        events.append((note.start, 1))
        events.append((note.end, -1))

    # Note Offs are processed before Note Ons at the same tick.
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    maximum = 0
    for _, change in events:
        active += change
        maximum = max(maximum, active)
    return maximum


def _max_notes_in_window(notes, tick_to_seconds, window_seconds=0.5):
    """Return the maximum note-on count in any half-open time window."""
    starts = sorted(tick_to_seconds(note.start) for note in notes)
    left = 0
    maximum = 0
    for right, current_time in enumerate(starts):
        while current_time - starts[left] >= window_seconds:
            left += 1
        maximum = max(maximum, right - left + 1)
    return maximum


def _note_priority(note, ticks_per_beat):
    """Higher values are more likely to remain in the mix."""
    duration_beats = max(0.0, (note.end - note.start) / ticks_per_beat)
    # Prefer keeping notes that will actually sound louder after CC7/CC11.
    effective_level = (
        int(note.velocity) * int(note.volume) ** 2 * int(note.expression) ** 2
    )
    # Duration breaks equal-loudness ties in favor of sustained parts.
    return (effective_level, min(duration_beats, 8.0))


def _trim_polyphony(notes, sound_limit, ticks_per_beat, tick_to_seconds,
                    nps_window_seconds=0.5, polyphony_limit=None):
    """Enforce both a sliding NPS window and simultaneous-note limit.

    A note is removed as a whole. On overload, the quietest note is discarded;
    longer notes win velocity ties. The NPS window is half-open: notes exactly
    0.5 seconds apart do not count in the same window.
    """
    if not notes:
        return [], 0
    if polyphony_limit is None:
        polyphony_limit = sound_limit

    kept = [True] * len(notes)
    active = {}
    recent = deque()

    for index, note in enumerate(notes):
        start_seconds = tick_to_seconds(note.start)

        # Expire notes that are no longer sounding.
        expired = [
            active_index for active_index, active_note in active.items()
            if active_note.end <= note.start
        ]
        for active_index in expired:
            del active[active_index]

        # Keep only note starts inside the trailing half-second window.
        cutoff = start_seconds - nps_window_seconds
        while recent and tick_to_seconds(notes[recent[0]].start) <= cutoff:
            recent.popleft()
        while recent and not kept[recent[0]]:
            recent.popleft()

        recent.append(index)

        # Enforce the rolling NPS limit. A previous note may be removed if it
        # has lower priority than the newly-arrived note.
        recent_indices = [i for i in recent if kept[i]]
        if len(recent_indices) > sound_limit:
            lowest_index = min(
                recent_indices,
                key=lambda i: (_note_priority(notes[i], ticks_per_beat), i)
            )
            kept[lowest_index] = False
            active.pop(lowest_index, None)

        if not kept[index]:
            continue

        # Enforce simultaneous polyphony independently of the NPS limit.
        active[index] = note
        if len(active) > polyphony_limit:
            lowest_index = min(
                active,
                key=lambda i: (_note_priority(notes[i], ticks_per_beat), i)
            )
            del active[lowest_index]
            kept[lowest_index] = False

    trimmed = [note for index, note in enumerate(notes) if kept[index]]
    return trimmed, len(notes) - len(trimmed)

def _new_id(counter):
    counter[0] += 1
    return f"b{counter[0]:08x}"


def _number_input(value):
    return [1, [4, str(value)]]


def _reporter_input(block_id, shadow_type=4, default="0"):
    return [3, block_id, [shadow_type, str(default)]]


def _add_block(blocks, counter, opcode, parent=None, inputs=None,
               fields=None, top_level=False, x=0, y=0, shadow=False):
    block_id = _new_id(counter)
    block = {
        "opcode": opcode,
        "next": None,
        "parent": parent,
        "inputs": inputs or {},
        "fields": fields or {},
        "shadow": shadow,
        "topLevel": top_level,
    }
    if top_level:
        block["x"] = x
        block["y"] = y
    blocks[block_id] = block
    return block_id


def _add_variable_reporter(blocks, counter, variable_id, name, parent):
    return _add_block(
        blocks, counter, "data_variable", parent=parent,
        fields={"VARIABLE": [name, variable_id]}
    )


def _add_list_item_reporter(blocks, counter, list_id, list_name,
                            index_variable_id, index_name, parent):
    reporter_id = _add_block(
        blocks, counter, "data_itemoflist", parent=parent,
        fields={"LIST": [list_name, list_id]}
    )
    index_id = _add_variable_reporter(
        blocks, counter, index_variable_id, index_name, reporter_id
    )
    blocks[reporter_id]["inputs"]["INDEX"] = _reporter_input(
        index_id, shadow_type=6, default="1"
    )
    return reporter_id


def _add_list_length_reporter(blocks, counter, list_id, list_name, parent):
    return _add_block(
        blocks, counter, "data_lengthoflist", parent=parent,
        fields={"LIST": [list_name, list_id]}
    )


def _add_subtract_reporter(blocks, counter, left_id, left_name,
                           right_id, right_name, parent):
    reporter_id = _add_block(
        blocks, counter, "operator_subtract", parent=parent
    )
    left = _add_variable_reporter(
        blocks, counter, left_id, left_name, reporter_id
    )
    right = _add_variable_reporter(
        blocks, counter, right_id, right_name, reporter_id
    )
    blocks[reporter_id]["inputs"] = {
        "NUM1": _reporter_input(left, 4, "0"),
        "NUM2": _reporter_input(right, 4, "0"),
    }
    return reporter_id


def _link(blocks, previous_id, next_id):
    if previous_id is not None:
        blocks[previous_id]["next"] = next_id


def _build_worker_sprite(stage_lists, counter, layer_order=1):
    """Build a hidden manager and a warp custom block that spawns one tick batch."""
    sprite_id = "worker-sprite"
    variable_names = [
        "index", "groupIndex", "previousStart", "groupStart",
        "groupEndIndex", "noteDuration", "notePitch", "noteInstrument",
        "noteVolume", "noteIsDrum",
    ]
    # These are sprite-local variables, not Stage cloud variables.
    variables = {
        f"var_{name}": [name, 0]
        for name in variable_names
    }
    var_ids = {name: f"var_{name}" for name in variable_names}

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" '
        'viewBox="0 0 1 1"><rect width="1" height="1" '
        'fill="#ffffff" fill-opacity="0"/></svg>'
    ).encode("utf-8")
    asset_id = hashlib.md5(svg).hexdigest()
    costume = {
        "assetId": asset_id,
        "name": "costume1",
        "bitmapResolution": 1,
        "dataFormat": "svg",
        "md5ext": f"{asset_id}.svg",
        "rotationCenterX": 0,
        "rotationCenterY": 0,
    }

    sprite = {
        "isStage": False,
        "name": "Note Worker",
        "variables": variables,
        "lists": {},
        "broadcasts": {},
        "blocks": {},
        "comments": {},
        "currentCostume": 0,
        "costumes": [costume],
        "sounds": [],
        "volume": 100,
        "layerOrder": layer_order,
        "visible": False,
        "x": 0,
        "y": 0,
        "size": 1,
        "direction": 90,
        "draggable": False,
        "rotationStyle": "all around",
    }
    blocks = sprite["blocks"]

    def add_set_from_list(parent_id, variable_name, list_name, index_name):
        block_id = _add_block(
            blocks, counter, "data_setvariableto", parent=parent_id,
            fields={"VARIABLE": [variable_name, var_ids[variable_name]]}
        )
        reporter = _add_list_item_reporter(
            blocks, counter, stage_lists[list_name][0], list_name,
            var_ids[index_name], index_name, block_id
        )
        blocks[block_id]["inputs"]["VALUE"] = _reporter_input(reporter)
        return block_id

    # The manager waits once per tick group, then invokes the warp batch block.
    flag = _add_block(
        blocks, counter, "event_whenflagclicked",
        top_level=True, x=40, y=40
    )
    set_tempo = _add_block(
        blocks, counter, "music_setTempo", parent=flag,
        inputs={"TEMPO": _number_input(120)}
    )
    blocks[flag]["next"] = set_tempo
    hide = _add_block(blocks, counter, "looks_hide", parent=set_tempo)
    blocks[set_tempo]["next"] = hide

    init_group = _add_block(
        blocks, counter, "data_setvariableto", parent=hide,
        fields={"VARIABLE": ["groupIndex", var_ids["groupIndex"]]},
        inputs={"VALUE": _number_input(1)}
    )
    blocks[hide]["next"] = init_group

    init_note = _add_block(
        blocks, counter, "data_setvariableto", parent=init_group,
        fields={"VARIABLE": ["index", var_ids["index"]]},
        inputs={"VALUE": _number_input(1)}
    )
    blocks[init_group]["next"] = init_note

    init_previous = _add_block(
        blocks, counter, "data_setvariableto", parent=init_note,
        fields={"VARIABLE": ["previousStart", var_ids["previousStart"]]},
        inputs={"VALUE": _number_input(0)}
    )
    blocks[init_note]["next"] = init_previous

    repeat_groups = _add_block(
        blocks, counter, "control_repeat", parent=init_previous
    )
    blocks[init_previous]["next"] = repeat_groups
    group_length = _add_list_length_reporter(
        blocks, counter, stage_lists["TimelineSeconds"][0],
        "TimelineSeconds", repeat_groups
    )
    blocks[repeat_groups]["inputs"]["TIMES"] = _reporter_input(
        group_length, 6, "0"
    )

    group_start = add_set_from_list(
        repeat_groups, "groupStart", "TimelineSeconds", "groupIndex"
    )
    wait_block = _add_block(
        blocks, counter, "control_wait", parent=repeat_groups
    )
    wait_difference = _add_subtract_reporter(
        blocks, counter,
        var_ids["groupStart"], "groupStart",
        var_ids["previousStart"], "previousStart",
        wait_block
    )
    blocks[wait_block]["inputs"]["DURATION"] = _reporter_input(
        wait_difference, 4, "0"
    )
    group_end = add_set_from_list(
        repeat_groups, "groupEndIndex", "TimelineEndIndices", "groupIndex"
    )

    # Apply the effective (20-500 BPM clamped) tempo before starting notes
    # at this same MIDI tick.
    apply_tempo = _add_block(
        blocks, counter, "music_setTempo", parent=repeat_groups
    )
    tempo_reporter = _add_list_item_reporter(
        blocks, counter, stage_lists["TimelineTempoBPM"][0],
        "TimelineTempoBPM", var_ids["groupIndex"], "groupIndex",
        apply_tempo
    )
    blocks[apply_tempo]["inputs"]["TEMPO"] = _reporter_input(
        tempo_reporter, 4, "120"
    )

    call_batch = _add_block(
        blocks, counter, "procedures_call"
    )
    blocks[call_batch]["mutation"] = {
        "tagName": "mutation",
        "children": [],
        "proccode": "spawn current tick notes",
        "argumentids": "[]",
        "argumentnames": "[]",
        "argumentdefaults": "[]",
        "warp": "true",
    }

    # Tempo-only timeline points have end index 0 and must not spawn clones.
    has_notes = _add_block(
        blocks, counter, "operator_gt", parent=repeat_groups
    )
    end_index_reporter = _add_variable_reporter(
        blocks, counter, var_ids["groupEndIndex"], "groupEndIndex", has_notes
    )
    blocks[has_notes]["inputs"] = {
        "OPERAND1": _reporter_input(end_index_reporter, 4, "0"),
        "OPERAND2": _number_input(0),
    }
    spawn_if = _add_block(
        blocks, counter, "control_if", parent=repeat_groups
    )
    # Scratch boolean inputs use type 2 with a reporter block ID only.
    blocks[spawn_if]["inputs"]["CONDITION"] = [2, has_notes]
    blocks[spawn_if]["inputs"]["SUBSTACK"] = [2, call_batch]
    blocks[call_batch]["parent"] = spawn_if

    update_previous = _add_block(
        blocks, counter, "data_setvariableto", parent=repeat_groups,
        fields={"VARIABLE": ["previousStart", var_ids["previousStart"]]}
    )
    previous_reporter = _add_variable_reporter(
        blocks, counter, var_ids["groupStart"], "groupStart", update_previous
    )
    blocks[update_previous]["inputs"]["VALUE"] = _reporter_input(previous_reporter)
    increment_group = _add_block(
        blocks, counter, "data_changevariableby", parent=repeat_groups,
        fields={"VARIABLE": ["groupIndex", var_ids["groupIndex"]]},
        inputs={"VALUE": _number_input(1)}
    )

    group_body = [
        group_start, wait_block, group_end, apply_tempo, spawn_if,
        update_previous, increment_group,
    ]
    for left, right in zip(group_body, group_body[1:]):
        _link(blocks, left, right)
    blocks[repeat_groups]["inputs"]["SUBSTACK"] = [2, group_body[0]]

    # Define a warp custom block. It creates every note clone belonging to
    # the current tick group before yielding back to the normal scheduler.
    definition = _add_block(
        blocks, counter, "procedures_definition",
        top_level=True, x=420, y=40
    )
    prototype = _add_block(
        blocks, counter, "procedures_prototype",
        parent=definition, shadow=True
    )
    procedure_mutation = {
        "tagName": "mutation",
        "children": [],
        "proccode": "spawn current tick notes",
        "argumentids": "[]",
        "argumentnames": "[]",
        "argumentdefaults": "[]",
        "warp": "true",
    }
    blocks[definition]["inputs"]["custom_block"] = [1, prototype]
    blocks[prototype]["mutation"] = procedure_mutation

    repeat_notes = _add_block(
        blocks, counter, "control_repeat", parent=definition
    )
    blocks[definition]["next"] = repeat_notes

    # Repeat (groupEndIndex - index + 1) times.
    subtract_count = _add_block(
        blocks, counter, "operator_subtract", parent=repeat_notes
    )
    group_end_reporter = _add_variable_reporter(
        blocks, counter, var_ids["groupEndIndex"], "groupEndIndex",
        subtract_count
    )
    index_reporter = _add_variable_reporter(
        blocks, counter, var_ids["index"], "index", subtract_count
    )
    blocks[subtract_count]["inputs"] = {
        "NUM1": _reporter_input(group_end_reporter, 4, "1"),
        "NUM2": _reporter_input(index_reporter, 4, "1"),
    }
    add_one = _add_block(
        blocks, counter, "operator_add", parent=repeat_notes
    )
    subtract_reporter = subtract_count
    blocks[add_one]["inputs"] = {
        "NUM1": _reporter_input(subtract_reporter, 4, "0"),
        "NUM2": _number_input(1),
    }
    blocks[repeat_notes]["inputs"]["TIMES"] = _reporter_input(add_one, 4, "1")

    set_duration = add_set_from_list(
        repeat_notes, "noteDuration", "DurationBeats", "index"
    )
    set_pitch = add_set_from_list(
        repeat_notes, "notePitch", "Pitch", "index"
    )
    set_instrument = add_set_from_list(
        repeat_notes, "noteInstrument", "Instrument", "index"
    )
    set_volume = add_set_from_list(
        repeat_notes, "noteVolume", "Volume", "index"
    )
    set_is_drum = add_set_from_list(
        repeat_notes, "noteIsDrum", "IsDrum", "index"
    )
    create_clone = _add_block(
        blocks, counter, "control_create_clone_of", parent=repeat_notes
    )
    menu_id = _add_block(
        blocks, counter, "control_create_clone_of_menu",
        parent=create_clone,
        fields={"CLONE_OPTION": ["_myself_", None]},
        shadow=True
    )
    blocks[create_clone]["inputs"]["CLONE_OPTION"] = [1, menu_id]
    increment_note = _add_block(
        blocks, counter, "data_changevariableby", parent=repeat_notes,
        fields={"VARIABLE": ["index", var_ids["index"]]},
        inputs={"VALUE": _number_input(1)}
    )

    procedure_body = [
        set_duration, set_pitch, set_instrument, set_volume,
        set_is_drum, create_clone, increment_note,
    ]
    for left, right in zip(procedure_body, procedure_body[1:]):
        _link(blocks, left, right)
    blocks[repeat_notes]["inputs"]["SUBSTACK"] = [2, procedure_body[0]]

    # Each clone inherits the manager's note variables and plays one note.
    clone_hat = _add_block(
        blocks, counter, "control_start_as_clone",
        top_level=True, x=800, y=40
    )
    set_volume_clone = _add_block(
        blocks, counter, "sound_setvolumeto", parent=clone_hat
    )
    blocks[clone_hat]["next"] = set_volume_clone
    volume_reporter = _add_variable_reporter(
        blocks, counter, var_ids["noteVolume"], "noteVolume",
        set_volume_clone
    )
    blocks[set_volume_clone]["inputs"]["VOLUME"] = _reporter_input(
        volume_reporter, 4, "100"
    )

    play_if_drum = _add_block(
        blocks, counter, "control_if_else", parent=set_volume_clone
    )
    blocks[set_volume_clone]["next"] = play_if_drum

    is_drum_reporter = _add_variable_reporter(
        blocks, counter, var_ids["noteIsDrum"], "noteIsDrum",
        play_if_drum
    )
    is_drum_condition = _add_block(
        blocks, counter, "operator_gt", parent=play_if_drum
    )
    blocks[is_drum_condition]["inputs"] = {
        "OPERAND1": _reporter_input(is_drum_reporter, 4, "0"),
        "OPERAND2": _number_input(0),
    }
    blocks[play_if_drum]["inputs"]["CONDITION"] = [2, is_drum_condition]

    # MIDI channel 10 (zero-based channel 9) uses Scratch's GM drum mapper.
    play_drum = _add_block(
        blocks, counter, "music_midiPlayDrumForBeats", parent=play_if_drum
    )
    drum_pitch_reporter = _add_variable_reporter(
        blocks, counter, var_ids["notePitch"], "notePitch", play_drum
    )
    drum_duration_reporter = _add_variable_reporter(
        blocks, counter, var_ids["noteDuration"], "noteDuration", play_drum
    )
    blocks[play_drum]["inputs"] = {
        "DRUM": _reporter_input(drum_pitch_reporter, 4, "36"),
        "BEATS": _reporter_input(drum_duration_reporter, 4, "0.25"),
    }
    blocks[play_if_drum]["inputs"]["SUBSTACK"] = [2, play_drum]

    set_instrument_clone = _add_block(
        blocks, counter, "music_midiSetInstrument", parent=play_if_drum
    )
    instrument_reporter = _add_variable_reporter(
        blocks, counter, var_ids["noteInstrument"],
        "noteInstrument", set_instrument_clone
    )
    blocks[set_instrument_clone]["inputs"]["INSTRUMENT"] = _reporter_input(
        instrument_reporter, 4, "1"
    )

    play_note = _add_block(
        blocks, counter, "music_playNoteForBeats", parent=set_instrument_clone
    )
    blocks[set_instrument_clone]["next"] = play_note
    pitch_reporter = _add_variable_reporter(
        blocks, counter, var_ids["notePitch"], "notePitch", play_note
    )
    duration_reporter = _add_variable_reporter(
        blocks, counter, var_ids["noteDuration"], "noteDuration", play_note
    )
    blocks[play_note]["inputs"] = {
        "NOTE": _reporter_input(pitch_reporter, 4, "60"),
        "BEATS": _reporter_input(duration_reporter, 4, "0.25"),
    }
    blocks[play_if_drum]["inputs"]["SUBSTACK2"] = [2, set_instrument_clone]

    delete_clone = _add_block(
        blocks, counter, "control_delete_this_clone", parent=play_if_drum
    )
    blocks[play_if_drum]["next"] = delete_clone

    return sprite, {f"{asset_id}.svg": svg}

def _build_stage(note_rows, tempo_points):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" '
        'viewBox="0 0 1 1"><rect width="1" height="1" '
        'fill="#ffffff" fill-opacity="0"/></svg>'
    ).encode("utf-8")
    asset_id = hashlib.md5(svg).hexdigest()

    # Build one ordered timeline containing both tempo changes and note batches.
    note_rows = sorted(note_rows, key=lambda row: (row[0], row[4]))
    notes_by_tick = defaultdict(list)
    for note_index, row in enumerate(note_rows, start=1):
        notes_by_tick[row[4]].append((note_index, row))

    tempo_by_tick = {tick: bpm for tick, _, bpm in tempo_points}
    timeline_ticks = sorted(set(notes_by_tick) | set(tempo_by_tick))

    timeline_seconds = []
    timeline_tempo_bpm = []
    timeline_end_indices = []
    seconds_by_tick = {
        int(tick): seconds for tick, seconds, _ in tempo_points
    }
    current_bpm = 120.0

    for tick in timeline_ticks:
        if tick in tempo_by_tick:
            current_bpm = tempo_by_tick[tick]
        timeline_seconds.append(seconds_by_tick[tick])
        timeline_tempo_bpm.append(round(current_bpm, 6))
        if tick in notes_by_tick:
            timeline_end_indices.append(notes_by_tick[tick][-1][0])
        else:
            timeline_end_indices.append(0)

    # Every note start is inserted into the timeline tempo points by the caller.
    list_values = {
        "DurationBeats": [row[1] for row in note_rows],
        "Pitch": [row[2] for row in note_rows],
        "Instrument": [row[3] for row in note_rows],
        "Volume": [row[5] for row in note_rows],
        "IsDrum": [row[6] for row in note_rows],
        "TimelineSeconds": timeline_seconds,
        "TimelineTempoBPM": timeline_tempo_bpm,
        "TimelineEndIndices": timeline_end_indices,
    }
    lists = {}
    stage_lists = {}
    for name, values in list_values.items():
        list_id = f"list_{name}"
        lists[list_id] = [name, values]
        stage_lists[name] = (list_id, values)

    stage = {
        "isStage": True,
        "name": "Stage",
        "variables": {},
        "lists": lists,
        "broadcasts": {},
        "blocks": {},
        "comments": {},
        "currentCostume": 0,
        "costumes": [{
            "assetId": asset_id,
            "name": "backdrop1",
            "bitmapResolution": 1,
            "dataFormat": "svg",
            "md5ext": f"{asset_id}.svg",
            "rotationCenterX": 0,
            "rotationCenterY": 0,
        }],
        "sounds": [],
        "volume": 100,
        "layerOrder": 0,
        "tempo": 120,
        "videoTransparency": 50,
        "videoState": "on",
        "textToSpeechLanguage": None,
    }
    return stage, stage_lists, {f"{asset_id}.svg": svg}


def build_sb3(midi, output_path, project_name="MIDI Project",
              sound_limit=DEFAULT_SOUND_LIMIT):
    """Build an SB3 project using Stage lists and batched per-tick clone creation."""
    if midi is None:
        raise SB3BuildError("MIDI parsing was skipped (polyphony limit reached)")
    if midi.format == 2:
        raise SB3BuildError(
            "MIDI Format 2 contains independent sequences and is not supported."
        )
    if midi.ticks_per_beat <= 0:
        raise SB3BuildError("Invalid ticks_per_beat")
    if not 1 <= int(sound_limit) <= SCRATCH_MAX_CLONES:
        raise SB3BuildError(
            f"--sound must be between 1 and {SCRATCH_MAX_CLONES}."
        )
    sound_limit = int(sound_limit)

    notes = _midi_notes(midi)
    notes.sort(key=lambda note: (note.start, note.end, note.channel, note.pitch))

    tick_to_seconds, tempo_points = _build_tempo_map(midi)

    original_maximum = _max_polyphony(notes)
    original_nps_window_maximum = _max_notes_in_window(
        notes, tick_to_seconds, NPS_WINDOW_SECONDS
    )
    original_note_count = len(notes)
    # Scratch's Music extension has a hard 30-sound concurrency limit.
    # Keep the requested rolling note-on cap, but never generate more
    # simultaneous notes than the extension can actually play.
    polyphony_limit = min(sound_limit, MUSIC_CONCURRENCY_LIMIT)
    notes, removed_notes = _trim_polyphony(
        notes, sound_limit, midi.ticks_per_beat, tick_to_seconds,
        nps_window_seconds=NPS_WINDOW_SECONDS,
        polyphony_limit=polyphony_limit
    )
    maximum = _max_polyphony(notes)
    nps_window_maximum = _max_notes_in_window(
        notes, tick_to_seconds, NPS_WINDOW_SECONDS
    )
    rows = []
    duration_limited_notes = 0
    tempo_ticks = [tick for tick, _, _ in tempo_points]
    tempo_bpms = [bpm for _, _, bpm in tempo_points]
    for note in notes:
        start_seconds = tick_to_seconds(note.start)
        end_seconds = tick_to_seconds(note.end)
        duration_seconds = max(0.001, end_seconds - start_seconds)
        tempo_index = max(0, bisect.bisect_right(tempo_ticks, note.start) - 1)
        start_bpm = tempo_bpms[tempo_index]

        # Scratch Music captures the current tempo when the note starts.
        # Express the MIDI wall-clock duration in beats at that BPM.
        requested_duration_beats = max(
            0.001, duration_seconds * start_bpm / 60.0
        )
        if requested_duration_beats > MAX_MUSIC_BEATS:
            duration_limited_notes += 1
        duration_beats = min(requested_duration_beats, MAX_MUSIC_BEATS)

        # Scratch Music has no MIDI velocity input. Approximate velocity
        # together with CC7 and CC11 using the sprite's 0-100% volume.
        # The MIDI-CI default mapping uses square-law CC7/CC11 response.
        # Velocity stays linear because Scratch exposes no MIDI velocity input.
        effective_volume = round(
            note.velocity * (note.volume ** 2) * (note.expression ** 2)
            * 100 / (127 ** 5),
            2,
        )
        rows.append((
            start_seconds,
            duration_beats,
            int(note.pitch),
            int(note.instrument),
            int(note.start),
            effective_volume,
            int(note.channel == 9),
        ))
    rows.sort(key=lambda row: (row[0], row[4]))

    # Add note-only ticks to the tempo map so the manager can schedule them.
    timeline_tempo_points = list(tempo_points)
    known_tempo_ticks = {tick for tick, _, _ in timeline_tempo_points}
    for tick in sorted({row[4] for row in rows} - known_tempo_ticks):
        tempo_index = max(
            0, bisect.bisect_right(tempo_ticks, tick) - 1
        )
        timeline_tempo_points.append((
            tick, tick_to_seconds(tick), tempo_bpms[tempo_index]
        ))
    timeline_tempo_points.sort(key=lambda item: item[0])

    stage, stage_lists, stage_assets = _build_stage(
        rows, timeline_tempo_points
    )
    counter = [0]
    worker, worker_assets = _build_worker_sprite(stage_lists, counter)

    project = {
        "targets": [stage, worker],
        "monitors": [],
        "extensions": ["music"],
        "meta": {
            "semver": "3.0.0",
            "vm": "0.2.0",
            "agent": "midi-to-sb3 clone-list builder",
        },
    }

    output_path = os.fspath(output_path)
    output_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(output_dir, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "project.json",
            json.dumps(project, ensure_ascii=False, separators=(",", ":")),
        )
        for name, data in {**stage_assets, **worker_assets}.items():
            archive.writestr(name, data)

    warnings = []
    if original_maximum > MUSIC_CONCURRENCY_LIMIT:
        warnings.append(
            f"Original polyphony reached {original_maximum}; Scratch Music "
            f"supports at most {MUSIC_CONCURRENCY_LIMIT} simultaneous sounds, "
            "so overlapping notes were reduced."
        )
    if duration_limited_notes:
        warnings.append(
            f"{duration_limited_notes} notes exceeded Scratch Music's "
            f"{MAX_MUSIC_BEATS:g}-beat maximum and were shortened to that limit."
        )

    return {
        "output": output_path,
        "tracks": len(midi.tracks),
        "notes": len(notes),
        "original_notes": original_note_count,
        "removed_notes": removed_notes,
        "original_max_polyphony": original_maximum,
        "original_nps_window_maximum": original_nps_window_maximum,
        "nps_window_maximum": nps_window_maximum,
        "nps_window_seconds": NPS_WINDOW_SECONDS,
        "voices": maximum,
        "max_polyphony": maximum,
        "sound_limit": sound_limit,
        "polyphony_limit": polyphony_limit,
        "music_concurrency_limit": MUSIC_CONCURRENCY_LIMIT,
        "duration_limited_notes": duration_limited_notes,
        "warnings": warnings,
        "list_items": len(rows),
        "tick_groups": sum(1 for end_index in stage_lists["TimelineEndIndices"][1] if end_index),
    }


def build_from_file(midi_path, output_path, project_name="MIDI Project",
                    sound_limit=DEFAULT_SOUND_LIMIT):
    """Parse a MIDI file (including the clone-capacity pre-check) and build SB3."""
    from midi_parser import parse_midi

    # Let the builder apply the user-selected sound cap instead of rejecting
    # the file at the detector's generic 300-voice threshold.
    midi = parse_midi(midi_path, skip_polyphony_check=True)
    if midi is None:
        raise SB3BuildError(
            "Polyphony limit reached; MIDI parser did not run."
        )
    return build_sb3(
        midi, output_path, project_name=project_name,
        sound_limit=sound_limit
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert a MIDI file to a Scratch 3.0 SB3 project."
    )
    parser.add_argument("input", help="Input MIDI file")
    parser.add_argument("output", nargs="?", help="Output SB3 file")
    parser.add_argument(
        "--sound", type=int, default=DEFAULT_SOUND_LIMIT,
        metavar="1-300",
        help="Maximum note-ons per 0.5s and requested polyphony (default: 30)"
    )
    args = parser.parse_args()

    if not 1 <= args.sound <= SCRATCH_MAX_CLONES:
        parser.error(f"--sound must be between 1 and {SCRATCH_MAX_CLONES}")

    input_path = args.input
    output_path = args.output
    if output_path is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as e:
            print(f"[ERROR] Tkinter is unavailable: {e}")
            return 1

        input_abs = os.path.abspath(input_path)
        root = tk.Tk()
        root.withdraw()
        try:
            output_path = filedialog.asksaveasfilename(
                parent=root,
                title="Save Scratch project",
                initialdir=os.path.dirname(input_abs),
                initialfile=os.path.splitext(os.path.basename(input_abs))[0] + ".sb3",
                defaultextension=".sb3",
                filetypes=[("Scratch 3 project", "*.sb3"), ("All files", "*.*")]
            )
        finally:
            root.destroy()

        if not output_path:
            print("[CANCEL] Save cancelled.")
            return 0

    try:
        result = build_from_file(
            input_path, output_path, sound_limit=args.sound
        )
        print("[SUCCESS] SB3 generated")
        print(f"Output: {result['output']}")
        print(f"Tracks: {result['tracks']}")
        print(f"Notes: {result['notes']} / {result['original_notes']}")
        print(f"Removed notes: {result['removed_notes']}")
        print(
            f"Max notes / {result['nps_window_seconds']:.1f}s: "
            f"{result['original_nps_window_maximum']} -> "
            f"{result['nps_window_maximum']} (limit: {result['sound_limit']})"
        )
        print(
            "Max Polyphony: "
            f"{result['original_max_polyphony']} -> "
            f"{result['max_polyphony']} (limit: {result['polyphony_limit']})"
        )
        print(f"Stage list items: {result['list_items']}")
        print(f"Tick groups: {result['tick_groups']}")
        for warning in result["warnings"]:
            print(f"[WARNING] {warning}")
        return 0
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
