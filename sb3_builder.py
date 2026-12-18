"""Build Scratch 3.0 projects from MIDI using a persistent voice pool.

MIDI note columns live in Stage lists. Each worker clone owns a queue of note
indices and reads the required columns directly when a note is scheduled.
This avoids copying every note field into a clone variable before playback.
The pool is bounded by required simultaneous polyphony and uses only standard
Scratch blocks plus the built-in Music extension.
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
DEFAULT_MIDI_BPM = 120.0
DEFAULT_SOUND_LIMIT = 30
DEFAULT_MIN_EFFECTIVE_NOTE_VOLUME = 43.0
MAX_MUSIC_BEATS = 100.0

# The colorful square-face costume copied from the user's reference SB3.
# It is only included when the optional -i visual mode is enabled.
VISUAL_COSTUME_SVG = (
    b'<svg version="1.1" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="43.125" height="42.125" viewBox="0,0,43.125,42.125"><g transform="translate(-218.4375,-158.9375)"><g stroke-miterlimit="10"><path d="M240,181v-1h1v1z" fill-opacity="0" fill="#ffffff" stroke="none" stroke-width="1"/><path d="M219.4375,200.0625v-40.125h41.125v40.125z" fill="#9966ff" stroke="#000000" stroke-width="2"/><path d="M249.8993,174.91753c0,-1.38071 1.11929,-2.5 2.5,-2.5c1.38071,0 2.5,1.11929 2.5,2.5c0,1.38071 -1.11929,2.5 -2.5,2.5c-1.38071,0 -2.5,-1.11929 -2.5,-2.5z" fill="#000000" stroke="none" stroke-width="0.5"/><path d="M250.2743,188.66753c0,-1.38071 1.11929,-2.5 2.5,-2.5c1.38071,0 2.5,1.11929 2.5,2.5c0,1.38071 -1.11929,2.5 -2.5,2.5c-1.38071,0 -2.5,-1.11929 -2.5,-2.5z" fill="#000000" stroke="none" stroke-width="0.5"/></g></g></svg>'
)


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
    track_index: int = 0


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
        start, velocity, program, volume, expression, track_index = note_data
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
            track_index=track_index,
        ))

    def release_sustained(channel, end_tick):
        for (note_channel, pitch), queue in sustained.items():
            if note_channel != channel:
                continue
            while queue:
                close_note(channel, pitch, queue.popleft(), end_tick)

    for tick, track_index, _, event in ordered_events:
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
                 expressions[channel], track_index)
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
    effective_level = _effective_note_volume(note)
    # Duration breaks equal-loudness ties in favor of sustained parts.
    return (effective_level, min(duration_beats, 8.0))


def _effective_note_volume(note):
    """Return MIDI-scale effective volume, clamped to Scratch's 0–100 range."""
    raw_volume = (
        int(note.velocity) * int(note.volume) ** 2 * int(note.expression) ** 2
        / (127 ** 4)
    )
    return round(max(0.0, min(100.0, raw_volume)), 2)


def _trim_polyphony(notes, sound_limit, ticks_per_beat, tick_to_seconds,
                    nps_window_seconds=0.5, polyphony_limit=None,
                    tick_to_bpm=None):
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
    # Track the actual minimum playback interval in seconds. Scratch Music
    # clamps a positive note duration to at least 0.001 beats, so two MIDI
    # notes separated by an extremely small tick interval may still overlap
    # in the generated project.
    active = {}
    recent = deque()

    for index, note in enumerate(notes):
        start_seconds = tick_to_seconds(note.start)

        # Expire notes that have finished their Scratch Music wait interval.
        expired = [
            active_index for active_index, active_end in active.items()
            if active_end <= start_seconds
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
        midi_duration = max(0.0, tick_to_seconds(note.end) - start_seconds)
        start_bpm = (
            max(1.0, float(tick_to_bpm(note.start)))
            if tick_to_bpm is not None else DEFAULT_MIDI_BPM
        )
        # Scratch Music clamps the duration in BEATS, not seconds. Convert
        # its 0.001-beat minimum at the tempo sampled when this note starts.
        minimum_playback_seconds = 0.001 * 60.0 / start_bpm
        active[index] = start_seconds + max(
            midi_duration, minimum_playback_seconds
        )
        if len(active) > polyphony_limit:
            lowest_index = min(
                active,
                key=lambda i: (_note_priority(notes[i], ticks_per_beat), i)
            )
            del active[lowest_index]
            kept[lowest_index] = False

    trimmed = [note for index, note in enumerate(notes) if kept[index]]
    return trimmed, len(notes) - len(trimmed)


def _assign_voice_queues(note_rows, max_voices=SCRATCH_MAX_CLONES):
    """Assign notes to the smallest possible set of non-overlapping voices."""
    voice_queues = []
    active = []
    available = []

    def playback_seconds(row):
        start_bpm = max(1.0, float(row[7]))
        beats = min(MAX_MUSIC_BEATS, max(0.001, float(row[1])))
        return max(0.001, beats * 60.0 / start_bpm)

    for note_index, row in enumerate(note_rows, start=1):
        start_seconds = float(row[0])
        while active and active[0][0] <= start_seconds:
            _, slot = heapq.heappop(active)
            heapq.heappush(available, slot)

        if available:
            slot = heapq.heappop(available)
        else:
            slot = len(voice_queues)
            voice_queues.append([])

        voice_queues[slot].append(note_index)
        heapq.heappush(active,(start_seconds + playback_seconds(row),slot))

    if len(voice_queues) > max_voices:
        raise SB3BuildError(
            "Persistent voice allocation exceeded the available clone budget "
            f"of {max_voices}."
        )
    return voice_queues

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


def _build_worker_sprite(stage_lists, counter, voice_count, layer_order=1,
                         visual_mode=False, sprite_name="MIDI Track",
                         reset_timer=True):
    """Build one manager sprite and a preallocated pool of persistent voices."""
    variable_names = [
        "voiceSlot", "voiceCursor", "voiceStartIndex", "voiceEndIndex",
        "noteIndex", "noteDuration", "notePitch", "noteInstrument",
        "noteVolume", "noteIsDrum", "noteTempo", "noteStartSeconds",
    ]
    # Sprite-local variables are copied into each clone, then remain local.
    variables = {
        f"var_{name}": [name, 0]
        for name in variable_names
    }
    var_ids = {name: f"var_{name}" for name in variable_names}

    if visual_mode:
        svg = VISUAL_COSTUME_SVG
        rotation_center = (21.5625, 21.0625)
        costume_name = "Colorful Dice"
    else:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" '
            'viewBox="0 0 1 1"><rect width="1" height="1" '
            'fill="#ffffff" fill-opacity="0"/></svg>'
        ).encode("utf-8")
        rotation_center = (0, 0)
        costume_name = "costume1"
    asset_id = hashlib.md5(svg).hexdigest()
    costume = {
        "assetId": asset_id,
        "name": costume_name,
        "bitmapResolution": 1,
        "dataFormat": "svg",
        "md5ext": f"{asset_id}.svg",
        "rotationCenterX": rotation_center[0],
        "rotationCenterY": rotation_center[1],
    }

    sprite = {
        "isStage": False,
        "name": sprite_name,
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
        "size": 80 if visual_mode else 1,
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

    def add_variable_set(parent_id, variable_name, value):
        return _add_block(
            blocks, counter, "data_setvariableto", parent=parent_id,
            fields={"VARIABLE": [variable_name, var_ids[variable_name]]},
            inputs={"VALUE": _number_input(value)}
        )

    def add_random_reporter(parent_id, minimum=1, maximum=360):
        random_id = _add_block(
            blocks, counter, "operator_random", parent=parent_id
        )
        blocks[random_id]["inputs"] = {
            "FROM": _number_input(minimum),
            "TO": _number_input(maximum),
        }
        return random_id

    def procedure_mutation(proccode, warp=True):
        return {
            "tagName": "mutation",
            "children": [],
            "proccode": proccode,
            "argumentids": "[]",
            "argumentnames": "[]",
            "argumentdefaults": "[]",
            "warp": "true" if warp else "false",
        }

    def add_procedure_call(parent_id, proccode):
        block_id = _add_block(
            blocks, counter, "procedures_call", parent=parent_id
        )
        blocks[block_id]["mutation"] = procedure_mutation(proccode)
        return block_id

    # Manager: set a known initial tempo, hide, then create exactly one clone
    # for each voice queue. Each clone captures its own voiceSlot value.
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
    manager_tail = hide
    if visual_mode and reset_timer:
        clear_pen = _add_block(
            blocks, counter, "pen_clear", parent=manager_tail
        )
        _link(blocks, manager_tail, clear_pen)
        manager_tail = clear_pen
    if reset_timer:
        timer_reset_block = _add_block(
            blocks, counter, "sensing_resettimer", parent=manager_tail
        )
        _link(blocks, manager_tail, timer_reset_block)
        manager_tail = timer_reset_block

    init_voice_slot = add_variable_set(manager_tail, "voiceSlot", 1)
    blocks[manager_tail]["next"] = init_voice_slot
    create_pool_call = add_procedure_call(
        init_voice_slot, "create persistent voice pool"
    )
    blocks[init_voice_slot]["next"] = create_pool_call

    # Warp procedure: creation is completed before the manager yields.
    create_definition = _add_block(
        blocks, counter, "procedures_definition",
        top_level=True, x=420, y=40
    )
    create_prototype = _add_block(
        blocks, counter, "procedures_prototype",
        parent=create_definition, shadow=True
    )
    create_mutation = procedure_mutation("create persistent voice pool")
    blocks[create_definition]["inputs"]["custom_block"] = [1, create_prototype]
    blocks[create_prototype]["mutation"] = create_mutation

    create_repeat = _add_block(
        blocks, counter, "control_repeat", parent=create_definition,
        inputs={"TIMES": _number_input(voice_count)}
    )
    blocks[create_definition]["next"] = create_repeat
    create_clone = _add_block(
        blocks, counter, "control_create_clone_of", parent=create_repeat
    )
    clone_menu = _add_block(
        blocks, counter, "control_create_clone_of_menu",
        parent=create_clone,
        fields={"CLONE_OPTION": ["_myself_", None]},
        shadow=True
    )
    blocks[create_clone]["inputs"]["CLONE_OPTION"] = [1, clone_menu]
    increment_voice = _add_block(
        blocks, counter, "data_changevariableby", parent=create_clone,
        fields={"VARIABLE": ["voiceSlot", var_ids["voiceSlot"]]},
        inputs={"VALUE": _number_input(1)}
    )
    _link(blocks, create_clone, increment_voice)
    blocks[create_repeat]["inputs"]["SUBSTACK"] = [2, create_clone]

    # Each persistent clone processes its own note-index queue in order.
    clone_hat = _add_block(
        blocks, counter, "control_start_as_clone",
        top_level=True, x=800, y=40
    )
    clone_setup_tail = clone_hat
    if visual_mode:
        show_clone = _add_block(
            blocks, counter, "looks_show", parent=clone_setup_tail
        )
        _link(blocks, clone_setup_tail, show_clone)
        clone_setup_tail = show_clone

        goto_random = _add_block(
            blocks, counter, "motion_goto", parent=clone_setup_tail
        )
        goto_menu = _add_block(
            blocks, counter, "motion_goto_menu", parent=goto_random,
            fields={"TO": ["_random_", None]}, shadow=True
        )
        blocks[goto_random]["inputs"]["TO"] = [1, goto_menu]
        _link(blocks, clone_setup_tail, goto_random)
        clone_setup_tail = goto_random

    set_start_index = add_set_from_list(
        clone_setup_tail, "voiceStartIndex", "VoiceStartIndices", "voiceSlot"
    )
    _link(blocks, clone_setup_tail, set_start_index)
    set_end_index = add_set_from_list(
        set_start_index, "voiceEndIndex", "VoiceEndIndices", "voiceSlot"
    )
    blocks[set_start_index]["next"] = set_end_index
    set_cursor = _add_block(
        blocks, counter, "data_setvariableto", parent=set_end_index,
        fields={"VARIABLE": ["voiceCursor", var_ids["voiceCursor"]]}
    )
    cursor_reporter = _add_variable_reporter(
        blocks, counter, var_ids["voiceStartIndex"], "voiceStartIndex",
        set_cursor
    )
    blocks[set_cursor]["inputs"]["VALUE"] = _reporter_input(cursor_reporter)
    blocks[set_end_index]["next"] = set_cursor

    clone_visual_tail = set_cursor
    if visual_mode:
        point_random = _add_block(
            blocks, counter, "motion_pointindirection",
            parent=clone_visual_tail
        )
        direction_value = add_random_reporter(point_random)
        blocks[point_random]["inputs"]["DIRECTION"] = _reporter_input(
            direction_value, 4, "90"
        )
        _link(blocks, clone_visual_tail, point_random)
        clone_visual_tail = point_random

        set_color_effect = _add_block(
            blocks, counter, "looks_seteffectto", parent=clone_visual_tail,
            fields={"EFFECT": ["COLOR", None]}
        )
        color_effect_value = add_random_reporter(set_color_effect)
        blocks[set_color_effect]["inputs"]["VALUE"] = _reporter_input(
            color_effect_value, 4, "0"
        )
        _link(blocks, clone_visual_tail, set_color_effect)
        clone_visual_tail = set_color_effect

        set_pen_color = _add_block(
            blocks, counter, "pen_setPenColorParamTo",
            parent=clone_visual_tail
        )
        pen_color_menu = _add_block(
            blocks, counter, "pen_menu_colorParam",
            parent=set_pen_color,
            fields={"colorParam": ["color", None]},
            shadow=True
        )
        pen_color_value = add_random_reporter(set_pen_color)
        blocks[set_pen_color]["inputs"] = {
            "COLOR_PARAM": [1, pen_color_menu],
            "VALUE": _reporter_input(pen_color_value, 4, "50"),
        }
        _link(blocks, clone_visual_tail, set_pen_color)
        clone_visual_tail = set_pen_color

        pen_down = _add_block(
            blocks, counter, "pen_penDown", parent=clone_visual_tail
        )
        _link(blocks, clone_visual_tail, pen_down)
        clone_visual_tail = pen_down

    repeat_notes = _add_block(
        blocks, counter, "control_repeat", parent=clone_visual_tail
    )
    _link(blocks, clone_visual_tail, repeat_notes)

    # Repeat (voiceEndIndex - voiceStartIndex + 1) times.
    subtract_count = _add_block(
        blocks, counter, "operator_subtract", parent=repeat_notes
    )
    end_reporter = _add_variable_reporter(
        blocks, counter, var_ids["voiceEndIndex"], "voiceEndIndex",
        subtract_count
    )
    start_reporter = _add_variable_reporter(
        blocks, counter, var_ids["voiceStartIndex"], "voiceStartIndex",
        subtract_count
    )
    blocks[subtract_count]["inputs"] = {
        "NUM1": _reporter_input(end_reporter, 4, "1"),
        "NUM2": _reporter_input(start_reporter, 4, "1"),
    }
    add_one = _add_block(
        blocks, counter, "operator_add", parent=repeat_notes
    )
    blocks[add_one]["inputs"] = {
        "NUM1": _reporter_input(subtract_count, 4, "0"),
        "NUM2": _number_input(1),
    }
    blocks[repeat_notes]["inputs"]["TIMES"] = _reporter_input(add_one, 4, "1")

    # Cache all note columns before any timed block. Scratch evaluates a
    # timed block's input reporters on every scheduler step, so list lookups
    # must not sit directly inside waits or the Music note block.
    set_note_index = add_set_from_list(
        repeat_notes, "noteIndex", "VoiceNoteIndices", "voiceCursor"
    )
    set_duration = add_set_from_list(
        set_note_index, "noteDuration", "DurationBeats", "noteIndex"
    )
    set_pitch = add_set_from_list(
        set_duration, "notePitch", "Pitch", "noteIndex"
    )
    set_instrument = add_set_from_list(
        set_pitch, "noteInstrument", "Instrument", "noteIndex"
    )
    set_volume = add_set_from_list(
        set_instrument, "noteVolume", "Volume", "noteIndex"
    )
    set_is_drum = add_set_from_list(
        set_volume, "noteIsDrum", "IsDrum", "noteIndex"
    )
    set_note_tempo = add_set_from_list(
        set_is_drum, "noteTempo", "StartTempoBPM", "noteIndex"
    )
    set_start_seconds = add_set_from_list(
        set_note_tempo, "noteStartSeconds", "StartSeconds", "noteIndex"
    )

    wait_if = _add_block(
        blocks, counter, "control_if", parent=set_start_seconds
    )
    wait_condition = _add_block(
        blocks, counter, "operator_gt", parent=wait_if
    )
    remaining_reporter = _add_block(
        blocks, counter, "operator_subtract", parent=wait_condition
    )
    start_again = _add_variable_reporter(
        blocks, counter, var_ids["noteStartSeconds"],
        "noteStartSeconds", remaining_reporter
    )
    elapsed_again = _add_block(
        blocks, counter, "sensing_timer", parent=remaining_reporter
    )
    blocks[remaining_reporter]["inputs"] = {
        "NUM1": _reporter_input(start_again, 4, "0"),
        "NUM2": _reporter_input(elapsed_again, 4, "0"),
    }
    blocks[wait_condition]["inputs"] = {
        "OPERAND1": _reporter_input(remaining_reporter, 4, "0"),
        "OPERAND2": _number_input(0),
    }
    blocks[wait_if]["inputs"]["CONDITION"] = [2, wait_condition]
    wait_block = _add_block(
        blocks, counter, "control_wait", parent=wait_if
    )
    wait_duration = _add_block(
        blocks, counter, "operator_subtract", parent=wait_block
    )
    start_wait = _add_variable_reporter(
        blocks, counter, var_ids["noteStartSeconds"],
        "noteStartSeconds", wait_duration
    )
    elapsed_wait = _add_block(
        blocks, counter, "sensing_timer", parent=wait_duration
    )
    blocks[wait_duration]["inputs"] = {
        "NUM1": _reporter_input(start_wait, 4, "0"),
        "NUM2": _reporter_input(elapsed_wait, 4, "0"),
    }
    blocks[wait_block]["inputs"]["DURATION"] = _reporter_input(
        wait_duration, 4, "0"
    )
    blocks[wait_if]["inputs"]["SUBSTACK"] = [2, wait_block]

    play_call = add_procedure_call(wait_if, "play current voice note")
    increment_cursor = _add_block(
        blocks, counter, "data_changevariableby", parent=play_call,
        fields={"VARIABLE": ["voiceCursor", var_ids["voiceCursor"]]},
        inputs={"VALUE": _number_input(1)}
    )
    for left, right in [
        (set_note_index, set_duration),
        (set_duration, set_pitch),
        (set_pitch, set_instrument),
        (set_instrument, set_volume),
        (set_volume, set_is_drum),
        (set_is_drum, set_note_tempo),
        (set_note_tempo, set_start_seconds),
        (set_start_seconds, wait_if),
        (wait_if, play_call),
        (play_call, increment_cursor),
    ]:
        _link(blocks, left, right)

    loop_tail = increment_cursor
    if visual_mode:
        move_steps = _add_block(
            blocks, counter, "motion_movesteps", parent=loop_tail,
            inputs={"STEPS": _number_input(10)}
        )
        _link(blocks, loop_tail, move_steps)
        bounce_edge = _add_block(
            blocks, counter, "motion_ifonedgebounce", parent=move_steps
        )
        _link(blocks, move_steps, bounce_edge)
        change_color = _add_block(
            blocks, counter, "looks_changeeffectby", parent=bounce_edge,
            fields={"EFFECT": ["COLOR", None]}
        )
        cursor_value = _add_variable_reporter(
            blocks, counter, var_ids["voiceCursor"], "voiceCursor",
            change_color
        )
        blocks[change_color]["inputs"]["CHANGE"] = _reporter_input(
            cursor_value, 4, "25"
        )
        _link(blocks, bounce_edge, change_color)
    blocks[repeat_notes]["inputs"]["SUBSTACK"] = [2, set_note_index]

    # Keep each pre-created voice clone alive after its queue is exhausted.
    # Every clone processes many notes sequentially; no per-note clone churn.
    finish_clone = _add_block(
        blocks, counter, "looks_hide", parent=repeat_notes
    )
    blocks[repeat_notes]["next"] = finish_clone

    # Use a normal procedure: Music note blocks yield while their sound plays.
    # A warp procedure would busy-retry that timed block for up to 500 ms.
    # The setup commands below are synchronous, so tempo/instrument are still
    # applied immediately before the Music block starts without interleaving.
    play_definition = _add_block(
        blocks, counter, "procedures_definition",
        top_level=True, x=420, y=380
    )
    play_prototype = _add_block(
        blocks, counter, "procedures_prototype",
        parent=play_definition, shadow=True
    )
    play_mutation = procedure_mutation(
        "play current voice note", warp=False
    )
    blocks[play_definition]["inputs"]["custom_block"] = [1, play_prototype]
    blocks[play_prototype]["mutation"] = play_mutation

    play_tempo = _add_block(
        blocks, counter, "music_setTempo", parent=play_definition
    )
    tempo_reporter = _add_variable_reporter(
        blocks, counter, var_ids["noteTempo"], "noteTempo", play_tempo
    )
    blocks[play_tempo]["inputs"]["TEMPO"] = _reporter_input(
        tempo_reporter, 4, "120"
    )
    play_volume = _add_block(
        blocks, counter, "sound_setvolumeto", parent=play_tempo
    )
    volume_reporter = _add_variable_reporter(
        blocks, counter, var_ids["noteVolume"], "noteVolume", play_volume
    )
    blocks[play_volume]["inputs"]["VOLUME"] = _reporter_input(
        volume_reporter, 4, "100"
    )
    play_if_drum = _add_block(
        blocks, counter, "control_if_else", parent=play_volume
    )
    is_drum_reporter = _add_variable_reporter(
        blocks, counter, var_ids["noteIsDrum"], "noteIsDrum", play_if_drum
    )
    is_drum_condition = _add_block(
        blocks, counter, "operator_gt", parent=play_if_drum
    )
    blocks[is_drum_condition]["inputs"] = {
        "OPERAND1": _reporter_input(is_drum_reporter, 4, "0"),
        "OPERAND2": _number_input(0),
    }
    blocks[play_if_drum]["inputs"]["CONDITION"] = [2, is_drum_condition]

    play_drum = _add_block(
        blocks, counter, "music_midiPlayDrumForBeats", parent=play_if_drum
    )
    drum_pitch = _add_variable_reporter(
        blocks, counter, var_ids["notePitch"], "notePitch", play_drum
    )
    drum_duration = _add_variable_reporter(
        blocks, counter, var_ids["noteDuration"], "noteDuration", play_drum
    )
    blocks[play_drum]["inputs"] = {
        "DRUM": _reporter_input(drum_pitch, 4, "36"),
        "BEATS": _reporter_input(drum_duration, 4, "0.25"),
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
        blocks, counter, "music_playNoteForBeats",
        parent=set_instrument_clone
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

    blocks[play_definition]["next"] = play_tempo
    blocks[play_tempo]["next"] = play_volume
    blocks[play_volume]["next"] = play_if_drum

    return sprite, {f"{asset_id}.svg": svg}


def _build_stage(note_rows, voice_queues, list_prefix=""):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" '
        'viewBox="0 0 1 1"><rect width="1" height="1" '
        'fill="#ffffff" fill-opacity="0"/></svg>'
    ).encode("utf-8")
    asset_id = hashlib.md5(svg).hexdigest()

    note_rows = sorted(note_rows, key=lambda row: (row[0], row[4]))
    voice_note_indices = []
    voice_start_indices = []
    voice_end_indices = []
    for queue in voice_queues:
        voice_start_indices.append(len(voice_note_indices) + 1)
        voice_note_indices.extend(queue)
        voice_end_indices.append(len(voice_note_indices))

    list_values = {
        "DurationBeats": [row[1] for row in note_rows],
        "Pitch": [row[2] for row in note_rows],
        "Instrument": [row[3] for row in note_rows],
        "Volume": [row[5] for row in note_rows],
        "IsDrum": [row[6] for row in note_rows],
        "StartTempoBPM": [row[7] for row in note_rows],
        "StartSeconds": [row[0] for row in note_rows],
        "VoiceNoteIndices": voice_note_indices,
        "VoiceStartIndices": voice_start_indices,
        "VoiceEndIndices": voice_end_indices,
    }
    lists = {}
    stage_lists = {}
    for name, values in list_values.items():
        list_id = f"list_{list_prefix}{name}"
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
              sound_limit=DEFAULT_SOUND_LIMIT, visual_mode=False,
              min_volume=DEFAULT_MIN_EFFECTIVE_NOTE_VOLUME):
    """Build an SB3 project using a fixed pool of persistent voice clones."""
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
    try:
        min_volume = float(min_volume)
    except (TypeError, ValueError):
        raise SB3BuildError("--min-volume must be a number between 0 and 100.")
    if not 0 <= min_volume <= 100:
        raise SB3BuildError("--min-volume must be between 0 and 100.")

    notes = _midi_notes(midi)
    notes.sort(key=lambda note: (note.start, note.end, note.channel, note.pitch))

    tick_to_seconds, tempo_points = _build_tempo_map(midi)

    original_maximum = _max_polyphony(notes)
    original_nps_window_maximum = _max_notes_in_window(
        notes, tick_to_seconds, NPS_WINDOW_SECONDS
    )
    original_note_count = len(notes)
    volume_filtered_notes = sum(
        1 for note in notes
        if _effective_note_volume(note) <= min_volume
    )
    notes = [
        note for note in notes
        if _effective_note_volume(note) > min_volume
    ]
    tempo_ticks = [tick for tick, _, _ in tempo_points]
    tempo_bpms = [bpm for _, _, bpm in tempo_points]
    # The Music extension has a hard concurrency ceiling. Its note block waits
    # for the note duration, while the audio release tail continues separately.
    polyphony_limit = min(sound_limit, MUSIC_CONCURRENCY_LIMIT)
    def tick_to_bpm(tick):
        tempo_index = max(
            0, bisect.bisect_right(tempo_ticks, int(tick)) - 1
        )
        return tempo_bpms[tempo_index]

    notes, capacity_trimmed_notes = _trim_polyphony(
        notes, sound_limit, midi.ticks_per_beat, tick_to_seconds,
        nps_window_seconds=NPS_WINDOW_SECONDS,
        polyphony_limit=polyphony_limit,
        tick_to_bpm=tick_to_bpm,
    )
    removed_notes = volume_filtered_notes + capacity_trimmed_notes
    maximum = _max_polyphony(notes)
    nps_window_maximum = _max_notes_in_window(
        notes, tick_to_seconds, NPS_WINDOW_SECONDS
    )

    rows = []
    duration_limited_notes = 0
    for note in notes:
        start_seconds = tick_to_seconds(note.start)
        end_seconds = tick_to_seconds(note.end)
        duration_seconds = max(0.001, end_seconds - start_seconds)
        tempo_index = max(0, bisect.bisect_right(tempo_ticks, note.start) - 1)
        start_bpm = tempo_bpms[tempo_index]

        # Scratch Music samples the Stage tempo when the note block starts.
        # Convert MIDI wall-clock duration to beats at that note's start BPM.
        requested_duration_beats = max(
            0.001, duration_seconds * start_bpm / 60.0
        )
        if requested_duration_beats > MAX_MUSIC_BEATS:
            duration_limited_notes += 1
        duration_beats = min(requested_duration_beats, MAX_MUSIC_BEATS)

        # Scratch Music has no MIDI velocity input. Approximate velocity,
        # CC7 and CC11 using the target volume set on each independent voice.
        effective_volume = _effective_note_volume(note)
        rows.append((
            start_seconds,
            duration_beats,
            int(note.pitch),
            int(note.instrument),
            int(note.start),
            effective_volume,
            int(note.channel == 9),
            start_bpm,
            int(note.track_index),
        ))
    rows.sort(key=lambda row: (row[0], row[4]))

    # Keep the original MIDI track identity on every note row. Each MIDI
    # track gets one manager sprite and its own persistent voice-clone pool.
    rows_by_track = defaultdict(list)
    for row in rows:
        rows_by_track[int(row[8])].append(row)

    stage, _, stage_assets = _build_stage([], [])
    sprites = []
    total_voice_count = 0
    remaining_clone_budget = SCRATCH_MAX_CLONES - len(midi.tracks)
    for track_index, track in enumerate(midi.tracks):
        track_rows = rows_by_track.get(track_index, [])
        track_queues = _assign_voice_queues(
            track_rows, max_voices=max(0, remaining_clone_budget)
        )
        track_voice_count = len(track_queues)
        total_voice_count += track_voice_count
        remaining_clone_budget -= track_voice_count

        prefix = "" if track_index == 0 else f"Track{track_index}_"
        track_stage, track_stage_lists, track_assets = _build_stage(
            track_rows, track_queues, list_prefix=prefix
        )
        stage["lists"].update(track_stage["lists"])
        stage_assets.update(track_assets)

        track_name = midi.tracks[track_index].name.strip()
        sprite_name = f"Track {track_index}"
        if track_name:
            sprite_name += f" - {track_name}"
        counter = [0]
        sprite, sprite_assets = _build_worker_sprite(
            track_stage_lists, counter, track_voice_count,
            layer_order=track_index + 1,
            visual_mode=visual_mode,
            sprite_name=sprite_name,
            reset_timer=(track_index == 0),
        )
        sprites.append(sprite)
        stage_assets.update(sprite_assets)

    voice_pool_size = total_voice_count
    project = {
        "targets": [stage, *sprites],
        "monitors": [],
        "extensions": ["music", "pen"] if visual_mode else ["music"],
        "meta": {
            "semver": "3.0.0",
            "vm": "0.2.0",
            "agent": "midi-to-sb3 persistent voice pool builder",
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
        "volume_filtered_notes": volume_filtered_notes,
        "min_volume": min_volume,
        "original_max_polyphony": original_maximum,
        "original_nps_window_maximum": original_nps_window_maximum,
        "nps_window_maximum": nps_window_maximum,
        "nps_window_seconds": NPS_WINDOW_SECONDS,
        "voices": voice_pool_size,
        "voice_pool_size": voice_pool_size,
        "persistent_clones_created": voice_pool_size,
        "track_sprite_count": len(midi.tracks),
        "track_voice_counts": {
            f"Track {index}": len(_assign_voice_queues(
                rows_by_track.get(index, []), max_voices=SCRATCH_MAX_CLONES
            ))
            for index in range(len(midi.tracks))
        },
        "max_polyphony": maximum,
        "sound_limit": sound_limit,
        "polyphony_limit": polyphony_limit,
        "music_concurrency_limit": MUSIC_CONCURRENCY_LIMIT,
        "duration_limited_notes": duration_limited_notes,
        "warnings": warnings,
        "list_items": len(rows),
        "tick_groups": len({row[4] for row in rows}),
        "visual_mode": bool(visual_mode),
    }


def build_from_file(midi_path, output_path, project_name="MIDI Project",
                    sound_limit=DEFAULT_SOUND_LIMIT, visual_mode=False,
                    min_volume=DEFAULT_MIN_EFFECTIVE_NOTE_VOLUME):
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
        sound_limit=sound_limit, visual_mode=visual_mode,
        min_volume=min_volume
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert a MIDI file to a Scratch 3.0 SB3 project."
    )
    parser.add_argument("input", help="Input MIDI file")
    parser.add_argument("output", nargs="?", help="Output SB3 file")
    parser.add_argument(
        "-i", "--image", "--illustration", dest="image_mode",
        action="store_true",
        help="Add colorful moving note sprites and Pen drawing trails"
    )
    parser.add_argument(
        "--min-volume", "--minvol", "-minvol",
        dest="min_volume", type=float,
        default=DEFAULT_MIN_EFFECTIVE_NOTE_VOLUME,
        metavar="0-100",
        help="Remove notes whose calculated Scratch Vol is at or below this value (default: 43)"
    )
    parser.add_argument(
        "--sound", type=int, default=DEFAULT_SOUND_LIMIT,
        metavar="1-300",
        help="Maximum note-ons per 0.5s and requested polyphony (default: 30)"
    )
    args = parser.parse_args()

    if not 1 <= args.sound <= SCRATCH_MAX_CLONES:
        parser.error(f"--sound must be between 1 and {SCRATCH_MAX_CLONES}")
    if not 0 <= args.min_volume <= 100:
        parser.error("--min-volume must be between 0 and 100")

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
            input_path, output_path, sound_limit=args.sound,
            visual_mode=args.image_mode, min_volume=args.min_volume
        )
        print("[SUCCESS] SB3 generated")
        print(f"Output: {result['output']}")
        print(f"Tracks: {result['tracks']}")
        print(f"Notes: {result['notes']} / {result['original_notes']}")
        print(
            f"Removed notes: {result['removed_notes']} "
            f"(Vol <= {result['min_volume']:g}: "
            f"{result['volume_filtered_notes']} by volume)"
        )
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
        print(
            "Visual mode: "
            + ("enabled (80% sprites + Pen trails)" if result["visual_mode"]
               else "disabled")
        )
        for warning in result["warnings"]:
            print(f"[WARNING] {warning}")
        return 0
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
