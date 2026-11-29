"""Speaker turns from frame-level diarization labels, and recognition windows built from them.

This module is plain Python so the timing rules can be tested without the
optional ``local`` extra. The constants were tuned on Korean meetings against
CLOVA Speech transcripts: merging short pauses, dropping blips, and joining
turns into 15-second windows gave the lowest character difference.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

FRAME_SECONDS = 0.01
MERGE_GAP_SECONDS = 0.8
MIN_TURN_SECONDS = 0.3
MAX_TURN_SECONDS = 30.0
WINDOW_SECONDS = 15.0
WINDOW_GAP_SECONDS = 1.0
# A language that covers this share of the speech is part of the meeting, not a
# misdetection to correct.
SECONDARY_LANGUAGE_SHARE = 0.15
ENGLISH = "en"


@dataclass(frozen=True)
class Turn:
    """One stretch of speech in seconds, owned by a 0-based speaker index."""

    start: float
    end: float
    speaker: int


QuietCut = Callable[[float, float], float | None]
"""Return a quieter cut time for a turn that starts at the first argument and is
cut at the second, or None to keep the cut."""


def turns_from_frame_labels(
    labels: Sequence[int], frame_seconds: float = FRAME_SECONDS
) -> list[Turn]:
    """Group per-frame speaker labels (-1 for silence) into speaker turns.

    Runs of the same speaker are merged across pauses of up to 0.8 s, runs
    shorter than 0.3 s are folded into the previous turn, and turns longer than
    30 s are cut so one recognition request never gets too long.
    """
    runs: list[tuple[float, float, int]] = []
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            if labels[start] >= 0:
                runs.append(
                    (start * frame_seconds, index * frame_seconds, labels[start])
                )
            start = index

    merged: list[list[float]] = []
    speakers: list[int] = []
    for begin, end, speaker in runs:
        if (
            merged
            and speakers[-1] == speaker
            and begin - merged[-1][1] <= MERGE_GAP_SECONDS
        ):
            merged[-1][1] = end
        elif end - begin >= MIN_TURN_SECONDS or not merged:
            merged.append([begin, end])
            speakers.append(speaker)
        else:
            merged[-1][1] = max(merged[-1][1], end)

    turns: list[Turn] = []
    for (begin, end), speaker in zip(merged, speakers):
        while end - begin > MAX_TURN_SECONDS:
            turns.append(Turn(begin, begin + MAX_TURN_SECONDS, speaker))
            begin += MAX_TURN_SECONDS
        turns.append(Turn(begin, end, speaker))
    return turns


def move_forced_cuts_to_quiet(turns: Sequence[Turn], quiet_cut: QuietCut) -> list[Turn]:
    """Move the 30-second cuts inside one speaker's turn to a quieter moment."""
    items = [[turn.start, turn.end] for turn in turns]
    for index in range(len(turns) - 1):
        same_speaker = turns[index].speaker == turns[index + 1].speaker
        if same_speaker and abs(items[index][1] - items[index + 1][0]) < 1e-6:
            boundary = quiet_cut(items[index][0], items[index][1])
            if boundary is not None:
                items[index][1] = items[index + 1][0] = boundary
    return [Turn(start, end, turn.speaker) for (start, end), turn in zip(items, turns)]


def group_turns(
    turns: Sequence[Turn],
    max_seconds: float = WINDOW_SECONDS,
    max_gap: float = WINDOW_GAP_SECONDS,
) -> list[Turn]:
    """Join neighbouring turns of any speaker into windows of up to max_seconds.

    Longer windows give the recognizer more context. Each window keeps the
    speaker who talks longest in it.
    """
    groups: list[tuple[list[float], list[Turn]]] = []
    for turn in turns:
        if groups:
            bounds, parts = groups[-1]
            if (
                turn.start - bounds[1] <= max_gap
                and turn.end - bounds[0] <= max_seconds
            ):
                bounds[1] = max(bounds[1], turn.end)
                parts.append(turn)
                continue
        groups.append(([turn.start, turn.end], [turn]))

    windows: list[Turn] = []
    for (start, end), parts in groups:
        talk: dict[int, float] = {}
        for part in parts:
            talk[part.speaker] = talk.get(part.speaker, 0.0) + part.end - part.start
        windows.append(Turn(start, end, max(talk, key=lambda key: talk[key])))
    return windows


def speakers_by_first_appearance(windows: Sequence[Turn]) -> dict[int, int]:
    """Map diarization speaker indexes to 1-based labels in speaking order."""
    labels: dict[int, int] = {}
    for window in windows:
        if window.speaker not in labels:
            labels[window.speaker] = len(labels) + 1
    return labels


def plan_language_retry(
    languages: Sequence[str | None],
    durations: Sequence[float],
    main_language: str | None,
) -> tuple[str | None, list[int]]:
    """Pick the language to force and the windows to transcribe again with it.

    Speech recognizers sometimes label a short or mumbled window as another
    language and write it in that script. ``languages`` holds the detected
    language code per window (None when the window produced no text). The main
    language is ``main_language`` when given, otherwise the language with the
    most speech. English and any language with at least 15% of the speech are
    kept as they are.
    """
    totals: dict[str, float] = {}
    for language, seconds in zip(languages, durations):
        if language:
            totals[language] = totals.get(language, 0.0) + seconds
    if not totals:
        return main_language, []

    target = main_language or max(totals, key=lambda key: totals[key])
    overall = sum(totals.values()) or 1.0
    expected = {target, ENGLISH} | {
        language
        for language, seconds in totals.items()
        if seconds / overall >= SECONDARY_LANGUAGE_SHARE
    }
    retry = [
        index
        for index, language in enumerate(languages)
        if language and language not in expected
    ]
    return target, retry
