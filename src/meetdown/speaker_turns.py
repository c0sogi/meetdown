"""Speaker turns from frame-level diarization labels, and recognition windows built from them.

This module is plain Python so the timing rules can be tested without the
optional ``local`` extra. The constants were tuned on Korean meetings against
CLOVA Speech transcripts: merging short pauses, dropping blips, and joining
turns into 15-second windows gave the lowest character difference.
"""

import math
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
# BCP 47 for "some language written in Latin script": the script alone cannot
# tell English from French or German, so auto mode does not guess one.
UNDETERMINED_LATIN = "und-Latn"


@dataclass(frozen=True)
class Turn:
    """One stretch of speech in seconds, owned by a 0-based speaker index."""

    start: float
    end: float
    speaker: int


QuietCut = Callable[[float, float], float | None]
"""Return a quieter cut time for a turn that starts at the first argument and is
cut at the second, or None to keep the cut."""


def labels_from_turns(
    turns: Sequence[tuple[float, float, int]],
    total_seconds: float,
    frame_seconds: float = FRAME_SECONDS,
) -> list[int]:
    """Paint (start, end, speaker) turns onto frames, -1 where nobody speaks.

    Where turns overlap, the speaker of the longer turn keeps the frame, so a
    short interjection does not split the main speaker's turn.
    """
    frames = max(0, math.ceil(total_seconds / frame_seconds))
    labels = [-1] * frames
    for start, end, speaker in sorted(turns, key=lambda turn: turn[1] - turn[0]):
        first = max(0, int(round(start / frame_seconds)))
        last = min(frames, int(round(end / frame_seconds)))
        if last > first:
            labels[first:last] = [speaker] * (last - first)
    return labels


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


_SCRIPT_RANGES: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("hangul", ((0xAC00, 0xD7A3), (0x1100, 0x11FF), (0x3130, 0x318F))),
    ("kana", ((0x3040, 0x30FF), (0x31F0, 0x31FF))),
    ("han", ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF))),
    ("cyrillic", ((0x0400, 0x04FF),)),
    ("arabic", ((0x0600, 0x06FF), (0x0750, 0x077F))),
    ("devanagari", ((0x0900, 0x097F),)),
    ("thai", ((0x0E00, 0x0E7F),)),
    ("greek", ((0x0370, 0x03FF),)),
    ("hebrew", ((0x0590, 0x05FF),)),
)
# The language a script stands for, and the languages written in it. Latin text
# counts as English unless the meeting's own language is written in Latin.
_SCRIPT_LANGUAGES: dict[str, tuple[str, frozenset[str]]] = {
    "hangul": ("ko", frozenset({"ko"})),
    "kana": ("ja", frozenset({"ja"})),
    "han": ("zh", frozenset({"zh", "yue", "ja"})),
    "cyrillic": (
        "ru",
        frozenset({"ru", "uk", "bg", "mk", "sr", "be", "kk", "ky", "tg", "mn"}),
    ),
    "arabic": ("ar", frozenset({"ar", "fa", "ur", "ps", "ku"})),
    "devanagari": ("hi", frozenset({"hi", "mr", "ne"})),
    "thai": ("th", frozenset({"th"})),
    "greek": ("el", frozenset({"el"})),
    "hebrew": ("he", frozenset({"he"})),
}
_NON_LATIN_LANGUAGES: frozenset[str] = frozenset(
    language for _, languages in _SCRIPT_LANGUAGES.values() for language in languages
)
_KANA_SHARE_FOR_JAPANESE = 0.1


def _script(char: str) -> str | None:
    point = ord(char)
    for name, ranges in _SCRIPT_RANGES:
        if any(low <= point <= high for low, high in ranges):
            return name
    if char.isascii() or 0x00C0 <= point <= 0x024F or 0x1E00 <= point <= 0x1EFF:
        return "latin"
    return None


def written_language(text: str, main_language: str | None = None) -> str | None:
    """Name the language a transcript is written in, judged by its script.

    The speech engine strips the language a model detected, and what the
    language retry needs is the script a window came out in: Korean speech
    written in Han or kana is the misdetection to redo. Japanese mixes Han with
    kana, so any real share of kana makes the text Japanese. Latin script names
    ``main_language`` when that is written in Latin script, English when the
    meeting's language is another script, and UNDETERMINED_LATIN when no
    language was given. Returns None for text without letters.
    """
    counts: dict[str, int] = {}
    for char in text:
        if char.isalpha() and (script := _script(char)) is not None:
            counts[script] = counts.get(script, 0) + 1
    if not counts:
        return None
    kana = counts.get("kana", 0)
    if kana and kana >= _KANA_SHARE_FOR_JAPANESE * (kana + counts.get("han", 0)):
        counts["kana"] = kana + counts.pop("han", 0)
    script = max(counts, key=lambda name: counts[name])
    if script == "latin":
        if not main_language:
            return UNDETERMINED_LATIN
        return main_language if main_language not in _NON_LATIN_LANGUAGES else ENGLISH
    default, languages = _SCRIPT_LANGUAGES[script]
    return main_language if main_language in languages else default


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
    most speech. English, undetermined Latin script and any language with at
    least 15% of the speech are kept as they are. When undetermined Latin script
    has the most speech, no language can be forced, so nothing is retried.
    """
    totals: dict[str, float] = {}
    for language, seconds in zip(languages, durations):
        if language:
            totals[language] = totals.get(language, 0.0) + seconds
    if not totals:
        return main_language, []

    target = main_language or max(totals, key=lambda key: totals[key])
    if target == UNDETERMINED_LATIN:
        return None, []
    overall = sum(totals.values()) or 1.0
    expected = {target, ENGLISH, UNDETERMINED_LATIN} | {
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
