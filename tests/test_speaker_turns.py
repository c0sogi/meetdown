import pytest

from meetdown.speaker_turns import (
    Turn,
    group_turns,
    labels_from_turns,
    move_forced_cuts_to_quiet,
    plan_language_retry,
    speakers_by_first_appearance,
    turns_from_frame_labels,
    written_language,
)


def frame_labels(*runs: tuple[int, int]) -> list[int]:
    """Expand (speaker, frame count) runs; -1 is silence and one frame is 10 ms."""
    labels: list[int] = []
    for speaker, frames in runs:
        labels.extend([speaker] * frames)
    return labels


def spans(turns: list[Turn]) -> list[tuple[float, float, int]]:
    return [(round(t.start, 3), round(t.end, 3), t.speaker) for t in turns]


def test_short_pauses_merge_and_blips_fold_into_the_previous_turn() -> None:
    labels = frame_labels((0, 100), (-1, 50), (0, 100), (1, 20), (-1, 200), (1, 200))

    turns = turns_from_frame_labels(labels)

    assert spans(turns) == [(0.0, 2.7, 0), (4.7, 6.7, 1)]


def test_long_turns_are_cut_every_thirty_seconds() -> None:
    turns = turns_from_frame_labels(frame_labels((0, 7000)))

    assert spans(turns) == [(0.0, 30.0, 0), (30.0, 60.0, 0), (60.0, 70.0, 0)]


def test_silence_only_audio_has_no_turns() -> None:
    assert turns_from_frame_labels(frame_labels((-1, 500))) == []
    assert turns_from_frame_labels([]) == []


def test_forced_cuts_move_to_the_quiet_point_but_speaker_changes_stay() -> None:
    turns = [Turn(0.0, 30.0, 0), Turn(30.0, 60.0, 0), Turn(60.0, 70.0, 1)]
    calls: list[tuple[float, float]] = []

    def quiet_cut(turn_start: float, cut: float) -> float | None:
        calls.append((turn_start, cut))
        return cut - 1.0

    moved = move_forced_cuts_to_quiet(turns, quiet_cut)

    assert spans(moved) == [(0.0, 29.0, 0), (29.0, 60.0, 0), (60.0, 70.0, 1)]
    assert calls == [(0.0, 30.0)]


def test_turns_join_into_windows_of_up_to_fifteen_seconds() -> None:
    turns = [
        Turn(0.0, 4.0, 0),
        Turn(4.5, 10.0, 1),
        Turn(10.2, 14.0, 0),
        Turn(16.0, 20.0, 1),
        Turn(20.5, 36.0, 1),
    ]

    windows = group_turns(turns)

    # Speaker 0 talks 7.8 s of the first window, so it owns the window.
    assert spans(windows) == [(0.0, 14.0, 0), (16.0, 20.0, 1), (20.5, 36.0, 1)]


def test_speaker_labels_follow_speaking_order() -> None:
    windows = [Turn(0, 1, 3), Turn(1, 2, 1), Turn(2, 3, 3), Turn(3, 4, 0)]

    assert speakers_by_first_appearance(windows) == {3: 1, 1: 2, 0: 3}


def test_stray_languages_are_retried_with_the_main_language() -> None:
    languages = ["ko", "ko", "zh", "en", "ja", None]
    durations = [10.0, 10.0, 1.0, 5.0, 1.0, 2.0]

    assert plan_language_retry(languages, durations, None) == ("ko", [2, 4])


def test_the_given_main_language_wins_over_the_most_spoken_one() -> None:
    languages = ["en", "en", "ko", "ja"]

    target, retry = plan_language_retry(languages, [10.0, 10.0, 5.0, 1.0], "ko")

    assert (target, retry) == ("ko", [3])


def test_languages_with_a_large_share_are_kept() -> None:
    languages = ["ko", "ja", "ja", "zh"]

    target, retry = plan_language_retry(languages, [10.0, 3.0, 3.0, 0.5], None)

    assert target == "ko"
    assert retry == [3]


@pytest.mark.parametrize("main_language", [None, "ko"])
def test_no_detected_language_means_no_retry(main_language: str | None) -> None:
    assert plan_language_retry([None, None], [1.0, 2.0], main_language) == (
        main_language,
        [],
    )


def test_turns_are_painted_onto_frames() -> None:
    labels = labels_from_turns([(0.0, 0.05, 0), (0.08, 0.1, 1)], 0.12)

    assert labels == [0, 0, 0, 0, 0, -1, -1, -1, 1, 1, -1, -1]


def test_where_turns_overlap_the_longer_turn_keeps_the_frames() -> None:
    long_turn, interjection = (0.0, 1.0, 0), (0.4, 0.5, 1)

    for order in ([long_turn, interjection], [interjection, long_turn]):
        labels = labels_from_turns(order, 1.0)
        assert set(labels) == {0}


def test_painted_turns_follow_the_usual_turn_rules() -> None:
    # A 0.5 s pause merges; the 0.1 s blip is folded into the turn before it.
    labels = labels_from_turns([(0.0, 2.0, 0), (2.5, 4.0, 0), (6.0, 6.1, 1)], 7.0)

    turns = turns_from_frame_labels(labels)

    assert [(turn.start, turn.speaker) for turn in turns] == [(0.0, 0)]
    assert turns[0].end == pytest.approx(6.1)


@pytest.mark.parametrize(
    ("text", "main_language", "expected"),
    [
        ("회의를 시작하겠습니다. sensor 결과를 보죠", None, "ko"),
        ("We will review the sensor results.", None, "und-Latn"),
        ("Nous allons commencer la réunion.", None, "und-Latn"),
        ("Nous allons commencer la réunion.", "fr", "fr"),
        ("We will review the sensor results.", "ko", "en"),
        ("Wir prüfen die Ergebnisse.", "de", "de"),
        ("会議を始めます", None, "ja"),
        ("我们开始开会", None, "zh"),
        ("我们开始开会", "yue", "yue"),
        ("Начнём совещание", None, "ru"),
        ("", None, None),
        ("12 34 ...", None, None),
    ],
)
def test_written_language_follows_the_script(
    text: str, main_language: str | None, expected: str | None
) -> None:
    assert written_language(text, main_language) == expected


def test_a_latin_script_meeting_in_auto_mode_retries_nothing() -> None:
    # A French meeting with an Arabic-script window: auto mode cannot tell French
    # from English by script, so it forces neither on the odd window.
    texts = ["Nous allons commencer la réunion.", "Voici les résultats.", "مرحبا"]
    languages = [written_language(text) for text in texts]

    assert languages == ["und-Latn", "und-Latn", "ar"]
    assert plan_language_retry(languages, [10.0, 10.0, 1.0], None) == (None, [])


def test_latin_windows_in_a_korean_meeting_are_kept() -> None:
    languages = ["ko", "und-Latn", "ko", "zh"]

    assert plan_language_retry(languages, [10.0, 1.0, 10.0, 1.0], None) == ("ko", [3])


def test_korean_written_in_han_is_retried_as_korean() -> None:
    texts = ["회의를 시작하겠습니다", "我们开始", "네"]
    languages = [written_language(text) for text in texts]

    target, retry = plan_language_retry(languages, [10.0, 1.0, 1.0], None)

    assert languages == ["ko", "zh", "ko"]
    assert (target, retry) == ("ko", [1])
