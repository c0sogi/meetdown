import pytest

from meetdown.speaker_turns import (
    Turn,
    group_turns,
    move_forced_cuts_to_quiet,
    plan_language_retry,
    speakers_by_first_appearance,
    turns_from_frame_labels,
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
