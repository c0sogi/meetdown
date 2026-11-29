import json
import unicodedata
from pathlib import Path

import pytest

from meetdown.cli import run
from meetdown.paths import resolve_input_path

NAME = "새로운 녹음 2.m4a"


def nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def test_decomposed_file_names_are_found_from_composed_names(tmp_path: Path) -> None:
    (tmp_path / nfd(NAME)).write_bytes(b"audio")

    resolved = resolve_input_path(tmp_path / nfc(NAME))

    assert resolved.read_bytes() == b"audio"
    assert nfc(resolved.name) == nfc(NAME)


def test_decomposed_folder_names_are_matched_too(tmp_path: Path) -> None:
    folder = tmp_path / nfd("음성메모")
    folder.mkdir()
    (folder / nfd(NAME)).write_bytes(b"audio")

    resolved = resolve_input_path(tmp_path / nfc("음성메모") / nfc(NAME))

    assert resolved.read_bytes() == b"audio"


def test_relative_paths_are_matched_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / nfd(NAME)).write_bytes(b"audio")

    assert resolve_input_path(nfc(NAME)).read_bytes() == b"audio"


def test_existing_and_missing_paths_are_returned_unchanged(tmp_path: Path) -> None:
    existing = tmp_path / "meeting.m4a"
    existing.write_bytes(b"audio")
    missing = tmp_path / nfc("없는 파일.m4a")

    assert resolve_input_path(existing) == existing
    assert resolve_input_path(missing) == missing


def test_cli_converts_json_saved_under_a_decomposed_name(tmp_path: Path) -> None:
    stored = tmp_path / nfd("회의 결과.json")
    stored.write_text(
        json.dumps({"text": "안녕하세요.", "segments": []}), encoding="utf-8"
    )
    output = tmp_path / "meeting.md"

    exit_code = run(
        ["--from-json", str(tmp_path / nfc("회의 결과.json")), "-o", str(output)]
    )

    assert exit_code == 0
    assert output.read_text(encoding="utf-8").startswith(f"# {nfc('회의 결과')}\n")
