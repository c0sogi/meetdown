"""The local pipeline with a stand-in for the CrispASR engine.

The engine and the GGUF models are not needed: the fake engine returns fixed
speaker turns and transcripts and prints to the process's own stdout and stderr
the way the real one does.
"""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

np = pytest.importorskip("numpy")

from meetdown import local  # noqa: E402
from meetdown.local_models import Hardware, HubModel  # noqa: E402
from meetdown.providers import ProviderConfig, ProviderError  # noqa: E402

SECONDS = 15


class FakeSession:
    def __init__(
        self, engine: "FakeEngine", path: str, n_threads: int, use_gpu: bool
    ) -> None:
        self._engine = engine
        self.backend = engine.backend
        engine.opened.append((Path(path).name, use_gpu))

    def transcribe(
        self, audio: Any, language: str | None = None
    ) -> list[SimpleNamespace]:
        os.write(1, b"nemotron: prompt kernel applied (stdout)\n")
        os.write(2, b"ggml_vulkan: Found 1 Vulkan devices (stderr)\n")
        self._engine.calls.append(language)
        text = self._engine.replies.pop(0)
        return [SimpleNamespace(text=text)] if text else []

    def close(self) -> None:
        self._engine.closed = True


class FakeEngine:
    def __init__(self, backend: str, replies: list[str]) -> None:
        self.backend = backend
        self.replies = list(replies)
        self.calls: list[str | None] = []
        self.opened: list[tuple[str, bool]] = []
        self.closed = False
        self.DiarizeMethod = SimpleNamespace(SORTFORMER=5)

    def DiarizeSegment(self, t0: float, t1: float) -> tuple[float, float]:  # noqa: N802
        return (t0, t1)

    def Session(self, path: str, *, n_threads: int, use_gpu: bool) -> FakeSession:  # noqa: N802
        return FakeSession(self, path, n_threads, use_gpu)

    def diarize_segments_with_turns(
        self, segments: Any, audio: Any, **options: Any
    ) -> tuple[bool, list[SimpleNamespace]]:
        assert options["method"] == 5
        assert options["pyannote_model_path"].endswith(
            "Nemotron-3-Diarization.q8_0.gguf"
        )
        # The second speaker's 0.8 s is under 15% of the speech, so a script
        # change there is a misdetection rather than a second meeting language.
        turns = [(0.0, 6.0, 0), (8.0, 8.8, 1), (11.0, 15.0, 0)]
        return True, [
            SimpleNamespace(t0=t0, t1=t1, speaker=speaker) for t0, t1, speaker in turns
        ]


def use_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine: FakeEngine
) -> None:
    machine = Hardware("vulkan", "NVIDIA GeForce RTX 4060", 8.0, 4, True)
    monkeypatch.setattr(local, "_LOADED", {})
    monkeypatch.setattr(local, "detect_hardware", lambda: machine)

    def decode_audio(*_args: object, **_kwargs: object) -> Any:
        return np.zeros(SECONDS * 16000, dtype=np.float32)

    def load_engine(_hardware: Hardware) -> FakeEngine:
        return engine

    monkeypatch.setattr(local, "decode_audio", decode_audio)
    monkeypatch.setattr(local, "_engine", load_engine)
    monkeypatch.setattr(local, "engine_version", lambda: "0.8.60+vulkan")

    def model_path(model: HubModel, report: object) -> Path:
        return tmp_path / model.filename

    monkeypatch.setattr(local, "_model_path", model_path)


def config(model: str, language: str = "auto") -> ProviderConfig:
    return ProviderConfig(
        provider="local",
        language=language,
        timeout_seconds=0,
        word_alignment=False,
        diarization=True,
        local_model=model,
        local_model_source="option",
    )


def test_windows_written_in_another_script_are_retried_in_the_main_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    engine = FakeEngine(
        "qwen3", ["회의를 시작합니다", "我们开始", "네 좋습니다", "우리 시작하죠"]
    )
    use_engine(monkeypatch, tmp_path, engine)

    run = local.run_local_transcription("meeting.m4a", config("best"))

    assert engine.calls == [None, None, None, "ko"]
    assert engine.opened == [("qwen3-asr-1.7b-q8_0.gguf", True)]
    texts = [segment["text"] for segment in run.response["segments"]]  # type: ignore[index]
    assert texts == ["회의를 시작합니다", "우리 시작하죠", "네 좋습니다"]
    languages = [segment["language"] for segment in run.response["segments"]]  # type: ignore[index]
    assert languages == ["ko", "ko", "ko"]
    speakers = [segment["speaker"]["label"] for segment in run.response["segments"]]  # type: ignore[index]
    assert speakers == ["1", "2", "1"]
    assert run.details["language_retries"] == 1
    assert run.details["model_file"] == "qwen3-asr-1.7b-q8_0.gguf"
    assert run.details["engine"] == "CrispASR 0.8.60+vulkan (qwen3 backend)"
    assert run.details["device"] == "NVIDIA GeForce RTX 4060 (8 GB, Vulkan)"
    captured = capfd.readouterr()
    assert "prompt kernel" not in captured.out + captured.err
    assert "Vulkan devices" not in captured.out + captured.err


def test_nemotron_is_told_the_meeting_language_from_the_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engine = FakeEngine("nemotron", ["회의를 시작합니다", "", "네 좋습니다"])
    use_engine(monkeypatch, tmp_path, engine)

    run = local.run_local_transcription("meeting.m4a", config("fast", "ko-KR"))

    assert engine.calls == ["ko", "ko", "ko"]
    assert run.details["language_retries"] == 0
    assert [segment["language"] for segment in run.response["segments"]] == ["ko", "ko"]  # type: ignore[index]


def test_nemotron_without_a_language_says_which_option_to_add(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_engine(monkeypatch, tmp_path, FakeEngine("nemotron", []))

    with pytest.raises(ValueError, match="--language"):
        local.run_local_transcription("meeting.m4a", config("fast"))


def test_a_model_for_another_engine_backend_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    engine = FakeEngine("whisper", [])
    use_engine(monkeypatch, tmp_path, engine)

    with pytest.raises(ProviderError, match="'whisper'"):
        local.run_local_transcription("meeting.m4a", config("best"))
    assert engine.closed


def test_engine_failures_carry_the_engine_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Failing(FakeEngine):
        def Session(self, path: str, *, n_threads: int, use_gpu: bool) -> FakeSession:  # noqa: N802
            os.write(2, b"ggml_vulkan: out of device memory\n")
            raise RuntimeError("Failed to open")

    use_engine(monkeypatch, tmp_path, Failing("qwen3", []))

    with pytest.raises(ProviderError, match="out of device memory"):
        local.run_local_transcription("meeting.m4a", config("best"))
