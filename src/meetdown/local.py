"""Transcribe meetings on this computer with open speech models.

The pipeline decodes the audio with ffmpeg, finds speaker turns with
Nemotron-3-Diarization, joins neighbouring turns into windows of up to 15 s,
transcribes the windows, and transcribes windows written in an unexpected
language again with the meeting's main language forced.

The models are GGUF files run by CrispASR, a ggml speech engine, so nothing here
needs PyTorch. This module needs the optional ``local`` extra. Import it lazily.
"""

import contextlib
import hashlib
import importlib
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from meetdown import text as ui_text
from meetdown.chunks import ChunkingError, ffmpeg_executable, validate_time_range
from meetdown.json_types import JsonObject
from meetdown.local_models import (
    DIARIZATION_MODEL,
    FAMILY_BY_BACKEND,
    LANGUAGES_BY_FAMILY,
    Hardware,
    HubModel,
    LocalFamily,
    LocalModelChoice,
    cpu_threads,
    detect_hardware,
    engine_version,
    estimated_minutes_per_hour,
    hub_file_reference,
    is_downloaded,
    model_file,
    resolve_local_model,
)
from meetdown.providers import ProviderConfig, ProviderError
from meetdown.speaker_turns import (
    Turn,
    group_turns,
    labels_from_turns,
    move_forced_cuts_to_quiet,
    UNDETERMINED_LATIN,
    plan_language_retry,
    speakers_by_first_appearance,
    turns_from_frame_labels,
    written_language,
)

SAMPLE_RATE = 16000
TURN_PADDING_SECONDS = 0.15
LOCAL_RUN_KEY = "local_run"
ENGINE_OUTPUT_TAIL = 600
NEMOTRON_CONTEXT_PRESET_ENV = "CRISPASR_NEMOTRON_CONTEXT_PRESET"
NEMOTRON_CONTEXT_PRESET = "3"
_HASH_CHUNK = 1 << 24

Progress = Callable[[str], None]


@dataclass(frozen=True)
class LocalRun:
    """A finished local transcription: the normalized response and run details."""

    response: JsonObject
    details: JsonObject


def _silent(_message: str) -> None:
    return None


class _Ticker:
    """Report progress every 10% so long runs show signs of life."""

    def __init__(self, total: int, emit: Callable[[int], None]) -> None:
        self._total = max(1, total)
        self._emit = emit
        self._next = 10

    def update(self, done: int) -> None:
        percent = min(100, done * 100 // self._total)
        if percent >= self._next:
            self._emit(percent)
            self._next = (percent // 10 + 1) * 10


class _EngineOutput:
    """What the speech engine prints, kept out of meetdown's own output.

    The engine writes device lists and per-call notes straight to the process's
    stdout and stderr, which would break ``--json`` and clutter the terminal.
    Each engine call runs with both redirected to a scratch file; the last
    characters are kept to explain a failure.
    """

    def __init__(self) -> None:
        self._tail = ""

    def tail(self) -> str:
        return " ".join(self._tail.split())[-ENGINE_OUTPUT_TAIL:]

    @contextlib.contextmanager
    def captured(self) -> Generator[None]:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        try:
            saved = (os.dup(1), os.dup(2))
        except OSError:  # no standard streams to redirect, for example under pythonw
            yield
            return
        sink = tempfile.TemporaryFile()
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                yield
            finally:
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
        finally:
            for descriptor in saved:
                os.close(descriptor)
            sink.seek(0)
            printed = sink.read().decode("utf-8", "replace")
            sink.close()
            self._tail = (self._tail + printed)[-ENGINE_OUTPUT_TAIL * 4 :]


def language_code(language: str) -> str | None:
    """Turn a --language value such as ko-KR into the code models use (ko)."""
    lowered = language.strip().lower().replace("_", "-")
    if not lowered or lowered == "auto":
        return None
    if lowered == "enko":
        return "ko"
    return lowered.split("-", 1)[0]


def decode_audio(
    audio_path: str | Path,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> Any:
    """Decode the selected range to 16 kHz mono float32 samples with ffmpeg."""
    numpy: Any = importlib.import_module("numpy")
    source = Path(audio_path)
    if not source.is_file():
        raise FileNotFoundError(ui_text.audio_file_not_found(source))
    validate_time_range(start_seconds, end_seconds)
    command = [ffmpeg_executable(), "-nostdin", "-hide_banner", "-loglevel", "error"]
    if start_seconds:
        command.extend(["-ss", str(start_seconds)])
    command.extend(["-i", str(source)])
    if end_seconds is not None:
        command.extend(["-t", str(end_seconds - start_seconds)])
    command.extend(
        [
            "-vn",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "f32le",
            "-",
        ]
    )
    try:
        completed = subprocess.run(command, check=False, capture_output=True)
    except OSError as exc:
        raise ChunkingError(ui_text.ffmpeg_failed_to_start("decoding", exc)) from exc
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", "replace").strip()
        raise ChunkingError(
            ui_text.ffmpeg_failed(
                "decode audio", stderr or ui_text.UNKNOWN_FFMPEG_ERROR
            )
        )
    samples = numpy.frombuffer(completed.stdout, dtype=numpy.float32).copy()
    if not len(samples):
        raise ChunkingError(ui_text.LOCAL_NO_AUDIO)
    return samples


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _remove_cached(path: Path) -> None:
    """Remove a cache entry and, where the hub cache links it, the blob behind it."""
    target = path.resolve()
    for item in {path, target}:
        with contextlib.suppress(OSError):
            item.unlink()


def _hub() -> Any:
    return importlib.import_module("huggingface_hub")


def _model_path(model: HubModel, report: Progress) -> Path:
    """Return the cached GGUF file, downloading and checking the pinned one once."""
    if is_downloaded(model):
        return model_file(model)
    report(ui_text.local_downloading(model.repo_id, model.download_gb))
    try:
        downloaded = Path(
            _hub().hf_hub_download(
                model.repo_id, model.filename, revision=model.revision
            )
        )
    except Exception as exc:  # network and hub errors vary by version
        raise ProviderError(ui_text.local_download_failed(model.repo_id, exc)) from exc
    if downloaded.stat().st_size != model.size or _sha256(downloaded) != model.sha256:
        _remove_cached(downloaded)
        raise ProviderError(
            ui_text.local_download_mismatch(model.filename, model.repo_id)
        )
    return downloaded


def _custom_model_path(model_id: str, report: Progress) -> tuple[Path, str]:
    """Return a GGUF file given by path or owner/repo/file.gguf, with its revision."""
    if Path(model_id).is_file():
        return Path(model_id), ui_text.LOCAL_FILE_REVISION
    reference = hub_file_reference(model_id)
    if reference is None:
        raise ProviderError(ui_text.local_model_unknown(model_id))
    repo_id, filename = reference
    report(ui_text.local_downloading_custom(model_id))
    try:
        return Path(_hub().hf_hub_download(repo_id, filename)), "latest"
    except Exception as exc:
        raise ProviderError(ui_text.local_download_failed(repo_id, exc)) from exc


def _engine(hardware: Hardware) -> Any:
    """Import the engine, pointing ggml at the GPU MEETDOWN_LOCAL_DEVICE names."""
    if hardware.gpu_index is not None:
        index = str(hardware.gpu_index)
        os.environ.setdefault("GGML_VK_VISIBLE_DEVICES", index)
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", index)
    # Nemotron's widest streaming preset (13 frames, about 1 s of look-ahead)
    # wrote the most of a Korean meeting; meetdown reads whole files, so the
    # extra latency does not matter.
    os.environ.setdefault(NEMOTRON_CONTEXT_PRESET_ENV, NEMOTRON_CONTEXT_PRESET)
    return importlib.import_module("crispasr")


_LOADED: dict[tuple[str, ...], Any] = {}


def _cached(key: tuple[str, ...], build: Callable[[], Any]) -> Any:
    """Keep loaded models for later files in the same process."""
    if key not in _LOADED:
        _LOADED[key] = build()
    return _LOADED[key]


def _quiet_cut_finder(audio: Any) -> Callable[[float, float], float | None]:
    numpy: Any = importlib.import_module("numpy")
    window = int(0.1 * SAMPLE_RATE)
    kernel = numpy.ones(window, dtype=numpy.float32)

    def quiet_cut(turn_start: float, cut_time: float) -> float | None:
        cut = int(cut_time * SAMPLE_RATE)
        left = max(int(turn_start * SAMPLE_RATE) + SAMPLE_RATE, cut - 5 * SAMPLE_RATE)
        if cut - left <= window:
            return None
        energy = numpy.convolve(numpy.abs(audio[left:cut]), kernel, mode="valid")
        return (left + int(numpy.argmin(energy)) + window // 2) / SAMPLE_RATE

    return quiet_cut


def find_speaker_turns(
    engine: Any,
    audio: Any,
    hardware: Hardware,
    output: _EngineOutput,
    report: Progress = _silent,
) -> list[Turn]:
    """Run Nemotron-3-Diarization over the whole recording and return speaker turns.

    The engine returns overlapping per-speaker turns; they are painted onto
    10 ms frames and grouped with the same rules as before, so short pauses
    merge, blips drop, and turns longer than 30 s are cut at a quiet moment.
    """
    path = _model_path(DIARIZATION_MODEL, report)
    seconds = len(audio) / SAMPLE_RATE
    try:
        with output.captured():
            ok, raw = engine.diarize_segments_with_turns(
                [engine.DiarizeSegment(0.0, seconds)],
                audio,
                method=engine.DiarizeMethod.SORTFORMER,
                pyannote_model_path=str(path),
                n_threads=hardware.threads or cpu_threads(),
            )
    except RuntimeError as exc:
        raise ProviderError(
            ui_text.local_engine_failed(
                "find speakers", hardware.describe(), output.tail()
            )
        ) from exc
    if not ok:
        raise ProviderError(
            ui_text.local_engine_failed(
                "find speakers", hardware.describe(), output.tail()
            )
        )
    labels = labels_from_turns(
        [(float(turn.t0), float(turn.t1), int(turn.speaker)) for turn in raw], seconds
    )
    turns = turns_from_frame_labels(labels)
    return move_forced_cuts_to_quiet(turns, _quiet_cut_finder(audio))


class _Recognizer:
    """One speech model loaded in the engine."""

    def __init__(
        self,
        engine: Any,
        path: Path,
        family: LocalFamily | None,
        hardware: Hardware,
        output: _EngineOutput,
    ) -> None:
        self._output = output
        try:
            with output.captured():
                self._session = engine.Session(
                    str(path),
                    n_threads=hardware.threads or cpu_threads(),
                    use_gpu=hardware.use_gpu,
                )
        except RuntimeError as exc:
            raise ProviderError(
                ui_text.local_engine_failed(
                    f"load {path.name}", hardware.describe(), output.tail()
                )
            ) from exc
        self.backend = str(self._session.backend)
        detected = FAMILY_BY_BACKEND.get(self.backend)
        if detected is None or (family is not None and family != detected):
            self._session.close()
            raise ProviderError(
                ui_text.local_model_unsupported(str(path), self.backend)
            )
        self.family: LocalFamily = detected
        self._languages = LANGUAGES_BY_FAMILY[detected]

    @property
    def detects_language(self) -> bool:
        """Qwen3-ASR finds the language itself; Nemotron in this engine needs one.

        Without a language, the engine's Nemotron port wrote almost nothing for
        Korean speech (37 of 40 meeting windows came back empty), so it is
        always told the meeting's language.
        """
        return self.family == "qwen3_asr"

    def supports(self, language: str) -> bool:
        return language in self._languages

    def transcribe(self, audio: Any, language: str | None) -> str:
        with self._output.captured():
            segments = self._session.transcribe(audio, language=language)
        parts = (str(segment.text).strip() for segment in segments)
        return " ".join(part for part in parts if part)


def _load_recognizer(
    engine: Any,
    choice: LocalModelChoice,
    hardware: Hardware,
    output: _EngineOutput,
    report: Progress,
) -> tuple[_Recognizer, str, Path]:
    """Load the speech model and return it with its revision and file."""
    if choice.spec is not None:
        path = _model_path(choice.spec.hub, report)
        family: LocalFamily | None = choice.spec.family
        revision = choice.spec.hub.revision
    else:
        path, revision = _custom_model_path(choice.model_id, report)
        family = None

    def build() -> _Recognizer:
        return _Recognizer(engine, path, family, hardware, output)

    key = ("asr", str(path), hardware.device, str(hardware.gpu_index))
    return _cached(key, build), revision, path


def _transcribe(
    recognizer: _Recognizer,
    piece: Any,
    language: str | None,
    hardware: Hardware,
    output: _EngineOutput,
) -> str:
    try:
        return recognizer.transcribe(piece, language)
    except RuntimeError as exc:
        raise ProviderError(
            ui_text.local_engine_failed(
                "transcribe a speech window", hardware.describe(), output.tail()
            )
        ) from exc


def run_local_transcription(
    audio_path: str | Path,
    config: ProviderConfig,
    *,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    progress: Progress | None = None,
) -> LocalRun:
    """Transcribe one file with the local model the config asks for.

    Segment times are on the source-media timeline, so ``start_seconds`` is
    added back to every timestamp.
    """
    report = progress or _silent
    started = time.perf_counter()
    hardware = detect_hardware()
    for note in hardware.notes:
        report(ui_text.warning(note))
    choice = resolve_local_model(
        config.local_model, hardware, source=config.local_model_source
    )
    report(
        ui_text.local_model_selected(
            choice.alias, choice.label, hardware.describe(), choice.reason
        )
    )

    audio = decode_audio(
        audio_path, start_seconds=start_seconds, end_seconds=end_seconds
    )
    audio_seconds = len(audio) / SAMPLE_RATE
    if choice.spec is not None:
        per_hour = estimated_minutes_per_hour(choice.spec, hardware)
        if per_hour is not None:
            report(
                ui_text.local_estimate(
                    audio_seconds / 60, per_hour * audio_seconds / 3600
                )
            )

    engine = _engine(hardware)
    output = _EngineOutput()
    report(ui_text.local_finding_speakers(DIARIZATION_MODEL.repo_id))
    diarization_started = time.perf_counter()
    turns = find_speaker_turns(engine, audio, hardware, output, report)
    diarization_seconds = time.perf_counter() - diarization_started
    windows = group_turns(turns)

    recognizer, revision, path = _load_recognizer(
        engine, choice, hardware, output, report
    )
    main_language = language_code(config.language)
    if main_language and not recognizer.supports(main_language):
        raise ValueError(
            ui_text.local_language_unsupported(config.language, choice.label)
        )
    if main_language is None and not recognizer.detects_language:
        raise ValueError(ui_text.local_language_required(choice.label))
    first_language = None if recognizer.detects_language else main_language

    recognition_started = time.perf_counter()
    pieces = [
        audio[
            max(0, int((window.start - TURN_PADDING_SECONDS) * SAMPLE_RATE)) : int(
                (window.end + TURN_PADDING_SECONDS) * SAMPLE_RATE
            )
        ]
        for window in windows
    ]
    report(ui_text.local_transcribing(len(windows), choice.label))
    ticker = _Ticker(
        len(windows),
        lambda percent: report(ui_text.local_recognition_progress(percent)),
    )
    texts: list[str] = []
    for done, piece in enumerate(pieces, start=1):
        texts.append(_transcribe(recognizer, piece, first_language, hardware, output))
        ticker.update(done)
    languages = [
        (first_language or written_language(text, main_language)) if text else None
        for text in texts
    ]

    target, retry = (
        plan_language_retry(
            languages, [window.end - window.start for window in windows], main_language
        )
        if first_language is None
        else (first_language, [])
    )
    if target and retry and recognizer.supports(target):
        report(ui_text.local_language_retry(len(retry), target))
        for index in retry:
            text = _transcribe(recognizer, pieces[index], target, hardware, output)
            texts[index] = text
            languages[index] = target if text else None
    else:
        retry = []
    recognition_seconds = time.perf_counter() - recognition_started

    offset_ms = start_seconds * 1000
    labels = speakers_by_first_appearance(
        [window for window, text in zip(windows, texts) if text]
    )
    segments: list[object] = []
    for window, text, language in zip(windows, texts, languages):
        if not text:
            continue
        segment: JsonObject = {
            "start": int(round(window.start * 1000 + offset_ms)),
            "end": int(round(window.end * 1000 + offset_ms)),
            "text": text,
        }
        if config.diarization:
            segment["speaker"] = {"label": str(labels[window.speaker])}
        if language and language != UNDETERMINED_LATIN:
            segment["language"] = language
        segments.append(segment)

    response: JsonObject = {
        "text": " ".join(text for text in texts if text),
        "segments": segments,
    }
    processing_seconds = time.perf_counter() - started
    details: JsonObject = {
        "model_id": choice.model_id,
        "model_alias": choice.alias,
        "model_revision": revision,
        "model_file": path.name,
        "model_choice": choice.reason,
        "diarization_model": (
            DIARIZATION_MODEL.repo_id
            if config.diarization
            else ui_text.local_speech_detection_only(DIARIZATION_MODEL.repo_id)
        ),
        "engine": ui_text.local_engine_label(engine_version(), recognizer.backend),
        "device": hardware.describe(),
        "speakers": len(labels) if config.diarization else None,
        "windows": len(windows),
        "language_retries": len(retry),
        "audio_seconds": round(audio_seconds, 1),
        "diarization_seconds": round(diarization_seconds, 1),
        "recognition_seconds": round(recognition_seconds, 1),
        "processing_seconds": round(processing_seconds, 1),
    }
    speakers = len(labels) if config.diarization else None
    report(ui_text.local_finished(processing_seconds, len(segments), speakers))
    return LocalRun(response=response, details=details)


def transcribe_local_file(audio_path: str | Path, config: ProviderConfig) -> JsonObject:
    """Library entry point: the response with run details under ``local_run``."""
    run = run_local_transcription(audio_path, config)
    response = dict(run.response)
    response[LOCAL_RUN_KEY] = run.details
    return response
