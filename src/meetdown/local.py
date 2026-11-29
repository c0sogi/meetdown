"""Transcribe meetings on this computer with open speech models.

The pipeline decodes the audio with ffmpeg, finds speaker turns with
Nemotron-3-Diarization, joins neighbouring turns into windows of up to 15 s,
transcribes the windows in batches, and transcribes windows detected in an
unexpected language again with the meeting's main language forced.

This module needs the optional ``local`` extra. Import it lazily.
"""

import importlib
import math
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from meetdown import text as ui_text
from meetdown.chunks import ChunkingError, ffmpeg_executable, validate_time_range
from meetdown.json_types import JsonObject
from meetdown.local_models import (
    DIARIZATION_MODEL,
    Hardware,
    HubModel,
    LocalFamily,
    LocalModelChoice,
    detect_hardware,
    estimated_minutes_per_hour,
    import_torch,
    is_downloaded,
    resolve_local_model,
    snapshot_dir,
)
from meetdown.providers import ProviderConfig, ProviderError
from meetdown.speaker_turns import (
    Turn,
    group_turns,
    move_forced_cuts_to_quiet,
    plan_language_retry,
    speakers_by_first_appearance,
    turns_from_frame_labels,
)

SAMPLE_RATE = 16000
TURN_PADDING_SECONDS = 0.15
SPEECH_THRESHOLD = 0.5
# Nemotron-3-Diarization ships low-latency streaming modes; meetdown reads whole
# files, so it uses 8 s chunks (100 encoder frames) with 4 look-ahead frames.
DIARIZATION_STREAMING_MODE = "offline8s"
DIARIZATION_CHUNK_FRAMES = (100, 4)
ACCELERATOR_BATCH_SIZE = 8
CPU_BATCH_SIZE = 4
MIN_NEW_TOKENS = 64
NEW_TOKENS_PER_SECOND = 10
CUSTOM_MODEL_PATTERNS = ["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"]
LOCAL_RUN_KEY = "local_run"
_LOCALE_TAG_RE = re.compile(r"<([a-z]{2,3}-[A-Z]{2})>")

Progress = Callable[[str], None]


class SpeechRecognizer(Protocol):
    def supports(self, language: str) -> bool: ...

    def transcribe(
        self, audios: Sequence[Any], language: str | None
    ) -> list[tuple[str, str | None]]: ...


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


def _model_path(model: HubModel, report: Progress) -> str:
    """Return the local snapshot folder, downloading the pinned files once."""
    if is_downloaded(model):
        return str(snapshot_dir(model))
    report(ui_text.local_downloading(model.repo_id, model.download_gb))
    hub: Any = importlib.import_module("huggingface_hub")
    try:
        return str(
            hub.snapshot_download(
                model.repo_id, revision=model.revision, allow_patterns=list(model.files)
            )
        )
    except Exception as exc:  # network and hub errors vary by version
        raise ProviderError(ui_text.local_download_failed(model.repo_id, exc)) from exc


def _custom_model_path(model_id: str, report: Progress) -> str:
    if Path(model_id).is_dir():
        return model_id
    report(ui_text.local_downloading_custom(model_id))
    hub: Any = importlib.import_module("huggingface_hub")
    try:
        return str(
            hub.snapshot_download(model_id, allow_patterns=CUSTOM_MODEL_PATTERNS)
        )
    except Exception as exc:
        raise ProviderError(ui_text.local_download_failed(model_id, exc)) from exc


_LOADED: dict[tuple[str, ...], Any] = {}


def _cached(key: tuple[str, ...], build: Callable[[], Any]) -> Any:
    """Keep loaded models for later files in the same process."""
    if key not in _LOADED:
        _LOADED[key] = build()
    return _LOADED[key]


def _transformers() -> Any:
    transformers: Any = importlib.import_module("transformers")
    transformers.logging.set_verbosity_error()
    # Weight-loading bars add noise to every run; download bars come from
    # huggingface_hub and stay visible.
    transformers.logging.disable_progress_bar()
    return transformers


def _compute_dtype(torch: Any, hardware: Hardware) -> Any:
    if hardware.device == "cuda":
        major, _minor = torch.cuda.get_device_capability(hardware.device_string)
        return torch.bfloat16 if major >= 8 else torch.float16
    if hardware.device == "mps":
        try:  # bfloat16 on Apple GPUs needs a recent macOS and PyTorch
            _probe = torch.zeros(1, dtype=torch.bfloat16, device="mps") + 1
        except (RuntimeError, TypeError):
            return torch.float16
        return torch.bfloat16
    return torch.float32


def _free_memory(torch: Any, hardware: Hardware) -> None:
    if hardware.device == "cuda":
        torch.cuda.empty_cache()
    elif hardware.device == "mps":
        torch.mps.empty_cache()


def _is_out_of_memory(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def _load_diarizer(torch: Any, hardware: Hardware, report: Progress) -> tuple[Any, Any]:
    path = _model_path(DIARIZATION_MODEL, report)

    def build() -> tuple[Any, Any]:
        transformers = _transformers()
        processor = transformers.AutoProcessor.from_pretrained(path)
        processor.streaming_modes = {
            **processor.streaming_modes,
            DIARIZATION_STREAMING_MODE: DIARIZATION_CHUNK_FRAMES,
        }
        processor.set_streaming_mode(DIARIZATION_STREAMING_MODE)
        model = transformers.AutoModelForAudioFrameClassification.from_pretrained(
            path, dtype=torch.float32
        )
        return processor, model.to(hardware.device_string).eval()

    return _cached(("diarization", path, hardware.device_string), build)


def _diarization_chunks(processor: Any, audio: Any) -> Iterator[Any]:
    """Feed the audio as consecutive streaming chunks, as the processor expects."""
    first = int(processor.num_samples_first_audio_chunk)
    if len(audio) <= first:
        yield processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=True,
            is_last_audio_chunk=True,
        )
        return
    yield processor(
        audio[:first],
        sampling_rate=SAMPLE_RATE,
        is_streaming=True,
        is_first_audio_chunk=True,
    )
    mel_frame = int(processor.num_mel_frames_per_step)
    start = int(processor.audio_chunk_start(mel_frame))
    while (end := start + int(processor.num_samples_per_audio_chunk)) <= len(audio):
        yield processor(
            audio[start:end],
            sampling_rate=SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=False,
        )
        mel_frame += int(processor.num_mel_frames_per_step)
        start = int(processor.audio_chunk_start(mel_frame))
    yield processor(
        audio[start:],
        sampling_rate=SAMPLE_RATE,
        is_streaming=True,
        is_first_audio_chunk=False,
        is_last_audio_chunk=True,
    )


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
    torch: Any, audio: Any, hardware: Hardware, report: Progress = _silent
) -> list[Turn]:
    """Run streaming diarization over the whole recording and return speaker turns."""
    processor, model = _load_diarizer(torch, hardware, report)
    step = int(processor.num_mel_frames_per_step) * int(
        processor.feature_extractor.hop_length
    )
    first = int(processor.num_samples_first_audio_chunk)
    total = 1 + max(0, math.ceil((len(audio) - first) / step))
    ticker = _Ticker(
        total, lambda percent: report(ui_text.local_diarization_progress(percent))
    )
    speaker_cache: Any = None
    logits: list[Any] = []
    with torch.inference_mode():
        for index, inputs in enumerate(_diarization_chunks(processor, audio), start=1):
            output = model(
                **inputs.to(model.device, dtype=model.dtype),
                speaker_cache=speaker_cache,
            )
            logits.append(output.logits.float())
            speaker_cache = output.speaker_cache
            ticker.update(index)
        probabilities = torch.cat(logits, dim=1)[0].sigmoid()
        active = probabilities.max(dim=-1).values > SPEECH_THRESHOLD
        speaker = probabilities.argmax(dim=-1)
        labels = torch.where(active, speaker, torch.full_like(speaker, -1))
    turns = turns_from_frame_labels([int(label) for label in labels.cpu().tolist()])
    return move_forced_cuts_to_quiet(turns, _quiet_cut_finder(audio))


class _QwenRecognizer:
    """Qwen3-ASR through transformers' native implementation."""

    def __init__(self, torch: Any, path: str, hardware: Hardware, dtype: Any) -> None:
        transformers = _transformers()
        names: Any = importlib.import_module(
            "transformers.models.qwen3_asr.processing_qwen3_asr"
        )
        self._torch = torch
        self._names: dict[str, str] = dict(names.LANGUAGE_CODE_TO_NAME)
        self._codes = {name.lower(): code for code, name in self._names.items()}
        self.processor = transformers.AutoProcessor.from_pretrained(path)
        model = transformers.AutoModelForMultimodalLM.from_pretrained(path, dtype=dtype)
        self.model = model.to(hardware.device_string).eval()

    def supports(self, language: str) -> bool:
        return language in self._names

    def transcribe(
        self, audios: Sequence[Any], language: str | None
    ) -> list[tuple[str, str | None]]:
        inputs = self.processor.apply_transcription_request(
            audio=list(audios), language=language
        )
        inputs = inputs.to(self.model.device, self.model.dtype)
        longest = max(len(audio) for audio in audios) / SAMPLE_RATE
        max_new_tokens = int(max(MIN_NEW_TOKENS, longest * NEW_TOKENS_PER_SECOND))
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        generated = output[:, inputs["input_ids"].shape[1] :]
        parsed: Any = self.processor.decode(generated, return_format="parsed")
        items: list[Any] = [parsed] if isinstance(parsed, dict) else list(parsed)
        results: list[tuple[str, str | None]] = []
        for item in items:
            detected = item.get("language")
            code = language or (
                self._codes.get(str(detected).lower()) if detected else None
            )
            if detected and code is None:
                code = str(detected).lower()
            results.append((str(item.get("transcription") or "").strip(), code))
        return results


class _NemotronRecognizer:
    """Nemotron 3.5 ASR (RNN-T) through transformers' native implementation."""

    def __init__(self, torch: Any, path: str, hardware: Hardware, dtype: Any) -> None:
        transformers = _transformers()
        self._torch = torch
        self.processor = transformers.AutoProcessor.from_pretrained(path)
        model = transformers.AutoModelForRNNT.from_pretrained(path, dtype=dtype)
        self.model = model.to(hardware.device_string).eval()
        self._prompts = set(self.processor.prompt_dictionary)

    def _locale(self, language: str) -> str | None:
        if language in self._prompts:
            return language
        return next(
            (
                key
                for key in sorted(self._prompts)
                if key.lower().startswith(f"{language}-")
            ),
            None,
        )

    def supports(self, language: str) -> bool:
        return self._locale(language) is not None

    def transcribe(
        self, audios: Sequence[Any], language: str | None
    ) -> list[tuple[str, str | None]]:
        locale = self._locale(language) if language else "auto"
        inputs = self.processor(
            list(audios),
            sampling_rate=SAMPLE_RATE,
            language=locale or "auto",
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with self._torch.inference_mode():
            output = self.model.generate(**inputs, return_dict_in_generate=True)
        raw = self.processor.batch_decode(output.sequences, skip_special_tokens=False)
        texts = self.processor.batch_decode(output.sequences, skip_special_tokens=True)
        results: list[tuple[str, str | None]] = []
        for raw_text, text in zip(raw, texts):
            match = _LOCALE_TAG_RE.search(str(raw_text))
            detected = match.group(1).split("-", 1)[0].lower() if match else None
            cleaned = _LOCALE_TAG_RE.sub("", str(text)).strip()
            results.append((cleaned, language or detected))
        return results


def _custom_family(path: str) -> LocalFamily:
    config = _transformers().AutoConfig.from_pretrained(path)
    model_type = str(getattr(config, "model_type", ""))
    if model_type == "qwen3_asr":
        return "qwen3_asr"
    if model_type in {"nemotron3_5_asr", "nemotron_asr_streaming"}:
        return "nemotron_asr"
    raise ProviderError(ui_text.local_model_unsupported(path, model_type))


def _load_recognizer(
    torch: Any,
    choice: LocalModelChoice,
    hardware: Hardware,
    dtype: Any,
    report: Progress,
) -> tuple[SpeechRecognizer, str]:
    """Load the speech recognizer and return it with the revision it came from."""
    if choice.spec is not None:
        path = _model_path(choice.spec.hub, report)
        family: LocalFamily = choice.spec.family
        revision = choice.spec.hub.revision
    else:
        path = _custom_model_path(choice.model_id, report)
        family = _custom_family(path)
        revision = "local folder" if Path(choice.model_id).is_dir() else "latest"

    def build() -> SpeechRecognizer:
        if family == "qwen3_asr":
            return _QwenRecognizer(torch, path, hardware, dtype)
        return _NemotronRecognizer(torch, path, hardware, dtype)

    key = ("asr", path, hardware.device_string, str(dtype))
    return _cached(key, build), revision


def _transcribe_in_batches(
    torch: Any,
    hardware: Hardware,
    recognizer: SpeechRecognizer,
    pieces: Sequence[Any],
    indices: Sequence[int],
    language: str | None,
    batch_size: int,
    on_done: Callable[[int], None],
) -> tuple[dict[int, tuple[str, str | None]], int]:
    """Transcribe pieces in length order, halving the batch after out-of-memory errors."""
    order = sorted(indices, key=lambda index: len(pieces[index]))
    results: dict[int, tuple[str, str | None]] = {}
    position = 0
    while position < len(order):
        ids = order[position : position + batch_size]
        try:
            outputs = recognizer.transcribe([pieces[index] for index in ids], language)
        except RuntimeError as exc:
            if not _is_out_of_memory(exc):
                raise
            _free_memory(torch, hardware)
            if batch_size == 1:
                raise ProviderError(
                    ui_text.local_out_of_memory(hardware.describe())
                ) from exc
            batch_size //= 2
            continue
        results.update(zip(ids, outputs))
        position += len(ids)
        on_done(position)
    return results, batch_size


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
    torch = import_torch()
    hardware = detect_hardware()
    for note in hardware.notes:
        report(ui_text.warning(note))
    choice = resolve_local_model(
        config.local_model, hardware, source=config.local_model_source
    )
    dtype = _compute_dtype(torch, hardware)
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

    report(ui_text.local_finding_speakers(DIARIZATION_MODEL.repo_id))
    diarization_started = time.perf_counter()
    turns = find_speaker_turns(torch, audio, hardware, report)
    diarization_seconds = time.perf_counter() - diarization_started
    _free_memory(torch, hardware)
    windows = group_turns(turns)

    recognizer, revision = _load_recognizer(torch, choice, hardware, dtype, report)
    main_language = language_code(config.language)
    if main_language and not recognizer.supports(main_language):
        raise ValueError(
            ui_text.local_language_unsupported(config.language, choice.label)
        )

    recognition_started = time.perf_counter()
    pieces = [
        audio[
            max(0, int((window.start - TURN_PADDING_SECONDS) * SAMPLE_RATE)) : int(
                (window.end + TURN_PADDING_SECONDS) * SAMPLE_RATE
            )
        ]
        for window in windows
    ]
    batch_size = ACCELERATOR_BATCH_SIZE if hardware.device != "cpu" else CPU_BATCH_SIZE
    report(ui_text.local_transcribing(len(windows), choice.label))
    ticker = _Ticker(
        len(windows),
        lambda percent: report(ui_text.local_recognition_progress(percent)),
    )
    results, batch_size = _transcribe_in_batches(
        torch,
        hardware,
        recognizer,
        pieces,
        range(len(pieces)),
        None,
        batch_size,
        ticker.update,
    )
    texts = [results[index][0] for index in range(len(windows))]
    languages = [
        results[index][1] if texts[index] else None for index in range(len(windows))
    ]

    target, retry = plan_language_retry(
        languages, [window.end - window.start for window in windows], main_language
    )
    if target and retry and recognizer.supports(target):
        report(ui_text.local_language_retry(len(retry), target))
        retried, batch_size = _transcribe_in_batches(
            torch,
            hardware,
            recognizer,
            pieces,
            retry,
            target,
            batch_size,
            _silent_count,
        )
        for index, (text, _language) in retried.items():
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
        if language:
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
        "model_choice": choice.reason,
        "diarization_model": (
            DIARIZATION_MODEL.repo_id
            if config.diarization
            else ui_text.local_speech_detection_only(DIARIZATION_MODEL.repo_id)
        ),
        "device": hardware.describe(),
        "dtype": str(dtype).removeprefix("torch."),
        "batch_size": batch_size,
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


def _silent_count(_done: int) -> None:
    return None


def transcribe_local_file(audio_path: str | Path, config: ProviderConfig) -> JsonObject:
    """Library entry point: the response with run details under ``local_run``."""
    run = run_local_transcription(audio_path, config)
    response = dict(run.response)
    response[LOCAL_RUN_KEY] = run.details
    return response
