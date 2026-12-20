import platform
import sys
from collections.abc import Iterable

from meetdown.constants import (
    AUTO_DETECT_API_KEY_ENV_NAMES,
    CLOVA_SPEECH_INVOKE_URL_ENV,
    CLOVA_SPEECH_SECRET_KEY_ENV,
    CRISPASR_VULKAN_INDEX,
    GEMINI_API_KEY_ENV,
    GOOGLE_API_KEY_ENV,
    LANGUAGE_AUTO,
    MEETDOWN_LOCAL_DEVICE_ENV,
    MEETDOWN_LOCAL_MODEL_ENV,
    MEETDOWN_PROVIDER_ENV,
    NOTION_PARENT_PAGE_ID_ENV,
    NOTION_TOKEN_ENV,
    OPENAI_API_KEY_ENV,
)

HELP_DESCRIPTION = """\
Turn a meeting recording into a Markdown transcript.

meetdown can use CLOVA Speech, OpenAI, Gemini, or open models on this computer
(--provider local). When --provider is omitted, it uses MEETDOWN_PROVIDER, or the
only provider with configured credentials, or local models when the local extra
is installed and no API provider is configured.
Common inputs include m4a, mp3, wav, flac, and mp4 files.
meetdown extracts audio and prepares a provider-friendly upload copy before transcription,
and splits long recordings automatically when they exceed a provider's request limit.
"""

ARG_AUDIO_PATH_HELP = (
    "Local audio or video file to transcribe, such as m4a, mp3, wav, flac, or mp4."
)
ARG_PROVIDER_GROUP = "provider and credentials"
ARG_PROVIDER_HELP = (
    f"Speech provider to use; local runs open models on this computer. Defaults to "
    f"{MEETDOWN_PROVIDER_ENV}, then to the only provider with configured credentials."
)
ARG_API_KEY_HELP = "Generic provider API key. Uses provider-specific environment variables when omitted."
ARG_API_URL_HELP = (
    "Provider API URL. For CLOVA, use the CLOVA Speech Invoke URL; "
    "/recognizer/upload is optional."
)
ARG_MODEL_HELP = (
    "Model to use. For --provider local: best, light, fast, auto (default), or a "
    "Hugging Face model ID; run 'meetdown models' to compare. OpenAI and Gemini take "
    "their own model names; CLOVA does not take --model."
)
ARG_OUTPUT_GROUP = "output"
ARG_OUTPUT_HELP = "Markdown output path."
ARG_TITLE_HELP = "Markdown document title."
ARG_FROM_JSON_HELP = (
    "Convert an existing normalized provider JSON response instead of calling the API."
)
ARG_SAVE_JSON_HELP = "Save the normalized transcription JSON to this path."
ARG_JSON_HELP = (
    "Print a machine-readable JSON summary to stdout. Progress messages go to stderr."
)
ARG_MEDIA_GROUP = "media selection and upload size"
ARG_CHUNK_DURATION_HELP = (
    "Split media before upload. Accepts seconds or s/m/h suffixes, "
    "such as 600, 10m, or 1h. When omitted, media longer than the provider's "
    "request limit is split automatically."
)
ARG_NO_AUTO_CHUNK_HELP = (
    "Do not split long media automatically or retry in chunks after a provider "
    "limit error."
)
ARG_CHUNK_FORMAT_HELP = "Exact temporary upload format. Overrides --compress."
ARG_COMPRESS_HELP = "Upload compression preset."
ARG_START_HELP = (
    "Only transcribe media after this time. Accepts 600, 10m, 01:23, or 01:02:03."
)
ARG_END_HELP = (
    "Stop transcription at this source-media time. Accepts 600, 10m, 01:23, "
    "or 01:02:03."
)
ARG_RECOGNITION_GROUP = "recognition"
ARG_LANGUAGE_HELP = "Recognition language."
ARG_WORD_ALIGNMENT_HELP = "Request word-level alignment when the provider supports it."
ARG_NO_DIARIZATION_HELP = "Disable speaker diarization when the provider supports it."
ARG_NOTION_GROUP = "notion"
ARG_NOTION_HELP = "Upload the saved Markdown file to Notion after transcription."
ARG_NOTION_PARENT_PAGE_ID_HELP = (
    f"Target Notion parent page ID. Uses {NOTION_PARENT_PAGE_ID_ENV} when omitted."
)
ARG_NOTION_TITLE_HELP = "Notion page title. Uses the Markdown title when omitted."
ARG_NOTION_DUPLICATE_STRATEGY_HELP = "How notionit handles same-title pages."
ARG_ADVANCED_GROUP = "advanced"
ARG_TIMEOUT_HELP = "HTTP timeout in seconds for provider upload."
ARG_VERSION_HELP = "Show version and exit."
TRANSCRIBE_COMMAND_HELP = "Transcribe audio or normalized provider JSON to Markdown."
QUICKSTART_COMMAND_HELP = "Show focused examples for common meetdown workflows."
DEFAULTS_COMMAND_HELP = "Show current provider, media, output, and Notion defaults."
MODELS_COMMAND_HELP = (
    "Compare local speech models and show which one auto picks on this computer."
)
ARG_MODELS_JSON_HELP = "Print the comparison as JSON."
MODELS_TITLE = "Local models"
MODELS_SUMMARY = (
    "Transcribe on this computer with --provider local; audio never leaves it. "
    "Each model downloads once from Hugging Face. Times are rough and include "
    "speaker detection."
)
HELP_EPILOG_SHORT = "Run 'meetdown quickstart' for examples or 'meetdown defaults' for current settings."
QUICKSTART_TITLE = "Quickstart"
QUICKSTART_SUMMARY = (
    "Pick the provider row that matches your credentials, then adjust output and media "
    "options as needed."
)

MARKDOWN_METADATA_HEADING = "## Metadata"
MARKDOWN_SOURCE_FILE_LABEL = "Source file"
MARKDOWN_CREATED_AT_LABEL = "Created at"
MARKDOWN_LANGUAGE_LABEL = "Recognition language"
MARKDOWN_CONFIDENCE_LABEL = "Overall confidence"
MARKDOWN_QUALITY_LABEL = "Quality check"
MARKDOWN_PROCESSING_HEADING = "## Processing options"
MARKDOWN_REPLAY_COMMAND_LABEL = "Replay command:"
MARKDOWN_PLACEHOLDER_NOTE = (
    "`<...>` placeholder values must be replaced before running this command."
)
MARKDOWN_FULL_TEXT_HEADING = "## Full text"
MARKDOWN_NO_FULL_TEXT = "_No full text._"
MARKDOWN_TRANSCRIPT_HEADING = "## Transcript"
MARKDOWN_NO_SEGMENTS = "_No transcript segments._"
MARKDOWN_NO_CONTENT = "_No content._"

OPTION_NOT_CONFIGURED = "not configured"
OPTION_NOT_SET = "not set"
OPTION_TRUE = "true"
OPTION_FALSE = "false"
OPTION_AVAILABLE = "available"
OPTION_NOT_INSTALLED = "not installed"
PROCESSING_NOT_USED = "not used"
PROCESSING_NOT_CHUNKED = "not chunked"
PROCESSING_START_OF_FILE = "start of file"
PROCESSING_END_OF_FILE = "end of file"
PROCESSING_CONFIGURED = "configured"
PROCESSING_PROVIDER_DEFAULT = "provider default"
PREPROCESSING_SOURCE_FILE = "source file"
PREPROCESSING_CHUNKED = "chunked"
PREPROCESSING_SELECTED_RANGE = "selected range"
PREPROCESSING_COMPRESSED_UPLOAD = "compressed upload"
PREPROCESSING_LOCAL_DECODE = "decoded locally to 16 kHz mono"


def comma_list(values: Iterable[str]) -> str:
    return ", ".join(values)


def provider_must_be_supported() -> str:
    return "provider must be one of: clova, openai, gemini, local"


def provider_is_ambiguous(configured: Iterable[str]) -> str:
    return (
        "provider is ambiguous because multiple provider API keys are configured: "
        f"{comma_list(configured)}. Pass --provider explicitly or set "
        f"{MEETDOWN_PROVIDER_ENV}."
    )


def default_provider_must_be_supported(value: str) -> str:
    return (
        f"{MEETDOWN_PROVIDER_ENV} must be one of: clova, openai, gemini, local "
        f"(got {value!r})"
    )


def provider_generic_key_is_ambiguous() -> str:
    return (
        "provider could not be inferred from a generic API key alone. "
        "Pass --provider or set exactly one provider-specific API key environment variable."
    )


def provider_could_not_be_inferred() -> str:
    return (
        f"provider could not be inferred. Pass --provider, set {MEETDOWN_PROVIDER_ENV}, "
        f"or set exactly one of {comma_list(AUTO_DETECT_API_KEY_ENV_NAMES)}. "
        "To transcribe on this computer without an API key, run "
        f"'{local_install_command()} <audio> --provider local'."
    )


def clova_model_not_supported() -> str:
    return "--model is not supported for clova"


def clova_language_must_be_supported(supported: str) -> str:
    return f"--language for clova must be one of: {supported}"


def clova_missing_api_url() -> str:
    return f"--api-url or {CLOVA_SPEECH_INVOKE_URL_ENV} is required for clova"


def clova_missing_api_key() -> str:
    return f"--api-key or {CLOVA_SPEECH_SECRET_KEY_ENV} is required for clova"


def openai_missing_api_key() -> str:
    return f"--api-key or {OPENAI_API_KEY_ENV} is required for openai"


def gemini_missing_api_key() -> str:
    return (
        f"--api-key, {GEMINI_API_KEY_ENV}, or {GOOGLE_API_KEY_ENV} "
        "is required for gemini"
    )


def missing_provider_config(provider: str) -> str:
    return f"{provider} provider is missing API URL or API key"


def missing_api_key(provider: str) -> str:
    return f"{provider} provider is missing API key"


def unsupported_provider(provider: str) -> str:
    return f"unsupported provider: {provider}"


def audio_file_not_found(path: object) -> str:
    return f"audio file not found: {path}"


FROM_JSON_MUST_CONTAIN_OBJECT = "--from-json must contain a JSON object"
AUDIO_PATH_REQUIRED = "audio_path is required unless --from-json is used"
INVOKE_URL_MUST_NOT_BE_EMPTY = "invoke_url must not be empty"


def transcribing_chunk(index: int, total: int, name: str, size_kib: float) -> str:
    return f"Transcribing chunk {index}/{total}: {name} ({size_kib:.1f} KiB)"


def transcribing_selected_range(name: str, size_kib: float) -> str:
    return f"Transcribing selected range: {name} ({size_kib:.1f} KiB)"


def transcribing_compressed_upload(name: str, size_kib: float) -> str:
    return f"Transcribing compressed upload: {name} ({size_kib:.1f} KiB)"


def wrote_file(path: object) -> str:
    return f"Wrote {path}"


def estimated_api_cost(amount: str, basis: str) -> str:
    return f"Estimated API cost: {amount} ({basis})"


def warning(message: str) -> str:
    return f"Warning: {message}"


def auto_chunk_reason(
    provider: str,
    limit_seconds: float,
    threshold_seconds: float,
    duration_seconds: float,
) -> str:
    return (
        f"{provider} accepts about {limit_seconds:.0f} s per request, meetdown splits "
        f"media over {threshold_seconds:.0f} s to stay clear of that limit, and the "
        f"media is {duration_seconds:.0f} s"
    )


def auto_chunking(chunk_label: str, reason: str) -> str:
    return f"Splitting media into {chunk_label} chunks because {reason}."


LIMIT_RETRY_REASON = "the provider rejected the whole file as too long or too large"


def retrying_with_chunks(chunk_label: str) -> str:
    return f"Retrying in {chunk_label} chunks because {LIMIT_RETRY_REASON}."


def processing_chunking(source: str, reason: str | None) -> str:
    return f"{source} ({reason})" if reason else source


SPEAKER_LABELS_RESET_PER_CHUNK = (
    "speaker labels restart in each chunk, so the same label in different chunks "
    "may belong to different people"
)
NO_TIMESTAMPED_SEGMENTS = (
    "the provider returned no timestamped segments; only full text is available"
)


def quality_detail_repetition(count: int) -> str:
    return f"repetition {count}"


def quality_detail_speech_rate(count: int) -> str:
    return f"implausible speech rate {count}"


def quality_detail_language(count: int) -> str:
    return f"Latin-script segments {count}"


def quality_summary(status: str, suspect_share: float, details: Iterable[str]) -> str:
    detail_list = list(details)
    if status == "ok":
        return status
    suffix = f"; {comma_list(detail_list)}" if detail_list else ""
    return f"{status}: {suspect_share:.0%} suspect{suffix}"


def quality_warning(summary: str) -> str:
    return (
        f"possible transcription hallucination ({summary}). Do not rely on names, "
        "dates, numbers, or decisions in flagged parts without checking the audio"
    )


def latin_script_warning(ratio: float) -> str:
    return (
        f"{ratio:.0%} of the letters are Latin script in a Korean transcript; Korean "
        "speech may have been transcribed as English"
    )


QUALITY_RECOMMENDATIONS = (
    "Re-transcribe with another provider, or with --no-diarization, and compare.",
    "Re-transcribe key ranges with --start and --end to confirm names, dates, "
    "and numbers.",
)


DEFAULTS_TITLE = "Current defaults"
DEFAULTS_RUNTIME_SECTION = "Runtime"
DEFAULTS_OUTPUT_SECTION = "Output"
DEFAULTS_MEDIA_SECTION = "Media"
DEFAULTS_MODELS_SECTION = "Models"
DEFAULTS_CREDENTIALS_SECTION = "Credentials"
DEFAULTS_NOTION_SECTION = "Notion"
DEFAULTS_PROVIDER_AUTO = "auto-detect"
DEFAULTS_NOT_INFERRED = "not inferred"
DEFAULTS_OUTPUT_PATH = "<audio>.md, or <from-json>.md when --from-json is used"
DEFAULTS_TITLE_VALUE = "input file stem"
DEFAULTS_CHUNK_FORMAT_VALUE = "derived from --compress unless --chunk-format is set"
DEFAULTS_PROVIDER_LABEL = "Provider"
DEFAULTS_CURRENT_PROVIDER_LABEL = "Detected now"
DEFAULTS_LANGUAGE_LABEL = "Language"
DEFAULTS_OUTPUT_LABEL = "Markdown path"
DEFAULTS_TITLE_LABEL = "Title"
DEFAULTS_COMPRESS_LABEL = "Compression"
DEFAULTS_CHUNK_FORMAT_LABEL = "Chunk format"
DEFAULTS_UPLOAD_FORMAT_LABEL = "Upload format"
DEFAULTS_CHUNK_DURATION_LABEL = "Chunk duration"
DEFAULTS_START_LABEL = "Start"
DEFAULTS_END_LABEL = "End"
DEFAULTS_WORD_ALIGNMENT_LABEL = "Word alignment"
DEFAULTS_DIARIZATION_LABEL = "Diarization"
DEFAULTS_TIMEOUT_SECONDS_LABEL = "Timeout"
DEFAULTS_WITHOUT_DIARIZATION_LABEL = "without diarization"
DEFAULTS_API_URL_LABEL = "API URL"
DEFAULTS_API_KEY_LABEL = "API key"
DEFAULTS_NOTION_UPLOAD_LABEL = "Upload"
DEFAULTS_NOTION_LIBRARY_LABEL = "Library"
DEFAULTS_NOTION_TOKEN_LABEL = "Token"
DEFAULTS_NOTION_PARENT_PAGE_LABEL = "Parent page"
DEFAULTS_NOTION_TITLE_LABEL = "Page title"
DEFAULTS_NOTION_DUPLICATE_STRATEGY_LABEL = "Duplicate strategy"
DEFAULTS_NOTION_TITLE_VALUE = "Markdown title"
DEFAULTS_SUMMARY = (
    "These values come from meetdown's current constants and your process environment."
)


def defaults_section(title: str) -> str:
    return f"{title}:"


def defaults_provider_setting(provider: str, setting: str) -> str:
    return f"{provider} {setting}"


def defaults_provider_inference_error(_error: object) -> str:
    return DEFAULTS_NOT_INFERRED


def defaults_provider_from_environment(value: str) -> str:
    return f"{value} ({MEETDOWN_PROVIDER_ENV})"


def notion_extra_missing() -> str:
    return (
        "Notion upload requires the optional notion extra. Install with "
        "'uv pip install \"meetdown[notion]\"' or run with "
        "'uvx \"meetdown[notion]\"'."
    )


def notion_missing_token() -> str:
    return f"Notion upload requires {NOTION_TOKEN_ENV}."


def notion_missing_parent_page() -> str:
    return (
        "Notion upload requires --notion-parent-page-id or "
        f"{NOTION_PARENT_PAGE_ID_ENV}."
    )


def notion_duplicate_strategy_unsupported(value: str) -> str:
    return f"unsupported Notion duplicate strategy: {value}"


def notion_upload_failed(error: object) -> str:
    return f"Notion upload failed: {error}"


def notion_upload_completed(url: str | None = None, status: str | None = None) -> str:
    if url:
        return f"Uploaded Markdown to Notion: {url}"
    if status:
        return f"Notion upload {status}."
    return "Uploaded Markdown to Notion."


TIME_FORMAT_HELP = "time must look like 600, 10m, 01:23, or 01:02:03"
TIME_FORMAT_WITH_SECONDS_SUFFIX_HELP = (
    "time must look like 600, 600s, 10m, 01:23, or 01:02:03"
)
TIME_MUST_NOT_BE_NEGATIVE = "time must not be negative"
START_TIME_MUST_NOT_BE_NEGATIVE = "start time must not be negative"
END_TIME_MUST_BE_AFTER_START = "end time must be greater than start time"
TIME_FIELDS_MUST_BE_UNDER_60 = "minute and second fields must be less than 60"
DURATION_MUST_BE_POSITIVE = "duration must be greater than zero"
MEDIA_DURATION_MUST_BE_POSITIVE = "media duration must be greater than zero"
FFMPEG_DURATION_UNREADABLE = "ffmpeg could not read media duration"
FFPROBE_DURATION_UNREADABLE = "ffprobe could not read media duration"
FFMPEG_NO_CHUNKS = "ffmpeg did not create any chunks"
UNKNOWN_FFMPEG_ERROR = "unknown ffmpeg error"
MERGED_CHUNKED_TRANSCRIPTION = "Merged chunked transcription"


def chunk_format_must_be_supported(supported: str) -> str:
    return f"chunk format must be one of: {supported}"


def ffmpeg_required() -> str:
    return (
        "ffmpeg is required for media extraction. Install ffmpeg or install "
        "meetdown with the imageio-ffmpeg dependency."
    )


def ffmpeg_failed_to_start(action: str, error: object) -> str:
    return f"ffmpeg failed to start for {action}: {error}"


def ffmpeg_failed(action: str, stderr: str) -> str:
    return f"ffmpeg failed to {action}: {stderr}"


def provider_http_failed(provider: str, status_code: int, body: str) -> str:
    return f"{provider} transcription failed with HTTP {status_code}: {body}"


def clova_http_failed(status_code: int, body: str) -> str:
    return f"CLOVA Speech request failed with HTTP {status_code}: {body}"


def provider_returned_non_json(provider: str, body: str) -> str:
    return f"{provider} returned non-JSON response: {body}"


def clova_returned_non_json(body: str) -> str:
    return f"CLOVA Speech returned non-JSON response: {body}"


def provider_returned_non_object(provider: str) -> str:
    return f"{provider} returned a JSON value that is not an object"


CLOVA_RETURNED_NON_OBJECT = "CLOVA Speech returned a JSON value that is not an object"
GEMINI_INLINE_LIMIT_EXCEEDED = (
    "Gemini inline audio requests are limited to about 20 MB. "
    "Use --chunk-duration or --compress smallest."
)
GEMINI_TRANSCRIPT_NOT_OBJECT = "Gemini transcript was not a JSON object"


GEMINI_DIARIZATION_INSTRUCTION = (
    "Include speaker labels when you can identify speaker changes."
)
GEMINI_NO_DIARIZATION_INSTRUCTION = "Do not invent speaker labels."
GEMINI_AUTO_LANGUAGE_INSTRUCTION = (
    "Detect the spoken language or languages automatically."
)


def gemini_transcription_prompt(language: str, diarization: bool) -> str:
    speaker_instruction = (
        GEMINI_DIARIZATION_INSTRUCTION
        if diarization
        else GEMINI_NO_DIARIZATION_INSTRUCTION
    )
    language_instruction = (
        GEMINI_AUTO_LANGUAGE_INSTRUCTION
        if language.strip().lower() == LANGUAGE_AUTO
        else f"The expected language is {language}."
    )
    return (
        "Transcribe this meeting audio. Return only JSON with this shape: "
        '{"text":"full transcript","segments":[{"start":0,"end":0,'
        '"text":"segment transcript","speaker":{"label":"1"}}]}. '
        "Use seconds for start and end. "
        f"{language_instruction} {speaker_instruction}"
    )


def engine_gpu_index() -> str | None:
    """CrispASR's Vulkan package index where it has builds for this platform.

    Windows x64 and Linux x86_64 get the Vulkan build from it; macOS gets the
    Metal build and other platforms the CPU build from PyPI.
    """
    machine = platform.machine().lower()
    if sys.platform in ("win32", "linux") and machine in ("amd64", "x86_64"):
        return CRISPASR_VULKAN_INDEX
    return None


def local_install_command() -> str:
    """The uvx prefix that installs the local extra with a GPU build of the engine."""
    index = engine_gpu_index()
    option = f"--index {index} " if index else ""
    return f'uvx {option}--from "meetdown[local]" meetdown'


def local_extra_missing(missing: Iterable[str]) -> str:
    return (
        "--provider local needs the optional local extra "
        f"(missing: {comma_list(missing)}). Run '{local_install_command()} ...' or "
        "install with 'uv pip install \"meetdown[local]\"'."
    )


def local_model_unknown(value: str) -> str:
    return (
        f"unknown local model {value!r}. Use best, light, fast, auto, a GGUF file "
        "on this computer, or a GGUF file on Hugging Face written as "
        "owner/repo/file.gguf. Run 'meetdown models' to compare them."
    )


def local_model_env_unknown(value: str) -> str:
    return (
        f"{MEETDOWN_LOCAL_MODEL_ENV} must be best, light, fast, auto, a GGUF file, "
        f"or owner/repo/file.gguf (got {value!r})"
    )


def local_model_reason(requested: str, source: str) -> str:
    if source == "environment":
        return f"chosen with {MEETDOWN_LOCAL_MODEL_ENV}={requested}"
    return f"chosen with --model {requested}"


def auto_choice_reason(why: str) -> str:
    return f"chosen by auto because {why}"


AUTO_REASON_GPU = "this GPU has enough memory for it"
AUTO_REASON_UNKNOWN_GPU = (
    "the GPU's memory could not be read; try --model best on a GPU with 6 GB or more"
)
AUTO_REASON_CPU = (
    "no supported GPU was found; --model best is more accurate but about 1.5 times "
    "as slow"
)
GPU_API_NAMES = {"cuda": "CUDA", "vulkan": "Vulkan", "metal": "Metal"}
UNKNOWN_GPU_NAME = "GPU"


def auto_reason_small_gpu(minimum_gb: float) -> str:
    return f"this GPU has less than {minimum_gb:g} GB of memory"


def auto_reason_small_mac(minimum_gb: float) -> str:
    return f"this Mac has less than {minimum_gb:g} GB of memory"


def local_gpu_index_unavailable(device: str, count: int) -> str:
    plural = "" if count == 1 else "s"
    return (
        f"{MEETDOWN_LOCAL_DEVICE_ENV}={device}, but nvidia-smi lists {count} NVIDIA "
        f"GPU{plural} (gpu:0 to gpu:{count - 1})."
    )


def local_gpu_index_unlisted(index: int) -> str:
    return (
        f"gpu:{index} is not an NVIDIA GPU that nvidia-smi lists, so its memory is "
        f"unknown. The Vulkan engine uses its device {index}."
    )


def local_device_unavailable(device: str) -> str:
    return (
        f"{MEETDOWN_LOCAL_DEVICE_ENV}={device}, but the installed speech engine has "
        f"no GPU support. Run meetdown with '{local_install_command()} ...' to get "
        "its GPU build, or set the variable to cpu."
    )


def local_device_unknown(device: str) -> str:
    return f"{MEETDOWN_LOCAL_DEVICE_ENV} must be cpu, gpu, or gpu:N (got {device!r})"


def local_gpu_build_missing(gpu_name: str) -> str:
    return (
        f"found {gpu_name}, but the installed speech engine has no GPU support, so "
        "local models run on the CPU, which is much slower. Run meetdown with "
        f"'{local_install_command()} ...' to get its GPU build."
    )


def local_model_selected(alias: str, label: str, hardware: str, reason: str) -> str:
    return f"Local model: {alias} ({label}) on {hardware}, {reason}."


def minutes_text(minutes: float) -> str:
    if minutes < 1:
        return "under a minute"
    return f"about {minutes:.0f} min"


def local_estimate(audio_minutes: float, minutes: float) -> str:
    return (
        f"The selected audio is {audio_minutes:.0f} min long; expect "
        f"{minutes_text(minutes)} of processing on this hardware."
    )


def local_downloading(repo_id: str, size_gb: float) -> str:
    return (
        f"Downloading {repo_id} ({size_gb:.1f} GB) to the Hugging Face cache. "
        "This happens once per model."
    )


def local_downloading_custom(model_id: str) -> str:
    return (
        f"Checking {model_id} in the Hugging Face cache and downloading it if missing."
    )


def local_download_mismatch(filename: str, repo_id: str) -> str:
    return (
        f"the downloaded {filename} from {repo_id} is not the pinned file (size or "
        "SHA-256 differ), so it was removed. Run meetdown again to download it again."
    )


def local_download_failed(repo_id: str, error: object) -> str:
    return (
        f"could not download {repo_id}: {error}. Check the network connection; once "
        "a model is downloaded, local runs work offline."
    )


def local_finding_speakers(repo_id: str) -> str:
    return f"Finding speakers with {repo_id}..."


def local_transcribing(windows: int, label: str) -> str:
    return f"Transcribing {windows} speech windows with {label}..."


def local_recognition_progress(percent: int) -> str:
    return f"Transcribing: {percent}%"


def local_language_retry(count: int, language: str) -> str:
    return (
        f"Transcribing {_count(count, 'window')} again as {language!r}; detected as "
        "another language."
    )


def local_finished(seconds: float, segments: int, speakers: int | None) -> str:
    minutes, rest = divmod(int(round(seconds)), 60)
    took = f"{minutes} min {rest} s" if minutes else f"{rest} s"
    found = f", {_count(speakers, 'speaker')}" if speakers is not None else ""
    return f"Local transcription took {took}: {_count(segments, 'segment')}{found}."


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


LOCAL_FILE_REVISION = "local file"


def local_engine_label(version: str | None, backend: str) -> str:
    return f"CrispASR {version or 'unknown version'} ({backend} backend)"


def local_speech_detection_only(repo_id: str) -> str:
    return f"{repo_id} (speech detection only)"


def local_model_unsupported(path: str, backend: str) -> str:
    return (
        f"{path} is not a supported local speech model (CrispASR backend "
        f"{backend!r}). Use a Qwen3-ASR or Nemotron 3.5 ASR GGUF made for CrispASR."
    )


def local_engine_failed(action: str, hardware: str, detail: str) -> str:
    tail = f" Engine output: {detail}" if detail else ""
    return (
        f"the local speech engine could not {action} on {hardware}. Try --model light "
        f"or --model fast, or set {MEETDOWN_LOCAL_DEVICE_ENV}=cpu.{tail}"
    )


def local_language_required(label: str) -> str:
    return (
        f"{label} needs the meeting's language: give --language (for example "
        "--language ko-KR), or use --model light or --model best, which detect it"
    )


def local_language_unsupported(language: str, label: str) -> str:
    return f"--language {language} is not supported by {label}; use auto or another language"


LOCAL_NO_AUDIO = "ffmpeg decoded no audio samples from the selected range"
LOCAL_CHUNKING_NOT_SUPPORTED = (
    "--chunk-duration is not used with --provider local; local runs read the whole "
    "recording because there is no request limit"
)


DEFAULTS_LOCAL_MODEL_AUTO = "auto (best or light for this computer)"
DEFAULTS_LOCAL_EXTRA_LABEL = "local extra"
MODELS_NOT_MEASURED = "not measured yet"
MODELS_PREDICTED_SUFFIX = " (predicted; the local extra is not installed)"
MODELS_DIFFERENCE_NOTE = (
    "vs CLOVA: character difference from a CLOVA Speech transcript of a 30-minute "
    "Korean meeting; lower is closer. CLOVA itself is not error-free."
)


def models_diarization_row(model_id: str, size_gb: float, downloaded: bool) -> str:
    state = "downloaded" if downloaded else "downloads on first run"
    return f"{model_id} ({size_gb:.1f} GB, used by every model; {state})"


def models_extra_missing(missing: Iterable[str]) -> str:
    return f"not installed (missing: {comma_list(missing)})"
