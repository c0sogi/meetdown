"""Local speech-model aliases, hardware detection, and the automatic model choice.

Nothing here loads the speech engine when the module loads, so ``meetdown models``,
``meetdown defaults``, and provider resolution stay fast and keep working
before the optional ``local`` extra is installed.

The local extra runs GGUF files with CrispASR, a ggml speech engine with Vulkan,
CUDA, Metal and CPU builds, so it needs no PyTorch. The measurements come from a
29.7-minute Korean meeting compared with its CLOVA Speech transcript, run on an
RTX 5070 Ti (16 GB, Vulkan) and a 16-core Ryzen 9 9950X. Other machines will
differ; treat the minutes as rough guides.
"""

import ctypes
import importlib
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

from meetdown import text as ui_text
from meetdown.constants import (
    LOCAL_MODEL_AUTO,
    MEETDOWN_LOCAL_DEVICE_ENV,
    MEETDOWN_LOCAL_MODEL_ENV,
)
from meetdown.json_types import JsonObject

LocalFamily = Literal["qwen3_asr", "nemotron_asr"]
DeviceKind = Literal["cuda", "vulkan", "metal", "cpu"]
DeviceRequest = Literal["auto", "cpu", "gpu"]
LocalModelSource = Literal["option", "environment", "default"]

ENGINE_PACKAGE = "crispasr"
LOCAL_EXTRA_MODULES = ("numpy", ENGINE_PACKAGE, "huggingface_hub")
MIN_ENGINE_VERSION = (0, 8, 60)
GPU_BEST_MIN_GB = 5.5
METAL_BEST_MIN_GB = 12.0
REFERENCE_CPU_THREADS = 16
MAX_CPU_THREADS = 16
GIB = 1024**3
_GPU_KINDS: tuple[DeviceKind, ...] = ("cuda", "vulkan", "metal")
_DEVICE_NAMES = ("gpu", "cuda", "vulkan", "metal", "mps")

# Languages each family can be told to transcribe in (ISO 639 codes). Qwen3-ASR
# lists 30; Nemotron 3.5 ASR takes the language part of its locale prompts.
QWEN3_LANGUAGES = frozenset(
    "zh en yue ar de fr es pt id it ko ru th vi ja tr hi ms nl sv da fi pl cs fil "
    "fa el hu mk ro".split()
)
NEMOTRON_LANGUAGES = frozenset(
    "af am ar ay az bg bn cs da de el en es et fa fi fr gn gu ha haw he hi hr hu hy "
    "id ig it ja ka km kn ko ku ky ln lt lv mi ml mr ms mt nah nb ne nl nn no ny or "
    "pl pt qu ro ru rw si sk sl sm so sv sw ta te tg th to tr uk ur uz vi yo zh zu".split()
)
FAMILY_BY_BACKEND: dict[str, LocalFamily] = {
    "qwen3": "qwen3_asr",
    "nemotron": "nemotron_asr",
}
LANGUAGES_BY_FAMILY: dict[LocalFamily, frozenset[str]] = {
    "qwen3_asr": QWEN3_LANGUAGES,
    "nemotron_asr": NEMOTRON_LANGUAGES,
}


@dataclass(frozen=True)
class HubModel:
    """A pinned GGUF file on the Hugging Face Hub, checked by size and SHA-256."""

    repo_id: str
    revision: str
    filename: str
    size: int
    sha256: str

    @property
    def download_gb(self) -> float:
        return round(self.size / 1e9, 1)


@dataclass(frozen=True)
class LocalModelSpec:
    alias: str
    label: str
    family: LocalFamily
    base_model: str
    hub: HubModel
    gpu_memory_gb: float
    ram_gb: float
    gpu_minutes_per_hour: float
    cpu_minutes_per_hour: float
    meeting_difference: float
    summary: str


DIARIZATION_MODEL = HubModel(
    repo_id="nvidia/Nemotron-3-Diarization",
    revision="52a432672732425e4c19765b9fec9b5810e6f4ba",
    filename="Nemotron-3-Diarization.q8_0.gguf",
    size=107_012_128,
    sha256="08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1",
)

BEST = LocalModelSpec(
    alias="best",
    label="Qwen3-ASR-1.7B",
    family="qwen3_asr",
    base_model="Qwen/Qwen3-ASR-1.7B",
    hub=HubModel(
        repo_id="cstr/qwen3-asr-1.7b-GGUF",
        revision="4ce923c5130a538937b4e692d97f80e92414aea7",
        filename="qwen3-asr-1.7b-q8_0.gguf",
        size=2_506_723_200,
        sha256="9851ab996591a2d0cb0efb216002764b509c86bd40c95e613d7b65b8e69c8a6e",
    ),
    gpu_memory_gb=4.9,
    ram_gb=3.4,
    gpu_minutes_per_hour=1.8,
    cpu_minutes_per_hour=14.0,
    meeting_difference=0.281,
    summary="Most accurate, including mixed Korean and English.",
)
LIGHT = LocalModelSpec(
    alias="light",
    label="Qwen3-ASR-0.6B",
    family="qwen3_asr",
    base_model="Qwen/Qwen3-ASR-0.6B",
    hub=HubModel(
        repo_id="cstr/qwen3-asr-0.6b-GGUF",
        revision="9583ae4cc0f74c1d1fa0e82f85657dbf876deb30",
        filename="qwen3-asr-0.6b-q8_0.gguf",
        size=1_006_809_760,
        sha256="f547589d5ca582e093b2d3312ad9ff13b609b43d413f972c0e92b823dde70a00",
    ),
    gpu_memory_gb=3.1,
    ram_gb=2.2,
    gpu_minutes_per_hour=1.5,
    cpu_minutes_per_hour=9.1,
    meeting_difference=0.326,
    summary="Smaller and faster; may write long English passages in Korean.",
)
FAST = LocalModelSpec(
    alias="fast",
    label="Nemotron 3.5 ASR 0.6B",
    family="nemotron_asr",
    base_model="nvidia/nemotron-3.5-asr-streaming-0.6b",
    hub=HubModel(
        repo_id="cstr/nemotron-3.5-asr-streaming-0.6b-GGUF",
        revision="7b663a85f616d612dc52e07fe804c1557fd7bcf5",
        filename="nemotron-3.5-asr-streaming-0.6b-q8_0.gguf",
        size=686_164_384,
        sha256="96e4e60b9ecea9ef97d9eb5677af7fd77b1d43b2784c6a6ea98e1858bda4f05e",
    ),
    gpu_memory_gb=1.4,
    ram_gb=1.5,
    gpu_minutes_per_hour=2.0,
    cpu_minutes_per_hour=4.9,
    meeting_difference=0.37,
    summary="Quickest on a CPU; a draft that skips some speech. Needs --language.",
)
LOCAL_MODELS: tuple[LocalModelSpec, ...] = (BEST, LIGHT, FAST)
LOCAL_MODELS_BY_ALIAS = {spec.alias: spec for spec in LOCAL_MODELS}


@dataclass(frozen=True)
class Hardware:
    """Where local models will run.

    ``memory_gb`` is GPU memory for CUDA and Vulkan GPUs (None when it is not
    known) and system memory for Apple Silicon and the CPU. ``engine_installed``
    is False when the device was predicted from the system alone, for example by
    ``meetdown models`` before the local extra is installed.
    """

    device: DeviceKind
    name: str
    memory_gb: float | None
    threads: int | None
    engine_installed: bool
    gpu_index: int | None = None
    notes: tuple[str, ...] = ()

    @property
    def use_gpu(self) -> bool:
        return self.device != "cpu"

    def describe(self) -> str:
        memory = f"{self.memory_gb:.0f} GB" if self.memory_gb is not None else None
        if self.device == "cpu":
            parts = [f"{self.threads} threads" if self.threads else None, memory]
        else:
            parts = [memory, ui_text.GPU_API_NAMES[self.device]]
        detail = ", ".join(part for part in parts if part)
        return f"{self.name} ({detail})" if detail else self.name


@dataclass(frozen=True)
class LocalModelChoice:
    """The model one run uses and why it was picked."""

    requested: str
    spec: LocalModelSpec | None
    model_id: str
    reason: str

    @property
    def alias(self) -> str:
        return self.spec.alias if self.spec is not None else self.model_id

    @property
    def label(self) -> str:
        return self.spec.label if self.spec is not None else self.model_id


def normalize_local_model(value: str) -> str:
    """Accept an alias, auto, a GGUF file on this computer, or owner/repo/file.gguf."""
    stripped = value.strip()
    lowered = stripped.lower()
    if lowered == LOCAL_MODEL_AUTO or lowered in LOCAL_MODELS_BY_ALIAS:
        return lowered
    if lowered.endswith(".gguf") and (
        Path(stripped).is_file() or hub_file_reference(stripped) is not None
    ):
        return stripped
    raise ValueError(ui_text.local_model_unknown(value))


def hub_file_reference(value: str) -> tuple[str, str] | None:
    """Split owner/repo/path/file.gguf into the repository and the file in it."""
    if "\\" in value or Path(value).is_absolute():
        return None
    parts = value.strip("/").split("/")
    if len(parts) < 3 or not all(parts) or not parts[-1].lower().endswith(".gguf"):
        return None
    return "/".join(parts[:2]), "/".join(parts[2:])


def requested_local_model(model: str | None) -> tuple[str, LocalModelSource]:
    """Return the model asked for by --model, then MEETDOWN_LOCAL_MODEL, then auto."""
    if model and model.strip():
        return normalize_local_model(model), "option"
    env_value = os.getenv(MEETDOWN_LOCAL_MODEL_ENV, "").strip()
    if env_value:
        try:
            return normalize_local_model(env_value), "environment"
        except ValueError as exc:
            raise ValueError(ui_text.local_model_env_unknown(env_value)) from exc
    return LOCAL_MODEL_AUTO, "default"


def choose_auto_model(hardware: Hardware) -> tuple[LocalModelSpec, str]:
    """Pick best, light, or fast for this hardware and say why."""
    if hardware.device in ("cuda", "vulkan"):
        if hardware.memory_gb is None:
            return LIGHT, ui_text.AUTO_REASON_UNKNOWN_GPU
        if hardware.memory_gb >= GPU_BEST_MIN_GB:
            return BEST, ui_text.AUTO_REASON_GPU
        return LIGHT, ui_text.auto_reason_small_gpu(GPU_BEST_MIN_GB)
    if hardware.device == "metal":
        if hardware.memory_gb is not None and hardware.memory_gb >= METAL_BEST_MIN_GB:
            return BEST, ui_text.AUTO_REASON_GPU
        return LIGHT, ui_text.auto_reason_small_mac(METAL_BEST_MIN_GB)
    # fast is never picked: it needs --language, and light runs in about 2 GB.
    return LIGHT, ui_text.AUTO_REASON_CPU


def resolve_local_model(
    requested: str, hardware: Hardware, source: LocalModelSource = "option"
) -> LocalModelChoice:
    if requested == LOCAL_MODEL_AUTO:
        spec, why = choose_auto_model(hardware)
        return LocalModelChoice(
            requested, spec, spec.hub.repo_id, ui_text.auto_choice_reason(why)
        )
    reason = ui_text.local_model_reason(requested, source)
    spec = LOCAL_MODELS_BY_ALIAS.get(requested)
    if spec is not None:
        return LocalModelChoice(requested, spec, spec.hub.repo_id, reason)
    return LocalModelChoice(requested, None, requested, reason)


def estimated_minutes_per_hour(
    spec: LocalModelSpec, hardware: Hardware
) -> float | None:
    """Rough processing minutes per hour of audio, or None when not measured."""
    if hardware.device in ("cuda", "vulkan"):
        return spec.gpu_minutes_per_hour
    if hardware.device == "metal":
        return None
    threads = hardware.threads or REFERENCE_CPU_THREADS
    return spec.cpu_minutes_per_hour * max(1.0, REFERENCE_CPU_THREADS / threads)


def cpu_threads() -> int:
    """Threads for CPU work: about one per physical core, at most 16."""
    logical = os.cpu_count() or 4
    return max(1, min(MAX_CPU_THREADS, logical // 2 if logical > 4 else logical))


def _version_tuple(text: str) -> tuple[int, ...]:
    numbers: list[int] = []
    for part in text.split(".")[:3]:
        match = re.match(r"\d+", part)
        if match is None:
            break
        numbers.append(int(match.group()))
    return tuple(numbers)


def missing_local_dependencies() -> list[str]:
    """Return the packages the local provider still needs."""
    missing = [
        name for name in LOCAL_EXTRA_MODULES if importlib.util.find_spec(name) is None
    ]
    if ENGINE_PACKAGE not in missing:
        try:
            installed = _version_tuple(version(ENGINE_PACKAGE))
        except PackageNotFoundError:
            installed = ()
        if installed < MIN_ENGINE_VERSION:
            wanted = ".".join(str(part) for part in MIN_ENGINE_VERSION)
            missing.append(f"{ENGINE_PACKAGE}>={wanted}")
    return missing


def local_dependencies_installed() -> bool:
    return not missing_local_dependencies()


def engine_version() -> str | None:
    try:
        return version(ENGINE_PACKAGE)
    except PackageNotFoundError:
        return None


def _engine_folders() -> list[Path]:
    folders: list[Path] = []
    spec = importlib.util.find_spec(ENGINE_PACKAGE)
    if spec is not None and spec.submodule_search_locations:
        folders.extend(Path(location) for location in spec.submodule_search_locations)
    override = os.getenv("CRISPASR_LIB_PATH", "").strip()
    if override:
        folders.append(Path(override).parent)
    return folders


def engine_gpu_backends() -> tuple[DeviceKind, ...]:
    """GPU APIs the installed engine build ships, judged from its ggml libraries."""
    folders = _engine_folders()
    names: set[str] = set()
    for folder in folders:
        try:
            names.update(path.name.lower() for path in folder.iterdir())
        except OSError:
            continue
    found: list[DeviceKind] = [
        kind
        for kind in _GPU_KINDS
        if any(name.startswith((f"ggml-{kind}", f"libggml-{kind}")) for name in names)
    ]
    if folders and "metal" not in found and _is_apple_silicon():
        found.append("metal")  # the macOS build links Metal into libcrispasr itself
    return tuple(found)


def predicted_gpu_backends() -> tuple[DeviceKind, ...]:
    """The GPU API the install command for this platform brings."""
    if _is_apple_silicon():
        return ("metal",)
    if ui_text.engine_gpu_index() is not None:
        return ("vulkan",)
    return ()


def parse_device_request(value: str) -> tuple[DeviceRequest, int | None]:
    """Read MEETDOWN_LOCAL_DEVICE: cpu, gpu, or gpu:N (cuda, vulkan, metal, mps work too)."""
    lowered = value.strip().lower()
    if not lowered:
        return "auto", None
    if lowered == "cpu":
        return "cpu", None
    name, colon, index = lowered.partition(":")
    if name in _DEVICE_NAMES and (not colon or index.isdigit()):
        return "gpu", int(index) if colon else None
    raise ValueError(ui_text.local_device_unknown(value))


def hub_cache_dir() -> Path:
    """The Hugging Face hub cache, following the same variables as huggingface_hub."""
    if importlib.util.find_spec("huggingface_hub") is not None:
        constants = importlib.import_module("huggingface_hub.constants")
        return Path(str(getattr(constants, "HF_HUB_CACHE")))
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.getenv(name)
        if value:
            return Path(value).expanduser()
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    xdg_cache = os.getenv("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "huggingface" / "hub"


def snapshot_dir(model: HubModel) -> Path:
    folder = f"models--{model.repo_id.replace('/', '--')}"
    return hub_cache_dir() / folder / "snapshots" / model.revision


def model_file(model: HubModel) -> Path:
    return snapshot_dir(model) / model.filename


def is_downloaded(model: HubModel) -> bool:
    try:
        return model_file(model).stat().st_size == model.size
    except OSError:
        return False


def parse_nvidia_smi(output: str) -> list[tuple[str, float]]:
    """Parse ``nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits``."""
    gpus: list[tuple[str, float]] = []
    for line in output.splitlines():
        name, _, memory = line.rpartition(",")
        try:
            gpus.append((name.strip(), float(memory) * 1024**2 / GIB))
        except ValueError:
            continue
    return [gpu for gpu in gpus if gpu[0]]


def nvidia_gpus() -> list[tuple[str, float]]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(completed.stdout) if completed.returncode == 0 else []


def system_memory_gb() -> float | None:
    if sys.platform == "win32":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys) / GIB
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB
    except (AttributeError, OSError, ValueError):
        return None


def _apple_chip_name() -> str:
    try:
        completed = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "Apple Silicon"
    return completed.stdout.strip() or "Apple Silicon"


def _cpu_hardware(installed: bool, notes: tuple[str, ...] = ()) -> Hardware:
    return Hardware(
        device="cpu",
        name="CPU",
        memory_gb=system_memory_gb(),
        threads=cpu_threads(),
        engine_installed=installed,
        notes=notes,
    )


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def detect_hardware() -> Hardware:
    """Find the device local models will run on, without loading the engine.

    MEETDOWN_LOCAL_DEVICE (cpu, gpu, or gpu:N) overrides the choice. Before the
    local extra is installed, the GPU API is the one its install command brings.
    """
    installed = importlib.util.find_spec(ENGINE_PACKAGE) is not None
    backends = engine_gpu_backends() if installed else predicted_gpu_backends()
    override = os.getenv(MEETDOWN_LOCAL_DEVICE_ENV, "")
    request, index = parse_device_request(override)
    if request == "cpu":
        return _cpu_hardware(installed)

    if "metal" in backends and _is_apple_silicon():
        return Hardware(
            "metal", _apple_chip_name(), system_memory_gb(), cpu_threads(), installed
        )
    gpus = nvidia_gpus()
    usable = [kind for kind in backends if kind in ("cuda", "vulkan")]
    if not usable:
        if request == "gpu":
            raise ValueError(ui_text.local_device_unavailable(override.strip()))
        notes = (ui_text.local_gpu_build_missing(gpus[0][0]),) if gpus else ()
        return _cpu_hardware(installed, notes)

    device: DeviceKind = "cuda" if "cuda" in usable and gpus else "vulkan"
    if gpus and (index is None or index < len(gpus)):
        name, memory = gpus[index or 0]
        return Hardware(device, name, memory, cpu_threads(), installed, index)
    if device == "cuda":
        # CUDA numbers the same NVIDIA GPUs nvidia-smi lists, so this one is absent.
        raise ValueError(
            ui_text.local_gpu_index_unavailable(override.strip(), len(gpus))
        )
    # Vulkan also numbers other GPUs (an integrated one, say), so the index may
    # be real; just do not borrow another GPU's name and memory for it.
    notes = (
        (ui_text.local_gpu_index_unlisted(index),) if gpus and index is not None else ()
    )
    return Hardware(
        device, ui_text.UNKNOWN_GPU_NAME, None, cpu_threads(), installed, index, notes
    )


def install_command() -> str:
    return ui_text.local_install_command()


def local_models_overview() -> JsonObject:
    """Everything ``meetdown models`` shows, as JSON-ready data."""
    missing = missing_local_dependencies()
    hardware = detect_hardware()
    auto_spec, auto_reason = choose_auto_model(hardware)
    try:
        default, default_source = requested_local_model(None)
        default_error = None
    except ValueError as exc:
        default, default_source, default_error = LOCAL_MODEL_AUTO, "default", str(exc)

    def model_row(spec: LocalModelSpec) -> JsonObject:
        minutes = estimated_minutes_per_hour(spec, hardware)
        return {
            "alias": spec.alias,
            "label": spec.label,
            "model_id": spec.hub.repo_id,
            "file": spec.hub.filename,
            "revision": spec.hub.revision,
            "base_model": spec.base_model,
            "download_gb": spec.hub.download_gb,
            "gpu_memory_gb": spec.gpu_memory_gb,
            "ram_gb": spec.ram_gb,
            "minutes_per_audio_hour_here": (
                round(minutes, 1) if minutes is not None else None
            ),
            "meeting_difference_vs_clova": spec.meeting_difference,
            "downloaded": is_downloaded(spec.hub),
            "summary": spec.summary,
        }

    return {
        "models": [model_row(spec) for spec in LOCAL_MODELS],
        "diarization_model": {
            "model_id": DIARIZATION_MODEL.repo_id,
            "file": DIARIZATION_MODEL.filename,
            "revision": DIARIZATION_MODEL.revision,
            "download_gb": DIARIZATION_MODEL.download_gb,
            "downloaded": is_downloaded(DIARIZATION_MODEL),
        },
        "default": default,
        "default_source": default_source,
        "default_error": default_error,
        "auto": {"alias": auto_spec.alias, "reason": auto_reason},
        "hardware": {
            "device": hardware.device,
            "name": hardware.name,
            "description": hardware.describe(),
            "memory_gb": (
                round(hardware.memory_gb, 1) if hardware.memory_gb is not None else None
            ),
            "detected_with_engine": hardware.engine_installed,
            "notes": list(hardware.notes),
        },
        "engine": {
            "package": ENGINE_PACKAGE,
            "version": engine_version(),
            "gpu_backends": list(
                engine_gpu_backends()
                if hardware.engine_installed
                else predicted_gpu_backends()
            ),
        },
        "local_extra_installed": not missing,
        "missing_dependencies": missing,
        "install_command": install_command(),
        "cache_dir": str(hub_cache_dir()),
    }
