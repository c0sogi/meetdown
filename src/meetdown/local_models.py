"""Local speech-model aliases, hardware detection, and the automatic model choice.

Nothing here imports torch when the module loads, so ``meetdown models``,
``meetdown defaults``, and provider resolution stay fast and keep working
before the optional ``local`` extra is installed.

The measurements come from a 29.7-minute Korean meeting compared with its
CLOVA Speech transcript, run on an RTX 5070 Ti (16 GB) and a 16-core Ryzen 9
9950X. Other machines will differ; treat the minutes as rough guides.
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
from typing import Any, Literal

from meetdown import text as ui_text
from meetdown.constants import (
    LOCAL_MODEL_AUTO,
    MEETDOWN_LOCAL_DEVICE_ENV,
    MEETDOWN_LOCAL_MODEL_ENV,
)
from meetdown.json_types import JsonObject

LocalFamily = Literal["qwen3_asr", "nemotron_asr"]
DeviceKind = Literal["cuda", "mps", "cpu"]
LocalModelSource = Literal["option", "environment", "default"]

LOCAL_EXTRA_MODULES = ("numpy", "torch", "transformers", "huggingface_hub")
MIN_TRANSFORMERS_VERSION = (5, 24, 1)
CUDA_BEST_MIN_GB = 5.5
MPS_BEST_MIN_GB = 15.0
CPU_LIGHT_MIN_GB = 6.0
REFERENCE_CPU_THREADS = 16
GIB = 1024**3


@dataclass(frozen=True)
class HubModel:
    """A pinned Hugging Face checkpoint and the files meetdown needs from it."""

    repo_id: str
    revision: str
    files: tuple[str, ...]
    download_gb: float


@dataclass(frozen=True)
class LocalModelSpec:
    alias: str
    label: str
    family: LocalFamily
    hub: HubModel
    gpu_memory_gb: float
    ram_gb: float
    gpu_minutes_per_hour: float
    cpu_minutes_per_hour: float
    meeting_difference: float
    summary: str


_QWEN_FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

DIARIZATION_MODEL = HubModel(
    repo_id="nvidia/Nemotron-3-Diarization",
    revision="52a432672732425e4c19765b9fec9b5810e6f4ba",
    files=("config.json", "model.safetensors", "processor_config.json"),
    download_gb=0.4,
)

BEST = LocalModelSpec(
    alias="best",
    label="Qwen3-ASR-1.7B",
    family="qwen3_asr",
    hub=HubModel(
        repo_id="Qwen/Qwen3-ASR-1.7B-hf",
        revision="bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
        files=_QWEN_FILES,
        download_gb=4.1,
    ),
    gpu_memory_gb=6.0,
    ram_gb=9.1,
    gpu_minutes_per_hour=1.5,
    cpu_minutes_per_hour=27.0,
    meeting_difference=0.268,
    summary="Most accurate, including mixed Korean and English.",
)
LIGHT = LocalModelSpec(
    alias="light",
    label="Qwen3-ASR-0.6B",
    family="qwen3_asr",
    hub=HubModel(
        repo_id="Qwen/Qwen3-ASR-0.6B-hf",
        revision="7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c",
        files=_QWEN_FILES,
        download_gb=1.6,
    ),
    gpu_memory_gb=3.7,
    ram_gb=4.0,
    gpu_minutes_per_hour=1.4,
    cpu_minutes_per_hour=16.0,
    meeting_difference=0.311,
    summary="Smaller and faster; may write long English passages in Korean.",
)
FAST = LocalModelSpec(
    alias="fast",
    label="Nemotron 3.5 ASR 0.6B",
    family="nemotron_asr",
    hub=HubModel(
        repo_id="nvidia/nemotron-3.5-asr-streaming-0.6b",
        revision="ea30d66debe3740a08b573244286791d423d6b3e",
        files=(
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
        download_gb=2.6,
    ),
    gpu_memory_gb=2.7,
    ram_gb=3.4,
    gpu_minutes_per_hour=0.5,
    cpu_minutes_per_hour=5.0,
    meeting_difference=0.403,
    summary="Quickest on a CPU; drafts only, it skips some speech.",
)
LOCAL_MODELS: tuple[LocalModelSpec, ...] = (BEST, LIGHT, FAST)
LOCAL_MODELS_BY_ALIAS = {spec.alias: spec for spec in LOCAL_MODELS}


@dataclass(frozen=True)
class Hardware:
    """Where local models will run.

    ``memory_gb`` is GPU memory for CUDA and system memory otherwise.
    ``torch_installed`` is False when the device was predicted without torch,
    for example by ``meetdown models`` before the local extra is installed.
    """

    device: DeviceKind
    name: str
    memory_gb: float | None
    threads: int | None
    torch_installed: bool
    device_string: str = "cpu"
    notes: tuple[str, ...] = ()

    def describe(self) -> str:
        memory = f"{self.memory_gb:.0f} GB" if self.memory_gb is not None else None
        if self.device == "cpu":
            parts = [f"{self.threads} threads" if self.threads else None, memory]
            detail = ", ".join(part for part in parts if part)
            return f"{self.name} ({detail})" if detail else self.name
        return f"{self.name} ({memory})" if memory else self.name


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
    """Accept an alias, auto, a Hugging Face model ID, or a local model folder."""
    stripped = value.strip()
    lowered = stripped.lower()
    if lowered == LOCAL_MODEL_AUTO or lowered in LOCAL_MODELS_BY_ALIAS:
        return lowered
    if "/" in stripped or "\\" in stripped or Path(stripped).is_dir():
        return stripped
    raise ValueError(ui_text.local_model_unknown(value))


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
    if hardware.device == "cuda":
        if hardware.memory_gb is None or hardware.memory_gb >= CUDA_BEST_MIN_GB:
            return BEST, ui_text.AUTO_REASON_GPU
        return LIGHT, ui_text.auto_reason_small_gpu(CUDA_BEST_MIN_GB)
    if hardware.device == "mps":
        if hardware.memory_gb is not None and hardware.memory_gb >= MPS_BEST_MIN_GB:
            return BEST, ui_text.AUTO_REASON_GPU
        return LIGHT, ui_text.AUTO_REASON_SMALL_MAC
    if hardware.memory_gb is not None and hardware.memory_gb < CPU_LIGHT_MIN_GB:
        return FAST, ui_text.AUTO_REASON_LOW_MEMORY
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
    if hardware.device == "cuda":
        return spec.gpu_minutes_per_hour
    if hardware.device == "mps":
        return None
    threads = hardware.threads or REFERENCE_CPU_THREADS
    return spec.cpu_minutes_per_hour * max(1.0, REFERENCE_CPU_THREADS / threads)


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
    if "transformers" not in missing:
        try:
            installed = _version_tuple(version("transformers"))
        except PackageNotFoundError:
            installed = ()
        if installed < MIN_TRANSFORMERS_VERSION:
            wanted = ".".join(str(part) for part in MIN_TRANSFORMERS_VERSION)
            missing.append(f"transformers>={wanted}")
    return missing


def local_dependencies_installed() -> bool:
    return not missing_local_dependencies()


def import_torch() -> Any:
    """Import torch with the environment local runs need."""
    if sys.platform == "darwin":
        # Let operators without an Apple GPU kernel fall back to the CPU.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return importlib.import_module("torch")


def hub_cache_dir() -> Path:
    """The Hugging Face hub cache, following the same variables as huggingface_hub."""
    if importlib.util.find_spec("huggingface_hub") is not None:
        constants: Any = importlib.import_module("huggingface_hub.constants")
        return Path(str(constants.HF_HUB_CACHE))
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


def is_downloaded(model: HubModel) -> bool:
    folder = snapshot_dir(model)
    return all((folder / name).is_file() for name in model.files)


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


def _cpu_hardware(
    threads: int | None, torch_installed: bool, notes: tuple[str, ...] = ()
) -> Hardware:
    return Hardware(
        device="cpu",
        name="CPU",
        memory_gb=system_memory_gb(),
        threads=threads,
        torch_installed=torch_installed,
        notes=notes,
    )


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def _predicted_hardware() -> Hardware:
    """Guess the device from the system alone, before torch is installed."""
    logical = os.cpu_count()
    override = os.getenv(MEETDOWN_LOCAL_DEVICE_ENV, "").strip().lower()
    if override == "cpu":
        return _cpu_hardware(logical, False)
    gpus = nvidia_gpus()
    if gpus:
        name, memory = gpus[0]
        return Hardware("cuda", name, memory, None, False, "cuda")
    if _is_apple_silicon():
        return Hardware(
            "mps", _apple_chip_name(), system_memory_gb(), None, False, "mps"
        )
    return _cpu_hardware(logical, False)


def detect_hardware(*, use_torch: bool = True) -> Hardware:
    """Find the device local models will run on.

    MEETDOWN_LOCAL_DEVICE (cpu, cuda, cuda:1, or mps) overrides the choice.
    """
    if not use_torch or importlib.util.find_spec("torch") is None:
        return _predicted_hardware()
    torch = import_torch()
    threads = int(torch.get_num_threads())
    override = os.getenv(MEETDOWN_LOCAL_DEVICE_ENV, "").strip().lower()
    cuda_ready = bool(torch.cuda.is_available())
    mps_ready = bool(torch.backends.mps.is_available())

    if override:
        if override == "cpu":
            return _cpu_hardware(threads, True)
        if override.startswith("cuda") and not cuda_ready:
            raise ValueError(ui_text.local_device_unavailable(override))
        if override == "mps" and not mps_ready:
            raise ValueError(ui_text.local_device_unavailable(override))
        if not (override.startswith("cuda") or override == "mps"):
            raise ValueError(ui_text.local_device_unknown(override))

    if override.startswith("cuda") or (not override and cuda_ready):
        device_string = override or "cuda"
        properties = torch.cuda.get_device_properties(torch.device(device_string))
        return Hardware(
            "cuda",
            str(properties.name),
            int(properties.total_memory) / GIB,
            threads,
            True,
            device_string,
        )
    if override == "mps" or mps_ready:
        return Hardware(
            "mps", _apple_chip_name(), system_memory_gb(), threads, True, "mps"
        )

    notes: tuple[str, ...] = ()
    gpus = nvidia_gpus()
    if gpus:
        notes = (ui_text.local_cuda_torch_missing(gpus[0][0]),)
    return _cpu_hardware(threads, True, notes)


def install_command() -> str:
    return ui_text.local_install_command()


def local_models_overview() -> JsonObject:
    """Everything ``meetdown models`` shows, as JSON-ready data."""
    missing = missing_local_dependencies()
    hardware = detect_hardware(use_torch="torch" not in missing)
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
            "revision": spec.hub.revision,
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
            "detected_with_torch": hardware.torch_installed,
            "notes": list(hardware.notes),
        },
        "local_extra_installed": not missing,
        "missing_dependencies": missing,
        "install_command": install_command(),
        "cache_dir": str(hub_cache_dir()),
    }
