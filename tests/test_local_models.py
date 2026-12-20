from collections.abc import Callable
from pathlib import Path

import pytest

from meetdown import local_models
from meetdown.constants import MEETDOWN_LOCAL_DEVICE_ENV, MEETDOWN_LOCAL_MODEL_ENV
from meetdown.local_models import (
    BEST,
    FAST,
    LIGHT,
    Hardware,
    HubModel,
    choose_auto_model,
    detect_hardware,
    engine_gpu_backends,
    estimated_minutes_per_hour,
    hub_file_reference,
    is_downloaded,
    missing_local_dependencies,
    normalize_local_model,
    parse_device_request,
    parse_nvidia_smi,
    requested_local_model,
    resolve_local_model,
)


def hardware(
    device: str, memory_gb: float | None, threads: int | None = 16
) -> Hardware:
    names = {
        "cuda": "NVIDIA GeForce RTX 4060",
        "vulkan": "NVIDIA GeForce RTX 4060",
        "metal": "Apple M2",
        "cpu": "CPU",
    }
    return Hardware(
        device=device,  # type: ignore[arg-type]
        name=names[device],
        memory_gb=memory_gb,
        threads=threads,
        engine_installed=True,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("best", "best"),
        (" Light ", "light"),
        ("FAST", "fast"),
        ("auto", "auto"),
        (
            "cstr/qwen3-asr-1.7b-GGUF/qwen3-asr-1.7b-q4_k.gguf",
            "cstr/qwen3-asr-1.7b-GGUF/qwen3-asr-1.7b-q4_k.gguf",
        ),
    ],
)
def test_local_model_names_accept_aliases_and_hub_files(
    value: str, expected: str
) -> None:
    assert normalize_local_model(value) == expected


def test_local_model_names_accept_a_gguf_file(tmp_path: Path) -> None:
    model = tmp_path / "my-model.gguf"
    model.write_bytes(b"GGUF")

    assert normalize_local_model(str(model)) == str(model)


@pytest.mark.parametrize(
    "value", ["biggest", "Qwen/Qwen3-ASR-1.7B-hf", "cstr/qwen3-asr-1.7b-GGUF"]
)
def test_unknown_local_model_points_to_the_models_command(value: str) -> None:
    with pytest.raises(ValueError, match="meetdown models"):
        normalize_local_model(value)


def test_a_folder_is_not_a_model(tmp_path: Path) -> None:
    folder = tmp_path / "checkpoint.gguf"
    folder.mkdir()

    with pytest.raises(ValueError, match="GGUF"):
        normalize_local_model(str(folder))


def test_hub_file_references_split_the_repository_from_the_file() -> None:
    assert hub_file_reference("owner/repo/sub/model.gguf") == (
        "owner/repo",
        "sub/model.gguf",
    )
    assert hub_file_reference("owner/repo") is None
    assert hub_file_reference("owner/repo/model.bin") is None
    assert hub_file_reference(r"C:\models\model.gguf") is None


def test_option_wins_over_the_environment_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MEETDOWN_LOCAL_MODEL_ENV, "fast")

    assert requested_local_model("light") == ("light", "option")
    assert requested_local_model(None) == ("fast", "environment")


def test_auto_is_the_default_without_option_or_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(MEETDOWN_LOCAL_MODEL_ENV, raising=False)

    assert requested_local_model(None) == ("auto", "default")


def test_invalid_environment_default_names_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MEETDOWN_LOCAL_MODEL_ENV, "huge")

    with pytest.raises(ValueError, match=MEETDOWN_LOCAL_MODEL_ENV):
        requested_local_model(None)


@pytest.mark.parametrize(
    ("machine", "expected"),
    [
        (hardware("vulkan", 16.0), BEST),
        (hardware("vulkan", 5.8), BEST),
        (hardware("vulkan", 4.0), LIGHT),
        (hardware("vulkan", None), LIGHT),
        (hardware("cuda", 8.0), BEST),
        (hardware("metal", 16.0), BEST),
        (hardware("metal", 8.0), LIGHT),
        (hardware("cpu", 32.0), LIGHT),
        (hardware("cpu", 3.0), LIGHT),
        (hardware("cpu", None), LIGHT),
    ],
)
def test_auto_picks_a_model_for_the_hardware(
    machine: Hardware, expected: local_models.LocalModelSpec
) -> None:
    spec, reason = choose_auto_model(machine)

    assert spec == expected
    assert spec != FAST
    assert reason


def test_resolved_choices_explain_where_they_came_from() -> None:
    machine = hardware("cpu", 32.0)

    auto = resolve_local_model("auto", machine)
    chosen = resolve_local_model("best", machine, source="option")
    from_env = resolve_local_model("fast", machine, source="environment")
    custom = resolve_local_model("someone/qwen3-asr-ko-GGUF/model.gguf", machine)

    assert (auto.alias, auto.model_id) == ("light", "cstr/qwen3-asr-0.6b-GGUF")
    assert auto.reason.startswith("chosen by auto because no supported GPU")
    assert chosen.reason == "chosen with --model best"
    assert from_env.reason == f"chosen with {MEETDOWN_LOCAL_MODEL_ENV}=fast"
    assert custom.spec is None
    assert (custom.alias, custom.model_id) == (
        "someone/qwen3-asr-ko-GGUF/model.gguf",
        "someone/qwen3-asr-ko-GGUF/model.gguf",
    )


def test_cpu_estimates_scale_with_fewer_threads() -> None:
    assert estimated_minutes_per_hour(BEST, hardware("cpu", 32.0, threads=16)) == (
        BEST.cpu_minutes_per_hour
    )
    assert estimated_minutes_per_hour(BEST, hardware("cpu", 32.0, threads=4)) == (
        BEST.cpu_minutes_per_hour * 4
    )
    assert estimated_minutes_per_hour(BEST, hardware("vulkan", 16.0)) == (
        BEST.gpu_minutes_per_hour
    )
    assert estimated_minutes_per_hour(BEST, hardware("metal", 16.0)) is None


def test_downloaded_means_the_pinned_file_has_its_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_models, "hub_cache_dir", lambda: tmp_path)
    model = HubModel("someone/model-GGUF", "abc123", "model.gguf", size=4, sha256="x")
    snapshot = tmp_path / "models--someone--model-GGUF" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)

    assert not is_downloaded(model)

    (snapshot / "model.gguf").write_bytes(b"GGU")
    assert not is_downloaded(model)

    (snapshot / "model.gguf").write_bytes(b"GGUF")
    assert is_downloaded(model)


def test_pinned_models_are_gguf_files_with_hashes() -> None:
    for model in (BEST.hub, LIGHT.hub, FAST.hub, local_models.DIARIZATION_MODEL):
        assert model.filename.endswith(".gguf")
        assert len(model.revision) == 40
        assert len(model.sha256) == 64
        assert model.size > 50_000_000


def test_nvidia_smi_output_is_parsed_in_gib() -> None:
    gpus = parse_nvidia_smi("NVIDIA GeForce RTX 5070 Ti, 16303\nbroken line\n")

    assert len(gpus) == 1
    assert gpus[0][0] == "NVIDIA GeForce RTX 5070 Ti"
    assert gpus[0][1] == pytest.approx(15.92, abs=0.01)


def found(_name: str) -> object:
    return object()


def engine_at(installed: str) -> Callable[[str], str]:
    return lambda _name: installed


def test_old_engine_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_models.importlib.util, "find_spec", found)
    monkeypatch.setattr(local_models, "version", engine_at("0.8.59"))

    assert missing_local_dependencies() == ["crispasr>=0.8.60"]


def test_gpu_builds_of_the_engine_are_new_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(local_models.importlib.util, "find_spec", found)
    monkeypatch.setattr(local_models, "version", engine_at("0.8.60+vulkan"))

    assert missing_local_dependencies() == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", ("auto", None)),
        ("CPU", ("cpu", None)),
        ("gpu", ("gpu", None)),
        ("gpu:1", ("gpu", 1)),
        ("cuda:1", ("gpu", 1)),
        ("vulkan", ("gpu", None)),
        ("mps", ("gpu", None)),
    ],
)
def test_device_requests_accept_gpu_names_and_indexes(
    value: str, expected: tuple[str, int | None]
) -> None:
    assert parse_device_request(value) == expected


@pytest.mark.parametrize("value", ["tpu", "gpu:x", "cuda:"])
def test_unknown_device_requests_name_the_variable(value: str) -> None:
    with pytest.raises(ValueError, match=MEETDOWN_LOCAL_DEVICE_ENV):
        parse_device_request(value)


def test_gpu_backends_come_from_the_engine_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("crispasr.dll", "ggml-base.dll", "ggml-vulkan.dll", "ggml-cpu.dll"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(local_models, "_engine_folders", lambda: [tmp_path])
    monkeypatch.setattr(local_models, "_is_apple_silicon", lambda: False)

    assert engine_gpu_backends() == ("vulkan",)

    (tmp_path / "libggml-cuda.so").write_bytes(b"")
    assert engine_gpu_backends() == ("cuda", "vulkan")


def machine_with(
    monkeypatch: pytest.MonkeyPatch,
    *,
    backends: tuple[str, ...],
    gpus: list[tuple[str, float]],
    device: str = "",
) -> Hardware:
    monkeypatch.setattr(local_models.importlib.util, "find_spec", found)
    monkeypatch.setattr(local_models, "engine_gpu_backends", lambda: backends)
    monkeypatch.setattr(local_models, "nvidia_gpus", lambda: gpus)
    monkeypatch.setattr(local_models, "_is_apple_silicon", lambda: False)
    monkeypatch.setenv(MEETDOWN_LOCAL_DEVICE_ENV, device)
    return detect_hardware()


def test_a_vulkan_build_uses_the_nvidia_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = machine_with(
        monkeypatch, backends=("vulkan",), gpus=[("NVIDIA GeForce RTX 5070 Ti", 15.9)]
    )

    assert (machine.device, machine.name, machine.memory_gb) == (
        "vulkan",
        "NVIDIA GeForce RTX 5070 Ti",
        15.9,
    )
    assert machine.describe() == "NVIDIA GeForce RTX 5070 Ti (16 GB, Vulkan)"
    assert machine.use_gpu


def test_a_cpu_build_with_an_nvidia_gpu_says_how_to_get_the_gpu_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    machine = machine_with(
        monkeypatch, backends=(), gpus=[("NVIDIA GeForce RTX 4060", 8.0)]
    )

    assert machine.device == "cpu"
    assert "GPU build" in machine.notes[0]


def test_the_device_variable_can_force_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = machine_with(
        monkeypatch,
        backends=("vulkan",),
        gpus=[("NVIDIA GeForce RTX 4060", 8.0)],
        device="cpu",
    )

    assert machine.device == "cpu"
    assert not machine.use_gpu


def test_asking_for_a_gpu_without_a_gpu_build_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="no GPU support"):
        machine_with(monkeypatch, backends=(), gpus=[], device="gpu")


def test_a_vulkan_index_past_the_nvidia_gpus_does_not_borrow_their_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Vulkan also counts an integrated GPU, so gpu:1 may be real on a one-NVIDIA PC.
    machine = machine_with(
        monkeypatch,
        backends=("vulkan",),
        gpus=[("NVIDIA GeForce RTX 5070 Ti", 15.9)],
        device="gpu:1",
    )

    assert (machine.name, machine.memory_gb, machine.gpu_index) == ("GPU", None, 1)
    assert "gpu:1" in machine.notes[0]
    assert choose_auto_model(machine)[0] == LIGHT


def test_a_cuda_index_past_the_nvidia_gpus_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="nvidia-smi lists 1 NVIDIA GPU"):
        machine_with(
            monkeypatch,
            backends=("cuda", "vulkan"),
            gpus=[("NVIDIA GeForce RTX 5070 Ti", 15.9)],
            device="gpu:2",
        )


def test_a_listed_gpu_index_uses_that_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = machine_with(
        monkeypatch,
        backends=("cuda", "vulkan"),
        gpus=[("NVIDIA GeForce RTX 4060", 8.0), ("NVIDIA GeForce RTX 5070 Ti", 15.9)],
        device="gpu:1",
    )

    assert (machine.device, machine.name, machine.gpu_index) == (
        "cuda",
        "NVIDIA GeForce RTX 5070 Ti",
        1,
    )


def test_an_unknown_vulkan_gpu_keeps_its_index(monkeypatch: pytest.MonkeyPatch) -> None:
    machine = machine_with(monkeypatch, backends=("vulkan",), gpus=[], device="gpu:1")

    assert (machine.device, machine.memory_gb, machine.gpu_index) == ("vulkan", None, 1)
    assert choose_auto_model(machine)[0] == LIGHT
