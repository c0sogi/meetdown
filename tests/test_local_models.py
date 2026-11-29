from pathlib import Path

import pytest

from meetdown import local_models
from meetdown.constants import MEETDOWN_LOCAL_MODEL_ENV
from meetdown.local_models import (
    BEST,
    FAST,
    LIGHT,
    Hardware,
    choose_auto_model,
    estimated_minutes_per_hour,
    is_downloaded,
    missing_local_dependencies,
    normalize_local_model,
    parse_nvidia_smi,
    requested_local_model,
    resolve_local_model,
)


def hardware(
    device: str, memory_gb: float | None, threads: int | None = 16
) -> Hardware:
    names = {"cuda": "NVIDIA GeForce RTX 4060", "mps": "Apple M2", "cpu": "CPU"}
    return Hardware(
        device=device,  # type: ignore[arg-type]
        name=names[device],
        memory_gb=memory_gb,
        threads=threads,
        torch_installed=True,
        device_string=device,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("best", "best"),
        (" Light ", "light"),
        ("FAST", "fast"),
        ("auto", "auto"),
        ("Qwen/Qwen3-ASR-1.7B-hf", "Qwen/Qwen3-ASR-1.7B-hf"),
    ],
)
def test_local_model_names_accept_aliases_and_hub_ids(
    value: str, expected: str
) -> None:
    assert normalize_local_model(value) == expected


def test_local_model_names_accept_a_local_folder(tmp_path: Path) -> None:
    folder = tmp_path / "my-model"
    folder.mkdir()

    assert normalize_local_model(str(folder)) == str(folder)


def test_unknown_local_model_points_to_the_models_command() -> None:
    with pytest.raises(ValueError, match="meetdown models"):
        normalize_local_model("biggest")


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
        (hardware("cuda", 16.0), BEST),
        (hardware("cuda", 5.8), BEST),
        (hardware("cuda", 4.0), LIGHT),
        (hardware("cuda", None), BEST),
        (hardware("mps", 16.0), BEST),
        (hardware("mps", 8.0), LIGHT),
        (hardware("cpu", 32.0), LIGHT),
        (hardware("cpu", 4.0), FAST),
        (hardware("cpu", None), LIGHT),
    ],
)
def test_auto_picks_a_model_for_the_hardware(
    machine: Hardware, expected: local_models.LocalModelSpec
) -> None:
    spec, reason = choose_auto_model(machine)

    assert spec == expected
    assert reason


def test_resolved_choices_explain_where_they_came_from() -> None:
    machine = hardware("cpu", 32.0)

    auto = resolve_local_model("auto", machine)
    chosen = resolve_local_model("best", machine, source="option")
    from_env = resolve_local_model("fast", machine, source="environment")
    custom = resolve_local_model("someone/qwen3-asr-ko", machine)

    assert (auto.alias, auto.model_id) == ("light", "Qwen/Qwen3-ASR-0.6B-hf")
    assert auto.reason.startswith("chosen by auto because no supported GPU")
    assert chosen.reason == "chosen with --model best"
    assert from_env.reason == f"chosen with {MEETDOWN_LOCAL_MODEL_ENV}=fast"
    assert custom.spec is None
    assert (custom.alias, custom.model_id) == (
        "someone/qwen3-asr-ko",
        "someone/qwen3-asr-ko",
    )


def test_cpu_estimates_scale_with_fewer_threads() -> None:
    assert estimated_minutes_per_hour(BEST, hardware("cpu", 32.0, threads=16)) == (
        BEST.cpu_minutes_per_hour
    )
    assert estimated_minutes_per_hour(BEST, hardware("cpu", 32.0, threads=4)) == (
        BEST.cpu_minutes_per_hour * 4
    )
    assert estimated_minutes_per_hour(BEST, hardware("cuda", 16.0)) == (
        BEST.gpu_minutes_per_hour
    )
    assert estimated_minutes_per_hour(BEST, hardware("mps", 16.0)) is None


def test_downloaded_means_every_pinned_file_is_in_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local_models, "hub_cache_dir", lambda: tmp_path)
    snapshot = (
        tmp_path / "models--Qwen--Qwen3-ASR-0.6B-hf" / "snapshots" / LIGHT.hub.revision
    )
    snapshot.mkdir(parents=True)
    for name in LIGHT.hub.files[:-1]:
        (snapshot / name).write_text("x", encoding="utf-8")

    assert not is_downloaded(LIGHT.hub)

    (snapshot / LIGHT.hub.files[-1]).write_text("x", encoding="utf-8")

    assert is_downloaded(LIGHT.hub)


def test_nvidia_smi_output_is_parsed_in_gib() -> None:
    gpus = parse_nvidia_smi("NVIDIA GeForce RTX 5070 Ti, 16303\nbroken line\n")

    assert len(gpus) == 1
    assert gpus[0][0] == "NVIDIA GeForce RTX 5070 Ti"
    assert gpus[0][1] == pytest.approx(15.92, abs=0.01)


def test_old_transformers_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_models.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(local_models, "version", lambda name: "4.57.0")

    assert missing_local_dependencies() == ["transformers>=5.24.1"]


def test_new_enough_packages_are_not_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_models.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(local_models, "version", lambda name: "5.25.0.dev0")

    assert missing_local_dependencies() == []
