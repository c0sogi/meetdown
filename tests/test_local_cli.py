import json
import re
import unicodedata
from pathlib import Path

import pytest

from meetdown import local_models
from meetdown.cli import build_defaults_report, default_cli_options, run
from meetdown.constants import (
    MEETDOWN_LOCAL_MODEL_ENV,
    MEETDOWN_PROVIDER_ENV,
    PROVIDER_ENV_NAMES,
)
from meetdown.local import LocalRun
from meetdown.local_models import Hardware
from meetdown.providers import ProviderConfig


def clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PROVIDER_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def local_extra(monkeypatch: pytest.MonkeyPatch, *, installed: bool = True) -> None:
    missing = [] if installed else ["numpy", "crispasr", "huggingface_hub"]
    monkeypatch.setattr(
        "meetdown.providers.missing_local_dependencies", lambda: list(missing)
    )


def fake_local_run(captured: dict[str, object]):
    def run_local(
        audio_path: object,
        config: ProviderConfig,
        *,
        start_seconds: float = 0.0,
        end_seconds: float | None = None,
        progress: object = None,
    ) -> LocalRun:
        captured.update(
            config=config, start=start_seconds, end=end_seconds, audio=audio_path
        )
        alias = "best" if config.local_model == "auto" else config.local_model
        return LocalRun(
            response={
                "text": "회의를 시작하겠습니다.",
                "segments": [
                    {
                        "start": 600_000,
                        "end": 602_000,
                        "text": "회의를 시작하겠습니다.",
                        "speaker": {"label": "1"},
                        "language": "ko",
                    }
                ],
            },
            details={
                "model_id": f"example/{alias}",
                "model_alias": alias,
                "model_revision": "abc123",
                "model_choice": "chosen by auto because this GPU has enough memory for it",
                "engine": "CrispASR 0.8.60+vulkan (qwen3 backend)",
                "device": "NVIDIA GeForce RTX 4060 (8 GB, Vulkan)",
                "speakers": 1,
                "processing_seconds": 12.5,
            },
        )

    return run_local


def prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, captured: dict[str, object]
) -> Path:
    clear_provider_env(monkeypatch)
    local_extra(monkeypatch)
    monkeypatch.setattr(
        "meetdown.cli.run_local_transcription", fake_local_run(captured)
    )
    monkeypatch.setattr(
        "meetdown.cli.probe_media_duration_seconds", lambda path: 1800.0
    )
    audio = tmp_path / "meeting.m4a"
    audio.write_bytes(b"fake audio")
    return audio


def test_local_run_records_the_model_and_costs_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}
    audio = prepare(tmp_path, monkeypatch, captured)
    output = tmp_path / "meeting.md"

    exit_code = run(
        [
            str(audio),
            "-o",
            str(output),
            "--provider",
            "local",
            "--model",
            "light",
            "--start",
            "10m",
            "--json",
        ]
    )

    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    config = captured["config"]
    assert isinstance(config, ProviderConfig)
    assert (config.local_model, config.local_model_source) == ("light", "option")
    assert (captured["start"], captured["end"]) == (600.0, None)
    assert summary["provider"] == "local"
    assert summary["model"] == "example/light"
    assert summary["local"]["model_alias"] == "light"
    assert summary["local"]["device"] == "NVIDIA GeForce RTX 4060 (8 GB, Vulkan)"
    assert summary["local"]["engine"] == "CrispASR 0.8.60+vulkan (qwen3 backend)"
    assert summary["estimated_cost"]["amount"] == "$0 USD"
    assert summary["media_duration_seconds"] == 1800.0

    markdown = output.read_text(encoding="utf-8")
    assert "- model: `example/light`" in markdown
    assert "- model_revision: `abc123`" in markdown
    assert "- preprocessing: `decoded locally to 16 kHz mono`" in markdown
    assert "api_key" not in markdown
    assert "--from 'meetdown[local]' meetdown" in markdown
    assert "--provider local --model light --language auto --start 10m" in markdown
    assert "--compress" not in markdown
    assert "--timeout" not in markdown


def test_typed_names_find_recordings_stored_with_decomposed_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}
    prepare(tmp_path, monkeypatch, captured)
    (tmp_path / unicodedata.normalize("NFD", "새로운 녹음 2.m4a")).write_bytes(b"memo")
    typed = tmp_path / unicodedata.normalize("NFC", "새로운 녹음 2.m4a")

    exit_code = run([str(typed), "--provider", "local", "--json"])

    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert Path(str(captured["audio"])).read_bytes() == b"memo"
    assert summary["title"] == unicodedata.normalize("NFC", "새로운 녹음 2")
    assert Path(summary["output"]).name == unicodedata.normalize(
        "NFC", "새로운 녹음 2.md"
    )


def test_local_runs_reject_chunk_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = prepare(tmp_path, monkeypatch, {})

    exit_code = run(
        [str(audio), "--provider", "local", "--chunk-duration", "10m", "--json"]
    )

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "invalid_option"
    assert "--chunk-duration" in payload["message"]


def test_missing_local_extra_has_a_stable_code_and_install_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clear_provider_env(monkeypatch)
    local_extra(monkeypatch, installed=False)
    audio = tmp_path / "meeting.m4a"
    audio.write_bytes(b"fake audio")

    exit_code = run([str(audio), "--provider", "local", "--json"])

    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["code"] == "provider_dependency_missing"
    assert "meetdown[local]" in payload["message"]


def test_local_is_used_when_installed_and_no_api_provider_is_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}
    audio = prepare(tmp_path, monkeypatch, captured)
    monkeypatch.setenv(MEETDOWN_LOCAL_MODEL_ENV, "fast")

    exit_code = run([str(audio), "-o", str(tmp_path / "out.md"), "--json"])

    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    config = captured["config"]
    assert isinstance(config, ProviderConfig)
    assert summary["provider"] == "local"
    assert summary["provider_source"] == "installed"
    assert (config.local_model, config.local_model_source) == ("fast", "environment")


def test_meetdown_provider_can_default_to_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = prepare(tmp_path, monkeypatch, {})
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv(MEETDOWN_PROVIDER_ENV, "local")

    exit_code = run([str(audio), "-o", str(tmp_path / "out.md"), "--json"])

    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["provider"], summary["provider_source"]) == ("local", "environment")


def fake_overview_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, installed: bool
) -> None:
    clear_provider_env(monkeypatch)
    machine = Hardware(
        device="vulkan",
        name="NVIDIA GeForce RTX 4060",
        memory_gb=8.0,
        threads=None,
        engine_installed=installed,
    )
    monkeypatch.setattr(local_models, "detect_hardware", lambda: machine)
    monkeypatch.setattr(
        local_models,
        "missing_local_dependencies",
        lambda: [] if installed else ["crispasr"],
    )
    monkeypatch.setattr(local_models, "hub_cache_dir", lambda: tmp_path)


def test_models_json_lists_aliases_and_the_auto_pick(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_overview_environment(tmp_path, monkeypatch, installed=True)

    exit_code = run(["models", "--json"])

    assert exit_code == 0
    overview = json.loads(capsys.readouterr().out)
    assert [model["alias"] for model in overview["models"]] == ["best", "light", "fast"]
    assert overview["auto"]["alias"] == "best"
    assert overview["default"] == "auto"
    assert (
        overview["hardware"]["description"] == "NVIDIA GeForce RTX 4060 (8 GB, Vulkan)"
    )
    assert not any(model["downloaded"] for model in overview["models"])
    assert all(model["file"].endswith(".gguf") for model in overview["models"])
    assert overview["engine"]["package"] == "crispasr"


def test_models_view_shows_the_install_command_when_the_extra_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_overview_environment(tmp_path, monkeypatch, installed=False)
    monkeypatch.setenv("COLUMNS", "200")

    exit_code = run(["models"])

    assert exit_code == 0
    output = re.sub(r"\s+", " ", capsys.readouterr().out)
    assert "best (auto)" in output
    assert 'meetdown[local]" meetdown meeting.m4a --provider local' in output
    assert "predicted; the local extra is not installed" in output
    assert "torch" not in output.lower()


def test_defaults_report_shows_the_local_model_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_provider_env(monkeypatch)
    monkeypatch.setenv(MEETDOWN_LOCAL_MODEL_ENV, "light")

    report = build_defaults_report(default_cli_options())

    assert re.search(r"local\s+light \(MEETDOWN_LOCAL_MODEL\)", report)
