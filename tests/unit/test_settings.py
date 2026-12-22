"""Configuration foundation tests for TC-FR-INFRA-004."""

# trunk-ignore-all(bandit/B101): Pytest uses assertions for test verification.

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from graphfoundry.config import SettingsLoadError, load_settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent a developer's real environment or dotenv file affecting tests."""
    for key in list(os.environ):
        if key.upper().startswith("GF_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)


def test_defaults() -> None:
    settings = load_settings()
    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.ray.address == "auto"
    assert settings.ray.readiness_timeout_seconds == 60
    assert settings.ray.poll_interval_seconds == 1.0


def test_dotenv_loading(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "GF_ENVIRONMENT=test\nGF_RAY__READINESS_TIMEOUT_SECONDS=90\n",
        encoding="utf-8",
    )
    settings = load_settings()
    assert settings.environment == "test"
    assert settings.ray.readiness_timeout_seconds == 90
    assert settings.ray.poll_interval_seconds == 1.0


def test_environment_overrides_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "GF_LOG_LEVEL=WARNING\nGF_RAY__READINESS_TIMEOUT_SECONDS=90\n"
        "GF_RAY__POLL_INTERVAL_SECONDS=2.5\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GF_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("GF_RAY__READINESS_TIMEOUT_SECONDS", "120")
    settings = load_settings()
    assert settings.log_level == "DEBUG"
    assert settings.ray.readiness_timeout_seconds == 120
    assert settings.ray.poll_interval_seconds == 2.5


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("GF_ENVIRONMENT", "unknown"),
        ("GF_LOG_LEVEL", "unknown"),
        ("GF_RAY__ADDRESS", "   "),
        ("GF_RAY__READINESS_TIMEOUT_SECONDS", "0"),
        ("GF_RAY__READINESS_TIMEOUT_SECONDS", "not-an-integer"),
        ("GF_RAY__POLL_INTERVAL_SECONDS", "0"),
        ("GF_RAY__POLL_INTERVAL_SECONDS", "nan"),
        ("GF_RAY__POLL_INTERVAL_SECONDS", "60"),
        ("GF_RAY", "not-json"),
    ],
)
def test_invalid_settings_rejected(monkeypatch: pytest.MonkeyPatch, key: str, value: str) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(SettingsLoadError, match="Invalid GraphFoundry configuration"):
        load_settings()


def test_unknown_dotenv_key_rejected(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("GF_UNKNOWN=1\n", encoding="utf-8")
    with pytest.raises(SettingsLoadError):
        load_settings()


def test_unrelated_process_variable_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNRELATED_SETTING", "value")
    assert load_settings().environment == "development"


def test_settings_are_immutable() -> None:
    settings = load_settings()
    with pytest.raises(ValidationError, match="frozen_instance"):
        settings.__setattr__("log_level", "DEBUG")
    with pytest.raises(ValidationError, match="frozen_instance"):
        settings.ray.__setattr__("address", "other")


def test_startup_error_does_not_display_input(monkeypatch: pytest.MonkeyPatch) -> None:
    marker = "PRIVATE_TEST_VALUE_NOT_FOR_LOGS"
    monkeypatch.setenv("GF_RAY__READINESS_TIMEOUT_SECONDS", marker)
    with pytest.raises(SettingsLoadError) as caught:
        load_settings()
    assert marker not in str(caught.value)
    assert caught.value.__suppress_context__


def test_unknown_nested_key_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GF_RAY__UNKNOWN", "1")
    with pytest.raises(SettingsLoadError):
        load_settings()


def test_example_matches_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    example = Path(__file__).resolve().parents[2] / ".env.example"
    monkeypatch.chdir(tmp_path)
    defaults = load_settings()
    (tmp_path / ".env").write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
    assert load_settings() == defaults
