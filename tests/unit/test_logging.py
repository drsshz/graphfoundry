"""Local logging contract tests."""

# trunk-ignore-all(bandit/B101): Pytest uses assertions for test verification.

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger
from pydantic import BaseModel

from graphfoundry.config import SettingsLoadError, load_settings
from graphfoundry.observability.logging import configure_logging


class LogLevel(BaseModel):
    """Subset of the native Loguru level record used by these tests."""

    name: str


class LogContext(BaseModel):
    """Representative application context."""

    service: str
    environment: str
    component: str | None = None
    job_id: str | None = None
    event: str | None = None


class LogRecord(BaseModel):
    """Subset of the native Loguru record."""

    message: str
    level: LogLevel
    extra: LogContext


class LogEnvelope(BaseModel):
    """Subset of the native Loguru JSON envelope."""

    record: LogRecord


@pytest.fixture(autouse=True)
def isolated_logging(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Isolate settings and remove application sinks after each test."""
    for key in list(os.environ):
        if key.upper().startswith("GF_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    try:
        yield
    finally:
        logger.remove()
        logger.configure(extra={})


def test_json_default_and_context(capsys: pytest.CaptureFixture[str]) -> None:
    settings = load_settings()
    assert settings.log_format == "json"
    configure_logging(settings)
    logger.bind(component="training", job_id="job-001", event="worker_ready").info("Worker ready")
    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1
    assert captured.err == ""
    record = LogEnvelope.model_validate_json(captured.out).record
    assert record.message == "Worker ready"
    assert record.level.name == "INFO"
    assert record.extra.service == "graphfoundry"
    assert record.extra.environment == "development"
    assert record.extra.component == "training"
    assert record.extra.job_id == "job-001"
    assert record.extra.event == "worker_ready"


def test_log_level_filter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GF_LOG_LEVEL", "WARNING")
    configure_logging(load_settings())
    logger.info("Filtered event")
    logger.warning("Visible event")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    record = LogEnvelope.model_validate_json(lines[0]).record
    assert record.message == "Visible event"
    assert record.level.name == "WARNING"


def test_reconfigure_does_not_duplicate(capsys: pytest.CaptureFixture[str]) -> None:
    settings = load_settings()
    configure_logging(settings)
    configure_logging(settings)
    logger.info("One event")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert LogEnvelope.model_validate_json(lines[0]).record.message == "One event"


def test_text_override_from_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".env").write_text("GF_LOG_FORMAT=json\n", encoding="utf-8")
    monkeypatch.setenv("GF_LOG_FORMAT", "text")
    settings = load_settings()
    assert settings.log_format == "text"
    configure_logging(settings)
    logger.info("Readable event")
    output = capsys.readouterr().out
    assert "Readable event" in output
    assert not output.lstrip().startswith("{")


def test_invalid_format_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GF_LOG_FORMAT", "xml")
    with pytest.raises(SettingsLoadError):
        load_settings()


def test_exception_does_not_dump_local_values(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(load_settings())
    private_marker = "PRIVATE_LOCAL_TEST_VALUE"
    try:
        if private_marker:
            raise RuntimeError("Controlled failure")
    except RuntimeError:
        logger.exception("Operation failed")
    output = capsys.readouterr().out
    assert private_marker not in output
    assert len(output.splitlines()) == 1
    assert LogEnvelope.model_validate_json(output).record.message == "Operation failed"
