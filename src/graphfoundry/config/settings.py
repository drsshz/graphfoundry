"""Typed startup configuration for GraphFoundry."""

from typing import Literal, Self

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    PostgresDsn,
    SecretStr,
    ValidationError,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError


class SettingsLoadError(RuntimeError):
    """A sanitized startup configuration failure."""


class RaySettings(BaseModel):
    """Ray connection and readiness settings; consumed in Phase 01."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
        str_strip_whitespace=True,
    )

    address: str = Field(default="auto", min_length=1)
    readiness_timeout_seconds: int = Field(default=60, gt=0)
    poll_interval_seconds: float = Field(default=1.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_readiness_window(self) -> Self:
        if self.poll_interval_seconds >= self.readiness_timeout_seconds:
            msg = "Polling interval must be smaller than the readiness timeout."
            raise ValueError(msg)
        return self


class ObjectStorageSettings(BaseModel):
    """S3-compatible endpoint settings consumed by data workloads."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
    )

    endpoint_url: AnyHttpUrl = Field(default=AnyHttpUrl("http://object-storage:8333"))
    region: str = Field(default="us-east-1", min_length=1)
    force_virtual_addressing: bool = False


class PostgreSQLSettings(BaseModel):
    """Local PostgreSQL connection settings."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
    )

    dsn: PostgresDsn = Field(
        default=PostgresDsn("postgresql+psycopg://graphfoundry@postgres:5432/graphfoundry")
    )


class Neo4jSettings(BaseModel):
    """Private Neo4j connection settings for graph ingestion and retrieval."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
    )

    uri: str = Field(default="bolt://neo4j:7687", min_length=1)
    username: str = Field(default="neo4j", min_length=1)
    password: SecretStr | None = None
    database: str = Field(default="neo4j", min_length=1)
    batch_size: int = Field(default=1_000, gt=0, le=10_000)
    retry_window_seconds: float = Field(default=30.0, gt=0, le=120, allow_inf_nan=False)


class ModelSettings(BaseModel):
    """Pinned local inference model and bounded CPU generation settings."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
    )

    model_id: str = Field(default="HuggingFaceTB/SmolLM2-360M-Instruct", min_length=1)
    revision: str = Field(default="a10cc1512eabd3dde888204e902eca88bddb4951", min_length=40)
    model_path: str | None = "/opt/models/smollm2-360m-instruct"
    torch_threads: int = Field(default=2, gt=0, le=2)
    max_prompt_tokens: int = Field(default=1_024, gt=0, le=2_048)
    max_new_tokens: int = Field(default=128, gt=0, le=128)
    serve_replicas: int = Field(default=1, ge=1, le=2)


class Settings(BaseSettings):
    """Immutable application settings loaded explicitly at startup."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="GF_",
        env_nested_delimiter="__",
        extra="forbid",
        frozen=True,
        validate_default=True,
        hide_input_in_errors=True,
    )

    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"
    ray: RaySettings = Field(default_factory=RaySettings)
    object_storage: ObjectStorageSettings = Field(default_factory=lambda: ObjectStorageSettings())
    postgresql: PostgreSQLSettings = Field(default_factory=lambda: PostgreSQLSettings())
    neo4j: Neo4jSettings = Field(default_factory=lambda: Neo4jSettings())
    model: ModelSettings = Field(default_factory=lambda: ModelSettings())
    openalex_api_key: SecretStr | None = None


def load_settings() -> Settings:
    """Load settings without exposing raw validation inputs in startup errors."""
    try:
        return Settings()
    except (ValidationError, SettingsError):
        # Do not log the original exception, its inputs, or arbitrary dotenv keys.
        msg = "Invalid GraphFoundry configuration. Check GF_ environment variables and .env."
        raise SettingsLoadError(msg) from None
