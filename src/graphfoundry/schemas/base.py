"""Reusable typed boundary contract policy."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class VersionedContract(BaseModel):
    """Base for version-1 structured contracts, not bulk data or tensors."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        validate_default=True,
        revalidate_instances="always",
        hide_input_in_errors=True,
    )

    schema_version: Literal["1"]
