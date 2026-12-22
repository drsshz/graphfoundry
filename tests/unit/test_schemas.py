"""Representative contract tests for TC-NFR-SCHEMA-001."""

# trunk-ignore-all(bandit/B101): Pytest uses assertions for test verification.

import pytest
from pydantic import Field, ValidationError

from graphfoundry.schemas import VersionedContract


class SampleContract(VersionedContract):
    """Test-only representative structured payload."""

    task_count: int = Field(gt=0)


def test_valid_contract() -> None:
    contract = SampleContract.model_validate({"schema_version": "1", "task_count": 4})
    assert contract.task_count == 4
    assert contract.model_dump() == {"schema_version": "1", "task_count": 4}
    assert SampleContract.model_validate_json(contract.model_dump_json()) == contract


@pytest.mark.parametrize(
    "payload",
    [
        {"schema_version": "1", "task_count": "4"},
        {"schema_version": "1", "task_count": True},
        {"schema_version": "1", "task_count": 0},
        {"schema_version": "2", "task_count": 4},
        {"schema_version": 1, "task_count": 4},
        {"schema_version": "1", "task_count": 4, "unexpected": 1},
        {"task_count": 4},
        {"schema_version": "1"},
    ],
)
def test_invalid_contract_rejected(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SampleContract.model_validate(payload)


def test_json_schema_is_exportable() -> None:
    schema = SampleContract.model_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"schema_version", "task_count"}


def test_contract_is_immutable() -> None:
    contract = SampleContract.model_validate({"schema_version": "1", "task_count": 4})
    with pytest.raises(ValidationError, match="frozen_instance"):
        contract.__setattr__("task_count", 5)


def test_contract_revalidates_existing_instances() -> None:
    invalid = SampleContract.model_construct(schema_version="1", task_count="4")
    with pytest.raises(ValidationError):
        SampleContract.model_validate(invalid)
