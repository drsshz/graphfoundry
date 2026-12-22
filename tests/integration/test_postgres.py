"""PostgreSQL connection, CRUD, and container-recreation persistence acceptance."""

# trunk-ignore-all(bandit/B101): Pytest assertions verify database behavior.

from __future__ import annotations

import os

import pytest
from sqlalchemy import create_engine, text

from graphfoundry.config import load_settings

pytestmark = [pytest.mark.integration, pytest.mark.postgres]


def test_postgres_crud_and_restart_persistence() -> None:
    settings = load_settings().postgresql
    engine = create_engine(str(settings.dsn), connect_args={"connect_timeout": 5})
    phase = os.environ["GF_POSTGRES_TEST_PHASE"]
    record_id = os.environ["GF_POSTGRES_TEST_ID"]

    try:
        with engine.begin() as connection:
            if phase == "seed":
                connection.execute(text("DROP TABLE IF EXISTS gf_acceptance_records"))
                connection.execute(
                    text(
                        "CREATE TABLE gf_acceptance_records "
                        "(id text PRIMARY KEY, value text NOT NULL)"
                    )
                )
                connection.execute(
                    text("INSERT INTO gf_acceptance_records (id, value) VALUES (:id, :value)"),
                    {"id": record_id, "value": "before-update"},
                )
                assert (
                    connection.scalar(
                        text("SELECT value FROM gf_acceptance_records WHERE id = :id"),
                        {"id": record_id},
                    )
                    == "before-update"
                )
                connection.execute(
                    text("UPDATE gf_acceptance_records SET value = :value WHERE id = :id"),
                    {"id": record_id, "value": "persisted"},
                )
                assert (
                    connection.scalar(
                        text("SELECT value FROM gf_acceptance_records WHERE id = :id"),
                        {"id": record_id},
                    )
                    == "persisted"
                )
                return

            if phase != "verify":
                pytest.fail("GF_POSTGRES_TEST_PHASE must be seed or verify.")

            assert (
                connection.scalar(
                    text("SELECT value FROM gf_acceptance_records WHERE id = :id"),
                    {"id": record_id},
                )
                == "persisted"
            )
            result = connection.execute(
                text("DELETE FROM gf_acceptance_records WHERE id = :id"),
                {"id": record_id},
            )
            assert result.rowcount == 1
            connection.execute(text("DROP TABLE gf_acceptance_records"))
    finally:
        engine.dispose()
