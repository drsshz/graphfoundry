"""Small read-only Cypher retrieval operations for the GraphRAG foundation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from neo4j import Driver, RoutingControl

from graphfoundry.config import load_settings
from graphfoundry.graph.ingestion import RECOMMENDATIONS_QUERY, create_driver

PAPER_EXISTS_QUERY = """
MATCH (paper:Paper {id: $paper_id})
RETURN count(paper) > 0 AS exists
"""


def recommend_shared_reference_papers(
    driver: Driver, paper_id: str, limit: int = 3
) -> list[dict[str, Any]]:
    """Return up to three titled papers sharing the most captured references."""
    if not paper_id.strip():
        raise ValueError("paper_id must not be empty.")
    if not 1 <= limit <= 3:
        raise ValueError("limit must be between 1 and 3.")
    records, _, _ = driver.execute_query(
        RECOMMENDATIONS_QUERY,
        paper_id=paper_id,
        limit=limit,
        routing_=RoutingControl.READ,
    )
    return [record.data() for record in records]


def paper_exists(driver: Driver, paper_id: str) -> bool:
    """Check a paper identifier without accepting or executing user Cypher."""
    if not paper_id.strip():
        raise ValueError("paper_id must not be empty.")
    records, _, _ = driver.execute_query(
        PAPER_EXISTS_QUERY,
        paper_id=paper_id,
        routing_=RoutingControl.READ,
    )
    return bool(records and records[0]["exists"])


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-id", required=True)
    parser.add_argument("--limit", type=int, default=3)
    options = parser.parse_args(arguments)
    settings = load_settings().neo4j
    driver = create_driver(settings)
    try:
        recommendations = recommend_shared_reference_papers(driver, options.paper_id, options.limit)
        print(json.dumps(recommendations, ensure_ascii=False, sort_keys=True))
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
