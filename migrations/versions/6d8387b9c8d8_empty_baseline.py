"""empty baseline

Revision ID: 6d8387b9c8d8
Revises:
Create Date: 2026-12-15 11:31:28.885825

"""

from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "6d8387b9c8d8"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    pass


def downgrade() -> None:
    """Downgrade schema."""
    pass
