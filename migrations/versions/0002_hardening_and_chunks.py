"""Harden sessions and persist document chunks for reliable index rebuilds."""

import sqlalchemy as sa
from alembic import op

revision = "0002_hardening_and_chunks"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def _add_columns(table: str, *columns: sa.Column) -> None:
    """Add columns portably.

    SQLite cannot ALTER TABLE ADD COLUMN with a non-constant default, so use
    Alembic's batch mode there. MySQL supports the direct path.
    """
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table(table) as batch:
            for column in columns:
                batch.add_column(column)
    else:
        for column in columns:
            op.add_column(table, column)


def _drop_columns(table: str, *names: str) -> None:
    if op.get_bind().dialect.name == "sqlite":
        with op.batch_alter_table(table) as batch:
            for name in names:
                batch.drop_column(name)
    else:
        for name in names:
            op.drop_column(table, name)


def upgrade() -> None:
    # User/session hardening
    _add_columns(
        "users",
        sa.Column("token_version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
    )
    op.create_index("ix_users_role", "users", ["role"])
    op.create_index("ix_users_is_active", "users", ["is_active"])
    op.create_index("ix_users_created_at", "users", ["created_at"])

    _add_columns(
        "refresh_sessions",
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.Column("user_agent", sa.String(length=255), nullable=True),
        sa.Column("client_ip", sa.String(length=64), nullable=True),
    )

    # Document metadata and durable chunk storage
    _add_columns(
        "documents",
        sa.Column("mime_type", sa.String(length=150), nullable=True),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
    )
    op.create_index("ix_documents_status", "documents", ["status"])
    op.create_index("ix_documents_created_at", "documents", ["created_at"])

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "document_id",
            sa.Integer(),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("section", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.UniqueConstraint(
            "document_id", "chunk_index", name="uq_document_chunk_index"
        ),
    )
    op.create_index(
        "ix_document_chunks_document_id", "document_chunks", ["document_id"]
    )

    # Query history enrichment
    _add_columns(
        "query_history",
        sa.Column(
            "usage_estimated", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
        sa.Column("citations_json", sa.Text(), nullable=True),
    )
    op.execute(
        "UPDATE query_history SET citations_json = '[]' WHERE citations_json IS NULL"
    )
    op.create_index("ix_query_history_provider", "query_history", ["provider"])
    op.create_index("ix_query_history_created_at", "query_history", ["created_at"])

    _add_columns("audit_logs", sa.Column("details", sa.Text(), nullable=True))
    op.create_index("ix_audit_logs_created_at", "audit_logs", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_audit_logs_created_at", table_name="audit_logs")
    _drop_columns("audit_logs", "details")

    op.drop_index("ix_query_history_created_at", table_name="query_history")
    op.drop_index("ix_query_history_provider", table_name="query_history")
    _drop_columns("query_history", "citations_json", "usage_estimated")

    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")
    op.drop_table("document_chunks")
    op.drop_index("ix_documents_created_at", table_name="documents")
    op.drop_index("ix_documents_status", table_name="documents")
    _drop_columns("documents", "updated_at", "error_message", "size_bytes", "mime_type")

    _drop_columns("refresh_sessions", "client_ip", "user_agent", "created_at")

    op.drop_index("ix_users_created_at", table_name="users")
    op.drop_index("ix_users_is_active", table_name="users")
    op.drop_index("ix_users_role", table_name="users")
    _drop_columns("users", "updated_at", "last_login_at", "token_version")
