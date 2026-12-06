from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)
MIGRATION_LOCK_ID = 7_429_186_004
MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class ConversationNotFoundError(LookupError):
    pass


class ConversationStore:
    def __init__(self, database_url: str):
        if not database_url.strip():
            raise ValueError("CONVERSATION_DATABASE_URL is required")
        self.database_url = database_url
        self.pool: AsyncConnectionPool | None = None

    async def open(self) -> None:
        self.pool = AsyncConnectionPool(
            self.database_url,
            min_size=1,
            max_size=10,
            open=False,
            kwargs={"row_factory": dict_row},
        )
        try:
            await self.pool.open(wait=True)
            await self.apply_migrations()
        except Exception:
            await self.pool.close()
            self.pool = None
            raise

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    async def check_ready(self) -> None:
        async with self._pool().connection() as connection:
            await connection.execute("SELECT 1")

    async def apply_migrations(self) -> None:
        pool = self._pool()
        migrations = sorted(MIGRATIONS_DIR.glob("[0-9]*.sql"))
        async with pool.connection() as connection:
            async with connection.transaction():
                await connection.execute(
                    "SELECT pg_advisory_xact_lock(%s)", (MIGRATION_LOCK_ID,)
                )
                await connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS app_schema_migrations (
                        version TEXT PRIMARY KEY,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                for migration in migrations:
                    version = migration.stem
                    result = await connection.execute(
                        "SELECT version FROM app_schema_migrations WHERE version=%s",
                        (version,),
                    )
                    if await result.fetchone() is not None:
                        continue
                    sql = migration.read_text(encoding="utf-8")
                    for statement in sql.split(";"):
                        if statement.strip():
                            await connection.execute(statement)
                    await connection.execute(
                        "INSERT INTO app_schema_migrations (version) VALUES (%s)",
                        (version,),
                    )
                    logger.info(
                        "Conversation database migration applied",
                        extra={"migration": version},
                    )

    async def create_conversation(
        self, document_id: int | None = None
    ) -> dict[str, Any]:
        conversation_id = uuid.uuid4()
        async with self._pool().connection() as connection:
            result = await connection.execute(
                """
                INSERT INTO conversations (id, document_id)
                VALUES (%s, %s)
                RETURNING id, document_id, created_at, updated_at
                """,
                (conversation_id, document_id),
            )
            row = await result.fetchone()
        return row

    async def get_conversation(
        self, conversation_id: uuid.UUID, message_limit: int = 200
    ) -> dict[str, Any] | None:
        async with self._pool().connection() as connection:
            result = await connection.execute(
                """
                SELECT id, document_id, created_at, updated_at
                FROM conversations WHERE id=%s
                """,
                (conversation_id,),
            )
            conversation = await result.fetchone()
            if conversation is None:
                return None
            result = await connection.execute(
                """
                SELECT id, role, content, document_id, citations, created_at
                FROM conversation_messages
                WHERE conversation_id=%s
                ORDER BY id DESC
                LIMIT %s
                """,
                (conversation_id, message_limit),
            )
            messages = list(reversed(await result.fetchall()))
        return {**conversation, "messages": messages}

    async def get_recent_turns(
        self, conversation_id: uuid.UUID, max_turns: int
    ) -> list[dict[str, str]]:
        if max_turns <= 0:
            return []
        async with self._pool().connection() as connection:
            result = await connection.execute(
                """
                SELECT role, content
                FROM conversation_messages
                WHERE conversation_id=%s
                ORDER BY id DESC
                LIMIT %s
                """,
                (conversation_id, max_turns * 2),
            )
            messages = list(reversed(await result.fetchall()))

        turns: list[dict[str, str]] = []
        pending_question: str | None = None
        for message in messages:
            if message["role"] == "user":
                pending_question = message["content"]
            elif message["role"] == "assistant" and pending_question is not None:
                turns.append(
                    {"question": pending_question, "answer": message["content"]}
                )
                pending_question = None
        return turns[-max_turns:]

    async def append_exchange(
        self,
        conversation_id: uuid.UUID,
        question: str,
        answer: str,
        citations: list[dict[str, Any]],
        document_id: int | None,
    ) -> None:
        async with self._pool().connection() as connection:
            async with connection.transaction():
                result = await connection.execute(
                    "SELECT id FROM conversations WHERE id=%s FOR UPDATE",
                    (conversation_id,),
                )
                if await result.fetchone() is None:
                    raise ConversationNotFoundError
                await connection.execute(
                    """
                    INSERT INTO conversation_messages
                        (conversation_id, role, content, document_id)
                    VALUES (%s, 'user', %s, %s)
                    """,
                    (conversation_id, question, document_id),
                )
                await connection.execute(
                    """
                    INSERT INTO conversation_messages
                        (conversation_id, role, content, document_id, citations)
                    VALUES (%s, 'assistant', %s, %s, %s)
                    """,
                    (
                        conversation_id,
                        answer,
                        document_id,
                        Jsonb(citations),
                    ),
                )
                await connection.execute(
                    """
                    UPDATE conversations
                    SET updated_at=now(),
                        document_id=COALESCE(document_id, %s)
                    WHERE id=%s
                    """,
                    (document_id, conversation_id),
                )

    def _pool(self) -> AsyncConnectionPool:
        if self.pool is None:
            raise RuntimeError("Conversation database is unavailable")
        return self.pool
