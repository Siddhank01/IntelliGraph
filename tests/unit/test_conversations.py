import asyncio
from contextlib import asynccontextmanager

from db import conversations


class FakeResult:
    def __init__(self, row=None):
        self.row = row

    async def fetchone(self):
        return self.row


class FakeConnection:
    def __init__(self):
        self.applied = set()
        self.statements = []

    @asynccontextmanager
    async def transaction(self):
        yield

    async def execute(self, statement, params=()):
        self.statements.append(statement.strip())
        if "SELECT version FROM app_schema_migrations" in statement:
            version = params[0]
            return FakeResult({"version": version} if version in self.applied else None)
        if "INSERT INTO app_schema_migrations" in statement:
            self.applied.add(params[0])
        return FakeResult()


class FakePool:
    def __init__(self, connection):
        self.fake_connection = connection

    @asynccontextmanager
    async def connection(self):
        yield self.fake_connection


def test_conversation_migration_is_additive_and_versioned(tmp_path, monkeypatch):
    migration = tmp_path / "001_conversations.sql"
    migration.write_text(
        (conversations.MIGRATIONS_DIR / "001_conversations.sql").read_text(
            encoding="utf-8"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(conversations, "MIGRATIONS_DIR", tmp_path)
    connection = FakeConnection()
    store = conversations.ConversationStore("postgresql://unused")
    store.pool = FakePool(connection)

    asyncio.run(store.apply_migrations())
    first_statement_count = len(connection.statements)
    asyncio.run(store.apply_migrations())

    executed_sql = "\n".join(connection.statements).lower()
    assert connection.applied == {"001_conversations"}
    assert "create table conversations" in executed_sql
    assert "create table conversation_messages" in executed_sql
    assert "conversation_messages_history_idx" in executed_sql
    assert "drop table" not in executed_sql
    assert "drop index" not in executed_sql
    assert len(connection.statements) == first_statement_count + 3
