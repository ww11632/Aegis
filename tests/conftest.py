"""Shared test fixtures.

Tests run entirely offline: the LLM is the deterministic fake client, embeddings are
lexical, and PostgreSQL comes from `pgserver` (embedded binaries, includes pgvector) so
no Docker daemon is needed. Tests that need a database skip when pgserver is missing.
"""

import os
from pathlib import Path

import pytest

from aegis.config import settings

# The data directory outlives a test run, so every fixture that touches a table resets it.
# Point AEGIS_TEST_PGDATA at an empty directory to run the suite against a brand-new cluster.
PGDATA = Path(os.environ.get("AEGIS_TEST_PGDATA", Path(__file__).parent / ".pgdata"))


@pytest.fixture(autouse=True)
def offline_llm():
    """Force the deterministic client so tests never hit the Gemini API."""
    original = settings.llm_provider
    settings.llm_provider = "fake"
    yield
    settings.llm_provider = original


@pytest.fixture(scope="session")
def pg_dsn() -> str:
    """A live PostgreSQL instance with pgvector, shared by the whole test session."""
    pgserver = pytest.importorskip("pgserver", reason="pip install pgserver to run DB tests")
    server = pgserver.get_server(PGDATA, cleanup_mode="stop")
    return server.get_uri()


@pytest.fixture
async def pg_store(pg_dsn):
    """A PgVectorStore against a clean table."""
    from aegis.rag.vector_store import TABLE, PgVectorStore

    store = await PgVectorStore.connect(dsn=pg_dsn)
    await store.setup()
    async with store._pool.acquire() as conn:  # noqa: SLF001 — test-only reset
        await conn.execute(f"TRUNCATE {TABLE}")
    try:
        yield store
    finally:
        await store.close()


@pytest.fixture
async def clean_sessions(pg_dsn):
    """Empty session memory before and after the test.

    Memory is what routing and agents read first, so one test's turns left in the shared
    database change the next test's routing. Isolation cannot depend on each test
    remembering to delete its own session.
    """
    from aegis.memory.session import STATE_TABLE, TURNS_TABLE, PgSessionStore

    store = await PgSessionStore.connect(dsn=pg_dsn)
    await store.setup()

    async def truncate():
        async with store._pool.acquire() as conn:  # noqa: SLF001 — test-only reset
            await conn.execute(f"TRUNCATE {TURNS_TABLE}, {STATE_TABLE}")

    await truncate()
    try:
        yield
    finally:
        await truncate()
        await store.close()
