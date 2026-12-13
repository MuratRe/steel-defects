import asyncio
from collections.abc import AsyncGenerator

import pytest
import pytest_asyncio
from sqlalchemy import URL, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from steel_defects.api.settings import Settings
from steel_defects.journal.models import Base

TEST_DB_NAME = "steel_test"


def _check_test_db(url: URL) -> None:
    if url.database != TEST_DB_NAME:
        raise RuntimeError(
            f"refused to modify database {url.database!r}: tests may only use {TEST_DB_NAME!r}"
        )


async def _recreate_schema(url: URL) -> None:
    _check_test_db(url)
    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)
    finally:
        await engine.dispose()


async def _truncate(url: URL) -> None:
    _check_test_db(url)
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            await conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    finally:
        await engine.dispose()


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    return Settings(POSTGRES_DB=TEST_DB_NAME)


@pytest.fixture(scope="session")
def _schema(test_settings: Settings) -> None:
    asyncio.run(_recreate_schema(test_settings.database_url()))


@pytest.fixture
def clean_db(_schema: None, test_settings: Settings) -> None:
    asyncio.run(_truncate(test_settings.database_url()))


@pytest_asyncio.fixture
async def session_factory(
    clean_db: None, test_settings: Settings
) -> AsyncGenerator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(test_settings.database_url())
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()
