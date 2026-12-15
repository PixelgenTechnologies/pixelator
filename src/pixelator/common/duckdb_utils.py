"""Shared DuckDB connection and SQL identifier helpers for Pixelator.

``connect_duckdb`` and ``resolve_duckdb_temp_dir`` ensure DuckDB's spill
(``temp_directory``) location is always set explicitly. DuckDB otherwise
defaults the spill location to a directory next to the database file, which
fails when the ``.pxl`` file lives on a networked filesystem (e.g. Fusion/S3).

``quote_identifier`` and ``qualified_name`` quote dynamic SQL identifiers (such
as table, schema, and column names read from a ``.pxl`` file) before they are
interpolated into DuckDB queries. ``duckdb_escape_literal`` escapes string
values, such as file paths, for interpolation inside single-quoted SQL literals
where DuckDB cannot bind them as parameters.

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

DEFAULT_DUCKDB_TEMP_DIR = Path("/tmp")


def quote_identifier(name: str) -> str:
    """Return ``name`` as a quoted DuckDB identifier.

    Use it for every identifier that is not a literal in the code, such as the
    table and column names read from a file's catalog.

    Raises:
        ValueError: If ``name`` contains a NUL character, which DuckDB treats as
            the end of the SQL text.
    """
    if "\x00" in name:
        raise ValueError(f"Invalid SQL identifier {name!r}: contains NUL.")
    return '"' + name.replace('"', '""') + '"'


def qualified_name(*parts: str) -> str:
    """Return ``parts`` (e.g. database, schema, table) as a quoted dotted name."""
    return ".".join(quote_identifier(part) for part in parts)


def duckdb_escape_literal(value: str | Path) -> str:
    """Escape ``value`` for interpolation inside a single-quoted DuckDB string literal.

    Bind values as parameters wherever DuckDB allows it. Use this only where it
    does not, such as a ``COPY ... TO`` target, an ``ATTACH`` path, or a ``SET``
    value, and wrap the returned string in single quotes (``f"'{duckdb_escape_literal(v)}'"``).
    In DuckDB's standard strings a single quote is escaped by doubling it and
    backslashes are literal.

    Raises:
        ValueError: If ``value`` contains a NUL character, which DuckDB treats as
            the end of the SQL text.
    """
    text = str(value)
    if "\x00" in text:
        raise ValueError(f"Invalid SQL string {text!r}: contains NUL.")
    return text.replace("'", "''")


def get_duckdb_temp_dir_from_env() -> Path | None:
    """Return ``PIXELATOR_DUCKDB_TEMP_DIR`` as a ``Path``, or ``None`` if unset."""
    value = os.environ.get("PIXELATOR_DUCKDB_TEMP_DIR")
    return Path(value) if value else None


def get_duckdb_max_temp_dir_size_from_env() -> str | None:
    """Return ``PIXELATOR_DUCKDB_MAX_TEMP_DIR_SIZE``, or ``None`` if unset."""
    value = os.environ.get("PIXELATOR_DUCKDB_MAX_TEMP_DIR_SIZE")
    return value.strip() if value else None


def get_duckdb_threads_from_env() -> str | None:
    """Return ``PIXELATOR_DUCKDB_THREADS``, or ``None`` if unset."""
    value = os.environ.get("PIXELATOR_DUCKDB_THREADS")
    return value.strip() if value else None


def get_duckdb_memory_limit_from_env() -> str | None:
    """Return ``PIXELATOR_DUCKDB_MEMORY_LIMIT``, or ``None`` if unset."""
    value = os.environ.get("PIXELATOR_DUCKDB_MEMORY_LIMIT")
    return value.strip() if value else None


@contextmanager
def duckdb_memory_limit(memory_limit: int | None) -> Iterator[None]:
    """Cap every connection that ``connect_duckdb`` opens inside the block.

    Sets ``PIXELATOR_DUCKDB_MEMORY_LIMIT`` for the duration of the block and
    restores its previous value afterwards. Connections opened with an explicit
    ``memory_limit`` setting keep it. Does nothing when ``memory_limit`` is ``None``.

    Args:
        memory_limit: The memory limit in bytes, or ``None`` for no limit.
    """
    if memory_limit is None:
        yield
        return
    previous = os.environ.get("PIXELATOR_DUCKDB_MEMORY_LIMIT")
    os.environ["PIXELATOR_DUCKDB_MEMORY_LIMIT"] = f"{memory_limit / 10**6}MiB"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PIXELATOR_DUCKDB_MEMORY_LIMIT", None)
        else:
            os.environ["PIXELATOR_DUCKDB_MEMORY_LIMIT"] = previous


def resolve_duckdb_temp_dir(temp_dir: Path | str | None = None) -> Path:
    """Resolve the DuckDB spill directory.

    Uses the explicit argument, then ``PIXELATOR_DUCKDB_TEMP_DIR``, then ``TMPDIR``,
    then ``/tmp``. An unset ``TMPDIR`` leaves the ``/tmp`` fallback unchanged.

    Args:
        temp_dir: An explicit spill directory that takes precedence over the env var.

    Returns:
        The resolved spill directory.
    """
    if temp_dir is not None:
        return Path(temp_dir)
    from_env = get_duckdb_temp_dir_from_env()
    if from_env is not None:
        return from_env
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        return Path(tmpdir)
    return DEFAULT_DUCKDB_TEMP_DIR


def connect_duckdb(
    database: str | Path = ":memory:",
    *,
    read_only: bool = False,
    config: dict | None = None,
    temp_dir: str | Path | None = None,
    temp_dir_size_limit: str | None = None,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection with the spill (temp) directory always set.

    This prevents DuckDB from spilling next to the database file, which may be on a
    networked filesystem.

    Args:
        database: The database to connect to. Defaults to an in-memory database.
        read_only: Whether to open the database in read-only mode.
        config: A DuckDB configuration dict passed through to ``duckdb.connect``.
            If it has no ``threads`` entry, ``PIXELATOR_DUCKDB_THREADS`` is used when set,
            and if it has no ``memory_limit`` entry, ``PIXELATOR_DUCKDB_MEMORY_LIMIT``.
        temp_dir: The spill directory. Defaults to ``PIXELATOR_DUCKDB_TEMP_DIR``,
            ``TMPDIR``, or ``/tmp``.
        temp_dir_size_limit: The spill directory size limit. Defaults to
            ``PIXELATOR_DUCKDB_MAX_TEMP_DIR_SIZE`` when unset.

    Returns:
        A DuckDB connection with ``temp_directory`` configured.
    """
    config = dict(config or {})
    env_threads = get_duckdb_threads_from_env()
    if env_threads is not None:
        config.setdefault("threads", env_threads)
    env_memory_limit = get_duckdb_memory_limit_from_env()
    if env_memory_limit is not None:
        config.setdefault("memory_limit", env_memory_limit)

    conn = duckdb.connect(database=str(database), read_only=read_only, config=config)

    resolved_temp_dir = str(resolve_duckdb_temp_dir(temp_dir).absolute())
    commands = [f"SET temp_directory = '{duckdb_escape_literal(resolved_temp_dir)}';"]

    resolved_size = temp_dir_size_limit or get_duckdb_max_temp_dir_size_from_env()
    if resolved_size is not None:
        commands.append(
            f"SET max_temp_directory_size = '{duckdb_escape_literal(resolved_size)}';"
        )

    conn.execute("\n".join(commands))
    return conn
