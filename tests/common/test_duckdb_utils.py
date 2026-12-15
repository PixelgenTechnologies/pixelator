"""Copyright © 2026 Pixelgen Technologies AB."""

import os
from pathlib import Path

import duckdb
import pytest

from pixelator.common.duckdb_utils import (
    connect_duckdb,
    duckdb_escape_literal,
    duckdb_memory_limit,
    resolve_duckdb_temp_dir,
)


def _threads(con) -> int:
    return con.execute("SELECT current_setting('threads')").fetchone()[0]


@pytest.mark.parametrize(
    "env_threads, config, expected",
    [
        ("1", None, 1),
        ("2", {"threads": "3"}, 3),
    ],
)
def test_connect_duckdb_threads_from_env(monkeypatch, env_threads, config, expected):
    """PIXELATOR_DUCKDB_THREADS sets the default; an explicit config wins."""
    monkeypatch.setenv("PIXELATOR_DUCKDB_THREADS", env_threads)
    with connect_duckdb(config=config) as con:
        assert _threads(con) == expected


def test_resolve_duckdb_temp_dir_fallback_order(monkeypatch, tmp_path):
    """Explicit path, then PIXELATOR_DUCKDB_TEMP_DIR, then TMPDIR, then /tmp."""
    explicit = tmp_path / "explicit"
    pixelator = tmp_path / "pixelator"
    tmpdir = tmp_path / "tmpdir"

    monkeypatch.setenv("PIXELATOR_DUCKDB_TEMP_DIR", str(pixelator))
    monkeypatch.setenv("TMPDIR", str(tmpdir))
    assert resolve_duckdb_temp_dir(explicit) == explicit
    assert resolve_duckdb_temp_dir() == pixelator

    monkeypatch.delenv("PIXELATOR_DUCKDB_TEMP_DIR")
    assert resolve_duckdb_temp_dir() == tmpdir

    monkeypatch.delenv("TMPDIR")
    assert resolve_duckdb_temp_dir() == Path("/tmp")


def test_connect_duckdb_threads_unset_keeps_duckdb_default(monkeypatch):
    """Without the env var, DuckDB keeps its own default thread count."""
    monkeypatch.delenv("PIXELATOR_DUCKDB_THREADS", raising=False)
    with connect_duckdb() as con, duckdb.connect() as reference:
        assert _threads(con) == _threads(reference)


def test_duckdb_escape_literal_escapes_quotes_and_rejects_nul(tmp_path):
    """Single quotes are doubled, backslashes stay literal, and NUL is rejected."""
    path = tmp_path / "dir'with\\quote.parquet"
    assert duckdb_escape_literal(path) == str(path).replace("'", "''")
    assert duckdb_escape_literal("a'b''c") == "a''b''''c"
    with pytest.raises(ValueError, match="contains NUL"):
        duckdb_escape_literal("bad\x00path")


def _memory_limit(con: duckdb.DuckDBPyConnection) -> str:
    return con.execute("SELECT current_setting('memory_limit')").fetchone()[0]


def test_duckdb_memory_limit_caps_connections_inside_the_block(monkeypatch):
    """Inside the block every connection is capped; an explicit setting still wins."""
    monkeypatch.delenv("PIXELATOR_DUCKDB_MEMORY_LIMIT", raising=False)
    with duckdb.connect() as reference:
        default = _memory_limit(reference)

    with duckdb_memory_limit(2 * 10**9):
        with connect_duckdb() as con:
            assert _memory_limit(con) == "1.9 GiB"
        with connect_duckdb(config={"memory_limit": "1GiB"}) as con:
            assert _memory_limit(con) == "1.0 GiB"

    assert "PIXELATOR_DUCKDB_MEMORY_LIMIT" not in os.environ
    with connect_duckdb() as con:
        assert _memory_limit(con) == default


def test_duckdb_memory_limit_none_changes_nothing(monkeypatch):
    """Without a limit the environment is left as it is."""
    monkeypatch.setenv("PIXELATOR_DUCKDB_MEMORY_LIMIT", "3GiB")
    with duckdb_memory_limit(None):
        assert os.environ["PIXELATOR_DUCKDB_MEMORY_LIMIT"] == "3GiB"
    assert os.environ["PIXELATOR_DUCKDB_MEMORY_LIMIT"] == "3GiB"
