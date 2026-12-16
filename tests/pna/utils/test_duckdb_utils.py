"""Copyright © 2025 Pixelgen Technologies AB."""

from unittest.mock import MagicMock, patch

import pytest

from pixelator.pna.utils import init_duckdb_conn
from pixelator.pna.utils.duckdb_utils import (
    DuckdbPerThreadMemoryError,
    get_single_thread_duckdb_config,
    parse_duckdb_memory_limit_to_bytes,
)


@pytest.mark.parametrize(
    ("setting", "expected_bytes"),
    [
        ("2.0 GiB", 2 * 1024**3),
        ("1024 MiB", 1024 * 1024**2),
        ("1.0 MiB", 1024**2),
        ("512 KiB", 512 * 1024),
        ("1000 B", 1000),
        ("1 GB", 1000**3),
        ("1 TB", 1000**4),
    ],
)
def test_parse_duckdb_memory_limit_to_bytes(setting: str, expected_bytes: int) -> None:
    """Verify parse duckdb memory limit to bytes.

    Args:
        setting: Setting.
        expected_bytes: Expected bytes.
    """
    assert parse_duckdb_memory_limit_to_bytes(setting) == expected_bytes


def test_parse_duckdb_memory_limit_to_bytes_rejects_unknown() -> None:
    """Verify parse duckdb memory limit to bytes rejects unknown.

    Returns:
        Result (None).
    """
    with pytest.raises(ValueError, match="Unrecognized"):
        parse_duckdb_memory_limit_to_bytes("12.5 XY")


@patch("pixelator.pna.utils.duckdb_utils.duckdb.connect")
def test_get_single_thread_duckdb_config_raises_when_per_thread_below_1mib(
    mock_connect: MagicMock,
) -> None:
    """Verify get single thread duckdb config raises when per thread below 1mib.

    Args:
        mock_connect: Mock connect.
    """
    mock_con = MagicMock()
    mock_connect.return_value.__enter__.return_value = mock_con
    mock_connect.return_value.__exit__.return_value = None
    mock_con.execute.return_value.fetchone.return_value = ("1000 B",)

    with pytest.raises(
        DuckdbPerThreadMemoryError, match="Not enough memory to share DuckDB work"
    ):
        get_single_thread_duckdb_config(10_000)


@patch("pixelator.pna.utils.duckdb_utils.duckdb.connect")
def test_get_single_thread_duckdb_config_allows_exactly_1_mib_per_thread(
    mock_connect: MagicMock,
) -> None:
    """Verify get single thread duckdb config allows exactly 1 mib per thread.

    Args:
        mock_connect: Mock connect.
    """
    mock_con = MagicMock()
    mock_connect.return_value.__enter__.return_value = mock_con
    mock_connect.return_value.__exit__.return_value = None
    mock_con.execute.return_value.fetchone.return_value = ("2.0 MiB",)

    cfg = get_single_thread_duckdb_config(2)

    assert cfg["threads"] == "1"
    assert cfg["memory_limit"] == f"{1024**2}B"


@patch("pixelator.pna.utils.duckdb_utils.duckdb.connect")
def test_get_single_thread_duckdb_config_splits_total_bytes(
    mock_connect: MagicMock,
) -> None:
    """Verify get single thread duckdb config splits total bytes.

    Args:
        mock_connect: Mock connect.
    """
    mock_con = MagicMock()
    mock_connect.return_value.__enter__.return_value = mock_con
    mock_connect.return_value.__exit__.return_value = None
    mock_con.execute.return_value.fetchone.return_value = ("1024 MiB",)

    cfg = get_single_thread_duckdb_config(4)

    assert cfg["memory_limit"] == f"{1024 * 1024**2 // 4}B"


def test_get_single_thread_duckdb_config_rejects_zero_threads() -> None:
    """Verify get single thread duckdb config rejects zero threads.

    Returns:
        Result (None).
    """
    with pytest.raises(ValueError, match="n_threads"):
        get_single_thread_duckdb_config(0)


@pytest.mark.parametrize(
    ("memory_limit_bytes", "expected_setting"),
    [
        (200 * 1024**2, "200.0 MiB"),
        (512 * 1024**2, "512.0 MiB"),
        (1024**3, "1.0 GiB"),
        (2 * 10**9, "1.8 GiB"),
    ],
)
def test_init_duckdb_conn_converts_memory_limit_bytes_to_mib(
    memory_limit_bytes: int, expected_setting: str
) -> None:
    """Verify init_duckdb_conn converts byte memory limits using binary MiB (1024**2)."""
    with init_duckdb_conn(memory_limit=memory_limit_bytes) as con:
        row = con.execute("SELECT current_setting('memory_limit')").fetchone()
    assert row is not None
    assert row[0] == expected_setting
