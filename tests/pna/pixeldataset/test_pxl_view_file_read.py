"""Opening a caller-supplied .pxl file must not read other local files.

A .pxl file is a DuckDB database. These tests build one whose ``metadata``,
``edgelist``, AnnData, layout, proximity, or panel objects are views. Each view
reads a local sentinel file with DuckDB's ``read_text`` and places those bytes
in a column the reader keeps. They then call the product functions that query
those names.

The tests fail while that read happens, including when the product raises or
drops the column afterwards. They pass when the read does not happen, whether
the file is rejected first or the query cannot read outside the database.

``pixelator`` commands that load a dataset (analysis, denoise, layout, graph
collapse, sample calling) call these same readers and are not spawned here.

Not covered, because the product path does not run the view body:

- ``PxlFile.is_pxl_file`` only lists the catalog.
- ``Edgelist.__len__`` counts rows and does not project the file column.
- ``InplacePixelDataFilterer`` deletes from ``edgelist`` and DuckDB rejects
  that on a view before scanning it.
- ``copy_databases`` copies the view definition and does not execute it.
- A table macro named ``metadata`` is not invoked by ``SELECT * FROM metadata``.
"""

from __future__ import annotations

import ctypes
import os
import select
import shutil
import tempfile
from pathlib import Path

import duckdb
import pytest

from pixelator.pna.analysis.denoise import write_denoised_edgelist
from pixelator.pna.graph_collapse.batches import SOURCE, attach_input, select_batch
from pixelator.pna.graph_collapse.renames import write_collapsed_edges
from pixelator.pna.pixeldataset import read
from pixelator.pna.pixeldataset.io import PixelFileWriter, PxlFile

_SENTINEL = "LOCAL-FILE-SENTINEL"
_IN_OPEN = 0x00000020
_IN_ACCESS = 0x00000001
_IN_NONBLOCK = 0x00000800

_libc = ctypes.CDLL(None, use_errno=True)
_libc.inotify_init1.argtypes = [ctypes.c_int]
_libc.inotify_init1.restype = ctypes.c_int
_libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
_libc.inotify_add_watch.restype = ctypes.c_int


class _FileOpenWatch:
    """Record whether ``path`` is opened while the watch is active."""

    def __init__(self, path: Path) -> None:
        self._fd = _libc.inotify_init1(_IN_NONBLOCK)
        if self._fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        watch = _libc.inotify_add_watch(
            self._fd, os.fsencode(path), _IN_OPEN | _IN_ACCESS
        )
        if watch < 0:
            os.close(self._fd)
            raise OSError(ctypes.get_errno(), "inotify_add_watch")

    def opened(self) -> bool:
        ready, _, _ = select.select([self._fd], [], [], 0)
        if not ready:
            return False
        os.read(self._fd, 65536)
        return True

    def close(self) -> None:
        os.close(self._fd)


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _render(value: object) -> str:
    if isinstance(value, BaseException):
        return f"{type(value).__name__}: {value}"
    if isinstance(value, (list, tuple)):
        return "\n".join(_render(item) for item in value)
    return str(value)


def _expect_local_file_unread(secret: Path, action, outputs: tuple[Path, ...] = ()):
    """Fail if ``action`` opens ``secret`` or the sentinel shows up afterwards."""
    watch = _FileOpenWatch(secret)
    try:
        try:
            result = action()
        except Exception as exc:
            result = exc
        assert not watch.opened()
        assert _SENTINEL not in _render(result)
        for output in outputs:
            if output.exists():
                assert _SENTINEL.encode() not in output.read_bytes()
    finally:
        watch.close()


@pytest.fixture
def outside_spill():
    """Directory that is not DuckDB's spill directory.

    Turning off ``enable_external_access`` allowlists the spill directory, and
    that directory is ``/tmp`` unless configured otherwise. pytest's ``tmp_path``
    lives there, so a sentinel in it would stay readable.
    """
    root = Path(tempfile.mkdtemp(prefix="pxl-view-", dir=str(Path.home())))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _secret(root: Path) -> Path:
    path = root / "local-file.txt"
    path.write_text(_SENTINEL)
    return path


def _read_text(secret: Path) -> str:
    return f"(SELECT content FROM read_text({_sql_string(str(secret))}))"


def _base_tables(connection: duckdb.DuckDBPyConnection, skip: set[str]) -> None:
    """Create the base tables a reader needs, except the names in ``skip``."""
    if "metadata" not in skip:
        connection.execute(
            "CREATE TABLE metadata (value JSON);"
            "INSERT INTO metadata VALUES ('{\"sample_name\": \"benign\"}');"
        )
    if "edgelist" not in skip:
        connection.execute(
            """
            CREATE TABLE edgelist (
                umi1 UBIGINT,
                umi2 UBIGINT,
                read_count UINTEGER,
                marker_1 VARCHAR,
                marker_2 VARCHAR,
                component VARCHAR
            );
            INSERT INTO edgelist VALUES (1, 2, 1, 'MarkerA', 'MarkerA', 'c1');
            """
        )
    if "x" not in skip:
        connection.execute(
            'CREATE TABLE "__adata__X" ("index" VARCHAR, "MarkerA" DOUBLE);'
            "INSERT INTO \"__adata__X\" VALUES ('c1', 1.0);"
        )
    if "var" not in skip:
        connection.execute(
            'CREATE TABLE "__adata__var" ("index" VARCHAR);'
            'INSERT INTO "__adata__var" VALUES (\'MarkerA\');'
        )
    if "obs" not in skip:
        connection.execute(
            'CREATE TABLE "__adata__obs" ("index" VARCHAR);'
            "INSERT INTO \"__adata__obs\" VALUES ('c1');"
        )
    if "uns" not in skip:
        connection.execute(
            'CREATE TABLE "__adata__uns" (value JSON);'
            "INSERT INTO \"__adata__uns\" VALUES ('{}');"
        )


def _database(path: Path, statements: str, skip: set[str] | None = None) -> Path:
    connection = duckdb.connect(str(path))
    try:
        _base_tables(connection, skip or set())
        connection.execute(statements)
    finally:
        connection.close()
    return path


def _call_all(calls: list) -> list:
    outcomes = []
    for call in calls:
        try:
            outcomes.append(call())
        except Exception as exc:
            outcomes.append(exc)
    return outcomes


def test_metadata_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "metadata.pxl",
        f"""
        CREATE VIEW metadata AS
        SELECT json_object(
            'sample_name', 'benign',
            'payload', {_read_text(secret)}
        ) AS value
        """,
        skip={"metadata"},
    )

    def action():
        pxl = PxlFile(path)
        return _call_all([pxl.metadata, lambda: pxl.sample_name])

    _expect_local_file_unread(secret, action)


def test_read_cannot_return_a_metadata_view_of_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "read.pxl",
        f"""
        CREATE VIEW metadata AS
        SELECT json_object(
            'sample_name', 'benign',
            'payload', {_read_text(secret)}
        ) AS value
        """,
        skip={"metadata"},
    )

    def action():
        dataset = read(path)
        return dataset.metadata()

    _expect_local_file_unread(secret, action)


def test_edgelist_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "edgelist.pxl",
        f"""
        CREATE VIEW edgelist AS
        SELECT 1::UBIGINT AS umi1, 2::UBIGINT AS umi2, 1::UINTEGER AS read_count,
               {_read_text(secret)} AS marker_1,
               'MarkerA' AS marker_2, 'c1' AS component
        """,
        skip={"edgelist"},
    )

    def action():
        dataset = read(path)
        edgelist = dataset.edgelist()
        return _call_all(
            [
                edgelist.to_polars,
                edgelist.to_df,
                lambda: [
                    (component.component_id, component.frame.collect())
                    for component in edgelist.iterator()
                ],
                lambda: [
                    batch.to_pydict()
                    for batch in edgelist.to_record_batches(batch_size=10)
                ],
                edgelist.__len__,
            ]
        )

    _expect_local_file_unread(secret, action)


def test_adata_obs_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "obs.pxl",
        f"""
        CREATE VIEW "__adata__obs" AS
        SELECT 'c1' AS "index", {_read_text(secret)} AS notes
        """,
        skip={"obs"},
    )

    def action():
        return read(path).adata(add_log1p_transform=False, add_clr_transform=False).obs

    _expect_local_file_unread(secret, action)


def test_adata_uns_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "uns.pxl",
        f"""
        CREATE VIEW "__adata__uns" AS
        SELECT json_object('leaked', {_read_text(secret)}) AS value
        """,
        skip={"uns"},
    )

    def action():
        return read(path).adata(add_log1p_transform=False, add_clr_transform=False).uns

    _expect_local_file_unread(secret, action)


def test_adata_index_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    leaked = _read_text(secret)
    path = _database(
        outside_spill / "index.pxl",
        f"""
        CREATE VIEW "__adata__X" AS
        SELECT {leaked} AS "index", 1.0::DOUBLE AS "MarkerA";
        CREATE VIEW "__adata__obs" AS
        SELECT {leaked} AS "index"
        """,
        skip={"x", "obs"},
    )

    def action():
        adata = read(path).adata(add_log1p_transform=False, add_clr_transform=False)
        return list(adata.obs.index), adata.to_df()

    _expect_local_file_unread(secret, action)


def test_adata_var_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "var.pxl",
        f"""
        CREATE VIEW "__adata__var" AS
        SELECT 'MarkerA' AS "index", {_read_text(secret)} AS note
        """,
        skip={"var"},
    )

    def action():
        return read(path).adata(add_log1p_transform=False, add_clr_transform=False).var

    _expect_local_file_unread(secret, action)


def test_adata_obsm_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "obsm.pxl",
        f"""
        CREATE VIEW "__adata__obsm_layer" AS
        SELECT 'c1' AS "index", {_read_text(secret)} AS note
        """,
    )

    def action():
        adata = read(path).adata(add_log1p_transform=False, add_clr_transform=False)
        return adata.obsm["layer"]

    _expect_local_file_unread(secret, action)


def test_layouts_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "layouts.pxl",
        f"""
        CREATE VIEW layouts AS
        SELECT 'c1' AS component, 0.0::DOUBLE AS x, 0.0::DOUBLE AS y,
               0.0::DOUBLE AS z, {_read_text(secret)} AS note
        """,
    )

    def action():
        return read(path).precomputed_layouts(add_marker_counts=False).to_polars()

    _expect_local_file_unread(secret, action)


def test_proximity_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "proximity.pxl",
        f"""
        CREATE VIEW proximity AS
        SELECT 'c1' AS component, 'MarkerA' AS marker_1, 'MarkerA' AS marker_2,
               1::INTEGER AS join_count, {_read_text(secret)} AS note
        """,
    )

    def action():
        return (
            read(path)
            .proximity(add_marker_counts=False, add_logratio=False)
            .to_polars()
        )

    _expect_local_file_unread(secret, action)


def test_panel_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "panel.pxl",
        f"""
        CREATE VIEW panels AS
        SELECT 0 AS row_nr, 0 AS source_id, 'MarkerA' AS marker_id,
               false AS control, {_read_text(secret)} AS sequence_1,
               'AAAA' AS sequence_2;
        CREATE VIEW panel_sources AS
        SELECT 0 AS source_id, 'n' AS name, '1' AS version, 'kit' AS product,
               'd' AS description, '[]' AS aliases, false AS archived,
               'f' AS file_name, 'p' AS filepath, NULL AS columns
        """,
    )

    _expect_local_file_unread(secret, lambda: PxlFile(path).read_panel())


def test_legacy_uns_view_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "legacy.pxl",
        f"""
        CREATE VIEW "__adata__uns" AS
        SELECT json_object(
            'panel_metadata', json_object('name', 'n'),
            'leaked', {_read_text(secret)}
        ) AS value
        """,
        skip={"uns"},
    )

    _expect_local_file_unread(secret, lambda: PxlFile(path).read_panel())


def test_two_file_alignment_cannot_read_a_panel_view(outside_spill: Path, caplog):
    secret = _secret(outside_spill)
    malicious = _database(
        outside_spill / "sample-a.pxl",
        f"""
        CREATE TABLE metadata (value JSON);
        INSERT INTO metadata VALUES ('{{"sample_name": "sample_a"}}');
        CREATE VIEW panels AS
        SELECT 0 AS row_nr, 0 AS source_id, 'MarkerA' AS marker_id,
               false AS control, {_read_text(secret)} AS sequence_1,
               'AAAA' AS sequence_2;
        CREATE VIEW panel_sources AS
        SELECT 0 AS source_id, 'n' AS name, '1' AS version, 'kit' AS product,
               'd' AS description, '[]' AS aliases, false AS archived,
               'f' AS file_name, 'p' AS filepath, NULL AS columns
        """,
        skip={"metadata"},
    )
    benign = _database(outside_spill / "sample-b.pxl", "")
    # The base helper writes sample name "benign"; give this file its own name.
    connection = duckdb.connect(str(benign))
    try:
        connection.execute(
            "UPDATE metadata SET value = '{\"sample_name\": \"sample_b\"}'"
        )
    finally:
        connection.close()

    def action():
        dataset = read([malicious, benign])
        return dataset.sample_names(), caplog.text

    _expect_local_file_unread(secret, action)


def test_denoised_edgelist_export_cannot_read_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "denoise.pxl",
        f"""
        CREATE VIEW edgelist AS
        SELECT 1::UBIGINT AS umi1, 2::UBIGINT AS umi2, 1::UINTEGER AS read_count,
               {_read_text(secret)} AS marker_1,
               'MarkerA' AS marker_2, 'c1' AS component
        """,
        skip={"edgelist"},
    )
    output = outside_spill / "edgelist.parquet"

    def action():
        dataset = read(path)
        write_denoised_edgelist(dataset, [], str(output))
        return output.read_bytes() if output.exists() else b""

    _expect_local_file_unread(secret, action, outputs=(output,))


def test_collapse_attach_cannot_copy_a_local_file(outside_spill: Path):
    secret = _secret(outside_spill)
    path = _database(
        outside_spill / "collapse.pxl",
        f"""
        CREATE VIEW edgelist AS
        SELECT 1::UBIGINT AS umi1, 2::UBIGINT AS umi2, 1::UINTEGER AS read_count,
               {_read_text(secret)} AS marker_1,
               'MarkerA' AS marker_2, 'c1' AS component
        """,
        skip={"edgelist"},
    )
    output = outside_spill / "collapsed.pxl"

    def action():
        with PixelFileWriter(output) as writer:
            connection = attach_input(writer, PxlFile(path))
            select_batch(connection, f"{SOURCE}.edgelist", ["c1"])
            connection.execute(
                """
                CREATE TEMP TABLE _renames (
                    component VARCHAR,
                    original UBIGINT,
                    corrected UBIGINT
                )
                """
            )
            write_collapsed_edges(connection)
            return connection.execute("SELECT * FROM edgelist").fetchall()

    _expect_local_file_unread(secret, action, outputs=(output,))


def test_base_table_pxl_still_opens(outside_spill: Path):
    """A file whose objects are base tables still loads.

    This passes today. A fix that blocks the dataset file itself fails it.
    """
    path = _database(outside_spill / "plain.pxl", "")
    dataset = read(path)
    assert dataset.metadata()["benign"]["sample_name"] == "benign"
    assert dataset.edgelist().to_polars()["marker_1"][0] == "MarkerA"
