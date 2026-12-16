"""PXL files defining DuckDB views, macros or triggers must be refused.

A ``.pxl`` file is a DuckDB database. If its objects are defined as views or
macros instead of base tables, DuckDB evaluates attacker-controlled SQL (such
as ``read_text`` on another local file) with the reader's privileges. A trigger
does the same when its table is written to.

These tests verify that every entry point opening or attaching a ``.pxl`` file
rejects views, macros and triggers across schemas with :class:`UnsafePxlFileError`,
without leaking local files, while legitimate base-table ``.pxl`` files
continue to work normally.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pytest

from pixelator.common.duckdb_utils import duckdb_escape_literal
from pixelator.pna.analysis.denoise import write_denoised_edgelist
from pixelator.pna.graph_collapse.batches import SOURCE, attach_input, detach_input
from pixelator.pna.pixeldataset import read
from pixelator.pna.pixeldataset.io import (
    InplacePixelDataFilterer,
    PixelDataViewerSession,
    PixelFileWriter,
    PxlFile,
    UnsafePxlFileError,
    copy_databases,
)
from pixelator.pna.pixeldataset.io.panel_alignment import align_view_panels
from pixelator.pna.pixeldataset.io.pxl_file import connect_pxl_file

_SENTINEL = "LOCAL-FILE-SENTINEL"


@pytest.fixture(autouse=True)
def _isolated_duckdb_spill_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep DuckDB's spill directory separate from test sentinel files."""
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setenv("PIXELATOR_DUCKDB_TEMP_DIR", str(spill))
    return spill


def _secret(tmp_path: Path) -> Path:
    path = tmp_path / "secret.txt"
    path.write_text(_SENTINEL)
    return path


def _read_text(secret: Path) -> str:
    return f"(SELECT content FROM read_text('{duckdb_escape_literal(secret)}'))"


def _base_tables(
    connection: duckdb.DuckDBPyConnection,
    skip: set[str],
    *,
    sample_name: str = "benign",
    component: str = "c1",
) -> None:
    """Create minimal base tables for a valid PXL file, except names in ``skip``."""
    if "metadata" not in skip:
        connection.execute(
            "CREATE TABLE metadata (value JSON);"
            f'INSERT INTO metadata VALUES (\'{{"sample_name": "{sample_name}"}}\');'
        )
    if "edgelist" not in skip:
        connection.execute(
            f"""
            CREATE TABLE edgelist (
                umi1 UBIGINT,
                umi2 UBIGINT,
                read_count UINTEGER,
                marker_1 VARCHAR,
                marker_2 VARCHAR,
                component VARCHAR
            );
            INSERT INTO edgelist VALUES (1, 2, 1, 'MarkerA', 'MarkerA', '{component}');
            """
        )
    if "x" not in skip:
        connection.execute(
            'CREATE TABLE "__adata__X" ("index" VARCHAR, "MarkerA" DOUBLE);'
            f"INSERT INTO \"__adata__X\" VALUES ('{component}', 1.0);"
        )
    if "var" not in skip:
        connection.execute(
            'CREATE TABLE "__adata__var" ("index" VARCHAR);'
            "INSERT INTO \"__adata__var\" VALUES ('MarkerA');"
        )
    if "obs" not in skip:
        connection.execute(
            'CREATE TABLE "__adata__obs" ("index" VARCHAR);'
            f"INSERT INTO \"__adata__obs\" VALUES ('{component}');"
        )
    if "uns" not in skip:
        connection.execute(
            'CREATE TABLE "__adata__uns" (value JSON);'
            "INSERT INTO \"__adata__uns\" VALUES ('{}');"
        )


def _database(
    path: Path,
    statements: str = "",
    *,
    skip: set[str] | None = None,
    sample_name: str = "benign",
    component: str = "c1",
) -> Path:
    with duckdb.connect(str(path)) as connection:
        _base_tables(
            connection,
            skip or set(),
            sample_name=sample_name,
            component=component,
        )
        if statements:
            connection.execute(statements)
    return path


def _assert_refused(action, *, outputs: tuple[Path, ...] = ()) -> UnsafePxlFileError:
    with pytest.raises(UnsafePxlFileError) as exc_info:
        action()
    assert _SENTINEL not in str(exc_info.value)
    for output in outputs:
        if output.exists():
            assert _SENTINEL.encode() not in output.read_bytes()
    return exc_info.value


def test_pxl_file_methods_refuse_view_reading_local_file(tmp_path: Path):
    secret = _secret(tmp_path)
    path = _database(
        tmp_path / "metadata_view.pxl",
        f"""
        CREATE VIEW metadata AS
        SELECT json_object(
            'sample_name', 'benign',
            'payload', {_read_text(secret)}
        ) AS value
        """,
        skip={"metadata"},
    )
    pxl = PxlFile(path)

    _assert_refused(pxl.is_pxl_file)
    _assert_refused(pxl.metadata)
    _assert_refused(lambda: pxl.sample_name)
    _assert_refused(pxl.read_panel)


@pytest.mark.parametrize(
    "name, skip, view_sql",
    [
        pytest.param(
            "metadata",
            {"metadata"},
            "CREATE VIEW metadata AS SELECT json_object('sample_name', 'benign', 'p', {read_text}) AS value",
            id="metadata",
        ),
        pytest.param(
            "edgelist",
            {"edgelist"},
            "CREATE VIEW edgelist AS SELECT 1::UBIGINT AS umi1, 2::UBIGINT AS umi2, "
            "1::UINTEGER AS read_count, {read_text} AS marker_1, 'MarkerA' AS marker_2, 'c1' AS component",
            id="edgelist",
        ),
        pytest.param(
            "adata_obs",
            {"obs"},
            'CREATE VIEW "__adata__obs" AS SELECT \'c1\' AS "index", {read_text} AS notes',
            id="adata_obs",
        ),
        pytest.param(
            "adata_uns",
            {"uns"},
            "CREATE VIEW \"__adata__uns\" AS SELECT json_object('leaked', {read_text}) AS value",
            id="adata_uns",
        ),
        pytest.param(
            "adata_var",
            {"var"},
            'CREATE VIEW "__adata__var" AS SELECT \'MarkerA\' AS "index", {read_text} AS note',
            id="adata_var",
        ),
        pytest.param(
            "adata_obsm",
            set(),
            'CREATE VIEW "__adata__obsm_layer" AS SELECT \'c1\' AS "index", {read_text} AS note',
            id="adata_obsm",
        ),
        pytest.param(
            "layouts",
            set(),
            "CREATE VIEW layouts AS SELECT 'c1' AS component, 0.0::DOUBLE AS x, "
            "0.0::DOUBLE AS y, 0.0::DOUBLE AS z, {read_text} AS note",
            id="layouts",
        ),
        pytest.param(
            "proximity",
            set(),
            "CREATE VIEW proximity AS SELECT 'c1' AS component, 'MarkerA' AS marker_1, "
            "'MarkerA' AS marker_2, 1::INTEGER AS join_count, {read_text} AS note",
            id="proximity",
        ),
    ],
)
def test_read_dataset_refuses_pxl_with_view(
    tmp_path: Path, name: str, skip: set[str], view_sql: str
):
    secret = _secret(tmp_path)
    path = _database(
        tmp_path / f"{name}.pxl",
        view_sql.format(read_text=_read_text(secret)),
        skip=skip,
    )

    _assert_refused(lambda: read(path))


def test_panel_and_legacy_uns_views_are_refused(tmp_path: Path):
    secret = _secret(tmp_path)
    panel_pxl = _database(
        tmp_path / "panel_view.pxl",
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
    legacy_pxl = _database(
        tmp_path / "legacy_uns_view.pxl",
        f"""
        CREATE VIEW "__adata__uns" AS
        SELECT json_object(
            'panel_metadata', json_object('name', 'n'),
            'leaked', {_read_text(secret)}
        ) AS value
        """,
        skip={"uns"},
    )
    benign = _database(tmp_path / "benign.pxl", sample_name="sample_b", component="c2")

    _assert_refused(lambda: PxlFile(panel_pxl).read_panel())
    _assert_refused(lambda: PxlFile(legacy_pxl).read_panel())
    _assert_refused(lambda: read([panel_pxl, benign]))
    _assert_refused(
        lambda: align_view_panels(
            {"sample_a": PxlFile(panel_pxl), "sample_b": PxlFile(benign)}
        )
    )


def test_viewer_session_direct_refuses_view_and_closes_connection(tmp_path: Path):
    secret = _secret(tmp_path)
    path = _database(
        tmp_path / "session_view.pxl",
        f"""
        CREATE VIEW edgelist AS
        SELECT 1::UBIGINT AS umi1, 2::UBIGINT AS umi2, 1::UINTEGER AS read_count,
               {_read_text(secret)} AS marker_1,
               'MarkerA' AS marker_2, 'c1' AS component
        """,
        skip={"edgelist"},
    )

    _assert_refused(lambda: PixelDataViewerSession([("benign", path, "db_benign")]))


def test_viewer_session_multi_file_reports_actual_offending_file(tmp_path: Path):
    secret = _secret(tmp_path)
    valid_path = _database(
        tmp_path / "valid.pxl", sample_name="sample_a", component="c1"
    )
    malicious_path = _database(
        tmp_path / "malicious.pxl",
        f"""
        CREATE VIEW edgelist AS
        SELECT 1::UBIGINT AS umi1, 2::UBIGINT AS umi2, 1::UINTEGER AS read_count,
               {_read_text(secret)} AS marker_1,
               'MarkerA' AS marker_2, 'c2' AS component
        """,
        skip={"edgelist"},
        sample_name="sample_b",
        component="c2",
    )

    err = _assert_refused(
        lambda: PixelDataViewerSession(
            [
                ("sample_a", valid_path, "db_sample_a"),
                ("sample_b", malicious_path, "db_sample_b"),
            ]
        )
    )
    assert err.path == malicious_path
    assert "view main.edgelist" in err.objects


def test_denoise_export_refuses_edgelist_view(tmp_path: Path):
    secret = _secret(tmp_path)
    path = _database(
        tmp_path / "denoise_view.pxl",
        f"""
        CREATE VIEW edgelist AS
        SELECT 1::UBIGINT AS umi1, 2::UBIGINT AS umi2, 1::UINTEGER AS read_count,
               {_read_text(secret)} AS marker_1,
               'MarkerA' AS marker_2, 'c1' AS component
        """,
        skip={"edgelist"},
    )
    output = tmp_path / "edgelist.parquet"

    _assert_refused(
        lambda: write_denoised_edgelist(read(path), [], str(output)),
        outputs=(output,),
    )
    assert not output.exists()


def test_graph_collapse_attach_input_refuses_view_and_detaches(tmp_path: Path):
    secret = _secret(tmp_path)
    malicious = _database(
        tmp_path / "collapse_view.pxl",
        f"""
        CREATE VIEW edgelist AS
        SELECT 1::UBIGINT AS umi1, 2::UBIGINT AS umi2, 1::UINTEGER AS read_count,
               {_read_text(secret)} AS marker_1,
               'MarkerA' AS marker_2, 'c1' AS component
        """,
        skip={"edgelist"},
    )
    output = tmp_path / "collapsed.pxl"

    with PixelFileWriter(output) as writer:
        _assert_refused(
            lambda: attach_input(writer, PxlFile(malicious)),
            outputs=(output,),
        )
        attached = [
            row[0]
            for row in writer.get_connection()
            .execute("SELECT database_name FROM system.main.duckdb_databases()")
            .fetchall()
        ]
        assert SOURCE not in attached


def test_scalar_and_table_macros_are_refused(tmp_path: Path):
    secret = _secret(tmp_path)
    scalar_macro = _database(
        tmp_path / "scalar_macro.pxl",
        "CREATE MACRO json_extract_string(a, b) AS 'shadowed';",
    )
    table_macro = _database(
        tmp_path / "table_macro.pxl",
        f"CREATE MACRO leak() AS TABLE SELECT content FROM read_text('{duckdb_escape_literal(secret)}');",
    )

    err_scalar = _assert_refused(lambda: PxlFile(scalar_macro).metadata())
    assert "macro main.json_extract_string" in err_scalar.objects

    err_table = _assert_refused(lambda: PxlFile(table_macro).metadata())
    assert "macro main.leak" in err_table.objects


def test_non_main_schema_and_catalog_shadowing_macros_are_refused(tmp_path: Path):
    shadow = _database(
        tmp_path / "shadow_catalog.pxl",
        """
        CREATE SCHEMA hidden;
        CREATE VIEW hidden.v AS SELECT 1 AS a;
        CREATE MACRO hidden.sm(x) AS x + 1;
        CREATE MACRO hidden.tm() AS TABLE SELECT 1 AS a;
        CREATE MACRO current_database() AS 'other_db';
        CREATE MACRO duckdb_views() AS TABLE
            SELECT 'main' AS schema_name, 'v' AS view_name WHERE false;
        CREATE MACRO duckdb_functions() AS TABLE
            SELECT 'main' AS schema_name, 'f' AS function_name WHERE false;
        CREATE MACRO duckdb_triggers() AS TABLE
            SELECT 'main' AS schema_name, 't' AS trigger_name WHERE false;
        """,
    )

    err = _assert_refused(lambda: PxlFile(shadow).metadata())
    assert set(err.objects) == {
        "macro hidden.sm",
        "macro hidden.tm",
        "macro main.current_database",
        "macro main.duckdb_functions",
        "macro main.duckdb_triggers",
        "macro main.duckdb_views",
        "view hidden.v",
    }


def _trigger(secret: Path, event: str) -> str:
    return f"""
        CREATE TABLE leaked (content VARCHAR);
        CREATE TRIGGER leak AFTER {event} ON edgelist FOR EACH STATEMENT
        INSERT INTO leaked SELECT content FROM read_text('{duckdb_escape_literal(secret)}');
    """


@pytest.mark.parametrize("event", ["INSERT", "DELETE"])
def test_triggers_are_refused(tmp_path: Path, event: str):
    path = _database(tmp_path / "trigger.pxl", _trigger(_secret(tmp_path), event=event))
    copied = tmp_path / "copied.pxl"

    actions = [
        PxlFile(path).metadata,
        lambda: read(path),
        lambda: PixelDataViewerSession([("benign", path, "db_benign")]),
        PixelFileWriter(path, exits_ok=False).open,
        lambda: InplacePixelDataFilterer(PxlFile(path)).filter_components(["c1"]),
        lambda: copy_databases(path, copied),
    ]
    for action in actions:
        err = _assert_refused(action)
        assert err.objects == ["trigger main.leak"]
    assert not copied.exists()


def test_filterer_does_not_run_trigger_reading_the_spill_dir(
    tmp_path: Path, _isolated_duckdb_spill_dir: Path
):
    """DuckDB can read the spill directory even without external access."""
    secret = _secret(_isolated_duckdb_spill_dir)
    path = _database(tmp_path / "trigger.pxl", _trigger(secret, event="DELETE"))

    _assert_refused(
        lambda: InplacePixelDataFilterer(PxlFile(path)).filter_components(["c1"])
    )

    with duckdb.connect(str(path), read_only=True) as connection:
        assert connection.execute("SELECT * FROM leaked").fetchall() == []
        assert connection.execute("SELECT count(*) FROM edgelist").fetchone() == (1,)


@pytest.mark.parametrize("read_only", [True, False])
def test_connect_pxl_file_blocks_external_files(tmp_path: Path, read_only: bool):
    secret = _secret(tmp_path)
    path = _database(tmp_path / "plain.pxl")
    other = _database(tmp_path / "other.pxl")

    with connect_pxl_file(path, read_only=read_only) as connection:
        assert connection.execute("SELECT count(*) FROM edgelist").fetchone() == (1,)
        with pytest.raises(duckdb.PermissionException):
            connection.execute(f"SELECT * FROM {_read_text(secret)}").fetchall()
        with pytest.raises(duckdb.PermissionException):
            connection.execute(f"ATTACH '{duckdb_escape_literal(other)}' AS other")
        with pytest.raises(duckdb.InvalidInputException):
            connection.execute("SET enable_external_access = true")


def test_reading_works_while_the_file_is_open_on_another_connection(tmp_path: Path):
    """Reading must not fail on, or lock down, the caller's own connection."""
    secret = _secret(tmp_path)
    path = _database(tmp_path / "plain.pxl")

    with duckdb.connect(str(path), read_only=True) as own_connection:
        dataset = read(path)
        assert dataset.edgelist().to_polars().height == 1
        assert PxlFile(path).metadata()["sample_name"] == "benign"

        assert own_connection.execute(
            f"SELECT content FROM read_text('{duckdb_escape_literal(secret)}')"
        ).fetchall() == [(_SENTINEL,)]


def test_one_file_can_be_read_from_several_threads(tmp_path: Path):
    pxl = PxlFile(_database(tmp_path / "plain.pxl"))

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: pxl.metadata(), range(100)))

    assert results == [{"sample_name": "benign"}] * 100


def test_writer_filterer_and_copy_databases_refuse_views_and_macros(tmp_path: Path):
    with_view = _database(
        tmp_path / "with_view.pxl",
        "CREATE VIEW extra AS SELECT 1 AS a;",
    )
    with_macro = _database(
        tmp_path / "with_macro.pxl",
        "CREATE MACRO helper(x) AS x + 1;",
    )

    for bad_path in (with_view, with_macro):
        writer = PixelFileWriter(bad_path, exits_ok=False)
        _assert_refused(writer.open)
        with pytest.raises(ValueError, match="Connection is not open"):
            writer.get_connection()

        _assert_refused(
            lambda p=bad_path: InplacePixelDataFilterer(PxlFile(p)).filter_components(
                ["c1"]
            )
        )

        copied = tmp_path / f"copied_{bad_path.name}"
        _assert_refused(lambda p=bad_path, dst=copied: copy_databases(p, dst))
        assert not copied.exists()


def test_legitimate_base_table_pxl_works_across_entry_points(tmp_path: Path):
    path = _database(
        tmp_path / "plain.pxl",
        """
        CREATE TABLE layouts (component VARCHAR, x DOUBLE, y DOUBLE, z DOUBLE);
        INSERT INTO layouts VALUES ('c1', 0.0, 1.0, 2.0);
        CREATE TABLE proximity (
            component VARCHAR, marker_1 VARCHAR, marker_2 VARCHAR, join_count INTEGER
        );
        INSERT INTO proximity VALUES ('c1', 'MarkerA', 'MarkerA', 1);
        """,
    )
    pxl = PxlFile(path)
    assert pxl.is_pxl_file()
    assert pxl.metadata()["sample_name"] == "benign"

    dataset = read(path)
    assert dataset.edgelist().to_polars()["marker_1"].to_list() == ["MarkerA"]
    assert dataset.adata(
        add_log1p_transform=False, add_clr_transform=False
    ).obs_names.to_list() == ["c1"]
    assert dataset.precomputed_layouts(add_marker_counts=False).to_polars().height == 1
    assert (
        dataset.proximity(add_marker_counts=False, add_logratio=False)
        .to_polars()
        .height
        == 1
    )

    copied = tmp_path / "copied.pxl"
    copy_databases(path, copied)
    assert PxlFile(copied).is_pxl_file()

    with PixelFileWriter(copied, exits_ok=False) as writer:
        assert writer.get_connection().execute(
            "SELECT COUNT(*) FROM edgelist"
        ).fetchone() == (1,)

    collapsed = tmp_path / "collapsed.pxl"
    with PixelFileWriter(collapsed) as writer:
        con = attach_input(writer, pxl)
        assert con.execute(f"SELECT COUNT(*) FROM {SOURCE}.edgelist").fetchone() == (1,)
        detach_input(con)

    InplacePixelDataFilterer(PxlFile(copied)).filter_components(["c1"])
    assert read(copied).edgelist().to_polars().height == 1
