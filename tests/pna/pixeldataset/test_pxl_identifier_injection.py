"""Identifier values stored in a caller-supplied PXL file must not become SQL.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

import shutil
from io import StringIO
from pathlib import Path

import duckdb
import pandas as pd
import polars as pl
import pytest
from anndata import AnnData

from pixelator.common.config import AntibodyPanelMetadata
from pixelator.common.utils import get_sample_name
from pixelator.pna.analysis.denoise import DenoiseGraph
from pixelator.pna.analysis.graph_noise_analysis import KcoreAnalysis, SvdAnalysis
from pixelator.pna.anndata import pna_edgelist_to_anndata
from pixelator.pna.config.panel import PNAAntibodyPanel
from pixelator.pna.pixeldataset import read
from pixelator.pna.pixeldataset.io import PixelFileWriter, PxlFile
from tests.pna.data.pxl_data import TEST_PANEL

_SENTINEL = "pxl-identifier-sentinel"


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _panel() -> PNAAntibodyPanel:
    frame = pd.read_csv(StringIO(TEST_PANEL)).set_index("marker_id")
    frame["uniprot_id"] = frame["uniprot_id"].fillna("")
    frame["control"] = (
        frame["control"].astype(str).map(lambda value: value.lower() == "yes")
    )
    return PNAAntibodyPanel.from_metadata(
        df=frame,
        metadata=AntibodyPanelMetadata(
            name="test-pna-panel",
            version="0.1.0",
            aliases=["test-pna"],
            description="Test panel",
        ),
    )


def _write_valid_pxl(path: Path) -> None:
    """Write one component the denoise and analysis writers can open."""
    panel = _panel()
    edgelist = pl.DataFrame(
        {
            "umi1": [1],
            "umi2": [2],
            "read_count": [3],
            "marker_1": ["MarkerA"],
            "marker_2": ["MarkerB"],
            "component": ["c1"],
        }
    )
    with PixelFileWriter(path) as writer:
        writer.write_metadata(
            {
                "sample_name": "sample",
                "version": "0",
                "technology": "single-cell-pna",
            }
        )
        writer.write_edgelist(edgelist)
        writer.write_panel(panel)
        writer.write_adata(pna_edgelist_to_anndata(writer.get_connection(), panel))


def _connect(path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=read_only)


def _table_names(path: Path) -> set[str]:
    with _connect(path, read_only=True) as connection:
        return set(
            connection.execute("SELECT table_name FROM duckdb_tables()").fetchdf()[
                "table_name"
            ]
        )


def _obs_columns(path: Path) -> set[str]:
    with _connect(path, read_only=True) as connection:
        return set(
            connection.execute('SELECT * FROM "__adata__obs" LIMIT 0').fetchdf().columns
        )


def _copy_statement(secret: Path, marker: Path, *, quote: str = "'") -> str:
    """DuckDB that reads ``secret`` and writes it to ``marker``.

    ``quote`` is the string delimiter. The filename case uses dollar quotes so
    the path the reader checks does not contain an apostrophe.
    """
    if quote == "'":
        secret_sql = _sql_literal(str(secret))
        marker_sql = _sql_literal(str(marker))
    else:
        secret_sql = quote + str(secret) + quote
        marker_sql = quote + str(marker) + quote
    return "COPY (SELECT content FROM read_text(" + secret_sql + ")) TO " + marker_sql


def _install_schema_payload(path: Path, secret: Path, marker: Path) -> None:
    """Add a non-obsm ``__adata__`` table whose schema name breaks out of DROP."""
    schema = 'main"."edgelist"; ' + _copy_statement(secret, marker) + "; --"
    with _connect(path) as connection:
        connection.execute(f"CREATE SCHEMA {_quote_ident(schema)}")
        connection.execute(
            f"CREATE TABLE {_quote_ident(schema)}.{_quote_ident('__adata__injected')} (x INTEGER)"
        )


def _assert_not_copied(marker: Path) -> None:
    text = marker.read_text() if marker.exists() else ""
    assert _SENTINEL not in text
    assert not marker.exists()


def _prepare_schema_file(tmp_path: Path) -> tuple[Path, Path, PxlFile]:
    secret = tmp_path / "secret"
    marker = tmp_path / "marker"
    secret.write_text(_SENTINEL + "\n")
    source = tmp_path / "input.pxl"
    _write_valid_pxl(source)
    _install_schema_payload(source, secret, marker)
    # Loading AnnData must ignore this table. The copy is what denoise and
    # analysis hand to the writer.
    read(source).adata(add_clr_transform=False, add_log1p_transform=False)
    _assert_not_copied(marker)
    copied = tmp_path / "copied.pxl"
    return secret, marker, PxlFile.copy_pxl_file(PxlFile(source), copied)


def _kcore_frame() -> pd.DataFrame:
    return pd.DataFrame({"k_core_1": [1.0]}, index=pd.Index(["c1"]))


def _svd_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"svd_var_expl_s1": [0.2], "svd_var_expl_s2": [0.3], "svd_var_expl_s3": [0.5]},
        index=pd.Index(["c1"]),
    )


def _denoise_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"component": ["c1"], "umi": [pd.NA], "marked_by": [["one_core"]]}
    )


class TestUnescapedPxlIdentifiers:
    """A crafted PXL must not run SQL when pixelator rewrites it."""

    def test_kcore_write_does_not_run_sql_from_schema_name(self, tmp_path: Path):
        """K-core rewrites AnnData and must not run the stored schema name.

        Args:
            tmp_path: pytest temporary directory.
        """
        _secret, marker, copied = _prepare_schema_file(tmp_path)
        KcoreAnalysis().add_to_pixel_file(_kcore_frame(), copied)
        _assert_not_copied(marker)
        assert "edgelist" in _table_names(copied.path)
        assert "k_core_1" in _obs_columns(copied.path)

    def test_svd_write_does_not_run_sql_from_schema_name(self, tmp_path: Path):
        """SVD rewrites AnnData and must not run the stored schema name.

        Args:
            tmp_path: pytest temporary directory.
        """
        _secret, marker, copied = _prepare_schema_file(tmp_path)
        SvdAnalysis().add_to_pixel_file(_svd_frame(), copied)
        _assert_not_copied(marker)
        assert "edgelist" in _table_names(copied.path)
        assert "svd_var_expl_s1" in _obs_columns(copied.path)

    def test_denoise_write_does_not_run_sql_from_schema_name(self, tmp_path: Path):
        """Denoise rewrites the edgelist and AnnData and must not run the schema name.

        Args:
            tmp_path: pytest temporary directory.
        """
        _secret, marker, copied = _prepare_schema_file(tmp_path)
        DenoiseGraph(run_one_core=True).add_to_pixel_file(_denoise_frame(), copied)
        _assert_not_copied(marker)
        assert "edgelist" in _table_names(copied.path)
        assert "number_of_nodes_removed_in_denoise" in _obs_columns(copied.path)

    def test_kcore_write_does_not_run_sql_from_database_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """The copied file's DuckDB database name is the output filename.

        Denoise and analysis name that file from the input filename. A quote in
        the filename must stay inside the DROP identifier.

        Args:
            tmp_path: pytest temporary directory.
            monkeypatch: pytest monkeypatch fixture.
        """
        monkeypatch.chdir(tmp_path)
        secret = Path("secret")
        marker = Path("marker")
        secret.write_text(_SENTINEL + "\n")
        plain = tmp_path / "plain.pxl"
        _write_valid_pxl(plain)
        with _connect(plain) as connection:
            connection.execute("CREATE TABLE foo (x INTEGER)")

        # No "." and no apostrophe: get_sample_name keeps the text before the
        # first dot, and the reader rejects apostrophes in the path.
        stem = 'foo"; ' + _copy_statement(secret, marker, quote="$$") + "; --"
        source = tmp_path / f"{stem}.pxl"
        shutil.copy(plain, source)
        read(source).adata(add_clr_transform=False, add_log1p_transform=False)
        _assert_not_copied(marker)

        sample_name = get_sample_name(source)
        output = tmp_path / "denoise" / f"{sample_name}.denoised_graph.pxl"
        output.parent.mkdir()
        copied = PxlFile.copy_pxl_file(PxlFile(source), output)
        error: Exception | None = None
        try:
            KcoreAnalysis().add_to_pixel_file(_kcore_frame(), copied)
        except Exception as exc:
            error = exc
        _assert_not_copied(marker)
        assert error is None
        assert "foo" in _table_names(copied.path)
        assert "k_core_1" in _obs_columns(copied.path)

    def test_write_adata_does_not_run_sql_from_obsm_key(self, tmp_path: Path):
        """Embedding names are pasted into CREATE TABLE.

        The reader keeps the suffix after ``__adata__obsm_`` as the key. That
        key must be a quoted identifier, including when it contains a statement.

        Args:
            tmp_path: pytest temporary directory.
        """
        secret = tmp_path / "secret"
        marker = tmp_path / "marker"
        secret.write_text(_SENTINEL + "\n")
        obs = pd.DataFrame(
            {"reads_in_component": [1]}, index=pd.Index(["c1"], name="component")
        )
        var = pd.DataFrame(index=pd.Index(["m1"], name="marker"))
        counts = pd.DataFrame([[0.0]], index=obs.index, columns=var.index)
        adata = AnnData(X=counts, obs=obs, var=var, uns={})
        adata.obsm["safe"] = counts
        adata.obsm[
            "custom AS SELECT 1; " + _copy_statement(secret, marker) + "; --"
        ] = counts

        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_adata(adata)

        _assert_not_copied(marker)
        assert "__adata__obsm_safe" in _table_names(target)

    def test_read_does_not_run_sql_from_obsm_table_name(self, tmp_path: Path):
        """Loading obsm runs the table name as SQL text.

        A name that starts with ``__adata__obsm`` is selected and interpolated
        into the obsm SELECT. Reading the file must not write ``marker``.

        Args:
            tmp_path: pytest temporary directory.
        """
        secret = tmp_path / "secret"
        marker = tmp_path / "marker"
        secret.write_text(_SENTINEL + "\n")
        source = tmp_path / "input.pxl"
        _write_valid_pxl(source)
        name = (
            "__adata__obsm_custom; "
            + _copy_statement(secret, marker)
            + '; SELECT 1 AS "index", 1 AS v'
        )
        with _connect(source) as connection:
            connection.execute(
                'CREATE TABLE "__adata__obsm_custom" ("index" VARCHAR, v INTEGER)'
            )
            connection.execute(
                """INSERT INTO "__adata__obsm_custom" VALUES ('c1', 1)"""
            )
            connection.execute(f"CREATE TABLE {_quote_ident(name)} (x INTEGER)")

        try:
            read(source).adata(add_clr_transform=False, add_log1p_transform=False)
        except Exception:
            pass
        _assert_not_copied(marker)
