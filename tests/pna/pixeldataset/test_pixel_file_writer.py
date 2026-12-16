"""Copyright © 2025 Pixelgen Technologies AB."""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pytest
from anndata import AnnData

from pixelator.common.config import AntibodyPanelMetadata
from pixelator.pna.config.panel import PNAAntibodyPanel
from pixelator.pna.pixeldataset import PNAPixelDataset
from pixelator.pna.pixeldataset.io import PixelFileWriter, copy_databases


class TestPixelFileWriter:
    """Represent test pixel file writer."""

    def test_open_honors_duckdb_temp_dir_env(self, tmp_path, monkeypatch):
        """The writer's DuckDB connection should use PIXELATOR_DUCKDB_TEMP_DIR for spilling.

        Args:
            tmp_path: tmp path.
            monkeypatch: pytest monkeypatch fixture.
        """
        duckdb_tmp = tmp_path / "duckdb_scratch"
        duckdb_tmp.mkdir()
        monkeypatch.setenv("PIXELATOR_DUCKDB_TEMP_DIR", str(duckdb_tmp))
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            setting = (
                writer.get_connection()
                .execute("SELECT current_setting('temp_directory')")
                .fetchone()[0]
            )
        assert setting == str(duckdb_tmp.absolute())

    def test_rewriting_edgelist_does_not_grow_the_file(self, tmp_path):
        """Replacing a table must reuse the old table's space, not add to it."""
        rng = np.random.default_rng(0)
        n = 500_000
        edgelist = pl.DataFrame(
            {
                "umi1": rng.integers(0, 2**60, n, dtype=np.uint64),
                "umi2": rng.integers(0, 2**60, n, dtype=np.uint64),
                "read_count": rng.integers(1, 100, n, dtype=np.uint32),
                "marker_1": [f"m{i % 50}" for i in range(n)],
                "marker_2": [f"m{i % 40}" for i in range(n)],
                "component": [f"c{i % 100}" for i in range(n)],
            }
        )
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_edgelist(edgelist)
        size_before = target.stat().st_size

        # Same shape as denoise: copy the file, then replace the edgelist.
        denoised = tmp_path / "denoised.pxl"
        denoised.write_bytes(target.read_bytes())
        with PixelFileWriter(denoised) as writer:
            writer.write_edgelist(edgelist.head(n - 1000))
            rows = (
                writer.get_connection()
                .execute("SELECT count(*) FROM edgelist")
                .fetchone()[0]
            )

        assert rows == n - 1000
        assert denoised.stat().st_size < size_before * 1.2

    def test_open_applies_memory_limit_and_threads(self, tmp_path):
        """The writer's DuckDB connection takes the memory limit and thread count."""
        with PixelFileWriter(
            tmp_path / "file.pxl", memory_limit=2 * 10**9, threads=3
        ) as writer:
            con = writer.get_connection()
            memory_limit = con.execute(
                "SELECT current_setting('memory_limit')"
            ).fetchone()[0]
            threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
        # 2G is 2000000000 bytes, which init_duckdb_conn expresses as 2000 MiB.
        assert memory_limit == "1.9 GiB"
        assert threads == 3

    def test_open_defaults_temp_directory_to_tmp(self, tmp_path, monkeypatch):
        """The writer should default the DuckDB spill directory to /tmp when env is unset.

        Args:
            tmp_path: tmp path.
            monkeypatch: pytest monkeypatch fixture.
        """
        monkeypatch.delenv("PIXELATOR_DUCKDB_TEMP_DIR", raising=False)
        monkeypatch.delenv("TMPDIR", raising=False)
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            setting = (
                writer.get_connection()
                .execute("SELECT current_setting('temp_directory')")
                .fetchone()[0]
            )
        assert setting == str(Path("/tmp").absolute())

    def test_write_edgelist(self, tmp_path, edgelist_parquet_path):
        """Verify write edgelist.

        Args:
            tmp_path: tmp path.
            edgelist_parquet_path: edgelist parquet path.
        """
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_edgelist(edgelist_parquet_path)

    @pytest.mark.parametrize(
        "table_name, dataframe_fixture",
        [
            ("edgelist", "edgelist_dataframe"),
            ("proximity", "proximity_dataframe"),
            ("layouts", "layout_dataframe"),
        ],
    )
    def test_tables_are_stored_sorted_by_component(
        self, tmp_path, request, table_name, dataframe_fixture
    ):
        """Tables with a component column are stored sorted by component, then markers.

        Args:
            tmp_path: tmp path.
            request: pytest request fixture, used to resolve the dataframe fixture.
            table_name: name of the table to write.
            dataframe_fixture: name of the fixture providing the data.
        """
        # Stack copies under distinct component ids so the order is observable
        # regardless of how many components the fixture happens to contain.
        base = request.getfixturevalue(dataframe_fixture)
        dataframe = pl.concat(
            [base.with_columns(component=pl.lit(f"{i:016x}")) for i in range(5)]
        )
        shuffled = dataframe.sample(fraction=1.0, shuffle=True, seed=42)
        assert not shuffled["component"].is_sorted()
        parquet_path = tmp_path / f"{table_name}.parquet"
        shuffled.write_parquet(parquet_path)

        sort_keys = [
            c for c in ("component", "marker_1", "marker_2") if c in dataframe.columns
        ]
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            getattr(writer, f"write_{table_name}")(parquet_path)
            stored = (
                writer.get_connection()
                .sql(f"SELECT {', '.join(sort_keys)} FROM {table_name}")
                .pl()
            )

        assert stored.equals(dataframe.select(sort_keys).sort(sort_keys))

    def test_write_adata(self, tmp_path, adata_data):
        """Verify write adata.

        Args:
            tmp_path: tmp path.
            adata_data: adata data.
        """
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_adata(adata_data)

    def test_write_adata_omits_derived_obsm(self, tmp_path, adata_data):
        """The clr and log1p transforms are not stored, other obsm entries are.

        Args:
            tmp_path: tmp path.
            adata_data: adata data.
        """
        adata_data = adata_data.copy()
        counts = adata_data.to_df()
        for key in ("clr", "log1p", "custom"):
            adata_data.obsm[key] = counts.astype(float)
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_adata(adata_data)
            tables = set(
                writer.get_connection()
                .sql("SELECT table_name FROM duckdb_tables()")
                .pl()["table_name"]
            )

        assert "__adata__obsm_custom" in tables
        assert "__adata__obsm_clr" not in tables
        assert "__adata__obsm_log1p" not in tables

    def test_write_adata_multiple_samples_raises(self, tmp_path, adata_data):
        """Verify write adata raises when obs contains multiple samples.

        Args:
            tmp_path: tmp path.
            adata_data: adata data.
        """
        adata_data = adata_data.copy()
        adata_data.obs["sample"] = "sample_1"
        adata_data.obs.iloc[0, adata_data.obs.columns.get_loc("sample")] = "sample_2"
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            with pytest.raises(ValueError, match="multiple samples"):
                writer.write_adata(adata_data)

    def test_write_edgelist_multiple_samples_raises(self, tmp_path, edgelist_dataframe):
        """Verify write edgelist raises when the edgelist contains multiple samples.

        Args:
            tmp_path: tmp path.
            edgelist_dataframe: edgelist dataframe.
        """
        edgelist_dataframe = edgelist_dataframe.with_columns(sample=pl.lit("sample_1"))
        edgelist_dataframe[0, "sample"] = "sample_2"
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            with pytest.raises(ValueError, match="multiple samples"):
                writer.write_edgelist(edgelist_dataframe)

    def test_write_metadata(self, tmp_path):
        """Verify write metadata.

        Args:
            tmp_path: tmp path.
        """
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_metadata({"sample": "test_sample", "version": "0.1.0"})

    def test_write_proximity(self, tmp_path, proximity_parquet_path):
        """Verify write proximity.

        Args:
            tmp_path: tmp path.
            proximity_parquet_path: proximity parquet path.
        """
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_proximity(proximity_parquet_path)

    def test_write_layouts(self, tmp_path, layout_parquet_path):
        """Verify write layouts.

        Args:
            tmp_path: tmp path.
            layout_parquet_path: layout parquet path.
        """
        target = tmp_path / "file.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_layouts(layout_parquet_path)

    def _var_columns(self, writer: PixelFileWriter) -> set[str]:
        frame = (
            writer.get_connection()
            .execute("SELECT * FROM __adata__var LIMIT 0")
            .fetchdf()
        )
        return set(frame.columns)

    def _adata_with_panel_columns(self) -> AnnData:
        return AnnData(
            X=np.zeros((1, 1)),
            obs=pd.DataFrame(index=["c1"]),
            var=pd.DataFrame(
                {
                    "antibody_count": [1],
                    "control": [False],
                    "sequence_1": ["AAAA"],
                    "sequence_2": ["AAAA"],
                },
                index=pd.Index(["CD3"], name="marker_id"),
            ),
            uns={"panel_metadata": {"name": "base"}, "other": "kept"},
        )

    def test_write_adata_omits_panel_columns_stored_in_the_panel_tables(self, tmp_path):
        """Panel fields joined onto var in memory stay out of the written var."""
        panel = PNAAntibodyPanel.from_metadata(
            pd.DataFrame(
                {"control": [False], "sequence_1": ["AAAA"], "sequence_2": ["AAAA"]},
                index=pd.Index(["CD3"], name="marker_id"),
            ),
            AntibodyPanelMetadata(name="base", version="1.0.0", product="proxiome"),
        )
        with PixelFileWriter(tmp_path / "file.pxl") as writer:
            writer.write_panel(panel)
            writer.write_adata(self._adata_with_panel_columns())
            columns = self._var_columns(writer)
            uns = writer.get_connection().execute("SELECT value FROM __adata__uns")
            uns_value = json.loads(uns.fetchone()[0])

        assert columns == {"index", "antibody_count"}
        assert uns_value == {"other": "kept"}

    def test_write_adata_keeps_var_columns_when_no_panel_is_stored(self, tmp_path):
        """A file without panel tables keeps whatever var and uns hold."""
        with PixelFileWriter(tmp_path / "file.pxl") as writer:
            writer.write_adata(self._adata_with_panel_columns())
            columns = self._var_columns(writer)
            uns = writer.get_connection().execute("SELECT value FROM __adata__uns")
            uns_value = json.loads(uns.fetchone()[0])

        assert {"control", "sequence_1", "sequence_2"} <= columns
        assert "panel_metadata" in uns_value

    def test_newly_written_pxl_uses_duckdb_v2_storage_format(self, tmp_path):
        """New PXL files created via PixelFileWriter and copy_databases use DuckDB 2.x storage."""
        target = tmp_path / "new.pxl"
        with PixelFileWriter(target) as writer:
            writer.write_metadata({"sample_name": "test_sample"})

        copied = tmp_path / "copied.pxl"
        copy_databases(target, copied)

        for path in (target, copied):
            with duckdb.connect(str(path), read_only=True) as con:
                row = con.execute(
                    "SELECT tags FROM duckdb_databases() WHERE internal = false"
                ).fetchone()
            assert row is not None
            assert row[0]["storage_version"].startswith("v2.")

    def test_v1_pxl_fixture_reads_cleanly(self, pna_pxl_file):
        """Existing DuckDB 1.x (v1.0.0+) PXL files remain readable under DuckDB 2.x."""
        with duckdb.connect(str(pna_pxl_file), read_only=True) as con:
            row = con.execute(
                "SELECT tags FROM duckdb_databases() WHERE internal = false"
            ).fetchone()
        assert row is not None
        assert row[0]["storage_version"] == "v1.0.0+"

        dataset = PNAPixelDataset.from_files(pna_pxl_file)
        assert dataset.metadata()
        assert dataset.adata().n_obs > 0
        assert dataset.edgelist().to_polars().height > 0
