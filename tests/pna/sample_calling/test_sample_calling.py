"""Tests for the ``sample_calling`` entry point.

Copyright © 2025 Pixelgen Technologies AB.
"""

from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from pixelator.pna import read
from pixelator.pna.config.panel import collapsed_hashing_marker_id
from pixelator.pna.pixeldataset.io import PixelFileWriter, PxlFile
from pixelator.pna.sample_calling import sample_calling
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from tests.pna.sample_calling.pruning_data import PRUNING_EDGES, PRUNING_MAPPING
from tests.pna.sample_calling.synthetic_data import (
    ENRICHMENT_THRESHOLD,
    N_CELLS,
    N_PER_INDEX,
    N_UNDETERMINED,
    SAMPLE_NAMES,
    build_panel,
    write_input_pxl,
)


def test_sample_calling(synthetic_hashed_pxl, synthetic_hashing_mapping, tmp_path):
    """Each sample file has its components, collapsed hash counts and the original counts in obs."""
    pxl = read(synthetic_hashed_pxl)
    result = sample_calling(
        input_pxl=pxl,
        hashing_antibody_mapping=synthetic_hashing_mapping,
        output_folder=tmp_path,
        remove_incompatible=False,
    )

    # One file per sample, plus the undetermined cells of the unmapped hash index
    assert len(result.output_files) == len(SAMPLE_NAMES) + 1

    original_counts = pxl.adata().to_df()
    for sample_name, file in result.output_files.items():
        dehashed_adata = read(file).adata()
        dehashed_counts = dehashed_adata.to_df()
        if sample_name == "undetermined":
            assert dehashed_counts.shape[0] == N_UNDETERMINED
            continue
        assert dehashed_counts.shape[0] == N_PER_INDEX
        for ab in synthetic_hashing_mapping.antibodies_by_sample[sample_name]:
            base_name = collapsed_hashing_marker_id(ab)
            assert all(
                original_counts.loc[
                    dehashed_counts.index,
                    original_counts.columns.str.contains(base_name),
                ].sum(axis=1)
                == dehashed_counts[base_name]
            )
            # We move the hash counts from the original counts into obs under
            # the name "original_hash_counts_{ab}"
            assert all(
                dehashed_adata.obs[f"original_hash_counts_{ab}"]
                == original_counts.loc[dehashed_counts.index, ab]
            )
        # The hashing antibodies should be removed from the adata
        assert (
            set(dehashed_adata.var.index).intersection(
                synthetic_hashing_mapping.hashing_antibodies
            )
            == set()
        )


def test_sample_calling_closes_viewer_session_before_opening_writer(
    synthetic_hashed_pxl, synthetic_hashing_mapping, tmp_path, monkeypatch
):
    """The input viewer session must be closed before PixelFileWriter opens."""
    from pixelator.pna.pixeldataset.io.pixel_data_viewer import PixelDataViewerSession

    open_sessions = 0
    sessions_open_when_writer_opened: list[int] = []

    original_init = PixelDataViewerSession.__init__
    original_close = PixelDataViewerSession.close
    original_writer_open = PixelFileWriter.open

    def tracking_init(self, *args, **kwargs):
        nonlocal open_sessions
        original_init(self, *args, **kwargs)
        open_sessions += 1

    def tracking_close(self):
        nonlocal open_sessions
        if self._connection is not None:
            open_sessions -= 1
        original_close(self)

    def tracking_writer_open(self):
        sessions_open_when_writer_opened.append(open_sessions)
        original_writer_open(self)

    monkeypatch.setattr(PixelDataViewerSession, "__init__", tracking_init)
    monkeypatch.setattr(PixelDataViewerSession, "close", tracking_close)
    monkeypatch.setattr(PixelFileWriter, "open", tracking_writer_open)

    pxl = read(synthetic_hashed_pxl)
    sample_calling(
        input_pxl=pxl,
        hashing_antibody_mapping=synthetic_hashing_mapping,
        output_folder=tmp_path,
        remove_incompatible=False,
    )

    assert len(sessions_open_when_writer_opened) == len(SAMPLE_NAMES) + 1
    assert sessions_open_when_writer_opened == [0] * (len(SAMPLE_NAMES) + 1)


def test_sample_calling_with_undetermined(
    synthetic_hashed_pxl, synthetic_hashing_mapping, tmp_path
):
    """With pruning, every called component reaches the enrichment threshold."""
    result = sample_calling(
        input_pxl=read(synthetic_hashed_pxl),
        hashing_antibody_mapping=synthetic_hashing_mapping,
        output_folder=tmp_path,
        remove_incompatible=True,
        enrichment_threshold=ENRICHMENT_THRESHOLD,
    )

    assert len(result.output_files) == len(SAMPLE_NAMES) + 1

    for sample_name, file in result.output_files.items():
        dehashed_adata = read(file).adata()
        if sample_name == "undetermined":
            assert dehashed_adata.n_obs == N_UNDETERMINED
        else:
            assert dehashed_adata.n_obs == N_PER_INDEX
            assert all(
                dehashed_adata.obs["hash_enrichment_factor"] >= ENRICHMENT_THRESHOLD
            )


def _write_pruning_input(path: Path, edges: list[tuple] = PRUNING_EDGES) -> None:
    """Write a pool of (umi1, umi2, marker_1, marker_2, component) edges as an input pxl."""
    panel = build_panel(["X", "Y", "H-1", "H-2"], {"H-1", "H-2"})
    write_input_pxl(path, edges, panel)


def _call_pruning_input(input_path: Path, out_dir: Path) -> None:
    out_dir.mkdir()
    sample_calling(
        input_pxl=read(input_path),
        hashing_antibody_mapping=PRUNING_MAPPING,
        output_folder=out_dir,
        remove_incompatible=True,
        enrichment_threshold=1.5,
        batch_edges=1,
    )


def test_sample_calling_reports_removed_nodes_in_obs(tmp_path: Path):
    """Removed incompatible, stranded and orphaned UMIs end up in obs."""
    _write_pruning_input(tmp_path / "input.pxl")
    _call_pruning_input(tmp_path / "input.pxl", tmp_path / "out")

    obs = read(tmp_path / "out" / "A.dehashed.pxl").adata().obs
    assert obs.loc["c1", "removed_incompatible_hashes"] == 2
    assert obs.loc["c1", "removed_stranded_nodes"] == 4
    assert obs.loc["c1", "total_removed_in_sample_calling"] == 6
    assert obs.loc["c2", "total_removed_in_sample_calling"] == 0
    assert obs.loc["c1", "n_edges"] == 5


def test_sample_calling_obs_has_rebuilt_metrics_and_the_original_hash_counts(
    tmp_path: Path,
):
    """The edge metrics are rebuilt after pruning, while the hash counts are the input's."""
    _write_pruning_input(tmp_path / "input.pxl")
    input_obs = read(tmp_path / "input.pxl").adata().obs
    _call_pruning_input(tmp_path / "input.pxl", tmp_path / "out")

    obs = read(tmp_path / "out" / "A.dehashed.pxl").adata().obs
    assert obs.loc["c1", "n_edges"] < input_obs.loc["c1", "n_edges"]
    hash_counts = [c for c in obs.columns if c.startswith("original_hash_counts_")]
    assert hash_counts == ["original_hash_counts_H-1", "original_hash_counts_H-2"]
    input_adata = read(tmp_path / "input.pxl").adata()
    for column in hash_counts:
        antibody = column.removeprefix("original_hash_counts_")
        np.testing.assert_array_equal(
            obs[column], input_adata[obs.index, antibody].X.ravel()
        )


def test_sample_calling_writes_a_null_file_for_a_sample_without_components(
    synthetic_hashed_pxl, synthetic_hashing_mapping, tmp_path
):
    """A sample of the samplesheet that no component was called as gets a null pxl."""
    mapping = HashedAntibodyMapping(
        {**dict(synthetic_hashing_mapping.antibodies_by_sample), "Empty": []},
        all_hashing_antibodies=sorted(synthetic_hashing_mapping.hashing_antibodies),
    )
    result = sample_calling(
        input_pxl=read(synthetic_hashed_pxl),
        hashing_antibody_mapping=mapping,
        output_folder=tmp_path,
        enrichment_threshold=ENRICHMENT_THRESHOLD,
        save_undetermined=False,
    )

    assert sorted(result.output_files) == sorted([*SAMPLE_NAMES, "Empty"])
    assert result.null_reasons == {
        "Empty": "No components were called for sample 'Empty'."
    }
    empty = PxlFile(result.output_files["Empty"])
    assert empty.is_null_file()
    assert empty.null_reason() == result.null_reasons["Empty"]
    assert (
        empty.metadata()["panel_name"]
        == PxlFile(synthetic_hashed_pxl).metadata()["panel_name"]
    )
    assert not any(
        PxlFile(path).is_null_file()
        for sample, path in result.output_files.items()
        if sample != "Empty"
    )


def test_sample_calling_gives_another_reason_when_all_edges_are_removed(tmp_path):
    """A sample whose called components lose every edge in pruning is null, with that reason."""
    edges = [
        (1, 101, "H-1", "X", "c1"),
        (2, 101, "H-1", "X", "c1"),
        # Called as B, but the only other end is an H-1 UMI, so every edge goes.
        (50, 500, "H-2", "H-1", "c2"),
        (51, 500, "H-2", "H-1", "c2"),
    ]
    _write_pruning_input(tmp_path / "input.pxl", edges)
    out = tmp_path / "out"
    out.mkdir()
    result = sample_calling(
        input_pxl=read(tmp_path / "input.pxl"),
        hashing_antibody_mapping=PRUNING_MAPPING,
        output_folder=out,
        enrichment_threshold=1.5,
    )

    assert result.null_reasons == {
        "B": "All edges of the components called for sample 'B' were removed."
    }
    assert PxlFile(result.output_files["B"]).is_null_file()
    assert not PxlFile(result.output_files["A"]).is_null_file()
    assert result.components["component"].to_list() == ["c1"]


def test_sample_calling_caps_every_connection_with_its_memory_limit(
    synthetic_hashed_pxl, synthetic_hashing_mapping, tmp_path, monkeypatch
):
    """``memory_limit`` caps the connections that read the input and those that write."""
    input_pxl = read(synthetic_hashed_pxl)
    limits = []
    original_connect = duckdb.connect

    def recording_connect(*args, **kwargs):
        con = original_connect(*args, **kwargs)
        limits.append(
            con.execute("SELECT current_setting('memory_limit')").fetchone()[0]
        )
        return con

    monkeypatch.setattr(duckdb, "connect", recording_connect)
    result = sample_calling(
        input_pxl=input_pxl,
        hashing_antibody_mapping=synthetic_hashing_mapping,
        output_folder=tmp_path,
        enrichment_threshold=ENRICHMENT_THRESHOLD,
        memory_limit=2 * 10**9,
    )

    # One connection for the input and one for each output file.
    assert len(limits) >= 1 + len(result.output_files)
    assert set(limits) == {"1.9 GiB"}


def test_sample_calling_skips_the_undetermined_file_but_keeps_its_components(
    synthetic_hashed_pxl, synthetic_hashing_mapping, tmp_path
):
    """Without ``save_undetermined`` no file is written, but the result still has them."""
    result = sample_calling(
        input_pxl=read(synthetic_hashed_pxl),
        hashing_antibody_mapping=synthetic_hashing_mapping,
        output_folder=tmp_path,
        remove_incompatible=True,
        enrichment_threshold=ENRICHMENT_THRESHOLD,
        save_undetermined=False,
    )

    assert sorted(result.output_files) == sorted(SAMPLE_NAMES)
    assert sorted(p.name for p in tmp_path.glob("*.dehashed.pxl")) == sorted(
        f"{name}.dehashed.pxl" for name in SAMPLE_NAMES
    )
    undetermined = result.components.filter(pl.col("sample") == "undetermined")
    assert undetermined.height == N_UNDETERMINED
    assert (undetermined["input_reads"] == undetermined["output_reads"]).all()
    assert result.components.height == N_CELLS
    input_obs = read(synthetic_hashed_pxl).adata().obs
    assert result.input_reads == int(input_obs["reads_in_component"].sum())
    for name, path in result.output_files.items():
        obs = read(path).adata().obs
        rows = result.components.filter(pl.col("sample") == name)
        assert sorted(rows["component"]) == sorted(obs.index)
        assert rows["output_reads"].sum() == obs["reads_in_component"].sum()
