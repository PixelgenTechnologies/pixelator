"""Tests for the sample calling module.

Copyright © 2025 Pixelgen Technologies AB.
"""

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pytest

from pixelator.common.config import AntibodyPanelMetadata
from pixelator.pna import read
from pixelator.pna.anndata import pna_edgelist_to_anndata
from pixelator.pna.config.panel import PNAAntibodyPanel, collapsed_hashing_marker_id
from pixelator.pna.pixeldataset.io import PixelFileWriter, PxlFile
from pixelator.pna.sample_calling import (
    create_final_report,
    create_null_final_report,
    create_null_sample_report,
    create_sample_report,
    create_sample_reports,
    sample_calling,
    warn_if_undetermined_has_high_enrichment,
)
from pixelator.pna.sample_calling.calling import call_samples
from pixelator.pna.sample_calling.components import count_original_hashes
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.output import (
    _markers_after_hash_collapse,
)
from tests.pna.sample_calling.pruning_data import PRUNING_EDGES, PRUNING_MAPPING
from tests.pna.sample_calling.synthetic_data import (
    ALL_HASHING_ANTIBODIES,
    ENRICHMENT_THRESHOLD,
    N_CELLS,
    N_PER_INDEX,
    N_UNDETERMINED,
    SAMPLE_NAMES,
)


def _panel(marker_ids: list[str], hashing: set[str]) -> PNAAntibodyPanel:
    frame = pd.DataFrame(
        {
            "marker_id": marker_ids,
            "control": [False] * len(marker_ids),
            "sequence_1": ["AAAA", "AAAC", "AAAG", "AAAT", "AACA"][: len(marker_ids)],
            "sequence_2": ["CCCC", "CCCA", "CCCG", "CCCT", "CCAC"][: len(marker_ids)],
            "sample_hashing": [marker_id in hashing for marker_id in marker_ids],
        }
    ).set_index("marker_id")
    return PNAAntibodyPanel.from_metadata(
        frame, AntibodyPanelMetadata(name="hashing", version="1.0.0")
    )


def test_markers_after_hash_collapse_appends_missing_bases():
    """Hashing clones drop out, and each new collapsed base is appended once, sorted."""
    panel = _panel(
        ["PD-1", "B2M", "CD29-1", "CD29-2", "ACTB-1"],
        {"CD29-1", "CD29-2", "ACTB-1"},
    )
    assert _markers_after_hash_collapse(panel, {"CD29-1", "CD29-2", "ACTB-1"}) == [
        "PD-1",
        "B2M",
        "ACTB",
        "CD29",
    ]


def _call_synthetic(pxl_path, mapping, threshold, undetermined="undetermined"):
    with read(pxl_path).view.open() as session:
        return call_samples(session.get_connection(), mapping, threshold, undetermined)


def test_call_samples(synthetic_hashed_pxl, synthetic_hashing_mapping):
    """Each mapped hash index is called as its sample, the unmapped one as undetermined."""
    calls = _call_synthetic(synthetic_hashed_pxl, synthetic_hashing_mapping, 1.5)

    comp_counts = calls.group_by("called_sample").len("count")
    assert set(comp_counts["called_sample"]) == {*SAMPLE_NAMES, "undetermined"}
    assert all(comp_counts["count"] == N_PER_INDEX)


def test_call_samples_should_use_all_hashing_antibodies(synthetic_hashed_pxl):
    """Unmapped hashing antibodies count towards the undetermined sample."""
    calls = _call_synthetic(
        synthetic_hashed_pxl,
        HashedAntibodyMapping(
            mapping={
                "PBMC": ["CD29-1", "B2M-1"],
                "Raji": ["CD29-2", "B2M-2"],
            },
            all_hashing_antibodies=ALL_HASHING_ANTIBODIES,
        ),
        1.5,
        undetermined="test",
    )
    # Cells with hashing index 3 and 4 only have unmapped hashing antibodies.
    comp_counts = calls.group_by("called_sample").len("count")
    assert comp_counts["count"].sum() == N_CELLS
    assert set(comp_counts["called_sample"].to_list()) == {"PBMC", "Raji", "test"}
    assert (
        comp_counts.filter(pl.col("called_sample") == "test")["count"].item()
        == 2 * N_PER_INDEX
    )


def test_call_samples_all_undetermined(synthetic_hashed_pxl, synthetic_hashing_mapping):
    """Every component is undetermined when no enrichment can reach the threshold."""
    calls = _call_synthetic(
        synthetic_hashed_pxl,
        synthetic_hashing_mapping,
        float("inf"),
        undetermined="test",
    )
    assert all(calls["called_sample"] == "test")


def test_call_samples_matches_the_count_matrix(
    synthetic_hashed_pxl, synthetic_hashing_mapping
):
    """The enrichment factor comes from the same hash counts as the count matrix."""
    pxl = read(synthetic_hashed_pxl)
    counts = pxl.adata().to_df()
    calls = _call_synthetic(synthetic_hashed_pxl, synthetic_hashing_mapping, 1.5)
    per_sample = pd.DataFrame(
        {
            sample: counts[list(antibodies)].sum(axis=1)
            for sample, antibodies in synthetic_hashing_mapping.antibodies_by_sample.items()
        }
        | {
            "undetermined": counts[
                sorted(synthetic_hashing_mapping.unmapped_hashing_antibodies)
            ].sum(axis=1)
        }
    )
    top_two = np.sort(per_sample.to_numpy(), axis=1)[:, ::-1][:, :2]
    expected = top_two[:, 0] / np.maximum(top_two[:, 1], 1)
    expected = pd.Series(expected, index=per_sample.index)
    got = calls.to_pandas().set_index("component")["hash_enrichment_factor"]
    pd.testing.assert_series_equal(
        got.sort_index(), expected.sort_index(), check_names=False
    )


def test_count_original_hashes_counts_both_sides_and_includes_every_antibody():
    """Each hashing antibody has a column counting its UMIs on both sides, and 0 where it is missing."""
    con = _edgelist_connection(
        [
            (1, 2, "H-1", "X", "c1"),  # a umi1 carrying H-1
            (1, 3, "H-1", "X", "c1"),  # a repeated UMI counts once
            (4, 5, "X", "H-1", "c1"),  # a umi2 carrying H-1
            (3, 4, "X", "H-2", "c2"),
            (5, 6, "X", "Y", "c3"),  # no hashing antibody
        ]
    )
    calls = call_samples(con, _TWO_SAMPLES, 1.5)

    counts = count_original_hashes(con, calls, {"H-1", "H-2", "H-3"})

    assert counts.columns == [
        "component",
        "original_hash_counts_H-1",
        "original_hash_counts_H-2",
        "original_hash_counts_H-3",
    ]
    assert counts.sort("component").rows() == [
        ("c1", 2, 0, 0),
        ("c2", 0, 1, 0),
        ("c3", 0, 0, 0),
    ]


def test_count_original_hashes_matches_the_count_matrix(
    synthetic_hashed_pxl, synthetic_hashing_mapping
):
    """The counts equal the hashing antibody columns of the input count matrix."""
    pxl = read(synthetic_hashed_pxl)
    matrix = pxl.adata().to_df()
    with pxl.view.open() as session:
        con = session.get_connection()
        calls = call_samples(con, synthetic_hashing_mapping, 1.5)
        counts = count_original_hashes(
            con, calls, synthetic_hashing_mapping.hashing_antibodies
        ).to_pandas()
    counts = counts.set_index("component").rename(
        columns=lambda c: c.removeprefix("original_hash_counts_")
    )
    expected = matrix[sorted(synthetic_hashing_mapping.hashing_antibodies)]
    pd.testing.assert_frame_equal(
        counts.loc[expected.index], expected, check_dtype=False, check_names=False
    )


def _edgelist_connection(rows: list[tuple]) -> duckdb.DuckDBPyConnection:
    """A connection whose ``edgelist`` has rows of (umi1, umi2, marker_1, marker_2, component)."""
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE edgelist (umi1 UBIGINT, umi2 UBIGINT, marker_1 VARCHAR, "
        "marker_2 VARCHAR, component VARCHAR)"
    )
    con.executemany("INSERT INTO edgelist VALUES (?, ?, ?, ?, ?)", rows)
    return con


_TWO_SAMPLES = HashedAntibodyMapping(
    {"A": ["H-1"], "B": ["H-2"]}, all_hashing_antibodies=["H-1", "H-2", "H-3"]
)


def test_call_samples_counts_hashing_umis_on_both_sides():
    """A hashing antibody on a umi1 and on a umi2 counts two UMIs, as in the counts."""
    con = _edgelist_connection([(1, 2, "H-1", "X", "c1"), (3, 4, "X", "H-1", "c1")])
    calls = call_samples(con, _TWO_SAMPLES, 1.5)
    assert calls.row(0, named=True) == {
        "component": "c1",
        "hash_enrichment_factor": 2.0,
        "called_sample": "A",
    }


def test_call_samples_divides_by_one_when_second_count_is_zero():
    """With no competing hash, the enrichment factor is the top count."""
    con = _edgelist_connection([(i, 100 + i, "H-2", "X", "c1") for i in range(3)])
    calls = call_samples(con, _TWO_SAMPLES, 10.0)
    assert calls["hash_enrichment_factor"].to_list() == [3.0]
    assert calls["called_sample"].to_list() == ["undetermined"]
    assert call_samples(con, _TWO_SAMPLES, 3.0)["called_sample"].to_list() == ["B"]


def test_call_samples_keeps_components_without_hashing_umis():
    """A component without hashing UMIs has enrichment 0 and is undetermined."""
    con = _edgelist_connection([(1, 2, "X", "X", "c1"), (3, 4, "H-1", "X", "c2")])
    calls = call_samples(con, _TWO_SAMPLES, 0.0, undetermined_sample_name="u")
    assert calls.to_dicts() == [
        {"component": "c1", "hash_enrichment_factor": 0.0, "called_sample": "u"},
        {"component": "c2", "hash_enrichment_factor": 1.0, "called_sample": "A"},
    ]


def test_call_samples_breaks_ties_by_sample_name():
    """Equal top counts are broken by sample name, whatever the mapping order."""
    mapping = HashedAntibodyMapping(
        {"B": ["H-2"], "A": ["H-1"]}, all_hashing_antibodies=["H-1", "H-2"]
    )
    con = _edgelist_connection([(1, 2, "H-1", "H-2", "c1")])
    calls = call_samples(con, mapping, 1.0)
    assert calls["called_sample"].to_list() == ["A"]
    assert calls["hash_enrichment_factor"].to_list() == [1.0]


def test_call_samples_unmapped_hashes_compete_as_undetermined():
    """Unmapped hashing antibodies win as the undetermined sample."""
    con = _edgelist_connection(
        [(i, 100 + i, "H-3", "X", "c1") for i in range(20)]
        + [(50, 51, "H-1", "X", "c1")]
    )
    calls = call_samples(con, _TWO_SAMPLES, 10.0)
    assert calls["called_sample"].to_list() == ["undetermined"]
    assert calls["hash_enrichment_factor"].to_list() == [20.0]


def test_sample_calling(synthetic_hashed_pxl, synthetic_hashing_mapping, tmp_path):
    """Test the sample calling functionality.

    Args:
        synthetic_hashed_pxl: Synthetic hashed pixel file.
        synthetic_hashing_mapping: Hashing antibody mapping of the synthetic pool.
        tmp_path: Tmp path.
    """
    pxl = read(synthetic_hashed_pxl)
    hashed_antibodies = synthetic_hashing_mapping
    output_folder = tmp_path
    sample_calling(
        input_pxl=pxl,
        hashing_antibody_mapping=hashed_antibodies,
        output_folder=output_folder,
        remove_incompatible=False,
    )

    output_files = list(output_folder.glob("*.dehashed.pxl"))
    # One file per sample, plus the undetermined cells of the unmapped hash index
    assert len(output_files) == len(SAMPLE_NAMES) + 1

    original_counts = pxl.adata().to_df()
    for file in output_files:
        dehashed_pxl = read(file)
        dehashed_adata = dehashed_pxl.adata()
        dehashed_counts = dehashed_adata.to_df()
        sample_name = list(dehashed_pxl.metadata().keys())[0]
        if sample_name == "undetermined":
            assert dehashed_counts.shape[0] == N_UNDETERMINED
            continue
        assert dehashed_counts.shape[0] == N_PER_INDEX
        for ab in hashed_antibodies.antibodies_by_sample[sample_name]:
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
                    hashed_antibodies.hashing_antibodies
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


def test_sample_calling_does_not_strip_suffix_from_non_hash_markers(
    tmp_path: Path,
):
    """Regression test for markers like `PD-1` being mangled to `PD`.

    The dehashing step should only strip `-<hash_index>` for *known hashing*
    antibodies, not for arbitrary biological marker IDs that happen to end
    with `-<digits>`.

    Args:
        tmp_path: Tmp path.
    """
    panel_df = pd.DataFrame(
        [
            {
                "marker_id": "PD-1",
                "control": False,
                "uniprot_id": "P00001",
                "sequence_1": "ATCGATCGAA",
                "sequence_2": "ATCGATCGAC",
            },
            {
                "marker_id": "HashA",
                "control": False,
                "uniprot_id": "P00002",
                "sequence_1": "ATCGATCGAT",
                "sequence_2": "ATCGATCGAG",
            },
            {
                "marker_id": "HashA-1",
                "control": False,
                "uniprot_id": "P00003",
                "sequence_1": "ATCGATCGTT",
                "sequence_2": "ATCGATCGTG",
            },
            {
                "marker_id": "HashB-2",
                "control": False,
                "uniprot_id": "P00004",
                "sequence_1": "ATCGATCGTA",
                "sequence_2": "ATCGATCGTC",
            },
        ]
    ).set_index("marker_id")

    panel = PNAAntibodyPanel.from_metadata(
        df=panel_df,
        metadata=AntibodyPanelMetadata(
            name="test-panel",
            version="0.1.0",
            aliases=["test-panel"],
            description="Synthetic panel for sample-calling dehashing regression test.",
        ),
    )

    # Keep the edgelist graph connected so "stranded node" removal
    # doesn't randomly drop unrelated marker counts in this unit test.
    edgelist = pl.DataFrame(
        {
            "umi1": pl.Series([1, 2, 3], dtype=pl.UInt64),
            "umi2": pl.Series([2, 3, 4], dtype=pl.UInt64),
            "read_count": pl.Series([10, 10, 10], dtype=pl.UInt32),
            "uei_count": pl.Series([5, 5, 5], dtype=pl.UInt32),
            "marker_1": ["PD-1", "PD-1", "HashA-1"],
            "marker_2": ["PD-1", "HashA-1", "HashA-1"],
            "component": ["c1", "c1", "c1"],
        }
    )

    target = tmp_path / "input.pxl"
    with PixelFileWriter(target) as writer:
        writer.write_edgelist(edgelist)
        con = writer.get_connection()
        adata = pna_edgelist_to_anndata(con, panel=panel)
        writer.write_panel(panel)
        writer.write_adata(adata)
        writer.write_metadata(
            {
                "sample_name": "input",
                "version": "0.1.0",
                "panel_name": "custom_panel",
            }
        )

    input_pxl = read(target)
    original_counts = input_pxl.adata().to_df()

    hashing_antibodies = HashedAntibodyMapping(
        mapping={"S1": ["HashA-1"]},
        all_hashing_antibodies=["HashA-1", "HashB-2"],
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sample_calling(
        input_pxl=input_pxl,
        hashing_antibody_mapping=hashing_antibodies,
        output_folder=out_dir,
        remove_incompatible=True,
        enrichment_threshold=1.5,
    )

    output_files = list(out_dir.glob("*.dehashed.pxl"))
    assert len(output_files) == 1

    dehashed_pxl = read(output_files[0])
    dehashed_counts = dehashed_pxl.adata().to_df()

    assert dehashed_counts.loc["c1", "PD-1"] == original_counts.loc["c1", "PD-1"]
    # the output keeps the whole panel, including the collapsed hashing markers
    assert PxlFile(output_files[0]).read_panel() == panel


def test_sample_calling_keeps_collapsed_hash_marker_missing_from_panel(
    tmp_path: Path,
):
    """A collapsed hashing id stays in var when the panel has no such marker."""
    panel_df = pd.DataFrame(
        [
            {
                "marker_id": "PD-1",
                "control": False,
                "uniprot_id": "P00001",
                "sequence_1": "ATCGATCGAA",
                "sequence_2": "ATCGATCGAC",
            },
            {
                "marker_id": "HashA-1",
                "control": False,
                "uniprot_id": "P00003",
                "sequence_1": "ATCGATCGTT",
                "sequence_2": "ATCGATCGTG",
            },
        ]
    ).set_index("marker_id")
    panel = PNAAntibodyPanel.from_metadata(
        df=panel_df,
        metadata=AntibodyPanelMetadata(name="test-panel", version="0.1.0"),
    )
    edgelist = pl.DataFrame(
        {
            "umi1": pl.Series([1, 2, 3], dtype=pl.UInt64),
            "umi2": pl.Series([2, 3, 4], dtype=pl.UInt64),
            "read_count": pl.Series([10, 10, 10], dtype=pl.UInt32),
            "uei_count": pl.Series([5, 5, 5], dtype=pl.UInt32),
            "marker_1": ["PD-1", "PD-1", "HashA-1"],
            "marker_2": ["PD-1", "HashA-1", "HashA-1"],
            "component": ["c1", "c1", "c1"],
        }
    )
    target = tmp_path / "input.pxl"
    with PixelFileWriter(target) as writer:
        writer.write_edgelist(edgelist)
        con = writer.get_connection()
        adata = pna_edgelist_to_anndata(con, panel=panel)
        writer.write_panel(panel)
        writer.write_adata(adata)
        writer.write_metadata({"sample_name": "input", "version": "0.1.0"})

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sample_calling(
        input_pxl=read(target),
        hashing_antibody_mapping=HashedAntibodyMapping(
            mapping={"S1": ["HashA-1"]},
            all_hashing_antibodies=["HashA-1"],
        ),
        output_folder=out_dir,
        remove_incompatible=True,
        enrichment_threshold=1.5,
    )

    dehashed_counts = read(next(out_dir.glob("*.dehashed.pxl"))).adata().to_df()
    assert "HashA" not in panel.markers
    assert "HashA-1" not in dehashed_counts.columns
    assert dehashed_counts.loc["c1", "HashA"] == 3


@pytest.mark.slow
def test_sample_calling_without_uei_count(tmp_path: Path):
    """sample_calling succeeds when the input edgelist has no uei_count column."""
    panel_df = pd.DataFrame(
        [
            {
                "marker_id": "PD-1",
                "control": False,
                "uniprot_id": "P00001",
                "sequence_1": "ATCGATCGAA",
                "sequence_2": "ATCGATCGAC",
            },
            {
                "marker_id": "HashA",
                "control": False,
                "uniprot_id": "P00002",
                "sequence_1": "ATCGATCGAT",
                "sequence_2": "ATCGATCGAG",
            },
            {
                "marker_id": "HashA-1",
                "control": False,
                "uniprot_id": "P00003",
                "sequence_1": "ATCGATCGTT",
                "sequence_2": "ATCGATCGTG",
            },
            {
                "marker_id": "HashB-2",
                "control": False,
                "uniprot_id": "P00004",
                "sequence_1": "ATCGATCGTA",
                "sequence_2": "ATCGATCGTC",
            },
        ]
    ).set_index("marker_id")

    panel = PNAAntibodyPanel.from_metadata(
        df=panel_df,
        metadata=AntibodyPanelMetadata(
            name="test-panel",
            version="0.1.0",
            aliases=["test-panel"],
            description="Synthetic panel for sample-calling without uei_count.",
        ),
    )

    edgelist = pl.DataFrame(
        {
            "umi1": pl.Series([1, 2, 3], dtype=pl.UInt64),
            "umi2": pl.Series([2, 3, 4], dtype=pl.UInt64),
            "read_count": pl.Series([10, 10, 10], dtype=pl.UInt32),
            "marker_1": ["PD-1", "PD-1", "HashA-1"],
            "marker_2": ["PD-1", "HashA-1", "HashA-1"],
            "component": ["c1", "c1", "c1"],
        }
    )
    assert "uei_count" not in edgelist.columns

    target = tmp_path / "input.pxl"
    with PixelFileWriter(target) as writer:
        writer.write_edgelist(edgelist)
        con = writer.get_connection()
        adata = pna_edgelist_to_anndata(con, panel=panel)
        writer.write_panel(panel)
        writer.write_adata(adata)
        writer.write_metadata(
            {
                "sample_name": "input",
                "version": "0.1.0",
                "panel_name": "custom_panel",
            }
        )

    input_pxl = read(target)
    hashing_antibodies = HashedAntibodyMapping(
        mapping={"S1": ["HashA-1"]},
        all_hashing_antibodies=["HashA-1", "HashB-2"],
    )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sample_calling(
        input_pxl=input_pxl,
        hashing_antibody_mapping=hashing_antibodies,
        output_folder=out_dir,
        remove_incompatible=True,
        enrichment_threshold=1.5,
    )

    output_files = list(out_dir.glob("*.dehashed.pxl"))
    assert len(output_files) == 1

    dehashed_edgelist = read(output_files[0]).edgelist().to_polars()
    assert "uei_count" not in dehashed_edgelist.columns
    assert set(dehashed_edgelist.columns) >= {
        "umi1",
        "umi2",
        "read_count",
        "marker_1",
        "marker_2",
        "component",
    }


def test_sample_calling_with_undetermined(
    synthetic_hashed_pxl, synthetic_hashing_mapping, tmp_path
):
    """Test the sample calling functionality.

    Args:
        synthetic_hashed_pxl: Synthetic hashed pixel file.
        synthetic_hashing_mapping: Hashing antibody mapping of the synthetic pool.
        tmp_path: Tmp path.
    """
    enrichment_threshold = ENRICHMENT_THRESHOLD
    pxl = read(synthetic_hashed_pxl)
    output_folder = tmp_path
    sample_calling(
        input_pxl=pxl,
        hashing_antibody_mapping=synthetic_hashing_mapping,
        output_folder=output_folder,
        remove_incompatible=True,
        enrichment_threshold=enrichment_threshold,
    )

    output_files = list(output_folder.glob("*.dehashed.pxl"))
    assert len(output_files) == len(SAMPLE_NAMES) + 1

    for file in output_files:
        dehashed_pxl = read(file)
        dehashed_counts = dehashed_pxl.adata().to_df()
        sample_name = list(dehashed_pxl.metadata().keys())[0]
        if sample_name == "undetermined":
            assert dehashed_counts.shape[0] == N_UNDETERMINED
        else:
            assert dehashed_counts.shape[0] == N_PER_INDEX
            assert all(
                dehashed_pxl.adata().obs["hash_enrichment_factor"]
                >= enrichment_threshold
            )


def _write_pruning_input(path: Path, edges: list[tuple] = PRUNING_EDGES) -> None:
    """Write a pool of (umi1, umi2, marker_1, marker_2, component) edges as an input pxl."""
    panel = _panel(["X", "Y", "H-1", "H-2"], {"H-1", "H-2"})
    edgelist = pl.DataFrame(
        edges,
        schema=["umi1", "umi2", "marker_1", "marker_2", "component"],
        orient="row",
    ).with_columns(
        pl.col("umi1", "umi2").cast(pl.UInt64),
        read_count=pl.lit(1, dtype=pl.UInt32),
    )
    with PixelFileWriter(path) as writer:
        writer.write_edgelist(edgelist)
        writer.write_panel(panel)
        writer.write_adata(pna_edgelist_to_anndata(writer.get_connection(), panel))
        writer.write_metadata({"sample_name": "input", "version": "0.1.0"})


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
        pool_metadata={"panel_name": "kept"},
    )

    assert sorted(result.output_files) == sorted([*SAMPLE_NAMES, "Empty"])
    assert result.null_reasons == {
        "Empty": "No components were called for sample 'Empty'."
    }
    empty = PxlFile(result.output_files["Empty"])
    assert empty.is_null_file()
    assert empty.null_reason() == result.null_reasons["Empty"]
    assert empty.metadata()["panel_name"] == "kept"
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


def _components(rows: list[tuple[str, str, float, int]]) -> pl.DataFrame:
    """Components of a sample calling result: (component, sample, enrichment, reads)."""
    return pl.DataFrame(
        rows,
        schema=["component", "sample", "hash_enrichment_factor", "output_reads"],
        orient="row",
    ).with_columns(
        input_reads=pl.col("output_reads") + 1,
        removed_incompatible_hashes=pl.lit(2),
    )


def test_create_final_report_works_when_no_undetermined_sample():
    """When ``undetermined`` is not a sample, the success rate is 100% and all reads count as output."""
    components = _components(
        [
            ("c1", "PBMC", 10.0, 30),
            ("c2", "PBMC", 9.5, 20),
            ("c3", "Raji", 8.0, 15),
        ]
    )
    report = create_final_report(components, input_reads=30 + 20 + 15)

    assert report.sample_id == "all"
    assert report.product_id == "single-cell-pna"
    assert report.report_type == "sample_calling_total"
    assert report.number_of_components == 3
    assert report.percentage_of_components_successfully_called == 1.0
    assert report.hash_enrichment_factors_per_sample == {
        "PBMC": [10.0, 9.5],
        "Raji": [8.0],
    }
    assert report.input_reads == 30 + 20 + 15
    assert report.output_reads == 30 + 20 + 15


def test_create_final_report_percentage_excludes_undetermined_components():
    """Success rate is 1 minus the fraction of undetermined components.

    Reads in the undetermined sample must not count toward output_reads.
    """
    components = _components(
        [
            ("a", "PBMC", 10.0, 10),
            ("b", "PBMC", 10.0, 20),
            ("c", "PBMC", 10.0, 30),
            ("d", "undetermined", 1.2, 100),
        ]
    )
    report = create_final_report(components, input_reads=10 + 20 + 30 + 100)

    assert report.number_of_components == 4
    assert report.percentage_of_components_successfully_called == pytest.approx(0.75)
    assert report.hash_enrichment_factors_per_sample["PBMC"] == [10.0, 10.0, 10.0]
    assert report.hash_enrichment_factors_per_sample["undetermined"] == [1.2]
    assert report.input_reads == 10 + 20 + 30 + 100
    assert report.output_reads == 10 + 20 + 30


def test_create_final_report_zero_success_when_all_components_undetermined():
    """When every component is undetermined, the success rate and output reads are 0."""
    components = _components(
        [("x", "undetermined", 1.1, 500), ("y", "undetermined", 1.2, 700)]
    )
    report = create_final_report(components, input_reads=1200)

    assert report.number_of_components == 2
    assert report.percentage_of_components_successfully_called == 0.0
    assert report.hash_enrichment_factors_per_sample["undetermined"] == [1.1, 1.2]
    assert report.input_reads == 1200
    # Every read ended up in undetermined, so none count as output.
    assert report.output_reads == 0


def test_create_final_report_raises_without_components():
    """An empty result points at the samplesheet."""
    with pytest.raises(ValueError, match="no components"):
        create_final_report(_components([]), input_reads=0)


def test_create_sample_report_sums_the_sample_components():
    """A sample report counts and sums only that sample's components."""
    components = _components(
        [("a", "PBMC", 10.0, 10), ("b", "PBMC", 12.0, 20), ("c", "Raji", 11.0, 5)]
    )
    report = create_sample_report(components, "PBMC")
    assert report.sample_id == "PBMC"
    assert report.number_of_components == 2
    assert report.number_of_incompatible_hashes_removed == 4
    assert report.input_reads == 32
    assert report.output_reads == 30


def test_create_null_sample_report_is_failed_with_no_counts():
    """A null sample report carries its reason and zero counts."""
    report = create_null_sample_report("S", "why")
    assert report.sample_id == "S"
    assert report.status == "failed"
    assert report.null_reason == "why"
    assert report.number_of_components == 0
    assert report.number_of_incompatible_hashes_removed == 0
    assert report.input_reads == 0
    assert report.output_reads == 0


def test_create_null_final_report_is_failed_for_the_whole_pool():
    """A null final report is failed, covers all samples and carries its reason."""
    report = create_null_final_report("why")
    assert report.sample_id == "all"
    assert report.status == "failed"
    assert report.null_reason == "why"
    assert report.number_of_components == 0
    assert report.hash_enrichment_factors_per_sample == {}


def test_create_sample_reports_covers_components_and_null_samples_sorted():
    """Every sample with components or a null file gets a report, sorted by name."""
    components = _components([("a", "Raji", 10.0, 10), ("b", "undetermined", 1.2, 5)])
    reports = create_sample_reports(components, {"PBMC": "why"})

    assert list(reports) == ["PBMC", "Raji", "undetermined"]
    assert reports["PBMC"].status == "failed"
    assert reports["PBMC"].null_reason == "why"
    assert reports["Raji"].number_of_components == 1
    assert reports["undetermined"].status == "passed"
    assert reports["undetermined"].number_of_components == 1


def test_create_final_report_sorts_the_enrichment_factors_by_component():
    """The factors of a sample follow the component order, whatever the row order."""
    components = _components([("c2", "PBMC", 9.5, 20), ("c1", "PBMC", 10.0, 30)])
    report = create_final_report(components, input_reads=50)
    assert report.hash_enrichment_factors_per_sample["PBMC"] == [10.0, 9.5]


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


def _undetermined(factors: list[float]) -> pl.DataFrame:
    """Components that are all undetermined, with the given enrichment factors."""
    return _components(
        [(f"c{i}", "undetermined", factor, 1) for i, factor in enumerate(factors)]
    )


def test_warn_if_undetermined_has_high_enrichment_logs_when_fraction_above_five_percent(
    caplog,
):
    """More than 5% strictly above the threshold should emit one WARNING.

    Args:
        caplog: Caplog.
    """
    with caplog.at_level(logging.WARNING, logger="pixelator.pna.sample_calling"):
        warn_if_undetermined_has_high_enrichment(
            _undetermined([10.5] * 6 + [1.5] * 94),
            enrichment_threshold=10.0,
        )
    assert len(caplog.records) == 1
    assert caplog.records[0].levelname == "WARNING"
    assert "samplesheet" in caplog.text


def test_warn_if_undetermined_has_high_enrichment_no_log_when_fraction_is_exactly_five_percent(
    caplog,
):
    """The check uses ``> 0.05``, so exactly 5% above threshold must not warn.

    Args:
        caplog: Caplog.
    """
    with caplog.at_level(logging.WARNING, logger="pixelator.pna.sample_calling"):
        warn_if_undetermined_has_high_enrichment(
            _undetermined([10.5] * 5 + [1.5] * 95),
            enrichment_threshold=10.0,
        )
    assert caplog.records == []


def test_warn_if_undetermined_has_high_enrichment_no_log_when_all_at_or_below_threshold(
    caplog,
):
    """Values equal to the threshold are not counted as high enrichment (strict ``>``).

    Args:
        caplog: Caplog.
    """
    with caplog.at_level(logging.WARNING, logger="pixelator.pna.sample_calling"):
        warn_if_undetermined_has_high_enrichment(
            _undetermined([10.0] * 50),
            enrichment_threshold=10.0,
        )
        warn_if_undetermined_has_high_enrichment(
            _undetermined([1.5, 2.5, 5.0]),
            enrichment_threshold=10.0,
        )
    assert caplog.records == []


def test_warn_if_undetermined_has_high_enrichment_logs_for_single_high_value(caplog):
    """One component above threshold is 100% of the undetermined set, which is > 5%.

    Args:
        caplog: Caplog.
    """
    with caplog.at_level(logging.WARNING, logger="pixelator.pna.sample_calling"):
        warn_if_undetermined_has_high_enrichment(
            _undetermined([10.5]),
            enrichment_threshold=10.0,
        )
    assert len(caplog.records) == 1


def test_warn_if_undetermined_has_high_enrichment_no_log_without_undetermined(caplog):
    """A table with no undetermined rows logs nothing, whatever the other samples hold.

    Args:
        caplog: Caplog.
    """
    with caplog.at_level(logging.WARNING, logger="pixelator.pna.sample_calling"):
        warn_if_undetermined_has_high_enrichment(
            _components([("a", "PBMC", 50.0, 10)]),
            enrichment_threshold=10.0,
        )
    assert caplog.records == []
