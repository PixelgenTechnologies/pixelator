"""Tests for the output of the sample calling module.

Copyright © 2026 Pixelgen Technologies AB.
"""

from pathlib import Path

import duckdb
import pandas as pd
import polars as pl

from pixelator.common.config import AntibodyPanelMetadata
from pixelator.pna import read
from pixelator.pna.anndata import pna_edgelist_to_anndata
from pixelator.pna.config.panel import PNAAntibodyPanel
from pixelator.pna.pixeldataset.io import PixelFileWriter, PxlFile
from pixelator.pna.sample_calling import sample_calling
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.output import (
    _markers_after_hash_collapse,
    write_sample_edgelists,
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


def _write_dehashing_input(
    target: Path, panel: PNAAntibodyPanel, *, with_uei_count: bool = True
) -> None:
    """Write a pxl file with one component of three edges over PD-1 and HashA-1.

    The graph is kept connected so that stranded node removal does not drop
    counts that the tests look at.
    """
    columns = {
        "umi1": pl.Series([1, 2, 3], dtype=pl.UInt64),
        "umi2": pl.Series([2, 3, 4], dtype=pl.UInt64),
        "read_count": pl.Series([10, 10, 10], dtype=pl.UInt32),
        "marker_1": ["PD-1", "PD-1", "HashA-1"],
        "marker_2": ["PD-1", "HashA-1", "HashA-1"],
        "component": ["c1", "c1", "c1"],
    }
    if with_uei_count:
        columns["uei_count"] = pl.Series([5, 5, 5], dtype=pl.UInt32)
    with PixelFileWriter(target) as writer:
        writer.write_edgelist(pl.DataFrame(columns))
        adata = pna_edgelist_to_anndata(writer.get_connection(), panel=panel)
        writer.write_panel(panel)
        writer.write_adata(adata)
        writer.write_metadata({"sample_name": "input", "version": "0.1.0"})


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


def _write_edgelists(
    tmp_path: Path, edgelist: pl.DataFrame, hashing_antibodies: set[str]
) -> dict[str, pl.DataFrame]:
    """Run ``write_sample_edgelists`` on ``edgelist`` and read the files back."""
    con = duckdb.connect()
    con.register("final_edgelist", edgelist)
    con.register(
        "calls_frame",
        pl.DataFrame({"component": ["c1", "c2"], "called_sample": ["S1", "S2"]}),
    )
    con.execute("CREATE TABLE calls AS SELECT * FROM calls_frame")
    paths = write_sample_edgelists(con, ["S1", "S2"], hashing_antibodies, tmp_path)
    assert set(paths) == {"S1", "S2"}
    return {sample: pl.read_parquet(path) for sample, path in paths.items()}


def test_write_sample_edgelists_splits_by_sample_and_collapses_hashing_markers(
    tmp_path: Path,
):
    edgelist = pl.DataFrame(
        {
            "umi1": [1, 2, 5],
            "umi2": [2, 3, 6],
            "read_count": [10, 10, 10],
            "uei_count": [5, 5, 5],
            "marker_1": ["PD-1", "PD-1", "HashA-1"],
            "marker_2": ["HashA-1", "PD-1", "PD-1"],
            "component": ["c1", "c1", "c2"],
        }
    )

    result = _write_edgelists(tmp_path, edgelist, {"HashA-1", "HashB-2"})

    assert result["S1"].columns == [
        "umi1",
        "umi2",
        "read_count",
        "uei_count",
        "marker_1",
        "marker_2",
        "component",
    ]
    assert result["S1"]["component"].to_list() == ["c1", "c1"]
    assert result["S1"].sort("umi1")["marker_1"].to_list() == ["PD-1", "PD-1"]
    assert result["S1"].sort("umi1")["marker_2"].to_list() == ["HashA", "PD-1"]
    assert result["S2"]["component"].to_list() == ["c2"]
    assert result["S2"]["marker_1"].to_list() == ["HashA"]
    assert result["S2"]["marker_2"].to_list() == ["PD-1"]
    assert result["S2"]["uei_count"].to_list() == [5]


def test_write_sample_edgelists_without_uei_count(tmp_path: Path):
    edgelist = pl.DataFrame(
        {
            "umi1": [1, 5],
            "umi2": [2, 6],
            "read_count": [10, 10],
            "marker_1": ["PD-1", "HashA-1"],
            "marker_2": ["HashA-1", "PD-1"],
            "component": ["c1", "c2"],
        }
    )

    result = _write_edgelists(tmp_path, edgelist, {"HashA-1"})

    assert "uei_count" not in result["S1"].columns
    assert "called_sample" not in result["S1"].columns
    assert result["S1"]["marker_2"].to_list() == ["HashA"]


def test_write_sample_edgelists_keeps_extra_input_columns(tmp_path: Path):
    edgelist = pl.DataFrame(
        {
            "umi1": [1, 5],
            "umi2": [2, 6],
            "read_count": [10, 10],
            "corrected_read_count": [9, 9],
            "marker_1": ["PD-1", "HashA-1"],
            "marker_2": ["HashA-1", "PD-1"],
            "component": ["c1", "c2"],
        }
    )

    result = _write_edgelists(tmp_path, edgelist, {"HashA-1"})

    assert result["S1"]["corrected_read_count"].to_list() == [9]


def test_sample_calling_does_not_strip_suffix_from_non_hash_markers(
    tmp_path: Path,
):
    """Regression test for markers like `PD-1` being mangled to `PD`.

    The dehashing step should only strip `-<hash_index>` for *known hashing*
    antibodies, not for arbitrary biological marker IDs that happen to end
    with `-<digits>`.
    """
    panel = _panel(["PD-1", "HashA", "HashA-1", "HashB-2"], {"HashA-1", "HashB-2"})
    target = tmp_path / "input.pxl"
    _write_dehashing_input(target, panel)
    input_pxl = read(target)
    original_counts = input_pxl.adata().to_df()

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sample_calling(
        input_pxl=input_pxl,
        hashing_antibody_mapping=HashedAntibodyMapping(
            mapping={"S1": ["HashA-1"]},
            all_hashing_antibodies=["HashA-1", "HashB-2"],
        ),
        output_folder=out_dir,
        remove_incompatible=True,
        enrichment_threshold=1.5,
    )

    output_files = list(out_dir.glob("*.dehashed.pxl"))
    assert len(output_files) == 1

    dehashed_counts = read(output_files[0]).adata().to_df()
    assert dehashed_counts.loc["c1", "PD-1"] == original_counts.loc["c1", "PD-1"]
    # the output keeps the whole panel, including the collapsed hashing markers
    assert PxlFile(output_files[0]).read_panel() == panel


def test_sample_calling_keeps_collapsed_hash_marker_missing_from_panel(
    tmp_path: Path,
):
    """A collapsed hashing id stays in var when the panel has no such marker."""
    panel = _panel(["PD-1", "HashA-1"], {"HashA-1"})
    target = tmp_path / "input.pxl"
    _write_dehashing_input(target, panel)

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


def test_sample_calling_without_uei_count(tmp_path: Path):
    """sample_calling succeeds when the input edgelist has no uei_count column."""
    panel = _panel(["PD-1", "HashA", "HashA-1", "HashB-2"], {"HashA-1", "HashB-2"})
    target = tmp_path / "input.pxl"
    _write_dehashing_input(target, panel, with_uei_count=False)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    sample_calling(
        input_pxl=read(target),
        hashing_antibody_mapping=HashedAntibodyMapping(
            mapping={"S1": ["HashA-1"]},
            all_hashing_antibodies=["HashA-1", "HashB-2"],
        ),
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
