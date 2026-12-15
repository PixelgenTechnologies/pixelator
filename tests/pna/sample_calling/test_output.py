"""Tests for the output of the sample calling module.

Copyright © 2026 Pixelgen Technologies AB.
"""

from pathlib import Path

import duckdb
import polars as pl

from pixelator.pna import read
from pixelator.pna.pixeldataset.io import PxlFile
from pixelator.pna.sample_calling import sample_calling
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.output import (
    _markers_after_hash_collapse,
    write_sample_edgelists,
)
from tests.pna.sample_calling.synthetic_data import build_panel, write_input_pxl

# One component of three edges over PD-1 and HashA-1. The graph is kept connected
# so that stranded node removal does not drop the counts that the tests look at.
_DEHASHING_EDGES = [
    (1, 2, "PD-1", "PD-1", "c1"),
    (2, 3, "PD-1", "HashA-1", "c1"),
    (3, 4, "HashA-1", "HashA-1", "c1"),
]


def test_markers_after_hash_collapse_appends_missing_bases():
    """Hashing clones drop out, and each new collapsed base is appended once, sorted."""
    panel = build_panel(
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
    panel = build_panel(["PD-1", "HashA", "HashA-1", "HashB-2"], {"HashA-1", "HashB-2"})
    target = tmp_path / "input.pxl"
    write_input_pxl(target, _DEHASHING_EDGES, panel, uei_count=True)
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
    panel = build_panel(["PD-1", "HashA-1"], {"HashA-1"})
    target = tmp_path / "input.pxl"
    write_input_pxl(target, _DEHASHING_EDGES, panel, uei_count=True)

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
    panel = build_panel(["PD-1", "HashA", "HashA-1", "HashB-2"], {"HashA-1", "HashB-2"})
    target = tmp_path / "input.pxl"
    write_input_pxl(target, _DEHASHING_EDGES, panel)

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
