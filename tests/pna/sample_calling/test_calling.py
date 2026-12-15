"""Tests for the calling of samples from hashing antibody counts.

Copyright © 2026 Pixelgen Technologies AB.
"""

import numpy as np
import pandas as pd
import polars as pl

from pixelator.pna import read
from pixelator.pna.sample_calling.calling import call_samples
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from tests.pna.sample_calling.edgelist_data import TWO_SAMPLES, edgelist_connection
from tests.pna.sample_calling.synthetic_data import (
    ALL_HASHING_ANTIBODIES,
    N_CELLS,
    N_PER_INDEX,
    SAMPLE_NAMES,
)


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


def test_call_samples_counts_hashing_umis_on_both_sides():
    """A hashing antibody on a umi1 and on a umi2 counts two UMIs, as in the counts."""
    con = edgelist_connection([(1, 2, "H-1", "X", "c1"), (3, 4, "X", "H-1", "c1")])
    calls = call_samples(con, TWO_SAMPLES, 1.5)
    assert calls.row(0, named=True) == {
        "component": "c1",
        "hash_enrichment_factor": 2.0,
        "called_sample": "A",
    }


def test_call_samples_divides_by_one_when_second_count_is_zero():
    """With no competing hash, the enrichment factor is the top count."""
    con = edgelist_connection([(i, 100 + i, "H-2", "X", "c1") for i in range(3)])
    calls = call_samples(con, TWO_SAMPLES, 10.0)
    assert calls["hash_enrichment_factor"].to_list() == [3.0]
    assert calls["called_sample"].to_list() == ["undetermined"]
    assert call_samples(con, TWO_SAMPLES, 3.0)["called_sample"].to_list() == ["B"]


def test_call_samples_keeps_components_without_hashing_umis():
    """A component without hashing UMIs has enrichment 0 and is undetermined."""
    con = edgelist_connection([(1, 2, "X", "X", "c1"), (3, 4, "H-1", "X", "c2")])
    calls = call_samples(con, TWO_SAMPLES, 0.0, undetermined_sample_name="u")
    assert calls.to_dicts() == [
        {"component": "c1", "hash_enrichment_factor": 0.0, "called_sample": "u"},
        {"component": "c2", "hash_enrichment_factor": 1.0, "called_sample": "A"},
    ]


def test_call_samples_breaks_ties_by_sample_name():
    """Equal top counts are broken by sample name, whatever the mapping order."""
    mapping = HashedAntibodyMapping(
        {"B": ["H-2"], "A": ["H-1"]}, all_hashing_antibodies=["H-1", "H-2"]
    )
    con = edgelist_connection([(1, 2, "H-1", "H-2", "c1")])
    calls = call_samples(con, mapping, 1.0)
    assert calls["called_sample"].to_list() == ["A"]
    assert calls["hash_enrichment_factor"].to_list() == [1.0]


def test_call_samples_unmapped_hashes_compete_as_undetermined():
    """Unmapped hashing antibodies win as the undetermined sample."""
    con = edgelist_connection(
        [(i, 100 + i, "H-3", "X", "c1") for i in range(20)]
        + [(50, 51, "H-1", "X", "c1")]
    )
    calls = call_samples(con, TWO_SAMPLES, 10.0)
    assert calls["called_sample"].to_list() == ["undetermined"]
    assert calls["hash_enrichment_factor"].to_list() == [20.0]


def test_call_samples_counts_a_umi_on_several_edges_once():
    """A hashing UMI on several edges counts once, as in the count matrix."""
    con = edgelist_connection(
        [(1, 2, "H-1", "X", "c1"), (1, 3, "H-1", "X", "c1"), (4, 5, "H-2", "X", "c1")]
    )
    calls = call_samples(con, TWO_SAMPLES, 1.0)
    assert calls["hash_enrichment_factor"].to_list() == [1.0]
