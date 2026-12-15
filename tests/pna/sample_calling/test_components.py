"""Tests for the table of components left after sample calling.

Copyright © 2026 Pixelgen Technologies AB.
"""

import duckdb
import pandas as pd

from pixelator.pna import read
from pixelator.pna.sample_calling.calling import call_samples
from pixelator.pna.sample_calling.components import (
    build_components,
    count_input_reads,
    count_original_hashes,
)
from pixelator.pna.sample_calling.pruning import REMOVAL_COLUMNS, prune_components
from tests.pna.sample_calling.edgelist_data import TWO_SAMPLES, edgelist_connection
from tests.pna.sample_calling.pruning_data import PRUNING_MAPPING


def _read_count_connection(rows: list[tuple]) -> duckdb.DuckDBPyConnection:
    """A connection whose ``edgelist`` has rows of (umi1, umi2, marker_1, marker_2, component, read_count)."""
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE edgelist (umi1 UBIGINT, umi2 UBIGINT, marker_1 VARCHAR, "
        "marker_2 VARCHAR, component VARCHAR, read_count UINTEGER)"
    )
    if rows:
        con.executemany("INSERT INTO edgelist VALUES (?, ?, ?, ?, ?, ?)", rows)
    return con


# c1 is called A and loses the edge of its incompatible H-2 UMI 4.
# c2 is called B and loses every edge, as they all touch the incompatible H-1 UMI 400.
# a0 is undetermined (tied hashes) and keeps all its edges.
READ_COUNT_EDGES = [
    (1, 101, "H-1", "X", "c1", 2),
    (2, 101, "H-1", "X", "c1", 3),
    (3, 101, "H-1", "X", "c1", 5),
    (4, 102, "H-2", "X", "c1", 7),
    (40, 400, "H-2", "H-1", "c2", 11),
    (41, 400, "H-2", "H-1", "c2", 13),
    (42, 400, "H-2", "H-1", "c2", 17),
    (5, 501, "H-1", "X", "a0", 19),
    (6, 501, "H-2", "X", "a0", 23),
]


def _called_and_pruned(rows, tmp_path):
    con = _read_count_connection(rows)
    call_samples(con, PRUNING_MAPPING, 1.5)
    removal = prune_components(con, tmp_path, "undetermined", batch_edges=1)
    return con, removal


def test_build_components_drops_removed_components_and_zero_fills(tmp_path):
    """A component without edges left is absent, one that lost nothing has no removal."""
    con, removal = _called_and_pruned(READ_COUNT_EDGES, tmp_path)

    components = build_components(con, removal)

    assert components.columns == [
        "component",
        "hash_enrichment_factor",
        "sample",
        "input_reads",
        "output_reads",
        *REMOVAL_COLUMNS,
    ]
    # Sorted by sample, then component: c1 (A) comes before a0 (undetermined)
    assert components["component"].to_list() == ["c1", "a0"]
    assert components["sample"].to_list() == ["A", "undetermined"]
    c1, a0 = components.iter_rows(named=True)
    assert c1["input_reads"] == 2 + 3 + 5 + 7
    assert c1["output_reads"] < c1["input_reads"]
    assert c1["total_removed_in_sample_calling"] > 0
    assert a0["input_reads"] == a0["output_reads"] == 19 + 23
    assert [a0[column] for column in REMOVAL_COLUMNS] == [0, 0, 0]


def test_count_input_reads_includes_removed_components(tmp_path):
    """The input reads count every component, including the one with no edges left."""
    con, removal = _called_and_pruned(READ_COUNT_EDGES, tmp_path)

    components = build_components(con, removal)

    total = sum(row[-1] for row in READ_COUNT_EDGES)
    assert count_input_reads(con) == total
    assert count_input_reads(con) > components["input_reads"].sum()


def test_count_input_reads_of_an_empty_edgelist_is_zero():
    assert count_input_reads(_read_count_connection([])) == 0


def test_count_original_hashes_counts_both_sides_and_includes_every_antibody():
    """Each hashing antibody has a column counting its UMIs on both sides, and 0 where it is missing."""
    con = edgelist_connection(
        [
            (1, 2, "H-1", "X", "c1"),  # a umi1 carrying H-1
            (1, 3, "H-1", "X", "c1"),  # a repeated UMI counts once
            (4, 5, "X", "H-1", "c1"),  # a umi2 carrying H-1
            (3, 4, "X", "H-2", "c2"),
            (5, 6, "X", "Y", "c3"),  # no hashing antibody
        ]
    )
    call_samples(con, TWO_SAMPLES, 1.5)

    counts = count_original_hashes(con, {"H-1", "H-2", "H-3"})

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
        call_samples(con, synthetic_hashing_mapping, 1.5)
        counts = count_original_hashes(
            con, synthetic_hashing_mapping.hashing_antibodies
        ).to_pandas()
    counts = counts.set_index("component").rename(
        columns=lambda c: c.removeprefix("original_hash_counts_")
    )
    expected = matrix[sorted(synthetic_hashing_mapping.hashing_antibodies)]
    pd.testing.assert_frame_equal(
        counts.loc[expected.index], expected, check_dtype=False, check_names=False
    )
