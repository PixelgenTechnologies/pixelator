"""Tests for removing incompatible hashing UMIs and the pieces they leave behind.

Copyright © 2026 Pixelgen Technologies AB.
"""

import duckdb
import networkx as nx
import numpy as np
import polars as pl
import pytest

from pixelator.pna.sample_calling.calling import call_samples
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.pruning import FINAL_EDGELIST_VIEW, prune_components
from tests.pna.sample_calling.pruning_data import PRUNING_EDGES, PRUNING_MAPPING


def _connection(rows: list[tuple]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE edgelist (umi1 UBIGINT, umi2 UBIGINT, marker_1 VARCHAR, "
        "marker_2 VARCHAR, component VARCHAR)"
    )
    con.executemany("INSERT INTO edgelist VALUES (?, ?, ?, ?, ?)", rows)
    return con


def _prune(rows, mapping, tmp_path, batch_edges=1000, threshold=1.5):
    con = _connection(rows)
    call_samples(con, mapping, threshold)
    stats = prune_components(con, tmp_path, "undetermined", batch_edges)
    final = con.execute(
        f"SELECT umi1, umi2, marker_1, marker_2, component FROM {FINAL_EDGELIST_VIEW} "
        "ORDER BY ALL"
    ).fetchall()
    return final, stats


@pytest.mark.parametrize("batch_edges", [1, 3, 1000])
def test_prune_components_removes_incompatible_stranded_and_orphaned(
    tmp_path, batch_edges
):
    """The hand-worked pool loses exactly the expected edges, whatever the batch size."""
    final, stats = _prune(PRUNING_EDGES, PRUNING_MAPPING, tmp_path, batch_edges)

    expected = sorted(
        row
        for row in PRUNING_EDGES
        if row[4] != "c1" or (row[1] == 101 and row[2] != "H-2")
    )
    assert final == expected
    assert stats.to_dicts() == [
        {
            "component": "c1",
            "removed_incompatible_hashes": 2,
            "removed_stranded_nodes": 4,
            "total_removed_in_sample_calling": 6,
        }
    ]
    assert list(tmp_path.iterdir()) == [tmp_path / "filtered_edgelist.parquet"]


def test_prune_components_drops_a_component_without_edges_left(tmp_path):
    """A component made only of incompatible edges has no edges left."""
    rows = [(i, 100 + i, "H-1", "X", "c1") for i in range(5)] + [
        (9, 109, "H-2", "X", "c1"),
        (40, 400, "H-1", "H-2", "c2"),
        (41, 400, "H-1", "H-2", "c2"),
    ]
    mapping = HashedAntibodyMapping(
        {"A": ["H-1"], "B": ["H-2"]}, all_hashing_antibodies=["H-1", "H-2"]
    )
    final, stats = _prune(rows, mapping, tmp_path, threshold=1.0)
    assert {row[4] for row in final} == {"c1"}
    assert stats.filter(pl.col("component") == "c2").row(0, named=True) == {
        "component": "c2",
        "removed_incompatible_hashes": 1,
        "removed_stranded_nodes": 2,
        "total_removed_in_sample_calling": 3,
    }


def test_prune_components_keeps_one_of_two_equal_pieces(tmp_path):
    """Two equally large pieces: one is kept, and always the same one."""
    rows = [
        (1, 101, "H-1", "X", "c1"),
        (2, 101, "H-1", "X", "c1"),
        (3, 101, "H-2", "X", "c1"),
        (3, 102, "H-2", "X", "c1"),
        (4, 102, "H-1", "X", "c1"),
        (5, 102, "H-1", "X", "c1"),
    ]
    mapping = HashedAntibodyMapping(
        {"A": ["H-1"], "B": ["H-2"]}, all_hashing_antibodies=["H-1", "H-2"]
    )
    results = {
        tuple(_prune(rows, mapping, tmp_path / str(i))[0])
        for i in range(3)
        if (tmp_path / str(i)).mkdir() is None
    }
    assert len(results) == 1
    (final,) = results
    assert {row[1] for row in final} in ({101}, {102})
    assert len(final) == 2


def test_prune_components_matches_networkx(tmp_path):
    """On random connected components, the kept edges are those of the largest piece."""
    rng = np.random.default_rng(1)
    rows = []
    for c in range(30):
        n_edges = int(rng.integers(5, 40))
        umi1 = rng.integers(0, 15, n_edges) + 1000 * c
        umi2 = rng.integers(0, 15, n_edges) + 1000 * c + 500
        # One marker per UMI, as in real data. Every third component leans to B.
        hash_mix = [0.1, 0.5, 0.4] if c % 3 == 0 else [0.5, 0.1, 0.4]
        marker_of = {
            int(u): str(m)
            for u, m in zip(
                range(1000 * c, 1000 * c + 15),
                rng.choice(["H-1", "H-2", "X"], 15, p=hash_mix),
            )
        }
        component = sorted(
            {
                (int(u), int(v), marker_of[int(u)], "X", f"c{c:02d}")
                for u, v in zip(umi1, umi2)
            }
        )
        # Input components are always connected: keep the largest piece only.
        pieces = nx.connected_components(nx.Graph((r[0], r[1]) for r in component))
        largest = max(pieces, key=lambda piece: (len(piece), -min(piece)))
        rows += [r for r in component if r[0] in largest]
    rows = sorted(rows)
    mapping = HashedAntibodyMapping(
        {"A": ["H-1"], "B": ["H-2"]}, all_hashing_antibodies=["H-1", "H-2"]
    )
    con = _connection(rows)
    calls = dict(
        call_samples(con, mapping, 1.5).select("component", "called_sample").rows()
    )
    prune_components(con, tmp_path, "undetermined", batch_edges=50)
    final = con.execute(
        f"SELECT umi1, umi2, marker_1, marker_2, component FROM {FINAL_EDGELIST_VIEW} "
        "ORDER BY ALL"
    ).fetchall()
    incompatible = {"A": "H-2", "B": "H-1", "undetermined": None}

    expected = []
    tied = set()
    for c in sorted({row[4] for row in rows}):
        kept = [r for r in rows if r[4] == c and r[2] != incompatible[calls[c]]]
        graph = nx.Graph((r[0], r[1]) for r in kept)
        if graph.number_of_nodes() == 0:
            continue
        pieces = sorted(nx.connected_components(graph), key=len, reverse=True)
        if len(pieces) > 1 and len(pieces[0]) == len(pieces[1]):
            # Either piece may be kept; only untied components are compared.
            tied.add(c)
            continue
        expected += [r for r in kept if r[0] in pieces[0]]
    assert len(tied) < 5
    assert set(calls.values()) == {"A", "B", "undetermined"}
    assert [r for r in final if r[4] not in tied] == sorted(expected)
