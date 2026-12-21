"""Copyright © 2025 Pixelgen Technologies AB."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl
import pytest

from pixelator.pna.graph import community_detection
from pixelator.pna.graph.community_detection import (
    RefinementOptions,
    StagedRefinementOptions,
    calculate_post_recovery_component_statistics,
    list_hive_partitions,
    refine_component,
    run_leiden_refinement,
)
from pixelator.pna.graph.component_recovery_utils import (
    write_hive_partitioned_edgelist_without_out_of_size_bound_components,
)
from pixelator.pna.graph.report import GraphStatistics
from pixelator.pna.utils.duckdb_utils import DuckdbPerThreadMemoryError


def test_calculate_post_recovery_component_statistics():
    """Edgelist stats: n_umi = n_unique(umi1) + n_unique(umi2) per component."""
    # Component A: two edges sharing umi1=1 and distinct umi2 → n_umi = 1 + 2 = 3, n_edges = 2
    # Component B: one edge → n_umi = 1 + 1 = 2, n_edges = 1
    edgelist = pl.DataFrame(
        {
            "umi1": [1, 1, 100],
            "umi2": [10, 11, 200],
            "component": ["A", "A", "B"],
        }
    )
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
        path = Path(f.name)
    try:
        edgelist.write_parquet(path)
        stats = GraphStatistics()
        out = calculate_post_recovery_component_statistics(path, stats)
    finally:
        path.unlink(missing_ok=True)

    assert out.component_count_post_recovery == 2
    assert out.edge_count_post_recovery == 3
    assert out.node_count_post_recovery == 5  # 3 + 2
    assert out.fraction_nodes_in_largest_component_post_recovery == pytest.approx(3 / 5)


def test_calculate_post_recovery_component_statistics_includes_discarded_large_components():
    """Components discarded early for being too large still count toward "largest component"."""
    edgelist = pl.DataFrame(
        {
            "umi1": [1, 1, 100],
            "umi2": [10, 11, 200],
            "component": ["A", "A", "B"],
        }
    )
    # Discarded upstream for being too large; its edges are gone, only its size is known.
    discarded_large_components = pl.DataFrame(
        {
            "component": ["huge"],
            "n_umi": pl.Series([1000], dtype=pl.UInt32),
            "n_edges": pl.Series([5000], dtype=pl.UInt32),
        }
    )
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
        path = Path(f.name)
    try:
        edgelist.write_parquet(path)
        stats = GraphStatistics()
        out = calculate_post_recovery_component_statistics(
            path, stats, discarded_large_components=discarded_large_components
        )
    finally:
        path.unlink(missing_ok=True)

    assert out.component_count_post_recovery == 3
    assert out.fraction_nodes_in_largest_component_post_recovery == pytest.approx(
        1000 / 1005
    )


def test_calculate_post_recovery_component_statistics_with_real_discarded_frame(
    tmp_path: Path,
):
    """The discarded-components frame produced upstream must concat with n_edges from pl.len().

    Regression test for a schema mismatch (Int64 vs UInt32) between the two `n_edges`
    columns being concatenated.
    """
    edgelist = pl.DataFrame(
        {
            "umi1": [1, 1, 100],
            "umi2": [10, 11, 200],
            "component": ["A", "A", "B"],
        }
    )
    kept_path = tmp_path / "edgelist.parquet"
    edgelist.write_parquet(kept_path)

    # A component large enough to be pruned upstream, producing the real
    # discarded-components frame (as returned by community detection).
    partitioned = tmp_path / "partitioned_edgelist.parquet"
    pl.DataFrame(
        {
            "component": ["huge", "huge"],
            "umi1": ["a", "c"],
            "umi2": ["b", "d"],
        }
    ).write_parquet(partitioned)
    _, discarded_large_components = (
        write_hive_partitioned_edgelist_without_out_of_size_bound_components(
            input_edgelist_path=partitioned,
            min_component_size_to_prune=0,
            max_component_size_to_prune=3,
            working_dir=tmp_path,
        )
    )

    stats = GraphStatistics()
    out = calculate_post_recovery_component_statistics(
        kept_path, stats, discarded_large_components=discarded_large_components
    )

    assert out.component_count_post_recovery == 3
    assert out.edge_count_post_recovery == 5


@patch("pixelator.pna.utils.duckdb_utils.duckdb.connect")
def test_run_leiden_refinement_raises_when_not_enough_memory_for_duckdb_workers(
    mock_connect: MagicMock,
) -> None:
    """DuckDB memory split across workers must leave at least 1 MiB per thread.

    Args:
        mock_connect: Mock connect.
    """
    mock_con = MagicMock()
    mock_connect.return_value.__enter__.return_value = mock_con
    mock_connect.return_value.__exit__.return_value = None
    mock_con.execute.return_value.fetchone.return_value = ("1000 B",)

    component_sizes = pl.DataFrame(
        {
            "component": pl.Series(dtype=pl.Utf8),
            "n_umi": pl.Series(dtype=pl.UInt32),
        }
    )

    with pytest.raises(
        DuckdbPerThreadMemoryError, match="Not enough memory to share DuckDB work"
    ):
        run_leiden_refinement(
            component_edgelists_path=Path("/nonexistent/edgelists"),
            refinement_options=StagedRefinementOptions(),
            component_stats=GraphStatistics(),
            component_sizes=component_sizes,
            max_workers=10_000,
        )


def _make_bipartite_clique_edges(
    start_a: int, start_b: int, n_a: int, n_b: int
) -> list[tuple[int, int]]:
    """Build all edges of a complete bipartite graph K_{n_a, n_b}."""
    return [(start_a + i, start_b + j) for i in range(n_a) for j in range(n_b)]


def _write_hive_partition(
    base_dir: Path,
    component_id: str,
    edges: list[tuple[int, int]],
    *,
    n_files: int = 1,
) -> Path:
    """Write a hive-partitioned component edgelist split across ``n_files`` parquet files."""
    partition_dir = base_dir / f"component={component_id}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = max(1, (len(edges) + n_files - 1) // n_files)
    for idx in range(n_files):
        chunk = edges[idx * chunk_size : (idx + 1) * chunk_size]
        df = pl.DataFrame(
            {
                "umi1": pl.Series([u for u, _ in chunk], dtype=pl.UInt64),
                "umi2": pl.Series([v for _, v in chunk], dtype=pl.UInt64),
            }
        )
        df.write_parquet(partition_dir / f"data_{idx}.parquet")
    return partition_dir


def test_refine_component_splits_weakly_connected_clusters(tmp_path: Path) -> None:
    """Native Leiden splits two dense clusters connected by a single bridge edge."""
    cluster1 = _make_bipartite_clique_edges(0, 100, 10, 10)
    cluster2 = _make_bipartite_clique_edges(1000, 1100, 10, 10)
    bridge = [(0, 1100)]
    partition_dir = _write_hive_partition(
        tmp_path, "comp0", cluster1 + cluster2 + bridge
    )

    comp_sizes, n_removed, discard_sizes = refine_component(
        component_id="comp0",
        component_edgelists_path=tmp_path,
        refinement_options=RefinementOptions(
            leiden_resolution=0.5,
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            min_component_size_to_prune=10,
        ),
    )

    assert n_removed == 1
    assert sorted(comp_sizes.tolist()) == [20, 20]
    assert discard_sizes.empty
    assert not partition_dir.exists()
    assert len(list_hive_partitions(tmp_path)) == 2


def test_refine_component_handles_multiple_parquet_files_in_partition(
    tmp_path: Path,
) -> None:
    """A hive partition split across multiple parquet files still refines cleanly."""
    cluster1 = _make_bipartite_clique_edges(0, 100, 10, 10)
    cluster2 = _make_bipartite_clique_edges(1000, 1100, 10, 10)
    bridge = [(0, 1100)]
    partition_dir = _write_hive_partition(
        tmp_path, "comp0", cluster1 + cluster2 + bridge, n_files=2
    )

    comp_sizes, n_removed, discard_sizes = refine_component(
        component_id="comp0",
        component_edgelists_path=tmp_path,
        refinement_options=RefinementOptions(
            leiden_resolution=0.5,
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            min_component_size_to_prune=10,
        ),
    )

    assert n_removed == 1
    assert sorted(comp_sizes.tolist()) == [20, 20]
    assert discard_sizes.empty
    assert not partition_dir.exists()
    assert len(list_hive_partitions(tmp_path)) == 2


def test_refine_component_merges_when_crossing_edges_exceed_threshold(
    tmp_path: Path,
) -> None:
    """Communities with >= max_edges_to_remove crossing edges are merged back together."""
    cluster1 = _make_bipartite_clique_edges(0, 100, 10, 10)
    cluster2 = _make_bipartite_clique_edges(1000, 1100, 10, 10)
    bridges = [(0, 1100), (1, 1101), (2, 1102)]
    partition_dir = _write_hive_partition(
        tmp_path, "comp0", cluster1 + cluster2 + bridges
    )

    comp_sizes, n_removed, discard_sizes = refine_component(
        component_id="comp0",
        component_edgelists_path=tmp_path,
        refinement_options=RefinementOptions(
            leiden_resolution=0.5,
            max_edges_to_remove=3,
            max_edges_to_remove_relative=None,
            min_component_size_to_prune=10,
        ),
    )

    assert comp_sizes.empty
    assert n_removed == 0
    assert discard_sizes.empty
    assert partition_dir.exists()


def test_refine_component_prunes_small_fragments(tmp_path: Path) -> None:
    """Sub-components below min_component_size_to_prune are discarded and not written."""
    large_cluster = _make_bipartite_clique_edges(0, 100, 15, 15)  # 30 UMIs
    small_cluster = _make_bipartite_clique_edges(1000, 1100, 6, 6)  # 12 UMIs
    bridge = [(0, 1100)]
    partition_dir = _write_hive_partition(
        tmp_path, "comp0", large_cluster + small_cluster + bridge
    )

    comp_sizes, n_removed, discard_sizes = refine_component(
        component_id="comp0",
        component_edgelists_path=tmp_path,
        refinement_options=RefinementOptions(
            leiden_resolution=0.5,
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            min_component_size_to_prune=15,
        ),
    )

    assert n_removed == 1
    assert comp_sizes.tolist() == [30]
    assert discard_sizes.tolist() == [12]
    assert not partition_dir.exists()
    assert len(list_hive_partitions(tmp_path)) == 1


def test_refine_component_no_split_on_single_dense_cluster(tmp_path: Path) -> None:
    """A single dense cluster at low resolution is not split and keeps its partition."""
    cluster = _make_bipartite_clique_edges(0, 100, 10, 10)
    partition_dir = _write_hive_partition(tmp_path, "comp0", cluster)

    comp_sizes, n_removed, discard_sizes = refine_component(
        component_id="comp0",
        component_edgelists_path=tmp_path,
        refinement_options=RefinementOptions(
            leiden_resolution=0.01,
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            min_component_size_to_prune=10,
        ),
    )

    assert comp_sizes.empty
    assert n_removed == 0
    assert discard_sizes.empty
    assert partition_dir.exists()


def test_refine_component_empty_partition(tmp_path: Path) -> None:
    """An empty partition returns empty results without failing."""
    partition_dir = _write_hive_partition(tmp_path, "comp0", [])

    comp_sizes, n_removed, discard_sizes = refine_component(
        component_id="comp0",
        component_edgelists_path=tmp_path,
        refinement_options=RefinementOptions(
            leiden_resolution=0.5,
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            min_component_size_to_prune=10,
        ),
    )

    assert comp_sizes.empty
    assert n_removed == 0
    assert discard_sizes.empty
    assert partition_dir.exists()


def test_refine_component_runs_in_memory_without_temp_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`refine_component` calls `run_leiden_from_edges` in memory with no temp parquet files."""
    cluster1 = _make_bipartite_clique_edges(0, 100, 10, 10)
    cluster2 = _make_bipartite_clique_edges(1000, 1100, 10, 10)
    bridge = [(0, 1100)]
    partition_dir = _write_hive_partition(
        tmp_path, "comp0", cluster1 + cluster2 + bridge, n_files=2
    )

    real_run_leiden = community_detection.run_leiden_from_edges
    calls: list[tuple[np.dtype, np.dtype, int]] = []

    def _spy_run_leiden(*, umi1, umi2, **kwargs):
        calls.append((umi1.dtype, umi2.dtype, len(umi1)))
        return real_run_leiden(umi1=umi1, umi2=umi2, **kwargs)

    def _forbid_io(*args, **kwargs):
        raise AssertionError("Unexpected temporary file or parquet I/O during Leiden")

    monkeypatch.setattr(community_detection, "run_leiden_from_edges", _spy_run_leiden)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", _forbid_io)
    monkeypatch.setattr(pl.DataFrame, "write_parquet", _forbid_io)
    monkeypatch.setattr(pl, "read_parquet", _forbid_io)

    comp_sizes, n_removed, discard_sizes = refine_component(
        component_id="comp0",
        component_edgelists_path=tmp_path,
        refinement_options=RefinementOptions(
            leiden_resolution=0.5,
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            min_component_size_to_prune=10,
        ),
    )

    assert calls == [(np.dtype("uint64"), np.dtype("uint64"), 201)]
    assert n_removed == 1
    assert sorted(comp_sizes.tolist()) == [20, 20]
    assert discard_sizes.empty
    assert not partition_dir.exists()


def test_refine_component_handles_high_bit_uint64_umis(tmp_path: Path) -> None:
    """High-bit uint64 UMIs (>= 2**63) refine cleanly through in-memory Leiden."""
    base = 1 << 63
    cluster1 = _make_bipartite_clique_edges(base, base + 100, 10, 10)
    cluster2 = _make_bipartite_clique_edges(base + 1000, base + 1100, 10, 10)
    bridge = [(base, base + 1100)]
    partition_dir = _write_hive_partition(
        tmp_path, "comp0", cluster1 + cluster2 + bridge
    )

    comp_sizes, n_removed, discard_sizes = refine_component(
        component_id="comp0",
        component_edgelists_path=tmp_path,
        refinement_options=RefinementOptions(
            leiden_resolution=0.5,
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            min_component_size_to_prune=10,
        ),
    )

    assert n_removed == 1
    assert sorted(comp_sizes.tolist()) == [20, 20]
    assert discard_sizes.empty
    assert not partition_dir.exists()
