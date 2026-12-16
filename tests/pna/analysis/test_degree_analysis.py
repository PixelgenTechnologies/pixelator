"""Tests for the node degree analysis.

Copyright © 2026 Pixelgen Technologies AB.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from pixelator.pna.analysis.graph_noise_analysis import (
    DegreeAnalysis,
    summarize_node_degrees,
)
from pixelator.pna.analysis_engine import AnalysisManager
from pixelator.pna.pixeldataset import PNAPixelDataset
from pixelator.pna.pixeldataset.io import PxlFile


def _histogram(degrees, node_type: str) -> dict[int, int]:
    rows = degrees[degrees["node_type"] == node_type]
    return dict(zip(rows["degree"], rows["n_nodes"]))


def test_summarize_node_degrees_counts_distinct_partners():
    """The degree of a node is its number of distinct partners.

    umi1=1 is linked to umi2=10 twice (with different markers) and to umi2=20
    once, so its degree is 2, not 3.
    """
    edgelist = pl.LazyFrame(
        {
            "marker_1": ["A", "B", "A", "C"],
            "marker_2": ["B", "A", "C", "D"],
            "umi1": [1, 1, 1, 2],
            "umi2": [10, 10, 20, 10],
        }
    )

    degrees = summarize_node_degrees(edgelist)

    assert list(degrees.columns) == ["node_type", "degree", "n_nodes"]
    # umi1: 1 -> {10, 20}, 2 -> {10}
    assert _histogram(degrees, "umi1") == {1: 1, 2: 1}
    # umi2: 10 -> {1, 2}, 20 -> {1}
    assert _histogram(degrees, "umi2") == {1: 1, 2: 1}


@pytest.fixture(name="degree_analysis_result")
def degree_analysis_result_fixture(synthetic_analysis_pxl_file: Path, tmp_path):
    """Run the degree analysis on the synthetic pxl file.

    Args:
        synthetic_analysis_pxl_file: Synthetic analysis pxl file.
        tmp_path: tmp path.
    """
    dataset = PNAPixelDataset.from_files(synthetic_analysis_pxl_file)
    analysis = DegreeAnalysis()
    manager = AnalysisManager([analysis], n_cores=1)
    output_pxl_file = PxlFile.copy_pxl_file(
        PxlFile(synthetic_analysis_pxl_file), tmp_path / "degree.pxl"
    )
    result = manager.execute(dataset, output_pxl_file)
    return dataset, analysis, result


def test_degree_analysis_adds_mean_degrees(degree_analysis_result):
    """The mean degree of each node type matches the component's edges and nodes.

    Each edge adds one to the degree of one umi1 node and one umi2 node, so the
    mean degree of a node type is the number of edges over its number of nodes.
    """
    dataset, _, result = degree_analysis_result
    obs = result.adata().obs
    edgelist = dataset.edgelist().to_polars()

    assert {"umi1_mean_degree", "umi2_mean_degree"} <= set(obs.columns)
    for component, edges in edgelist.group_by("component"):
        unique_edges = edges.select("umi1", "umi2").unique()
        n_edges = unique_edges.height
        n_umi1 = unique_edges["umi1"].n_unique()
        n_umi2 = unique_edges["umi2"].n_unique()
        component_id = component[0]
        assert obs.loc[component_id, "umi1_mean_degree"] == pytest.approx(
            n_edges / n_umi1
        )
        assert obs.loc[component_id, "umi2_mean_degree"] == pytest.approx(
            n_edges / n_umi2
        )


def test_degree_analysis_sample_distribution(degree_analysis_result):
    """The sample-level distribution counts every node of the dataset once."""
    dataset, analysis, _ = degree_analysis_result
    edgelist = dataset.edgelist().to_polars()
    unique_edges = edgelist.select("component", "umi1", "umi2").unique()

    distribution = analysis.degree_distribution
    assert distribution is not None
    for node_type in ["umi1", "umi2"]:
        histogram = _histogram(distribution, node_type)
        n_nodes = unique_edges.select("component", node_type).unique().height
        assert sum(histogram.values()) == n_nodes
        assert np.all(np.array(list(histogram.keys())) >= 1)
