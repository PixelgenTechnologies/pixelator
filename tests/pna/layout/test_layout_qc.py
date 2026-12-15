"""Tests for layout quality-control helpers.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from pixelator.common.graph import Graph
from pixelator.pna.layout import (
    compute_layout_qc,
    filter_components_by_layout_qc,
    layout_passes_qc,
    summarize_layout_qc,
)
from pixelator.pna.pixeldataset import PNAPixelDataset


def _graph_from_networkx(g: nx.Graph) -> Graph:
    return Graph.from_raw(g)


def test_compute_layout_qc_average_degree_and_sphere_like_metrics():
    """Average degree and shape metrics behave as expected on controlled data."""
    g = _graph_from_networkx(nx.complete_graph(20))
    rng = np.random.default_rng(0)
    # Nearly isotropic Gaussian cloud -> low elongation / flatness, near-0 kurtosis.
    coords = pd.DataFrame(
        rng.normal(size=(20, 3)),
        columns=["x", "y", "z"],
    )
    metrics = compute_layout_qc(g, coords)

    assert metrics["average_degree"] == pytest.approx(19.0)
    assert metrics["kurtosis"] == pytest.approx(0.0, abs=1.5)
    assert 0.0 <= metrics["elongation"] < 0.5
    assert 0.0 <= metrics["flatness"] < 0.5
    assert layout_passes_qc(metrics, coords)


def test_compute_layout_qc_elongation_and_flatness_on_ellipsoid():
    """Elongation and flatness rise for an elongated, flattened point cloud."""
    g = _graph_from_networkx(nx.path_graph(200))
    rng = np.random.default_rng(1)
    coords = pd.DataFrame(
        {
            "x": rng.normal(0, 5, 200),
            "y": rng.normal(0, 1, 200),
            "z": rng.normal(0, 0.2, 200),
        }
    )
    metrics = compute_layout_qc(g, coords)

    assert metrics["elongation"] > 0.5
    assert metrics["flatness"] > 0.5


def test_compute_layout_qc_zero_radius_variance_is_nan_but_passes():
    """Layouts with identical radii have NA kurtosis and still pass by default."""
    g = _graph_from_networkx(nx.complete_graph(12))
    layout = pd.DataFrame({"x": np.zeros(12), "y": np.zeros(12), "z": np.zeros(12)})
    metrics = compute_layout_qc(g, layout)

    assert np.isnan(metrics["kurtosis"])
    assert layout_passes_qc(metrics, layout)


def test_layout_passes_qc_respects_optional_shape_thresholds():
    """Optional elongation / flatness thresholds can fail an otherwise good layout."""
    g = _graph_from_networkx(nx.path_graph(100))
    rng = np.random.default_rng(2)
    coords = pd.DataFrame(
        {
            "x": rng.normal(0, 5, 100),
            "y": rng.normal(0, 1, 100),
            "z": rng.normal(0, 0.2, 100),
        }
    )
    metrics = compute_layout_qc(g, coords)

    assert layout_passes_qc(metrics, coords, min_average_degree=1.0)
    assert not layout_passes_qc(
        metrics,
        coords,
        min_average_degree=1.0,
        max_elongation=0.1,
        max_flatness=0.1,
    )


def test_compute_layout_qc_ignores_all_missing_z_column():
    """All-missing ``z`` columns are dropped so 2D layouts still QC cleanly."""
    g = _graph_from_networkx(nx.complete_graph(20))
    rng = np.random.default_rng(3)
    coords = pd.DataFrame(
        {
            "x": rng.normal(size=20),
            "y": rng.normal(size=20),
            "z": np.full(20, np.nan),
        }
    )
    metrics = compute_layout_qc(g, coords)

    assert np.isfinite(metrics["average_degree"])
    assert np.isfinite(metrics["elongation"])
    assert np.isnan(metrics["flatness"])
    assert layout_passes_qc(metrics, coords)


def test_summarize_and_filter_layout_qc_with_provided_layouts(
    synthetic_analysis_pxl_dataset: PNAPixelDataset,
):
    """Summarize/filter use provided layouts and match technical pass/fail logic."""
    components = synthetic_analysis_pxl_dataset.adata().obs.index[:2].tolist()
    dataset = synthetic_analysis_pxl_dataset.filter(components=components)
    layouts = dataset.layouts(
        algorithm="spectral_3d",
        add_marker_counts=False,
        random_seed=0,
    ).to_df()

    qc = summarize_layout_qc(
        dataset,
        layout_algorithm="spectral_3d",
        layouts=layouts,
    )
    assert list(qc.columns) == [
        "component",
        "layout",
        "average_degree",
        "kurtosis",
        "elongation",
        "flatness",
        "passed",
    ]
    assert set(qc["component"]) == set(components)
    assert (
        qc["component"].tolist()
        == dataset.adata(
            add_clr_transform=False, add_log1p_transform=False
        ).obs.index.tolist()
    )
    assert (qc["layout"] == "spectral_3d").all()
    assert qc["average_degree"].notna().all()

    # With a very strict kurtosis cutoff, every evaluated cell fails.
    strict = summarize_layout_qc(
        dataset,
        layout_algorithm="spectral_3d",
        layouts=layouts,
        max_kurtosis=-1e9,
    )
    assert not strict["passed"].any()

    with pytest.raises(ValueError, match="No components passed layout QC"):
        filter_components_by_layout_qc(
            dataset,
            layout_algorithm="spectral_3d",
            layouts=layouts,
            max_kurtosis=-1e9,
            verbose=False,
        )

    # Loose thresholds keep every evaluated component.
    filtered = filter_components_by_layout_qc(
        dataset,
        layout_algorithm="spectral_3d",
        layouts=layouts,
        min_average_degree=0.0,
        max_kurtosis=1e9,
        verbose=False,
    )
    assert set(filtered.adata().obs.index) == set(components)


def test_summarize_layout_qc_computes_layouts(
    synthetic_analysis_pxl_dataset: PNAPixelDataset,
):
    """When layouts are not provided, QC computes them with the chosen algorithm."""
    dataset = synthetic_analysis_pxl_dataset.filter(
        components=synthetic_analysis_pxl_dataset.adata().obs.index[:2]
    )
    qc = summarize_layout_qc(
        dataset,
        layout_algorithm="spectral_3d",
        random_seed=0,
    )
    assert len(qc) == 2
    assert (qc["layout"] == "spectral_3d").all()
    assert qc["passed"].dtype == bool


def test_summarize_layout_qc_missing_layout_name_errors(
    synthetic_analysis_pxl_dataset: PNAPixelDataset,
):
    """Unknown layout names in a provided layouts table raise a clear error."""
    components = synthetic_analysis_pxl_dataset.adata().obs.index[:1].tolist()
    dataset = synthetic_analysis_pxl_dataset.filter(components=components)
    layouts = dataset.layouts(
        algorithm="spectral_3d",
        add_marker_counts=False,
        random_seed=0,
    ).to_df()

    with pytest.raises(ValueError, match="not found in layouts"):
        summarize_layout_qc(
            dataset,
            layout_algorithm="wpmds_3d",
            layouts=layouts,
        )
