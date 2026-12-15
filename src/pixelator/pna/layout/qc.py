"""Quality control helpers for Component graph layouts.

Computes layout quality metrics (average degree, node-radius excess kurtosis,
elongation, and flatness) and filters Components that fail configured
thresholds. Metrics match the definitions used by pixelatorR's
``SummarizeLayoutQC`` / ``FilterCellsByLayoutQC``.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

import logging
from typing import Mapping

import numpy as np
import pandas as pd

from pixelator.common.graph import Graph
from pixelator.common.graph.backends.protocol import (
    DEFAULT_LAYOUT_ALGORITHM,
    SupportedLayoutAlgorithm,
)
from pixelator.pna.graph import PNAGraph
from pixelator.pna.pixeldataset import PNAPixelDataset

logger = logging.getLogger(__name__)

_COORD_COLUMNS = ("x", "y", "z")
_EIGENVALUE_REL_TOL = 1e-8


def compute_layout_qc(
    graph: Graph | PNAGraph,
    layout: pd.DataFrame | np.ndarray,
) -> dict[str, float]:
    r"""Compute layout QC metrics for one Component graph and its layout.

    Let :math:`G` be the Component graph with :math:`n` nodes, :math:`x_i` the
    layout coordinates of node :math:`i`, and :math:`\deg(i)` the degree of
    node :math:`i`.

    * **Average degree:**
      :math:`\bar{d} = \frac{1}{n}\sum_{i=1}^{n} \deg(i)`. Low values
      indicate a sparse graph that is unlikely to be a well-formed cell.
    * **Node-radius excess kurtosis:** Let :math:`c` be the layout centroid,
      :math:`r_i = \lVert x_i - c \rVert`, :math:`\bar{r}` the mean radius,
      and :math:`\delta_i = r_i - \bar{r}`. Then
      :math:`\kappa = \frac{\frac{1}{n}\sum \delta_i^4}
      {(\frac{1}{n}\sum \delta_i^2)^2} - 3`. Excess kurtosis is 0 for a
      normal distribution; high values mean a few nodes lie far from the rest.
      It is ``NaN`` when all radii are equal or when :math:`n < 4`.
    * **Elongation and flatness:** The layout is centered and scaled, then
      projected onto its principal axes. Let :math:`w_k` be the distance
      between the 5th and 95th percentiles of the coordinates on principal
      axis :math:`k`, ordered so that :math:`w_1 \ge w_2 \ge w_3`. Then
      :math:`\mathrm{elongation} = 1 - w_2 / w_1` and
      :math:`\mathrm{flatness} = 1 - w_3 / w_2`. Both are 0 when the widths
      are equal. They are ``NaN`` when principal eigenvalues are tied or when
      a required width is zero.

    Args:
        graph: Component graph used for average degree.
        layout: Layout coordinates as a DataFrame with ``x``/``y`` (and
            optionally ``z``) columns, or as an ``(n, d)`` numeric array.

    Returns:
        A mapping with ``average_degree``, ``kurtosis``, ``elongation``, and
        ``flatness``. Missing metrics are ``NaN``.
    """
    n_nodes = graph.vcount()
    if n_nodes == 0:
        average_degree = float("nan")
    else:
        # Undirected graphs: mean degree == 2 * |E| / |V|.
        average_degree = float(2 * graph.ecount() / n_nodes)

    kurtosis = float("nan")
    elongation = float("nan")
    flatness = float("nan")

    coords = _extract_coordinates(layout)
    if coords is None:
        return {
            "average_degree": average_degree,
            "kurtosis": kurtosis,
            "elongation": elongation,
            "flatness": flatness,
        }

    n, _ = coords.shape
    if n < 2 or not np.isfinite(coords).all():
        return {
            "average_degree": average_degree,
            "kurtosis": kurtosis,
            "elongation": elongation,
            "flatness": flatness,
        }

    centered = coords - coords.mean(axis=0, keepdims=True)
    if not np.isfinite(centered).all():
        return {
            "average_degree": average_degree,
            "kurtosis": kurtosis,
            "elongation": elongation,
            "flatness": flatness,
        }

    if n >= 4:
        radii = np.sqrt(np.sum(centered * centered, axis=1))
        deviations = radii - radii.mean()
        second_moment = float(np.mean(deviations**2))
        if np.isfinite(second_moment) and second_moment > 0:
            kurtosis = float(np.mean(deviations**4) / (second_moment**2) - 3)

    extent = float(np.max(np.abs(centered)))
    if extent > 0:
        centered = centered / extent

    # Principal-axis widths (scale- and rotation-invariant).
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    projected = centered @ eigenvectors

    ambiguous = False
    for i in range(len(eigenvalues) - 1):
        scale = max(float(eigenvalues[i]), float(eigenvalues[i + 1]))
        if (
            scale > np.finfo(float).eps
            and abs(float(eigenvalues[i] - eigenvalues[i + 1]))
            <= _EIGENVALUE_REL_TOL * scale
        ):
            ambiguous = True
            break

    if not ambiguous:
        axis_widths = np.sort(
            [
                float(
                    np.quantile(projected[:, i], 0.95)
                    - np.quantile(projected[:, i], 0.05)
                )
                for i in range(projected.shape[1])
            ]
        )[::-1]
        if axis_widths[0] > np.finfo(float).eps:
            elongation = float(1.0 - axis_widths[1] / axis_widths[0])
        if len(axis_widths) >= 3 and axis_widths[1] > np.finfo(float).eps:
            flatness = float(1.0 - axis_widths[2] / axis_widths[1])

    return {
        "average_degree": average_degree,
        "kurtosis": kurtosis,
        "elongation": elongation,
        "flatness": flatness,
    }


def layout_passes_qc(
    metrics: Mapping[str, float],
    layout: pd.DataFrame | np.ndarray,
    *,
    min_average_degree: float = 2.5,
    max_kurtosis: float = 5.0,
    max_elongation: float | None = None,
    max_flatness: float | None = None,
) -> bool:
    """Return whether layout metrics pass the given QC thresholds.

    A layout passes when coordinates are finite (at least ``x`` and ``y``),
    ``average_degree >= min_average_degree``, and ``kurtosis <= max_kurtosis``
    (or kurtosis is ``NaN``). Elongation and flatness are checked only when
    their thresholds are set.

    Args:
        metrics: Output of :func:`compute_layout_qc`.
        layout: Layout coordinates used to validate finiteness.
        min_average_degree: Minimum allowed average node degree.
        max_kurtosis: Maximum allowed node-radius excess kurtosis.
        max_elongation: Optional maximum allowed elongation.
        max_flatness: Optional maximum allowed flatness.

    Returns:
        ``True`` if the layout passes all active thresholds.
    """
    coords = _extract_coordinates(layout)
    coords_valid = (
        coords is not None
        and coords.shape[0] >= 1
        and coords.shape[1] >= 2
        and np.isfinite(coords).all()
    )

    average_degree = metrics["average_degree"]
    kurtosis = metrics["kurtosis"]
    passed = (
        coords_valid
        and np.isfinite(average_degree)
        and average_degree >= min_average_degree
        and (not np.isfinite(kurtosis) or kurtosis <= max_kurtosis)
    )
    if max_elongation is not None:
        elongation = metrics["elongation"]
        passed = passed and (
            not np.isfinite(elongation) or elongation <= max_elongation
        )
    if max_flatness is not None:
        flatness = metrics["flatness"]
        passed = passed and (not np.isfinite(flatness) or flatness <= max_flatness)
    return bool(passed)


def summarize_layout_qc(
    dataset: PNAPixelDataset,
    *,
    layout_algorithm: SupportedLayoutAlgorithm = DEFAULT_LAYOUT_ALGORITHM,
    layouts: pd.DataFrame | None = None,
    min_average_degree: float = 2.5,
    max_kurtosis: float = 5.0,
    max_elongation: float | None = None,
    max_flatness: float | None = None,
    random_seed: int | None = None,
    **layout_kwargs,
) -> pd.DataFrame:
    """Summarize layout QC metrics for every Component in a dataset.

    For each Component, builds the graph and evaluates QC metrics on a Layout.
    Layout coordinates are taken from ``layouts`` when provided (for example
    the output of :meth:`~pixelator.pna.pixeldataset.PNAPixelDataset.layouts`
    or a stored layouts table); otherwise a Layout is computed with
    ``layout_algorithm``.

    Args:
        dataset: Dataset whose active Components are evaluated.
        layout_algorithm: Layout algorithm name written to the result, and
            used to compute Layouts when ``layouts`` is not provided. When
            ``layouts`` contains a ``layout`` column, only rows matching this
            algorithm are used.
        layouts: Optional Layout coordinates with at least ``component``,
            ``x``, and ``y`` columns (``z`` optional).
        min_average_degree: Minimum allowed average node degree.
        max_kurtosis: Maximum allowed node-radius excess kurtosis.
        max_elongation: Optional maximum allowed elongation.
        max_flatness: Optional maximum allowed flatness.
        random_seed: Seed for Layout algorithms with a stochastic element.
        **layout_kwargs: Forwarded to the Layout algorithm when computing
            Layouts.

    Returns:
        A DataFrame with one row per Component and columns ``component``,
        ``layout``, ``average_degree``, ``kurtosis``, ``elongation``,
        ``flatness``, and ``passed``.

    Raises:
        ValueError: If ``layouts`` is provided but a Component has no matching
            Layout rows.
    """
    layout_by_component: dict[str, pd.DataFrame] | None = None
    if layouts is not None:
        layout_by_component = _layouts_by_component(layouts, layout_algorithm)

    ordered_components = dataset.adata(
        add_clr_transform=False, add_log1p_transform=False
    ).obs.index.to_list()

    rows: list[dict] = []
    for component_id in ordered_components:
        component = next(
            iter(dataset.filter(components=[component_id]).edgelist().iterator())
        )
        graph = component.graph
        if layout_by_component is not None:
            try:
                layout = layout_by_component[component_id]
            except KeyError as exc:
                raise ValueError(
                    f"No layout coordinates found for component "
                    f"{component_id!r} and layout {layout_algorithm!r}."
                ) from exc
        else:
            layout = graph.layout_coordinates(
                layout_algorithm=layout_algorithm,
                get_node_marker_matrix=False,
                random_seed=random_seed,
                **layout_kwargs,
            )
        metrics = compute_layout_qc(graph, layout)
        passed = layout_passes_qc(
            metrics,
            layout,
            min_average_degree=min_average_degree,
            max_kurtosis=max_kurtosis,
            max_elongation=max_elongation,
            max_flatness=max_flatness,
        )
        rows.append(
            {
                "component": component_id,
                "layout": layout_algorithm,
                **metrics,
                "passed": passed,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "component",
                "layout",
                "average_degree",
                "kurtosis",
                "elongation",
                "flatness",
                "passed",
            ]
        )
    return pd.DataFrame(rows)


def filter_components_by_layout_qc(
    dataset: PNAPixelDataset,
    *,
    layout_algorithm: SupportedLayoutAlgorithm = DEFAULT_LAYOUT_ALGORITHM,
    layouts: pd.DataFrame | None = None,
    min_average_degree: float = 2.5,
    max_kurtosis: float = 5.0,
    max_elongation: float | None = None,
    max_flatness: float | None = None,
    random_seed: int | None = None,
    verbose: bool = True,
    **layout_kwargs,
) -> PNAPixelDataset:
    """Return a dataset subset to Components whose Layout passes QC.

    Args:
        dataset: Dataset whose active Components are evaluated.
        layout_algorithm: Layout algorithm name, and the algorithm used to
            compute Layouts when ``layouts`` is not provided.
        layouts: Optional Layout coordinates; see :func:`summarize_layout_qc`.
        min_average_degree: Minimum allowed average node degree.
        max_kurtosis: Maximum allowed node-radius excess kurtosis.
        max_elongation: Optional maximum allowed elongation.
        max_flatness: Optional maximum allowed flatness.
        random_seed: Seed for Layout algorithms with a stochastic element.
        verbose: If ``True``, log how many Components were removed.
        **layout_kwargs: Forwarded to the Layout algorithm when computing
            Layouts.

    Returns:
        A filtered :class:`~pixelator.pna.pixeldataset.PNAPixelDataset`
        containing only Components that passed layout QC.

    Raises:
        ValueError: If no Component passes layout QC.
    """
    qc = summarize_layout_qc(
        dataset,
        layout_algorithm=layout_algorithm,
        layouts=layouts,
        min_average_degree=min_average_degree,
        max_kurtosis=max_kurtosis,
        max_elongation=max_elongation,
        max_flatness=max_flatness,
        random_seed=random_seed,
        **layout_kwargs,
    )

    if qc.empty:
        raise ValueError(f"No components passed layout QC for {layout_algorithm!r}.")

    failed = qc.loc[~qc["passed"], "component"].tolist()
    keep = qc.loc[qc["passed"], "component"].tolist()
    if not keep:
        raise ValueError(f"No components passed layout QC for {layout_algorithm!r}.")

    n_removed = len(failed)
    if verbose:
        logger.info(
            "Filtered out %s of %s components failing layout QC for %s",
            n_removed,
            len(qc),
            layout_algorithm,
        )

    return dataset.filter(components=keep)


def _extract_coordinates(
    layout: pd.DataFrame | np.ndarray,
) -> np.ndarray | None:
    """Return an ``(n, d)`` float array of layout coordinates, or ``None``.

    For DataFrames, only ``x``/``y``/``z`` columns whose values are all finite
    are kept. That way a 2D layout table that still has an all-missing ``z``
    column (for example after concatenating with 3D layouts) is evaluated in
    2D instead of being treated as invalid.
    """
    if isinstance(layout, np.ndarray):
        coords = np.asarray(layout, dtype=float)
        if coords.ndim != 2 or coords.shape[1] < 2:
            return None
        return coords

    coord_cols: list[str] = []
    for col in _COORD_COLUMNS:
        if col not in layout.columns:
            continue
        values = layout[col].to_numpy(dtype=float, copy=False)
        if np.isfinite(values).all():
            coord_cols.append(col)
    if len(coord_cols) < 2:
        return None
    return layout.loc[:, coord_cols].to_numpy(dtype=float, copy=True)


def _layouts_by_component(
    layouts: pd.DataFrame,
    layout_algorithm: str,
) -> dict[str, pd.DataFrame]:
    """Group layout rows by component, optionally filtered by algorithm name."""
    if "component" not in layouts.columns:
        raise ValueError("layouts must contain a 'component' column.")

    filtered = layouts
    if "layout" in layouts.columns:
        filtered = layouts.loc[layouts["layout"] == layout_algorithm]
        if filtered.empty:
            available = sorted(layouts["layout"].dropna().unique().tolist())
            raise ValueError(
                f"Layout {layout_algorithm!r} not found in layouts. "
                f"Available layouts: {available}."
            )

    grouped: dict[str, pd.DataFrame] = {}
    for component_id, frame in filtered.groupby("component", sort=False):
        grouped[str(component_id)] = frame
    return grouped
