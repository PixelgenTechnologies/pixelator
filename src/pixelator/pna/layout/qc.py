"""Quality control metrics for Component graph layouts.

Computes layout quality metrics (average degree, node-radius excess kurtosis,
elongation, and flatness). User-facing QC over a collection of Layouts lives
on :class:`~pixelator.pna.pixeldataset.layouts.Layouts`
(:meth:`~pixelator.pna.pixeldataset.layouts.Layouts.summarize_qc`,
:meth:`~pixelator.pna.pixeldataset.layouts.Layouts.filter_by_qc`).

Metrics match the definitions used by pixelatorR's ``SummarizeLayoutQC`` /
``FilterCellsByLayoutQC``.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from pixelator.common.graph import Graph
from pixelator.pna.graph import PNAGraph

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


def _extract_coordinates(
    layout: pd.DataFrame | np.ndarray,
) -> np.ndarray | None:
    """Return an ``(n, d)`` float array of layout coordinates, or ``None``.

    For DataFrames, keep ``x``/``y``/``z`` columns that have at least one
    finite value. An all-missing ``z`` column (for example after concatenating
    2D and 3D layouts) is dropped so the layout is evaluated in 2D. Columns
    with only some non-finite values are kept; callers then reject the layout
    when any selected coordinate is non-finite, instead of silently scoring a
    lower-dimensional slice.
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
        if np.isfinite(values).any():
            coord_cols.append(col)
    if len(coord_cols) < 2:
        return None
    return layout.loc[:, coord_cols].to_numpy(dtype=float, copy=True)
