"""On-the-fly layouts wrapper for PNA pixel datasets.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import polars as pl

from pixelator.common.graph.backends.protocol import (
    DEFAULT_LAYOUT_ALGORITHM,
    SupportedLayoutAlgorithm,
)
from pixelator.pna.pixeldataset.edgelist import Edgelist
from pixelator.pna.pixeldataset.io import PixelDataViewer
from pixelator.pna.pixeldataset.io.anndata_helper import AnnDataHelper
from pixelator.pna.utils import normalize_input_to_set


class Layouts:
    """Collection of layouts for one or more Components.

    A Layout places each pixel (node) of a Component graph in 2D or 3D so you
    can visualise a representation of the cell (for example a scatter of
    ``x``/``y``/``z`` points colored by marker abundance).
    Get a collection from :meth:`~pixelator.pna.pixeldataset.PNAPixelDataset.layouts`; coordinates
    are computed when you materialize data. Prefer this over the deprecated
    :meth:`~pixelator.pna.pixeldataset.PNAPixelDataset.precomputed_layouts`.

    Example usage:

    .. code-block:: python

        layouts = pxl_dataset.filter(components=component_id).layouts()
        df = layouts.to_df()  # pandas: all selected Components

        # Then either for a single Component:
        first = layouts.first().to_df()  # only the first Component

        # Or iterate over all Components in the collection:
        for component_id, frame in layouts.iterator():
            # one Component at a time (use this for many or large cells)
            ...

        # Quality-control a Layout collection:
        qc = layouts.summarize_qc()
        passing = layouts.filter_by_qc()
        dataset = pxl_dataset.filter(components=passing.components)

    Use :meth:`to_polars` instead of :meth:`to_df` when you want a polars
    DataFrame. Each row is one node; columns include ``x``, ``y``, and for 3D
    algorithms ``z``, plus ``component``, ``sample``, ``layout``, and (by
    default) per-marker counts.
    """

    def __init__(
        self,
        view: PixelDataViewer,
        components: str | Iterable[str] | None = None,
        adata_helper: AnnDataHelper | None = None,
        algorithm: SupportedLayoutAlgorithm = DEFAULT_LAYOUT_ALGORITHM,
        add_marker_counts: bool = True,
        add_spherical_norm: bool = False,
        random_seed: int | None = None,
        algorithm_kwargs: dict | None = None,
    ):
        """Create a new Layouts collection.

        Prefer :meth:`~pixelator.pna.pixeldataset.PNAPixelDataset.layouts` over
        constructing this class directly.
        """
        self._view = view
        self._components = normalize_input_to_set(components)
        self._adata_helper = (
            adata_helper
            if adata_helper is not None
            else AnnDataHelper(self._view, components=self._components)
        )
        self._algorithm = algorithm
        self._add_marker_counts = add_marker_counts
        self._add_spherical_norm = add_spherical_norm
        self._random_seed = random_seed
        self._algorithm_kwargs = algorithm_kwargs or {}

    def _obs(self):
        return self._adata_helper.read_adata(
            add_clr_transform=False, add_log1p_transform=False
        ).obs

    def _ordered_components(self) -> list[str]:
        ordered = self._obs().index.to_list()
        if self._components is None:
            return ordered
        return [
            component_id for component_id in ordered if component_id in self._components
        ]

    @property
    def components(self) -> set[str]:
        """Get the component names."""
        return set(self._ordered_components())

    def first(self) -> Layouts:
        """Return a Layouts collection with only the first Component.

        Useful when you want to inspect or plot a single component without
        computing Layouts for every Component in the collection.
        """
        ordered = self._ordered_components()
        if not ordered:
            raise ValueError("No components available to compute a Layout.")
        return Layouts(
            view=self._view,
            components=[ordered[0]],
            adata_helper=self._adata_helper,
            algorithm=self._algorithm,
            add_marker_counts=self._add_marker_counts,
            add_spherical_norm=self._add_spherical_norm,
            random_seed=self._random_seed,
            algorithm_kwargs=self._algorithm_kwargs,
        )

    def _compute_component(self, component_id: str) -> pl.DataFrame:
        edgelist = Edgelist(
            self._view,
            components=[component_id],
            adata_helper=self._adata_helper,
        )
        component = next(iter(edgelist.iterator()))
        coordinates = component.graph.layout_coordinates(
            layout_algorithm=self._algorithm,
            get_node_marker_matrix=self._add_marker_counts,
            random_seed=self._random_seed,
            **self._algorithm_kwargs,
        )
        sample = self._obs().loc[component_id, "sample"]
        coordinates = coordinates.reset_index(drop=True)
        coordinates["component"] = component_id
        coordinates["graph_projection"] = "full"
        coordinates["layout"] = self._algorithm
        coordinates["sample"] = sample
        return self._post_process(pl.from_pandas(coordinates))

    def _post_process(self, df: pl.DataFrame) -> pl.DataFrame:
        if self._add_spherical_norm:
            coord_cols = [c for c in ("x", "y", "z") if c in df.columns]
            coordinates = df.select(coord_cols).to_numpy()
            normalized_coordinates = pl.DataFrame(
                coordinates / (1 * np.linalg.norm(coordinates, axis=1))[:, None],
                schema={f"{c}_norm": pl.Float32 for c in coord_cols},
            )
            df = df.hstack(normalized_coordinates)
        return df

    def to_polars(self) -> pl.DataFrame:
        """Return Layouts for all selected Components as a polars DataFrame."""
        frames = [frame for _, frame in self.iterator(return_polars_df=True)]
        if not frames:
            return pl.DataFrame()
        df = pl.concat(frames, how="diagonal_relaxed")
        if self._add_marker_counts:
            df = df.with_columns(pl.selectors.unsigned_integer().fill_null(0))
        return df

    def to_df(self) -> pd.DataFrame:
        """Return Layouts for all selected Components as a pandas DataFrame."""
        return self.to_polars().to_pandas()

    def iterator(
        self, return_polars_df: bool = False
    ) -> Iterable[tuple[str, pd.DataFrame | pl.DataFrame]]:
        """Yield ``(component_id, dataframe)`` pairs, one Component at a time.

        Prefer this over :meth:`to_df` when working with many or large
        Components so each Layout can be processed without holding all of
        them in memory.
        """
        for component_id in self._ordered_components():
            frame = self._compute_component(component_id)
            if return_polars_df:
                yield component_id, frame
            else:
                yield component_id, frame.to_pandas()

    def is_empty(self) -> bool:
        """Return True when there are no Components to layout."""
        return not self._ordered_components()

    def _graph_and_layout_for_qc(self, component_id: str):
        """Build the Component graph and Layout coordinates used for QC."""
        edgelist = Edgelist(
            self._view,
            components=[component_id],
            adata_helper=self._adata_helper,
        )
        component = next(iter(edgelist.iterator()))
        graph = component.graph
        layout = graph.layout_coordinates(
            layout_algorithm=self._algorithm,
            get_node_marker_matrix=False,
            random_seed=self._random_seed,
            **self._algorithm_kwargs,
        )
        return graph, layout

    def summarize_qc(
        self,
        *,
        min_average_degree: float = 2.5,
        max_kurtosis: float = 5.0,
        max_elongation: float | None = None,
        max_flatness: float | None = None,
    ) -> pd.DataFrame:
        """Summarize layout QC metrics for every Component in this collection.

        For each Component, builds the graph, computes a Layout with this
        collection's algorithm, and reports average degree, node-radius excess
        kurtosis, elongation, flatness, and whether the Layout passes the
        thresholds.

        Args:
            min_average_degree: Minimum allowed average node degree.
            max_kurtosis: Maximum allowed node-radius excess kurtosis.
            max_elongation: Optional maximum allowed elongation.
            max_flatness: Optional maximum allowed flatness.

        Returns:
            A DataFrame with one row per Component and columns ``component``,
            ``layout``, ``average_degree``, ``kurtosis``, ``elongation``,
            ``flatness``, and ``passed``.
        """
        # Import lazily to avoid a circular import through pixelator.pna.layout.
        from pixelator.pna.layout.qc import compute_layout_qc, layout_passes_qc

        rows: list[dict] = []
        for component_id in self._ordered_components():
            graph, layout = self._graph_and_layout_for_qc(component_id)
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
                    "layout": self._algorithm,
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

    def passing_components(
        self,
        *,
        min_average_degree: float = 2.5,
        max_kurtosis: float = 5.0,
        max_elongation: float | None = None,
        max_flatness: float | None = None,
    ) -> list[str]:
        """Return Component IDs whose Layout passes QC, in dataset order.

        Args:
            min_average_degree: Minimum allowed average node degree.
            max_kurtosis: Maximum allowed node-radius excess kurtosis.
            max_elongation: Optional maximum allowed elongation.
            max_flatness: Optional maximum allowed flatness.

        Returns:
            Component IDs that pass layout QC.
        """
        qc = self.summarize_qc(
            min_average_degree=min_average_degree,
            max_kurtosis=max_kurtosis,
            max_elongation=max_elongation,
            max_flatness=max_flatness,
        )
        return qc.loc[qc["passed"], "component"].tolist()

    def filter_by_qc(
        self,
        *,
        min_average_degree: float = 2.5,
        max_kurtosis: float = 5.0,
        max_elongation: float | None = None,
        max_flatness: float | None = None,
    ) -> Layouts:
        """Return a Layouts collection limited to Components that pass QC.

        To filter the underlying dataset, pass the result's components into
        :meth:`~pixelator.pna.pixeldataset.PNAPixelDataset.filter`::

            passing = dataset.layouts(algorithm="wpmds_3d").filter_by_qc()
            dataset = dataset.filter(components=passing.components)

        Args:
            min_average_degree: Minimum allowed average node degree.
            max_kurtosis: Maximum allowed node-radius excess kurtosis.
            max_elongation: Optional maximum allowed elongation.
            max_flatness: Optional maximum allowed flatness.

        Returns:
            A new :class:`~pixelator.pna.pixeldataset.layouts.Layouts` collection
            with only passing Components.

        Raises:
            ValueError: If no Component passes layout QC.
        """
        keep = self.passing_components(
            min_average_degree=min_average_degree,
            max_kurtosis=max_kurtosis,
            max_elongation=max_elongation,
            max_flatness=max_flatness,
        )
        if not keep:
            raise ValueError(f"No components passed layout QC for {self._algorithm!r}.")
        return Layouts(
            view=self._view,
            components=keep,
            adata_helper=self._adata_helper,
            algorithm=self._algorithm,
            add_marker_counts=self._add_marker_counts,
            add_spherical_norm=self._add_spherical_norm,
            random_seed=self._random_seed,
            algorithm_kwargs=self._algorithm_kwargs,
        )

    def describe(self) -> str:
        """Return a description of the Layouts."""
        return (
            f"Layouts({len(self._ordered_components()):,} components, "
            f"algorithm={self._algorithm})"
        )

    def __str__(self):
        """Get a string representation of the Layouts."""
        return (
            f"Layouts({len(self._ordered_components()):,} components, "
            f"algorithm={self._algorithm})"
        )

    def __repr__(self):
        """Get a string representation of the Layouts."""
        return str(self)

    def _ipython_display_(self):
        return print(self.describe())
