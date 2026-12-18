"""Proximity wrapper for PNA pixel datasets.

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

from typing import Iterable, Literal

import numpy as np
import pandas as pd
import polars as pl
from anndata import AnnData
from scipy import sparse

from pixelator.pna.analysis.analytical_proximity_query_helper import (
    DEFAULT_MIN_STD,
    add_join_count_p,
)
from pixelator.pna.pixeldataset.io import PixelDataViewer, QueryBuilder
from pixelator.pna.pixeldataset.io.anndata_helper import AnnDataHelper
from pixelator.pna.pixeldataset.proximity_tensor import (
    ALL_PROXIMITY_TENSOR_METRICS,
    DEFAULT_PROXIMITY_TENSOR_METRICS,
    DEFAULT_TENSOR_CHUNK_SIZE,
    ProximityTensor,
    ProximityTensorMetric,
    compute_proximity_tensor_from_directed_pairs,
    proximity_tensor_from_polars,
)
from pixelator.pna.utils import normalize_input_to_list, normalize_input_to_set

_PASSING_MARKERS_TABLE = "_pixelator_passing_markers"


def _dense_count_matrix(adata: AnnData) -> np.ndarray:
    """Return ``adata.X`` as a dense 2D NumPy array."""
    x = adata.X
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


def _validate_proximity_thresholds(
    min_marker_count: int | None,
    background_threshold_pct: float | None,
) -> None:
    """Validate optional marker count and frequency pushdown thresholds."""
    if min_marker_count is not None:
        if (
            isinstance(min_marker_count, bool)
            or not isinstance(min_marker_count, (int, np.integer))
            or min_marker_count < 0
        ):
            raise ValueError(
                "min_marker_count must be a non-negative integer, "
                f"got {min_marker_count!r}."
            )
    if background_threshold_pct is not None:
        if (
            isinstance(background_threshold_pct, bool)
            or not isinstance(
                background_threshold_pct, (int, float, np.integer, np.floating)
            )
            or not np.isfinite(background_threshold_pct)
            or background_threshold_pct < 0
            or background_threshold_pct > 1
        ):
            raise ValueError(
                "background_threshold_pct must be a number within [0, 1], "
                f"got {background_threshold_pct!r}."
            )


class Proximity:
    """Representation of a proximity data.

    This class allows you to access the proximity data as a pandas or polars
    DataFrame, or as a compact ``(n_components, n_pairs)``
    :class:`~pixelator.pna.pixeldataset.proximity_tensor.ProximityTensor`
    via :meth:`to_tensor`. From there you can analyze the data further using your
    favorite data analysis tools.
    """

    def __init__(
        self,
        view: PixelDataViewer,
        components: str | list[str] | set[str] | None = None,
        markers: str | list[str] | set[str] | None = None,
        adata_helper: AnnDataHelper | None = None,
        add_marker_counts: bool = True,
        add_log2_ratio: bool = True,
        calculate_from_edgelist: bool = False,
        min_marker_count: int | None = None,
        background_threshold_pct: float | None = None,
    ):
        """Create a new instance of Proximity."""
        _validate_proximity_thresholds(min_marker_count, background_threshold_pct)
        self._view = view
        self._components = normalize_input_to_set(components)
        self._markers = normalize_input_to_set(markers)
        self._adata_helper = (
            adata_helper
            if adata_helper is not None
            else AnnDataHelper(view, components=self._components, markers=self._markers)
        )
        self._add_marker_counts = add_marker_counts
        self._add_log2_ratio_col = add_log2_ratio
        self._calculate_from_edgelist = calculate_from_edgelist
        self._min_marker_count = (
            int(min_marker_count) if min_marker_count is not None else None
        )
        self._background_threshold_pct = (
            float(background_threshold_pct)
            if background_threshold_pct is not None
            else None
        )
        self._query_builder = QueryBuilder()

    @property
    def _has_marker_threshold(self) -> bool:
        return (
            self._min_marker_count is not None
            or self._background_threshold_pct is not None
        )

    @property
    def components(self) -> set[str]:
        """Get the component names."""
        return (
            self._components
            if self._components is not None
            else set(
                self._adata_helper.read_adata(
                    add_clr_transform=False, add_log1p_transform=False
                ).obs.index.to_list()
            )
        )

    @property
    def markers(self) -> set[str]:
        """Get the marker names."""
        return (
            self._markers
            if self._markers is not None
            else set(
                self._adata_helper.read_adata(
                    add_clr_transform=False, add_log1p_transform=False
                ).var.index.to_list()
            )
        )

    def _passing_markers_from_adata(self, adata: AnnData) -> pl.DataFrame:
        """Compute per-component passing markers from count/frequency thresholds."""
        has_sample = "sample" in adata.obs.columns
        empty_schema: dict[str, pl.DataType] = (
            {"sample": pl.String(), "component": pl.String(), "marker": pl.String()}
            if has_sample
            else {"component": pl.String(), "marker": pl.String()}
        )
        if adata.n_obs == 0 or adata.n_vars == 0:
            return pl.DataFrame(schema=empty_schema)

        x = _dense_count_matrix(adata)
        counts = np.asarray(x, dtype=np.uint32)
        passing = np.ones(counts.shape, dtype=bool)

        if self._min_marker_count is not None:
            passing &= counts >= self._min_marker_count

        if self._background_threshold_pct is not None:
            node_counts = x.sum(axis=1, dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                freqs = counts.astype(np.float64) / node_counts[:, None]
            passing &= freqs >= self._background_threshold_pct

        comp_idx, marker_idx = np.nonzero(passing)
        if len(comp_idx) == 0:
            return pl.DataFrame(schema=empty_schema)

        comp_names = adata.obs_names.to_numpy(dtype=object)
        marker_names = adata.var_names.to_numpy(dtype=object)
        columns: dict[str, pl.Series] = {}
        if has_sample:
            sample_names = adata.obs["sample"].astype(str).to_numpy(dtype=object)
            columns["sample"] = pl.Series(
                "sample", sample_names[comp_idx], dtype=pl.String
            )
        columns["component"] = pl.Series(
            "component", comp_names[comp_idx], dtype=pl.String
        )
        columns["marker"] = pl.Series(
            "marker", marker_names[marker_idx], dtype=pl.String
        )
        return pl.DataFrame(columns)

    def _resolve_query_components(
        self, adata: AnnData, passing_df: pl.DataFrame
    ) -> list[str] | None:
        """Narrow component filter when thresholds eliminate entire components."""
        passing_components = passing_df["component"].unique().to_list()
        if self._components is not None:
            return [c for c in passing_components if c in self._components]
        if len(passing_components) < adata.obs_names.nunique():
            return passing_components
        return None

    def __len__(self) -> int:
        """Get the number of proximity scores."""
        if self._has_marker_threshold:
            adata = self._adata_helper.read_adata(
                add_clr_transform=False, add_log1p_transform=False
            )
            passing_df = self._passing_markers_from_adata(adata)
            if passing_df.is_empty():
                return 0
            query_components = self._resolve_query_components(adata, passing_df)
            query = self._query_builder.proximity_len_query(
                query_components,
                normalize_input_to_list(self._markers),
                calculate_from_edgelist=self._calculate_from_edgelist,
                passing_markers_table=_PASSING_MARKERS_TABLE,
                passing_markers_has_sample="sample" in passing_df.columns,
            )
            with self._view.open() as session:
                session.get_connection().register(
                    _PASSING_MARKERS_TABLE, passing_df.to_arrow()
                )
                return int(session.execute_scalar(query))

        query = self._query_builder.proximity_len_query(
            normalize_input_to_list(self._components),
            normalize_input_to_list(self._markers),
            calculate_from_edgelist=self._calculate_from_edgelist,
        )
        with self._view.open() as session:
            return int(session.execute_scalar(query))

    def is_empty(self):
        """Check if the proximity data is empty."""
        return len(self) == 0

    def _add_marker_counts_to_proximity_df(
        self, adata: AnnData, proximity_df: pl.DataFrame
    ):
        marker_counts = pl.DataFrame(adata.to_df().reset_index())
        node_counts = (
            marker_counts.drop("component")
            .transpose(column_names=marker_counts["component"])
            .sum()
            .transpose(column_names=["node_counts"])
            .with_columns(component=marker_counts["component"])
        )
        marker_counts = marker_counts.unpivot(
            index="component", variable_name="marker", value_name="marker_1_count"
        )
        marker_counts = marker_counts.with_columns(
            pl.col("marker_1_count").alias("marker_2_count")
        )
        # Cast to uint32 integers to lower memory usage
        marker_counts = marker_counts.with_columns(
            marker_1_count=pl.col("marker_1_count").cast(pl.UInt32),
            marker_2_count=pl.col("marker_2_count").cast(pl.UInt32),
        )
        marker_counts = marker_counts.join(
            node_counts,
            on="component",
            how="left",
        )
        marker_counts = marker_counts.with_columns(
            marker_1_freq=pl.col("marker_1_count") / pl.col("node_counts"),
            marker_2_freq=pl.col("marker_2_count") / pl.col("node_counts"),
        )
        proximity_df = (
            proximity_df.join(
                marker_counts.select(
                    ["component", "marker", "marker_1_count", "marker_1_freq"]
                ),
                left_on=["component", "marker_1"],
                right_on=["component", "marker"],
                how="left",
            )
            .join(
                marker_counts.select(
                    ["component", "marker", "marker_2_count", "marker_2_freq"]
                ),
                left_on=["component", "marker_2"],
                right_on=["component", "marker"],
                how="left",
            )
            .with_columns(
                min_count=pl.min_horizontal("marker_1_count", "marker_2_count")
            )
        )

        return proximity_df

    def _add_log2_ratio(self, proximity: pl.DataFrame) -> pl.DataFrame:
        jc = proximity["join_count"].to_numpy().astype(np.float64, copy=False)
        mean = (
            proximity["join_count_expected_mean"]
            .to_numpy()
            .astype(np.float64, copy=False)
        )
        # Setting values < 1 to 1 avoids division by zero and log2(0)
        log2_ratio = np.log2(np.maximum(jc, 1.0) / np.maximum(mean, 1.0))
        return proximity.with_columns(
            log2_ratio=pl.Series("log2_ratio", log2_ratio, dtype=pl.Float64)
        )

    def _post_process(
        self, df: pl.DataFrame, *, adata: AnnData | None = None
    ) -> pl.DataFrame:
        if self._calculate_from_edgelist:
            df = add_join_count_p(df)

        if self._add_marker_counts:
            if adata is None:
                adata = self._adata_helper.read_adata(
                    add_clr_transform=False, add_log1p_transform=False
                )
            df = self._add_marker_counts_to_proximity_df(adata, df)

        if self._add_log2_ratio_col:
            if "log2_ratio" not in df.columns:
                df = self._add_log2_ratio(df)
            elif df.columns[-1] != "log2_ratio":
                ordered = [col for col in df.columns if col != "log2_ratio"]
                ordered.append("log2_ratio")
                df = df.select(ordered)

        return df

    def to_df(self) -> pd.DataFrame:
        """Get the proximity data as a pandas DataFrame."""
        return self.to_polars().to_pandas()

    def to_polars(self) -> pl.DataFrame:
        """Get the proximity data as a polars DataFrame."""
        adata: AnnData | None = None
        passing_df: pl.DataFrame | None = None

        if self._has_marker_threshold:
            adata = self._adata_helper.read_adata(
                add_clr_transform=False, add_log1p_transform=False
            )
            passing_df = self._passing_markers_from_adata(adata)
            if passing_df.is_empty():
                query_components: list[str] | None = []
            else:
                query_components = self._resolve_query_components(adata, passing_df)
        else:
            query_components = normalize_input_to_list(self._components)

        query = self._query_builder.proximity_query(
            query_components,
            normalize_input_to_list(self._markers),
            calculate_from_edgelist=self._calculate_from_edgelist,
            passing_markers_table=(
                _PASSING_MARKERS_TABLE if passing_df is not None else None
            ),
            passing_markers_has_sample=(
                passing_df is not None and "sample" in passing_df.columns
            ),
            add_log2_ratio=(self._add_log2_ratio_col and self._calculate_from_edgelist),
        )
        with self._view.open() as session:
            if passing_df is not None:
                session.get_connection().register(
                    _PASSING_MARKERS_TABLE, passing_df.to_arrow()
                )
            df = session.execute_lazy(query).collect()
        return self._post_process(df, adata=adata)

    def to_tensor(
        self,
        *,
        metrics: Iterable[ProximityTensorMetric] = DEFAULT_PROXIMITY_TENSOR_METRICS,
        dtype: Literal["float32", "float64"] = "float64",
        min_std: float = DEFAULT_MIN_STD,
        chunk_size: int = DEFAULT_TENSOR_CHUNK_SIZE,
    ) -> ProximityTensor:
        """Compute proximity scores as a compact ``(n_components, n_pairs)`` tensor.

        Applies any active component, marker, ``min_marker_count``, and
        ``background_threshold_pct`` filters while keeping per-component total
        edge counts unchanged. Respects ``calculate_from_edgelist``: when
        ``True``, scores are computed from the edgelist; when ``False``, scores
        are read from the stored ``proximity`` table.

        Args:
            metrics: Metrics to populate on the returned
                :class:`~pixelator.pna.pixeldataset.proximity_tensor.ProximityTensor`.
                Defaults to ``("log2_ratio", "join_count_z")``.
            dtype: Floating-point precision for score arrays (``"float32"`` or
                ``"float64"``). ``join_count_p`` is always stored in ``float64``.
            min_std: Minimum standard deviation floor for ``join_count_z`` when
                computing from the edgelist.
            chunk_size: Number of components processed per batch when computing
                from the edgelist.

        Returns:
            A :class:`~pixelator.pna.pixeldataset.proximity_tensor.ProximityTensor`
            of shape ``(n_components, n_pairs)``.
        """
        passing_df: pl.DataFrame | None = None
        if self._has_marker_threshold:
            adata = self._adata_helper.read_adata(
                add_clr_transform=False, add_log1p_transform=False
            )
            passing_df = self._passing_markers_from_adata(adata)
            if passing_df.is_empty():
                if not self._calculate_from_edgelist:
                    empty_prox = pl.DataFrame(
                        schema={
                            "sample": pl.String,
                            "component": pl.String,
                            "marker_1": pl.String,
                            "marker_2": pl.String,
                        }
                    )
                    return proximity_tensor_from_polars(
                        empty_prox,
                        metrics=metrics,
                        dtype=dtype,
                        min_std=min_std,
                        chunk_size=chunk_size,
                    )
                empty_pairs = pl.DataFrame(
                    schema={
                        "sample": pl.String,
                        "component": pl.String,
                        "marker_1": pl.String,
                        "marker_2": pl.String,
                        "cnt": pl.UInt64,
                    }
                )
                return compute_proximity_tensor_from_directed_pairs(
                    empty_pairs,
                    markers=self._markers,
                    passing_markers=passing_df,
                    metrics=metrics,
                    dtype=dtype,
                    min_std=min_std,
                    chunk_size=chunk_size,
                )
            query_components = self._resolve_query_components(adata, passing_df)
        else:
            query_components = normalize_input_to_list(self._components)

        if not self._calculate_from_edgelist:
            query = self._query_builder.proximity_query(
                query_components,
                normalize_input_to_list(self._markers),
                calculate_from_edgelist=False,
                passing_markers_table=(
                    _PASSING_MARKERS_TABLE if passing_df is not None else None
                ),
                passing_markers_has_sample=(
                    passing_df is not None and "sample" in passing_df.columns
                ),
            )
            with self._view.open() as session:
                if passing_df is not None:
                    session.get_connection().register(
                        _PASSING_MARKERS_TABLE, passing_df.to_arrow()
                    )
                df = session.execute_lazy(query).collect()
            return proximity_tensor_from_polars(
                df,
                metrics=metrics,
                dtype=dtype,
                min_std=min_std,
                chunk_size=chunk_size,
            )

        query = self._query_builder.proximity_directed_pairs_query(query_components)
        with self._view.open() as session:
            directed_pairs = session.execute_eager(query)

        return compute_proximity_tensor_from_directed_pairs(
            directed_pairs,
            markers=self._markers,
            passing_markers=passing_df,
            metrics=metrics,
            dtype=dtype,
            min_std=min_std,
            chunk_size=chunk_size,
        )

    def __str__(self) -> str:
        """Get a string representation of the Proximity."""
        n_proximity = len(self)
        parts = [
            f"Proximity({n_proximity:,} elements",
            f"add_marker_counts={self._add_marker_counts}",
            f"add_logratio={self._add_log2_ratio_col}",
            f"calculate_from_edgelist={self._calculate_from_edgelist}",
        ]
        if self._min_marker_count is not None:
            parts.append(f"min_marker_count={self._min_marker_count}")
        if self._background_threshold_pct is not None:
            parts.append(f"background_threshold_pct={self._background_threshold_pct}")
        return ", ".join(parts) + ")"

    def __repr__(self):
        """Get a string representation of the Proximity."""
        return str(self)

    def _ipython_display_(self):
        return print(str(self))


__all__ = [
    "ALL_PROXIMITY_TENSOR_METRICS",
    "DEFAULT_PROXIMITY_TENSOR_METRICS",
    "DEFAULT_TENSOR_CHUNK_SIZE",
    "Proximity",
    "ProximityTensor",
    "ProximityTensorMetric",
]
