"""Proximity wrapper for PNA pixel datasets.

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
from anndata import AnnData
from scipy import sparse

from pixelator.pna.analysis.analytical_proximity_query_helper import add_join_count_p
from pixelator.pna.pixeldataset.io import PixelDataViewer, QueryBuilder
from pixelator.pna.pixeldataset.io.anndata_helper import AnnDataHelper
from pixelator.pna.utils import normalize_input_to_list, normalize_input_to_set


def _dense_count_matrix(adata: AnnData) -> np.ndarray:
    """Return ``adata.X`` as a dense 2D NumPy array."""
    x = adata.X
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


class Proximity:
    """Representation of a proximity data.

    This class allows you to access the proximity data as a pandas or polars
    DataFrame. From there you can analyze the data further using your favorite
    data analysis tools.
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
    ):
        """Create a new instance of Proximity."""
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
        self._query_builder = QueryBuilder()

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

    def __len__(self) -> int:
        """Get the number of proximity scores."""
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
    ) -> pl.DataFrame:
        if proximity_df.is_empty():
            return proximity_df.with_columns(
                marker_1_count=pl.Series("marker_1_count", [], dtype=pl.UInt32),
                marker_1_freq=pl.Series("marker_1_freq", [], dtype=pl.Float64),
                marker_2_count=pl.Series("marker_2_count", [], dtype=pl.UInt32),
                marker_2_freq=pl.Series("marker_2_freq", [], dtype=pl.Float64),
                min_count=pl.Series("min_count", [], dtype=pl.UInt32),
            )

        comp_names = adata.obs_names.to_list()
        marker_names = adata.var_names.to_list()
        n_rows = proximity_df.height
        if not comp_names or not marker_names:
            return proximity_df.with_columns(
                marker_1_count=pl.Series(
                    "marker_1_count", [None] * n_rows, dtype=pl.UInt32
                ),
                marker_1_freq=pl.Series(
                    "marker_1_freq", [None] * n_rows, dtype=pl.Float64
                ),
                marker_2_count=pl.Series(
                    "marker_2_count", [None] * n_rows, dtype=pl.UInt32
                ),
                marker_2_freq=pl.Series(
                    "marker_2_freq", [None] * n_rows, dtype=pl.Float64
                ),
                min_count=pl.Series("min_count", [None] * n_rows, dtype=pl.UInt32),
            )

        x = _dense_count_matrix(adata)
        counts = np.asarray(x, dtype=np.uint32)
        node_counts = x.sum(axis=1, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            freqs = counts.astype(np.float64) / node_counts[:, None]

        if adata.obs_names.is_unique:
            comp_enum = pl.Enum(comp_names)
            c_idx_s = (
                proximity_df["component"].cast(comp_enum, strict=False).to_physical()
            )
        elif "sample" in adata.obs.columns and "sample" in proximity_df.columns:
            obs_lookup = pl.DataFrame(
                {
                    "sample": pl.Series(
                        "sample",
                        adata.obs["sample"].astype(str).to_list(),
                        dtype=pl.String,
                    ),
                    "component": pl.Series("component", comp_names, dtype=pl.String),
                    "_c_idx": pl.Series(
                        "_c_idx", np.arange(len(comp_names), dtype=np.int64)
                    ),
                }
            ).unique(subset=["sample", "component"], keep="first")
            c_idx_s = proximity_df.select("sample", "component").join(
                obs_lookup,
                on=["sample", "component"],
                how="left",
                maintain_order="left",
            )["_c_idx"]
        else:
            unique_comp_names = list(dict.fromkeys(comp_names))
            first_row_indices = np.fromiter(
                (comp_names.index(name) for name in unique_comp_names),
                dtype=np.int64,
                count=len(unique_comp_names),
            )
            counts = counts[first_row_indices]
            freqs = freqs[first_row_indices]
            comp_enum = pl.Enum(unique_comp_names)
            c_idx_s = (
                proximity_df["component"].cast(comp_enum, strict=False).to_physical()
            )

        if not adata.var_names.is_unique:
            unique_marker_names = list(dict.fromkeys(marker_names))
            first_col_indices = np.fromiter(
                (marker_names.index(name) for name in unique_marker_names),
                dtype=np.int64,
                count=len(unique_marker_names),
            )
            counts = counts[:, first_col_indices]
            freqs = freqs[:, first_col_indices]
            marker_names = unique_marker_names

        marker_enum = pl.Enum(marker_names)
        m1_idx_s = (
            proximity_df["marker_1"].cast(marker_enum, strict=False).to_physical()
        )
        m2_idx_s = (
            proximity_df["marker_2"].cast(marker_enum, strict=False).to_physical()
        )

        if (
            c_idx_s.null_count() == 0
            and m1_idx_s.null_count() == 0
            and m2_idx_s.null_count() == 0
        ):
            c_idx = c_idx_s.to_numpy()
            m1_idx = m1_idx_s.to_numpy()
            m2_idx = m2_idx_s.to_numpy()
            c1 = counts[c_idx, m1_idx]
            c2 = counts[c_idx, m2_idx]
            f1 = freqs[c_idx, m1_idx]
            f2 = freqs[c_idx, m2_idx]
            min_c = np.minimum(c1, c2)
            return proximity_df.with_columns(
                marker_1_count=pl.Series("marker_1_count", c1, dtype=pl.UInt32),
                marker_1_freq=pl.Series("marker_1_freq", f1, dtype=pl.Float64),
                marker_2_count=pl.Series("marker_2_count", c2, dtype=pl.UInt32),
                marker_2_freq=pl.Series("marker_2_freq", f2, dtype=pl.Float64),
                min_count=pl.Series("min_count", min_c, dtype=pl.UInt32),
            )

        c_valid = c_idx_s.is_not_null()
        v1 = c_valid & m1_idx_s.is_not_null()
        v2 = c_valid & m2_idx_s.is_not_null()
        c_safe = c_idx_s.fill_null(0).to_numpy()
        m1_safe = m1_idx_s.fill_null(0).to_numpy()
        m2_safe = m2_idx_s.fill_null(0).to_numpy()

        c1_s = pl.Series("marker_1_count", counts[c_safe, m1_safe], dtype=pl.UInt32)
        f1_s = pl.Series("marker_1_freq", freqs[c_safe, m1_safe], dtype=pl.Float64)
        c2_s = pl.Series("marker_2_count", counts[c_safe, m2_safe], dtype=pl.UInt32)
        f2_s = pl.Series("marker_2_freq", freqs[c_safe, m2_safe], dtype=pl.Float64)

        return proximity_df.with_columns(
            marker_1_count=pl.when(v1).then(c1_s).otherwise(None),
            marker_1_freq=pl.when(v1).then(f1_s).otherwise(None),
            marker_2_count=pl.when(v2).then(c2_s).otherwise(None),
            marker_2_freq=pl.when(v2).then(f2_s).otherwise(None),
        ).with_columns(min_count=pl.min_horizontal("marker_1_count", "marker_2_count"))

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

    def _post_process(self, df: pl.DataFrame) -> pl.DataFrame:
        if self._calculate_from_edgelist:
            df = add_join_count_p(df)

        if self._add_marker_counts:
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
        query = self._query_builder.proximity_query(
            normalize_input_to_list(self._components),
            normalize_input_to_list(self._markers),
            calculate_from_edgelist=self._calculate_from_edgelist,
            add_log2_ratio=(self._add_log2_ratio_col and self._calculate_from_edgelist),
        )
        with self._view.open() as session:
            df = session.execute_lazy(query).collect()
        return self._post_process(df)

    def __str__(self) -> str:
        """Get a string representation of the Proximity."""
        n_proximity = len(self)
        return ", ".join(
            [
                f"Proximity({n_proximity:,} elements",
                f"add_marker_counts={self._add_marker_counts}",
                f"add_logratio={self._add_log2_ratio_col}",
                f"calculate_from_edgelist={self._calculate_from_edgelist})",
            ]
        )

    def __repr__(self):
        """Get a string representation of the Proximity."""
        return str(self)

    def _ipython_display_(self):
        return print(str(self))
