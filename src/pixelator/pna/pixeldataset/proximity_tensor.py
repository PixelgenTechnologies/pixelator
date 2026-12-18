"""Compact ``(n_components, n_pairs)`` proximity tensor representation.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import erfc

from pixelator.pna.analysis.analytical_proximity_query_helper import DEFAULT_MIN_STD
from pixelator.pna.utils.utils import normalize_input_to_list

ProximityTensorMetric = Literal[
    "join_count",
    "join_count_expected_mean",
    "join_count_expected_sd",
    "join_count_z",
    "join_count_p",
    "log2_ratio",
]

ALL_PROXIMITY_TENSOR_METRICS: Sequence[ProximityTensorMetric] = (
    "join_count",
    "join_count_expected_mean",
    "join_count_expected_sd",
    "join_count_z",
    "join_count_p",
    "log2_ratio",
)
DEFAULT_PROXIMITY_TENSOR_METRICS: Sequence[ProximityTensorMetric] = (
    "log2_ratio",
    "join_count_z",
)
DEFAULT_TENSOR_CHUNK_SIZE = 32

_SUPPORTED_METRICS_SET = frozenset(ALL_PROXIMITY_TENSOR_METRICS)
_SUMMARY_METRICS = frozenset({"log2_ratio", "join_count_z"})
_SUMMARY_STATS = frozenset({"mean", "median"})
_INV_SQRT2 = 1.0 / np.sqrt(2.0)
_MEDIAN_PAIR_CHUNK = 2048


@dataclass(frozen=True, slots=True)
class ProximityTensor:
    """Compact ``(n_components, n_pairs)`` representation of proximity scores.

    Marker pairs follow the lexicographic upper triangle ``(markers[i], markers[j])``
    for ``0 <= i <= j < len(markers)``, matching ``np.triu_indices(len(markers))``.
    Undetected ``(component, pair)`` entries have ``detected[c, p] == False`` and
    zero values in numeric score arrays (``1.0`` in ``join_count_p``), so
    zero-padded cohort summaries can operate directly on the dense arrays.

    Attributes:
        components: Component IDs along axis 0 (length ``C``).
        samples: Sample name for each component along axis 0 (length ``C``).
        markers: Sorted unique marker names defining axis 1 (length ``M``).
        detected: Boolean mask of shape ``(C, P)`` where ``True`` indicates that
            both markers of pair ``p`` were present in component ``c`` and passed
            any active marker/count/frequency filters.
        log2_ratio: Optional ``(C, P)`` float array of ``log2_ratio`` scores.
        join_count_z: Optional ``(C, P)`` float array of ``join_count_z`` scores.
        join_count: Optional ``(C, P)`` uint32 array of observed join counts.
        join_count_expected_mean: Optional ``(C, P)`` float array of expected means.
        join_count_expected_sd: Optional ``(C, P)`` float array of expected SDs.
        join_count_p: Optional ``(C, P)`` float64 array of two-sided p-values.
    """

    components: Sequence[str]
    samples: Sequence[str]
    markers: Sequence[str]
    detected: np.ndarray
    log2_ratio: np.ndarray | None = None
    join_count_z: np.ndarray | None = None
    join_count: np.ndarray | None = None
    join_count_expected_mean: np.ndarray | None = None
    join_count_expected_sd: np.ndarray | None = None
    join_count_p: np.ndarray | None = None

    @property
    def n_components(self) -> int:
        """Number of components along axis 0."""
        return len(self.components)

    @property
    def n_markers(self) -> int:
        """Number of unique markers."""
        return len(self.markers)

    @property
    def n_pairs(self) -> int:
        """Number of unordered marker pairs along axis 1."""
        m = len(self.markers)
        return m * (m + 1) // 2

    @property
    def shape(self) -> tuple[int, int]:
        """Shape ``(n_components, n_pairs)`` of each score array."""
        return (self.n_components, self.n_pairs)

    @property
    def pair_indices(self) -> tuple[np.ndarray, np.ndarray]:
        """Upper-triangle index arrays ``(marker_1_idx, marker_2_idx)``."""
        return np.triu_indices(self.n_markers)

    @property
    def marker_pairs(self) -> Sequence[tuple[str, str]]:
        """Ordered ``(marker_1, marker_2)`` pairs corresponding to axis 1."""
        triu_i, triu_j = self.pair_indices
        return tuple(
            (self.markers[int(i)], self.markers[int(j)])
            for i, j in zip(triu_i, triu_j, strict=True)
        )

    @property
    def available_metrics(self) -> Sequence[ProximityTensorMetric]:
        """Metric names populated on this tensor in canonical column order."""
        return tuple(
            name
            for name in ALL_PROXIMITY_TENSOR_METRICS
            if getattr(self, name) is not None
        )

    def get_metric(self, name: ProximityTensorMetric) -> np.ndarray:
        """Return the ``(C, P)`` array for ``name``.

        Args:
            name: Metric name to retrieve.

        Returns:
            The ``(C, P)`` NumPy array for ``name``.

        Raises:
            ValueError: If ``name`` is not a recognized metric or was not computed.
        """
        if name not in _SUPPORTED_METRICS_SET:
            raise ValueError(
                f"Unknown metric {name!r}; expected one of {ALL_PROXIMITY_TENSOR_METRICS}."
            )
        array = getattr(self, name)
        if array is None:
            raise ValueError(
                f"Metric {name!r} was not computed on this ProximityTensor "
                f"(available: {self.available_metrics})."
            )
        return array

    def to_polars(self) -> pl.DataFrame:
        """Expand detected ``(component, pair)`` entries into a long-format Polars DataFrame."""
        metrics = self.available_metrics
        c_idx, p_idx = np.nonzero(self.detected)

        if len(c_idx) == 0:
            schema: dict[str, pl.DataType] = {
                "sample": pl.String(),
                "component": pl.String(),
                "marker_1": pl.String(),
                "marker_2": pl.String(),
            }
            for name in metrics:
                arr = self.get_metric(name)
                if arr.dtype == np.uint32:
                    schema[name] = pl.UInt32()
                elif arr.dtype == np.float32:
                    schema[name] = pl.Float32()
                else:
                    schema[name] = pl.Float64()
            return pl.DataFrame(schema=schema)

        triu_i, triu_j = self.pair_indices
        samples_arr = np.asarray(self.samples, dtype=object)
        components_arr = np.asarray(self.components, dtype=object)
        markers_arr = np.asarray(self.markers, dtype=object)

        columns: dict[str, pl.Series] = {
            "sample": pl.Series("sample", samples_arr[c_idx], dtype=pl.String),
            "component": pl.Series("component", components_arr[c_idx], dtype=pl.String),
            "marker_1": pl.Series(
                "marker_1", markers_arr[triu_i[p_idx]], dtype=pl.String
            ),
            "marker_2": pl.Series(
                "marker_2", markers_arr[triu_j[p_idx]], dtype=pl.String
            ),
        }
        for name in metrics:
            arr = self.get_metric(name)
            columns[name] = pl.Series(name, arr[c_idx, p_idx])
        return pl.DataFrame(columns)

    def to_df(self) -> pd.DataFrame:
        """Expand detected ``(component, pair)`` entries into a long-format pandas DataFrame."""
        return self.to_polars().to_pandas()

    def summarize(
        self,
        proximity_metric: Literal["log2_ratio", "join_count_z"] = "log2_ratio",
        *,
        group_vars: str | Sequence[str] | None = None,
        obs: pd.DataFrame | None = None,
        include_missing_obs: bool = True,
        summary_stat: Literal["mean", "median"] = "mean",
    ) -> pd.DataFrame:
        """Summarize per-component proximity scores directly on the ``(C, P)`` tensor.

        Matches the output schema and semantics of
        :func:`~pixelator.pna.analysis.proximity.summarize_proximity_scores`
        without materializing a long-format DataFrame.

        Args:
            proximity_metric: Metric to summarize (``"log2_ratio"`` or
                ``"join_count_z"``). Defaults to ``"log2_ratio"``.
            group_vars: Optional column name(s) to stratify the summary by.
                ``"sample"`` is always available from the tensor; other columns
                are looked up in ``obs``.
            obs: Optional component metadata DataFrame indexed by component ID
                (e.g. ``dataset.adata().obs``), required when ``group_vars``
                references columns other than ``"sample"``.
            include_missing_obs: If ``True``, components where a pair was not
                detected contribute ``0`` to the summary statistic.
            summary_stat: Summary statistic to compute (``"mean"`` or
                ``"median"``). Defaults to ``"mean"``.

        Returns:
            A pandas DataFrame with columns ``[*group_vars, "marker_1",
            "marker_2", "n_cells_detected", "n_cells", "n_cells_missing",
            "pct_detected", f"{summary_stat}_{proximity_metric}"]``.

        Raises:
            ValueError: If ``proximity_metric`` or ``summary_stat`` is invalid,
                the metric is not present on the tensor, or required grouping
                columns/components are missing.
        """
        if proximity_metric not in _SUMMARY_METRICS:
            raise ValueError(
                f"proximity_metric must be one of {tuple(sorted(_SUMMARY_METRICS))}, "
                f"got {proximity_metric!r}."
            )
        if summary_stat not in _SUMMARY_STATS:
            raise ValueError(
                f"summary_stat must be one of {tuple(sorted(_SUMMARY_STATS))}, "
                f"got {summary_stat!r}."
            )

        values = self.get_metric(proximity_metric)
        group_cols = normalize_input_to_list(group_vars) or []
        summary_col = f"{summary_stat}_{proximity_metric}"
        output_columns = [
            *group_cols,
            "marker_1",
            "marker_2",
            "n_cells_detected",
            "n_cells",
            "n_cells_missing",
            "pct_detected",
            summary_col,
        ]

        if self.n_components == 0 or self.n_pairs == 0:
            return pd.DataFrame(columns=output_columns)

        triu_i, triu_j = self.pair_indices
        markers_arr = np.asarray(self.markers, dtype=object)

        if not group_cols:
            return _summarize_stratum(
                values=values,
                detected=self.detected,
                row_indices=None,
                triu_i=triu_i,
                triu_j=triu_j,
                markers_arr=markers_arr,
                include_missing_obs=include_missing_obs,
                summary_stat=summary_stat,
                summary_col=summary_col,
                stratum_values={},
                output_columns=output_columns,
            )

        group_df = _build_group_frame(
            components=self.components,
            samples=self.samples,
            group_cols=group_cols,
            obs=obs,
        )
        frames: list[pd.DataFrame] = []
        for keys, group in group_df.groupby(group_cols, sort=True):
            key_tuple = keys if isinstance(keys, tuple) else (keys,)
            stratum_values = dict(zip(group_cols, key_tuple, strict=True))
            row_indices = group["_row_idx"].to_numpy(dtype=np.intp)
            frame = _summarize_stratum(
                values=values,
                detected=self.detected,
                row_indices=row_indices,
                triu_i=triu_i,
                triu_j=triu_j,
                markers_arr=markers_arr,
                include_missing_obs=include_missing_obs,
                summary_stat=summary_stat,
                summary_col=summary_col,
                stratum_values=stratum_values,
                output_columns=output_columns,
            )
            if not frame.empty:
                frames.append(frame)

        if not frames:
            return pd.DataFrame(columns=output_columns)
        return pd.concat(frames, ignore_index=True)[output_columns]


def _build_group_frame(
    *,
    components: Sequence[str],
    samples: Sequence[str],
    group_cols: list[str],
    obs: pd.DataFrame | None,
) -> pd.DataFrame:
    """Resolve ``group_cols`` aligned to tensor axis 0."""
    data: dict[str, object] = {"_row_idx": np.arange(len(components), dtype=np.intp)}
    extra_cols = [col for col in group_cols if col != "sample"]

    if "sample" in group_cols:
        if obs is not None and "sample" in obs.columns:
            extra_cols = group_cols
        else:
            data["sample"] = list(samples)

    if extra_cols:
        if obs is None:
            raise ValueError(
                f"obs must be provided when group_vars contains {extra_cols}."
            )
        missing_cols = [col for col in extra_cols if col not in obs.columns]
        if missing_cols:
            raise ValueError(
                f"obs is missing required group_vars column(s): {sorted(missing_cols)}."
            )
        if obs.index.is_unique:
            missing_components = [comp for comp in components if comp not in obs.index]
            if missing_components:
                raise ValueError(
                    f"obs is missing component(s) present in tensor: {missing_components[:5]}."
                )
            aligned = obs.loc[list(components), extra_cols]
            for col in extra_cols:
                data[col] = aligned[col].to_numpy()
        elif "sample" in obs.columns:
            obs_keys = pd.DataFrame(
                {
                    "_sample": obs["sample"].astype(str).to_numpy(),
                    "_component": obs.index.astype(str).to_numpy(),
                    **{col: obs[col].to_numpy() for col in extra_cols},
                }
            ).drop_duplicates(subset=["_sample", "_component"], keep="first")
            tensor_keys = pd.DataFrame(
                {
                    "_sample": list(samples),
                    "_component": list(components),
                    "_row_idx": np.arange(len(components), dtype=np.intp),
                }
            )
            merged = tensor_keys.merge(
                obs_keys, on=["_sample", "_component"], how="left", indicator=True
            )
            missing_mask = merged["_merge"] != "both"
            if missing_mask.any():
                missing_components = merged.loc[missing_mask, "_component"].tolist()
                raise ValueError(
                    f"obs is missing component(s) present in tensor: {missing_components[:5]}."
                )
            for col in extra_cols:
                data[col] = merged[col].to_numpy()
        else:
            dedup_obs = obs[~obs.index.duplicated(keep="first")]
            missing_components = [
                comp for comp in components if comp not in dedup_obs.index
            ]
            if missing_components:
                raise ValueError(
                    f"obs is missing component(s) present in tensor: {missing_components[:5]}."
                )
            aligned = dedup_obs.loc[list(components), extra_cols]
            for col in extra_cols:
                data[col] = aligned[col].to_numpy()

    return pd.DataFrame(data)


def _summarize_stratum(
    *,
    values: np.ndarray,
    detected: np.ndarray,
    row_indices: np.ndarray | None,
    triu_i: np.ndarray,
    triu_j: np.ndarray,
    markers_arr: np.ndarray,
    include_missing_obs: bool,
    summary_stat: Literal["mean", "median"],
    summary_col: str,
    stratum_values: dict[str, object],
    output_columns: list[str],
) -> pd.DataFrame:
    """Summarize one stratum of rows in ``values``."""
    sub_det = detected if row_indices is None else detected[row_indices]
    n_cells = sub_det.shape[0]
    if n_cells == 0:
        return pd.DataFrame(columns=output_columns)

    n_detected = sub_det.sum(axis=0, dtype=np.int64)
    keep = np.flatnonzero(n_detected > 0)
    if len(keep) == 0:
        return pd.DataFrame(columns=output_columns)

    sub_vals = values if row_indices is None else values[row_indices]
    n_det_keep = n_detected[keep]
    n_missing_keep = n_cells - n_det_keep
    pct_detected_keep = n_det_keep / n_cells

    if summary_stat == "mean":
        sums = sub_vals[:, keep].sum(axis=0, dtype=np.float64)
        denom: int | np.ndarray = n_cells if include_missing_obs else n_det_keep
        stat_vals = sums / denom
    elif include_missing_obs:
        stat_vals = np.median(sub_vals[:, keep], axis=0).astype(np.float64, copy=False)
    else:
        stat_vals = np.empty(len(keep), dtype=np.float64)
        for start in range(0, len(keep), _MEDIAN_PAIR_CHUNK):
            end = min(start + _MEDIAN_PAIR_CHUNK, len(keep))
            cols = keep[start:end]
            masked = np.where(
                sub_det[:, cols],
                sub_vals[:, cols].astype(np.float64, copy=False),
                np.nan,
            )
            stat_vals[start:end] = np.nanmedian(masked, axis=0)

    data: dict[str, object] = {
        col: [val] * len(keep) for col, val in stratum_values.items()
    }
    data.update(
        {
            "marker_1": markers_arr[triu_i[keep]],
            "marker_2": markers_arr[triu_j[keep]],
            "n_cells_detected": n_det_keep,
            "n_cells": np.full(len(keep), n_cells, dtype=np.int64),
            "n_cells_missing": n_missing_keep,
            "pct_detected": pct_detected_keep,
            summary_col: stat_vals,
        }
    )
    return pd.DataFrame(data)[output_columns]


def _empty_tensor(
    metrics: Sequence[ProximityTensorMetric],
    out_dtype: np.dtype,
) -> ProximityTensor:
    """Return an empty ``(0, 0)`` ProximityTensor with typed metric arrays."""
    metric_arrays: dict[str, np.ndarray | None] = {
        name: None for name in ALL_PROXIMITY_TENSOR_METRICS
    }
    for name in metrics:
        if name == "join_count":
            metric_arrays[name] = np.empty((0, 0), dtype=np.uint32)
        elif name == "join_count_p":
            metric_arrays[name] = np.empty((0, 0), dtype=np.float64)
        else:
            metric_arrays[name] = np.empty((0, 0), dtype=out_dtype)
    return ProximityTensor(
        components=(),
        samples=(),
        markers=(),
        detected=np.empty((0, 0), dtype=bool),
        **metric_arrays,
    )


def _validate_tensor_options(
    metrics: Iterable[ProximityTensorMetric],
    dtype: Literal["float32", "float64"],
    min_std: float,
    chunk_size: int,
) -> tuple[tuple[ProximityTensorMetric, ...], np.dtype[np.floating]]:
    """Validate common ProximityTensor construction parameters."""
    metrics_tuple = tuple(dict.fromkeys(metrics))
    if not metrics_tuple:
        raise ValueError("metrics must contain at least one metric name.")
    invalid_metrics = [m for m in metrics_tuple if m not in _SUPPORTED_METRICS_SET]
    if invalid_metrics:
        raise ValueError(
            f"Unsupported metric(s) {invalid_metrics}; expected subset of "
            f"{ALL_PROXIMITY_TENSOR_METRICS}."
        )
    out_dtype: np.dtype[np.floating]
    if dtype == "float32":
        out_dtype = np.dtype(np.float32)
    elif dtype == "float64":
        out_dtype = np.dtype(np.float64)
    else:
        raise ValueError(f"dtype must be 'float32' or 'float64', got {dtype!r}.")
    if (
        isinstance(min_std, bool)
        or not isinstance(min_std, (int, float, np.integer, np.floating))
        or not np.isfinite(min_std)
        or min_std <= 0
    ):
        raise ValueError(f"min_std must be a positive finite number, got {min_std!r}.")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, (int, np.integer))
        or chunk_size < 1
    ):
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    return metrics_tuple, out_dtype


def proximity_tensor_from_polars(
    proximity_df: pl.DataFrame,
    *,
    metrics: Iterable[ProximityTensorMetric] = DEFAULT_PROXIMITY_TENSOR_METRICS,
    dtype: Literal["float32", "float64"] = "float64",
    min_std: float = DEFAULT_MIN_STD,
    chunk_size: int = DEFAULT_TENSOR_CHUNK_SIZE,
) -> ProximityTensor:
    """Pack a long-format proximity Polars DataFrame into a ``(C, P)`` ProximityTensor.

    Args:
        proximity_df: Long-format proximity table containing ``sample``,
            ``component``, ``marker_1``, ``marker_2``, and metric columns.
        metrics: Metrics to populate on the returned :class:`ProximityTensor`.
            If ``"log2_ratio"`` is requested and not present as a column, it is
            derived from ``join_count`` and ``join_count_expected_mean``.
        dtype: Storage floating-point precision for score arrays (``"float32"``
            or ``"float64"``). ``join_count_p`` is always stored in ``float64``.
        min_std: Validated for option parity with edgelist scoring.
        chunk_size: Validated for option parity with edgelist scoring.

    Returns:
        A :class:`ProximityTensor` with shape ``(C, P)``.

    Raises:
        ValueError: If options are invalid or a requested metric column is missing.
    """
    metrics_tuple, out_dtype = _validate_tensor_options(
        metrics, dtype, min_std, chunk_size
    )
    if proximity_df.is_empty():
        return _empty_tensor(metrics_tuple, out_dtype)

    if "sample" in proximity_df.columns:
        df = proximity_df
    else:
        df = proximity_df.with_columns(pl.lit("").alias("sample"))

    comp_sample_df = (
        df.select("component", "sample").unique().sort("component", "sample")
    )
    n_comp = comp_sample_df.height
    comp_list = comp_sample_df["component"].to_list()
    sample_list = comp_sample_df["sample"].to_list()
    unique_component_names = comp_sample_df["component"].n_unique() == n_comp

    if unique_component_names:
        comp_enum = pl.Enum(comp_list)
        c_idx = (
            df["component"]
            .cast(comp_enum)
            .to_physical()
            .to_numpy()
            .astype(np.int64, copy=False)
        )
    else:
        indexed_cs = comp_sample_df.with_row_index("_c_idx")
        c_idx = (
            df.select("component", "sample")
            .join(
                indexed_cs,
                on=["component", "sample"],
                how="left",
                maintain_order="left",
            )["_c_idx"]
            .to_numpy()
            .astype(np.int64, copy=False)
        )

    kept_markers = sorted(
        set(pl.concat([df["marker_1"], df["marker_2"]]).unique().to_list())
    )
    n_markers = len(kept_markers)
    n_pairs = n_markers * (n_markers + 1) // 2
    marker_enum = pl.Enum(kept_markers)
    m1 = (
        df["marker_1"]
        .cast(marker_enum)
        .to_physical()
        .to_numpy()
        .astype(np.int64, copy=False)
    )
    m2 = (
        df["marker_2"]
        .cast(marker_enum)
        .to_physical()
        .to_numpy()
        .astype(np.int64, copy=False)
    )
    a = np.minimum(m1, m2)
    b = np.maximum(m1, m2)
    p_idx = a * (2 * n_markers - a - 1) // 2 + b

    detected = np.zeros((n_comp, n_pairs), dtype=bool)
    detected[c_idx, p_idx] = True

    metric_arrays: dict[str, np.ndarray | None] = {
        name: None for name in ALL_PROXIMITY_TENSOR_METRICS
    }
    for name in metrics_tuple:
        if name == "log2_ratio" and "log2_ratio" not in df.columns:
            if (
                "join_count" not in df.columns
                or "join_count_expected_mean" not in df.columns
            ):
                raise ValueError(
                    "Stored proximity table is missing 'log2_ratio' and cannot "
                    "derive it without 'join_count' and 'join_count_expected_mean'."
                )
            jc_vals = df["join_count"].to_numpy().astype(np.float64, copy=False)
            mean_vals = (
                df["join_count_expected_mean"].to_numpy().astype(np.float64, copy=False)
            )
            vals: np.ndarray = np.log2(
                np.maximum(jc_vals, 1.0) / np.maximum(mean_vals, 1.0)
            )
        elif name not in df.columns:
            raise ValueError(
                f"Stored proximity table is missing requested metric column {name!r}."
            )
        else:
            vals = df[name].to_numpy()

        if name == "join_count":
            arr = np.zeros((n_comp, n_pairs), dtype=np.uint32)
            arr[c_idx, p_idx] = vals.astype(np.uint32, copy=False)
        elif name == "join_count_p":
            arr = np.ones((n_comp, n_pairs), dtype=np.float64)
            arr[c_idx, p_idx] = vals.astype(np.float64, copy=False)
        else:
            arr = np.zeros((n_comp, n_pairs), dtype=out_dtype)
            arr[c_idx, p_idx] = vals.astype(out_dtype, copy=False)
        metric_arrays[name] = arr

    return ProximityTensor(
        components=tuple(comp_list),
        samples=tuple(sample_list),
        markers=tuple(kept_markers),
        detected=detected,
        **metric_arrays,
    )


def compute_proximity_tensor_from_directed_pairs(
    directed_pairs: pl.DataFrame,
    *,
    markers: set[str] | None = None,
    passing_markers: pl.DataFrame | None = None,
    metrics: Iterable[ProximityTensorMetric] = DEFAULT_PROXIMITY_TENSOR_METRICS,
    dtype: Literal["float32", "float64"] = "float64",
    min_std: float = DEFAULT_MIN_STD,
    chunk_size: int = DEFAULT_TENSOR_CHUNK_SIZE,
) -> ProximityTensor:
    """Compute a compact ``(C, P)`` ProximityTensor from sparse directed pair counts.

    Total edge counts (``E``) and per-marker side counts (``e1``, ``e2``) are
    always computed over the full ``directed_pairs`` table before applying
    ``markers`` or ``passing_markers`` filters, preserving exact analytical
    Hypergeometric moments.

    Args:
        directed_pairs: Polars DataFrame with columns ``sample``, ``component``,
            ``marker_1``, ``marker_2``, and ``cnt`` from
            :func:`~pixelator.pna.analysis.analytical_proximity_query_helper.directed_pair_counts_query`.
        markers: Optional set of marker names to keep in the output tensor.
        passing_markers: Optional Polars DataFrame with columns ``component``
            and ``marker`` (and optionally ``sample``) specifying per-component
            passing markers (from ``min_marker_count`` /
            ``background_threshold_pct``).
        metrics: Metrics to populate on the returned :class:`ProximityTensor`.
            Defaults to ``("log2_ratio", "join_count_z")``.
        dtype: Storage floating-point precision for score arrays (``"float32"``
            or ``"float64"``). Intermediate scoring always runs in ``float64``,
            and ``join_count_p`` is always stored in ``float64`` to avoid
            underflow at large ``|z|``.
        min_std: Minimum standard deviation floor for ``join_count_z``.
        chunk_size: Number of components processed per batch.

    Returns:
        A :class:`ProximityTensor` with shape ``(C, P)``.

    Raises:
        ValueError: If ``metrics``, ``dtype``, ``min_std``, or ``chunk_size``
            are invalid.
    """
    metrics_tuple, out_dtype = _validate_tensor_options(
        metrics, dtype, min_std, chunk_size
    )

    if (
        directed_pairs.is_empty()
        or (markers is not None and len(markers) == 0)
        or (passing_markers is not None and passing_markers.is_empty())
    ):
        return _empty_tensor(metrics_tuple, out_dtype)

    comp_sample_df = (
        directed_pairs.select("component", "sample")
        .unique()
        .sort("component", "sample")
    )
    n_comp = comp_sample_df.height
    comp_list = comp_sample_df["component"].to_list()
    sample_list = comp_sample_df["sample"].to_list()
    unique_component_names = comp_sample_df["component"].n_unique() == n_comp

    if unique_component_names:
        comp_enum = pl.Enum(comp_list)
        c_idx = (
            directed_pairs["component"]
            .cast(comp_enum)
            .to_physical()
            .to_numpy()
            .astype(np.int64, copy=False)
        )
    else:
        indexed_cs = comp_sample_df.with_row_index("_c_idx")
        c_idx = (
            directed_pairs.select("component", "sample")
            .join(
                indexed_cs,
                on=["component", "sample"],
                how="left",
                maintain_order="left",
            )["_c_idx"]
            .to_numpy()
            .astype(np.int64, copy=False)
        )

    cnt = directed_pairs["cnt"].to_numpy().astype(np.float64, copy=False)
    total_edges = np.bincount(c_idx, weights=cnt, minlength=n_comp)
    var_denom = total_edges * total_edges * np.maximum(total_edges - 1.0, 1.0)

    all_markers_set = set(
        pl.concat([directed_pairs["marker_1"], directed_pairs["marker_2"]])
        .unique()
        .to_list()
    )
    kept_markers_set = (
        all_markers_set.intersection(markers)
        if markers is not None
        else all_markers_set
    )
    if passing_markers is not None:
        kept_markers_set = kept_markers_set.intersection(
            passing_markers["marker"].unique().to_list()
        )
    kept_markers = sorted(kept_markers_set)
    if not kept_markers:
        return _empty_tensor(metrics_tuple, out_dtype)

    n_markers = len(kept_markers)
    marker_enum = pl.Enum(kept_markers)
    m1_s = directed_pairs["marker_1"].cast(marker_enum, strict=False).to_physical()
    m2_s = directed_pairs["marker_2"].cast(marker_enum, strict=False).to_physical()
    v1_s = m1_s.is_not_null()
    v2_s = m2_s.is_not_null()
    v1 = v1_s.to_numpy()
    v2 = v2_s.to_numpy()

    m1_valid = m1_s.filter(v1_s).to_numpy().astype(np.int64, copy=False)
    m2_valid = m2_s.filter(v2_s).to_numpy().astype(np.int64, copy=False)

    e1 = np.bincount(
        c_idx[v1] * n_markers + m1_valid,
        weights=cnt[v1],
        minlength=n_comp * n_markers,
    ).reshape(n_comp, n_markers)
    e2 = np.bincount(
        c_idx[v2] * n_markers + m2_valid,
        weights=cnt[v2],
        minlength=n_comp * n_markers,
    ).reshape(n_comp, n_markers)

    marker_present = (e1 > 0.0) | (e2 > 0.0)

    if passing_markers is not None:
        passing_mask = np.zeros((n_comp, n_markers), dtype=bool)
        pm_m_s = passing_markers["marker"].cast(marker_enum, strict=False).to_physical()
        pm_has_sample = "sample" in passing_markers.columns
        if unique_component_names and not pm_has_sample:
            pm_c_s = (
                passing_markers["component"].cast(comp_enum, strict=False).to_physical()
            )
            pm_valid_s = pm_c_s.is_not_null() & pm_m_s.is_not_null()
            if pm_valid_s.any():
                pm_c = pm_c_s.filter(pm_valid_s).to_numpy().astype(np.intp, copy=False)
                pm_m = pm_m_s.filter(pm_valid_s).to_numpy().astype(np.intp, copy=False)
                passing_mask[pm_c, pm_m] = True
        else:
            join_cols = ["sample", "component"] if pm_has_sample else ["component"]
            pm_with_m = passing_markers.with_columns(_m_idx=pm_m_s).filter(
                pl.col("_m_idx").is_not_null()
            )
            joined = (
                comp_sample_df.with_row_index("_c_idx")
                .select("_c_idx", *join_cols)
                .join(pm_with_m, on=join_cols, how="inner")
            )
            if not joined.is_empty():
                passing_mask[
                    joined["_c_idx"].to_numpy().astype(np.intp, copy=False),
                    joined["_m_idx"].to_numpy().astype(np.intp, copy=False),
                ] = True
        marker_present &= passing_mask

    # Filter both_kept edges before any component/marker pruning.
    both_s = v1_s & v2_s
    both = both_s.to_numpy()
    c_both = c_idx[both]
    m1_both = m1_s.filter(both_s).to_numpy().astype(np.int64, copy=False)
    m2_both = m2_s.filter(both_s).to_numpy().astype(np.int64, copy=False)
    cnt_both = cnt[both]

    keep_comp_mask = marker_present.any(axis=1)
    if not keep_comp_mask.any():
        return _empty_tensor(metrics_tuple, out_dtype)

    if not keep_comp_mask.all():
        comp_remap = np.full(n_comp, -1, dtype=np.int64)
        kept_comp_indices = np.flatnonzero(keep_comp_mask)
        comp_remap[kept_comp_indices] = np.arange(
            len(kept_comp_indices), dtype=np.int64
        )
        comp_list = [comp_list[int(i)] for i in kept_comp_indices]
        sample_list = [sample_list[int(i)] for i in kept_comp_indices]
        total_edges = total_edges[kept_comp_indices]
        var_denom = var_denom[kept_comp_indices]
        e1 = e1[kept_comp_indices]
        e2 = e2[kept_comp_indices]
        marker_present = marker_present[kept_comp_indices]
        n_comp = len(kept_comp_indices)

        c_both = comp_remap[c_both]
        valid_edge = c_both >= 0
        c_both = c_both[valid_edge]
        m1_both = m1_both[valid_edge]
        m2_both = m2_both[valid_edge]
        cnt_both = cnt_both[valid_edge]

    keep_marker_mask = marker_present.any(axis=0)
    if not keep_marker_mask.all():
        marker_remap = np.full(n_markers, -1, dtype=np.int64)
        kept_marker_indices = np.flatnonzero(keep_marker_mask)
        marker_remap[kept_marker_indices] = np.arange(
            len(kept_marker_indices), dtype=np.int64
        )
        kept_markers = [kept_markers[int(i)] for i in kept_marker_indices]
        e1 = e1[:, kept_marker_indices]
        e2 = e2[:, kept_marker_indices]
        marker_present = marker_present[:, kept_marker_indices]
        n_markers = len(kept_marker_indices)

        m1_both = marker_remap[m1_both]
        m2_both = marker_remap[m2_both]
        valid_edge = (m1_both >= 0) & (m2_both >= 0)
        c_both = c_both[valid_edge]
        m1_both = m1_both[valid_edge]
        m2_both = m2_both[valid_edge]
        cnt_both = cnt_both[valid_edge]

    n_pairs = n_markers * (n_markers + 1) // 2
    triu_i, triu_j = np.triu_indices(n_markers)
    is_self = triu_i == triu_j

    a_both = np.minimum(m1_both, m2_both)
    b_both = np.maximum(m1_both, m2_both)
    p_both = a_both * (2 * n_markers - a_both - 1) // 2 + b_both

    order = np.argsort(c_both, kind="mergesort")
    c_both = c_both[order]
    p_both = p_both[order]
    cnt_both = cnt_both[order]

    metrics_set = set(metrics_tuple)
    need_mean = bool(
        metrics_set
        & {
            "join_count_expected_mean",
            "join_count_z",
            "join_count_p",
            "log2_ratio",
        }
    )
    need_sd = bool(
        metrics_set & {"join_count_expected_sd", "join_count_z", "join_count_p"}
    )
    need_z = bool(metrics_set & {"join_count_z", "join_count_p"})
    need_jc = bool(
        metrics_set & {"join_count", "join_count_z", "join_count_p", "log2_ratio"}
    )

    detected = np.zeros((n_comp, n_pairs), dtype=bool)
    out_log2 = (
        np.zeros((n_comp, n_pairs), dtype=out_dtype)
        if "log2_ratio" in metrics_set
        else None
    )
    out_z = (
        np.zeros((n_comp, n_pairs), dtype=out_dtype)
        if "join_count_z" in metrics_set
        else None
    )
    out_jc = (
        np.zeros((n_comp, n_pairs), dtype=np.uint32)
        if "join_count" in metrics_set
        else None
    )
    out_mean = (
        np.zeros((n_comp, n_pairs), dtype=out_dtype)
        if "join_count_expected_mean" in metrics_set
        else None
    )
    out_sd = (
        np.zeros((n_comp, n_pairs), dtype=out_dtype)
        if "join_count_expected_sd" in metrics_set
        else None
    )
    out_p = (
        np.ones((n_comp, n_pairs), dtype=np.float64)
        if "join_count_p" in metrics_set
        else None
    )

    min_std_f = float(min_std)
    edge_ptr = 0
    n_edges_both = len(c_both)

    for c_start in range(0, n_comp, chunk_size):
        c_end = min(c_start + chunk_size, n_comp)
        b_size = c_end - c_start

        pres_b = marker_present[c_start:c_end]
        det_b = pres_b[:, triu_i] & pres_b[:, triu_j]
        detected[c_start:c_end] = det_b

        edge_end = int(np.searchsorted(c_both, c_end, side="left"))
        if need_jc:
            if edge_end > edge_ptr:
                c_slice = c_both[edge_ptr:edge_end] - c_start
                p_slice = p_both[edge_ptr:edge_end]
                cnt_slice = cnt_both[edge_ptr:edge_end]
                jc_b = np.bincount(
                    c_slice * n_pairs + p_slice,
                    weights=cnt_slice,
                    minlength=b_size * n_pairs,
                ).reshape(b_size, n_pairs)
            else:
                jc_b = np.zeros((b_size, n_pairs), dtype=np.float64)
            if out_jc is not None:
                out_jc[c_start:c_end] = np.where(det_b, jc_b, 0.0).astype(
                    np.uint32, copy=False
                )
        edge_ptr = edge_end

        if not (need_mean or need_sd):
            continue

        e1_b = e1[c_start:c_end]
        e2_b = e2[c_start:c_end]
        e_tot = total_edges[c_start:c_end, None]

        e1_a = e1_b[:, triu_i]
        e2_a = e2_b[:, triu_i]
        e1_j = e1_b[:, triu_j]
        e2_j = e2_b[:, triu_j]

        if need_mean:
            inv_e = 1.0 / e_tot
            mean_ab = (e1_a * e2_j) * inv_e
            mean_ba = (e1_j * e2_a) * inv_e
            mean_b = np.where(is_self, mean_ab, mean_ab + mean_ba)
            if out_mean is not None:
                out_mean[c_start:c_end] = np.where(det_b, mean_b, 0.0).astype(
                    out_dtype, copy=False
                )
            if out_log2 is not None:
                log2_b = np.log2(np.maximum(jc_b, 1.0) / np.maximum(mean_b, 1.0))
                out_log2[c_start:c_end] = np.where(det_b, log2_b, 0.0).astype(
                    out_dtype, copy=False
                )

        if need_sd:
            inv_vd = 1.0 / var_denom[c_start:c_end, None]
            var_ab = (e1_a * e2_j * (e_tot - e1_a) * (e_tot - e2_j)) * inv_vd
            var_ba = (e1_j * e2_a * (e_tot - e1_j) * (e_tot - e2_a)) * inv_vd
            cov_b = (e1_a * e1_j * e2_a * e2_j) * inv_vd
            var_b = np.where(is_self, var_ab, var_ab + var_ba + 2.0 * cov_b)
            sd_b = np.sqrt(np.maximum(var_b, 0.0))
            if out_sd is not None:
                out_sd[c_start:c_end] = np.where(det_b, sd_b, 0.0).astype(
                    out_dtype, copy=False
                )

            if need_z:
                z_b = (jc_b - mean_b) / np.maximum(sd_b, min_std_f)
                z_b = np.where(det_b, z_b, 0.0)
                if out_z is not None:
                    out_z[c_start:c_end] = z_b.astype(out_dtype, copy=False)
                if out_p is not None:
                    p_b = erfc(np.abs(z_b) * _INV_SQRT2)
                    out_p[c_start:c_end] = np.where(det_b, p_b, 1.0)

    # Sanity check: edge_ptr reached n_edges_both when all components were processed.
    assert edge_ptr == n_edges_both

    return ProximityTensor(
        components=tuple(comp_list),
        samples=tuple(sample_list),
        markers=tuple(kept_markers),
        detected=detected,
        log2_ratio=out_log2,
        join_count_z=out_z,
        join_count=out_jc,
        join_count_expected_mean=out_mean,
        join_count_expected_sd=out_sd,
        join_count_p=out_p,
    )
