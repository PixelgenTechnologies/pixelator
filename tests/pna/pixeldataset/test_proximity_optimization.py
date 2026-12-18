"""Unit and numerical-equivalence tests for proximity computation optimizations.

Covers:
1. DuckDB pushdown of `min_marker_count` and `background_threshold_pct` before
   the M x M self-join while keeping component edge totals exact.
2. Single-scan `directed_pairs` SQL, cancellation-free Hypergeometric moments,
   and `scipy.special.erfc` p-values.
3. Compatibility across `v1.0.0+` and `v2.0.0+` `.pxl` storage formats.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pytest
from pandas.testing import assert_frame_equal
from scipy.stats import norm

from pixelator.common.duckdb_utils import connect_duckdb
from pixelator.pna.analysis.analytical_proximity_query_helper import (
    add_join_count_p,
    jcs_with_analytical_stats,
)
from pixelator.pna.analysis.proximity import (
    filter_proximity_scores,
    jcs_with_analytical_stats_from_edgelist,
)
from pixelator.pna.pixeldataset import PNAPixelDataset
from pixelator.pna.pixeldataset.io import PixelFileWriter, QueryBuilder, copy_databases
from tests.pna.pixeldataset.ann_data_test_helpers import make_test_adata

_KEY_COLS = ["sample", "component", "marker_1", "marker_2"]
_SCORE_COLS = [
    "join_count",
    "join_count_expected_mean",
    "join_count_expected_sd",
    "join_count_z",
    "join_count_p",
    "log2_ratio",
]


def _sort_by_key(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(_KEY_COLS).reset_index(drop=True)


def _exact_hypergeom_unordered_moments(
    e_total: int,
    e1_a: int,
    e2_a: int,
    e1_b: int,
    e2_b: int,
    *,
    is_self: bool,
) -> tuple[float, float]:
    """Reference exact rational mean and SD under the edge-level null model."""
    e = Fraction(e_total)
    if e_total <= 1:
        mean_ab = Fraction(e1_a * e2_b, e_total)
        mean = mean_ab if is_self else mean_ab + Fraction(e1_b * e2_a, e_total)
        return float(mean), 0.0

    denom = e * e * (e - 1)
    mean_ab = Fraction(e1_a * e2_b) / e
    var_ab = Fraction(e1_a * e2_b * (e_total - e1_a) * (e_total - e2_b)) / denom
    if is_self:
        return float(mean_ab), float(var_ab) ** 0.5

    mean_ba = Fraction(e1_b * e2_a) / e
    var_ba = Fraction(e1_b * e2_a * (e_total - e1_b) * (e_total - e2_a)) / denom
    cov = Fraction(e1_a * e1_b * e2_a * e2_b) / denom
    return float(mean_ab + mean_ba), float(var_ab + var_ba + 2 * cov) ** 0.5


class TestNumericalStabilityAndEdgeCases:
    """Verify cancellation-free Hypergeometric moments, zero variance, and erfc."""

    def test_high_frequency_cancellation_matches_exact_rationals(self):
        """Degenerate high-frequency case avoids float64 catastrophic cancellation."""
        # 199,998 (A, A) edges + 1 (A, B) + 1 (B, A) => E=200,000, e1(A)=e2(A)=199,999.
        # The old expanded E*p*q + E*(E-1)*a*b - (E*p*q)^2 formula had ~358% error here.
        n_aa = 199_998
        edgelist = pl.DataFrame(
            {
                "sample": ["s1"] * (n_aa + 2),
                "component": ["c1"] * (n_aa + 2),
                "marker_1": ["A"] * (n_aa + 1) + ["B"],
                "marker_2": ["A"] * n_aa + ["B", "A"],
            }
        )
        sql, params = jcs_with_analytical_stats(add_log2_ratio=True)
        with connect_duckdb() as con:
            con.register("edgelist", edgelist.to_arrow())
            sql_res = add_join_count_p(con.sql(sql, params=params).pl()).to_pandas()

        indexed = sql_res.set_index(["marker_1", "marker_2"])
        for (m1, m2), (e1_a, e2_a, e1_b, e2_b, is_self) in {
            ("A", "A"): (199_999, 199_999, 199_999, 199_999, True),
            ("A", "B"): (199_999, 199_999, 1, 1, False),
            ("B", "B"): (1, 1, 1, 1, True),
        }.items():
            exp_mean, exp_sd = _exact_hypergeom_unordered_moments(
                200_000, e1_a, e2_a, e1_b, e2_b, is_self=is_self
            )
            row = indexed.loc[(m1, m2)]
            assert row["join_count_expected_mean"] == pytest.approx(
                exp_mean, rel=1e-14, abs=1e-14
            ), f"sql mean mismatch for {(m1, m2)}"
            assert row["join_count_expected_sd"] == pytest.approx(
                exp_sd, rel=1e-13, abs=1e-15
            ), f"sql sd mismatch for {(m1, m2)}"

    def test_zero_variance_single_edge_and_homogeneous_components(self):
        """E=1 and all-(A, A) components yield sd=0 with finite z and p=1."""
        edgelist = pl.DataFrame(
            {
                "sample": ["s1"] * 11,
                "component": ["c_single"] + ["c_homo"] * 10,
                "marker_1": ["A"] + ["X"] * 10,
                "marker_2": ["B"] + ["X"] * 10,
            }
        )
        sql, params = jcs_with_analytical_stats(add_log2_ratio=True)
        with connect_duckdb() as con:
            con.register("edgelist", edgelist.to_arrow())
            sql_df = add_join_count_p(con.sql(sql, params=params).pl()).to_pandas()

        assert np.isfinite(sql_df["join_count_expected_mean"]).all()
        assert np.isfinite(sql_df["join_count_expected_sd"]).all()
        assert np.isfinite(sql_df["join_count_z"]).all()
        assert np.isfinite(sql_df["join_count_p"]).all()
        assert (sql_df["join_count_expected_sd"] == 0.0).all()
        assert (sql_df["join_count_z"] == 0.0).all()
        assert (sql_df["join_count_p"] == 1.0).all()

    def test_add_join_count_p_erfc_matches_norm_sf_including_tails(self):
        """`add_join_count_p` matches `2 * norm.sf(|z|)` across [0, 38] and empty."""
        z_vals = np.array(
            [0.0, 1e-8, 0.5, 1.96, -3.5, 10.0, -15.0, 25.0, 36.3, np.nan, np.inf]
        )
        df = pl.DataFrame({"join_count_z": z_vals})
        out = add_join_count_p(df)["join_count_p"].to_numpy()
        expected = 2.0 * norm.sf(np.abs(z_vals))

        finite_mask = np.isfinite(z_vals)
        # Condition number of erfc(z / sqrt(2)) scales with z^2, so at z=36.3
        # a 1-ULP rounding difference in z/sqrt(2) is ~1e-13 relative.
        np.testing.assert_allclose(
            out[finite_mask], expected[finite_mask], rtol=1e-12, atol=1e-15
        )
        assert np.max(np.abs(out[finite_mask] - expected[finite_mask])) < 1e-15
        assert np.isnan(out[z_vals != z_vals]).all()
        assert out[np.isinf(z_vals)][0] == 0.0
        # Extreme PBMC z=36.3 does not underflow float64.
        assert out[8] > 0.0

        empty = pl.DataFrame({"join_count_z": pl.Series([], dtype=pl.Float64)})
        empty_out = add_join_count_p(empty)
        assert empty_out.height == 0
        assert empty_out["join_count_p"].dtype == pl.Float64

    def test_empty_edgelist_and_empty_filter_lists(self):
        """Empty edgelist and explicit empty component/marker filters return 0 rows."""
        empty_edges = pl.DataFrame(
            schema={
                "sample": pl.String,
                "component": pl.String,
                "marker_1": pl.String,
                "marker_2": pl.String,
            }
        )
        sql, params = jcs_with_analytical_stats(add_log2_ratio=True)
        with connect_duckdb() as con:
            con.register("edgelist", empty_edges.to_arrow())
            res = con.sql(sql, params=params).pl()
        assert res.height == 0
        assert "log2_ratio" in res.columns

        non_empty = pl.DataFrame(
            {
                "sample": ["s1"],
                "component": ["c1"],
                "marker_1": ["A"],
                "marker_2": ["B"],
            }
        )
        for kwargs in ({"components": []}, {"markers": []}):
            sql_f, params_f = jcs_with_analytical_stats(**kwargs)
            with connect_duckdb() as con:
                con.register("edgelist", non_empty.to_arrow())
                res_f = con.sql(sql_f, params=params_f).pl()
            assert res_f.height == 0

    def test_query_builder_single_component_uses_equality(self):
        """Single-component analytical query keeps `component = $components` for zonemap pruning."""
        query = QueryBuilder().proximity_query(
            ["c1"], None, calculate_from_edgelist=True
        )
        assert "component = $components" in query.sql
        assert query.params["components"] == "c1"

    def test_jcs_from_edgelist_all_markers_filtered_returns_empty_schema(self):
        """`jcs_with_analytical_stats_from_edgelist` handles all-filtered markers."""
        edgelist = pl.DataFrame(
            {
                "umi1": pl.Series([1, 2], dtype=pl.UInt64),
                "umi2": pl.Series([3, 4], dtype=pl.UInt64),
                "marker_1": ["A", "B"],
                "marker_2": ["B", "A"],
            }
        )
        out = jcs_with_analytical_stats_from_edgelist(edgelist, min_marker_count=100)
        assert out.empty
        assert list(out.columns) == [
            "marker_1",
            "marker_2",
            "join_count",
            "join_count_expected_mean",
            "join_count_expected_sd",
            "join_count_z",
            "join_count_p",
        ]


class TestFilterPushdownParity:
    """Verify DuckDB pushdown matches unfiltered + `filter_proximity_scores`."""

    @pytest.mark.parametrize(
        "min_marker_count,background_threshold_pct",
        [
            (10, None),
            (None, 0.001),
            (10, 0.001),
            (0, None),
            (None, 0.0),
        ],
    )
    def test_pushdown_matches_unfiltered_plus_post_filter(
        self,
        pna_pxl_dataset: PNAPixelDataset,
        min_marker_count: int | None,
        background_threshold_pct: float | None,
    ):
        """Pushdown produces exact same rows, counts, and scores as post-filtering."""
        unfiltered = pna_pxl_dataset.proximity(calculate_from_edgelist=True).to_df()
        if min_marker_count is None and background_threshold_pct is None:
            expected = unfiltered
        else:
            expected = filter_proximity_scores(
                unfiltered,
                background_threshold_pct=background_threshold_pct,
                background_threshold_count=min_marker_count,
            )

        pushed_prox = pna_pxl_dataset.proximity(
            calculate_from_edgelist=True,
            min_marker_count=min_marker_count,
            background_threshold_pct=background_threshold_pct,
        )
        pushed = pushed_prox.to_df()

        assert len(pushed_prox) == len(pushed)
        assert len(pushed) == len(expected)
        assert list(pushed.columns) == list(unfiltered.columns)

        assert_frame_equal(
            _sort_by_key(pushed),
            _sort_by_key(expected),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_pushdown_preserves_exact_edge_counts_under_subset_and_panel_filters(
        self, pna_pxl_dataset: PNAPixelDataset
    ):
        """Component subset, marker panel, and threshold pushdown keep E, e1, e2 exact."""
        components = sorted(pna_pxl_dataset.components())[:2]
        markers = ["CD3e", "CD45RA", "CD44", "B2M", "CD59"]

        full = pna_pxl_dataset.proximity(calculate_from_edgelist=True).to_df()
        subset_unfiltered = full[
            full["component"].isin(components)
            & full["marker_1"].isin(markers)
            & full["marker_2"].isin(markers)
            & (full["min_count"] >= 10)
        ]

        pushed_prox = pna_pxl_dataset.filter(
            components=components, markers=markers
        ).proximity(
            calculate_from_edgelist=True,
            min_marker_count=10,
        )
        pushed = pushed_prox.to_df()

        assert len(pushed_prox) == len(pushed)
        assert len(pushed) == len(subset_unfiltered)
        # Edge-level statistics are identical to full unfiltered calculation.
        assert_frame_equal(
            _sort_by_key(pushed)[_KEY_COLS + _SCORE_COLS],
            _sort_by_key(subset_unfiltered)[_KEY_COLS + _SCORE_COLS],
            rtol=1e-12,
            atol=1e-12,
        )

    def test_pushdown_eliminating_all_or_some_components(
        self, pna_pxl_dataset: PNAPixelDataset
    ):
        """Partial and total component elimination by thresholds work cleanly."""
        adata = pna_pxl_dataset.adata(
            add_clr_transform=False, add_log1p_transform=False
        )
        per_cell_max = np.asarray(adata.X).max(axis=1)
        # Threshold between min and max of per-cell maxima drops >=1 cell while keeping >=1.
        mid_thresh = int(np.sort(per_cell_max)[len(per_cell_max) // 2])
        if per_cell_max.min() < mid_thresh <= per_cell_max.max():
            unfiltered = pna_pxl_dataset.proximity(calculate_from_edgelist=True).to_df()
            expected = filter_proximity_scores(
                unfiltered, background_threshold_count=mid_thresh
            )
            partial_prox = pna_pxl_dataset.proximity(
                calculate_from_edgelist=True, min_marker_count=mid_thresh
            )
            partial = partial_prox.to_df()
            assert len(partial_prox) == len(partial)
            assert partial["component"].nunique() < adata.n_obs
            assert_frame_equal(
                _sort_by_key(partial),
                _sort_by_key(expected),
                rtol=1e-12,
                atol=1e-12,
            )

        # Threshold above global maximum eliminates everything.
        extreme = int(per_cell_max.max()) + 10
        empty_prox = pna_pxl_dataset.proximity(
            calculate_from_edgelist=True, min_marker_count=extreme
        )
        assert len(empty_prox) == 0
        assert empty_prox.is_empty()
        empty_pl = empty_prox.to_polars()
        assert empty_pl.height == 0
        assert set(_KEY_COLS + _SCORE_COLS) <= set(empty_pl.columns)

        empty_pct_prox = pna_pxl_dataset.proximity(
            calculate_from_edgelist=True, background_threshold_pct=1.0
        )
        assert len(empty_pct_prox) == 0
        assert empty_pct_prox.to_polars().height == 0

    def test_pushdown_on_precomputed_proximity_table(
        self, pna_pxl_dataset: PNAPixelDataset
    ):
        """Thresholds also work consistently when `calculate_from_edgelist=False`."""
        unfiltered = pna_pxl_dataset.proximity(calculate_from_edgelist=False).to_df()
        expected = filter_proximity_scores(
            unfiltered,
            background_threshold_pct=0.001,
            background_threshold_count=10,
        )
        pushed_prox = pna_pxl_dataset.proximity(
            calculate_from_edgelist=False,
            min_marker_count=10,
            background_threshold_pct=0.001,
        )
        pushed = pushed_prox.to_df()
        assert len(pushed_prox) == len(pushed)
        assert_frame_equal(
            _sort_by_key(pushed),
            _sort_by_key(expected),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_threshold_validation_errors(self, pna_pxl_dataset: PNAPixelDataset):
        """Invalid threshold arguments raise clear ValueErrors."""
        with pytest.raises(ValueError, match="min_marker_count"):
            pna_pxl_dataset.proximity(min_marker_count=-1)
        with pytest.raises(ValueError, match="min_marker_count"):
            pna_pxl_dataset.proximity(min_marker_count=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="background_threshold_pct"):
            pna_pxl_dataset.proximity(background_threshold_pct=-0.01)
        with pytest.raises(ValueError, match="background_threshold_pct"):
            pna_pxl_dataset.proximity(background_threshold_pct=1.5)
        with pytest.raises(ValueError, match="background_threshold_pct"):
            pna_pxl_dataset.proximity(background_threshold_pct=float("nan"))

    def test_multi_sample_duplicate_component_ids_isolate_thresholds(
        self, pna_pxl_dataset: PNAPixelDataset, tmp_path: Path
    ):
        """Duplicate component IDs across samples isolate threshold pushdown by sample."""
        base_edges = pna_pxl_dataset.edgelist().to_polars().drop("sample")
        base_adata = pna_pxl_dataset.adata(
            add_clr_transform=False, add_log1p_transform=False
        )
        base_meta = next(iter(pna_pxl_dataset.metadata().values()))

        comp_ids = base_adata.obs_names[:2].tolist()
        markers = base_adata.var_names[:3].tolist()
        edges_sub = base_edges.filter(
            pl.col("component").is_in(comp_ids)
            & pl.col("marker_1").is_in(markers)
            & pl.col("marker_2").is_in(markers)
        )
        present_markers = sorted(
            set(edges_sub["marker_1"].to_list()) | set(edges_sub["marker_2"].to_list())
        )
        assert len(present_markers) >= 2
        m_a, m_b = present_markers[0], present_markers[1]

        counts_a = np.full((len(comp_ids), len(present_markers)), 50, dtype=np.uint32)
        counts_b = np.full((len(comp_ids), len(present_markers)), 50, dtype=np.uint32)
        counts_a[:, present_markers.index(m_a)] = 100
        counts_a[:, present_markers.index(m_b)] = 2
        counts_b[:, present_markers.index(m_a)] = 2
        counts_b[:, present_markers.index(m_b)] = 100

        sample_paths: list[Path] = []
        for sample_name, x_mat in (("sample_a", counts_a), ("sample_b", counts_b)):
            adata = make_test_adata(comp_ids, present_markers, x=x_mat)
            meta = dict(base_meta)
            meta["sample_name"] = sample_name
            out_path = tmp_path / f"{sample_name}_dup_push.pxl"
            with PixelFileWriter(out_path, exits_ok=True) as writer:
                writer.write_edgelist(edges_sub)
                writer.write_adata(adata)
                writer.write_metadata(meta)
            single_ds = PNAPixelDataset.from_files(out_path)
            precomputed = (
                single_ds.proximity(
                    calculate_from_edgelist=True,
                    add_marker_counts=False,
                    add_logratio=False,
                )
                .to_polars()
                .drop("sample")
            )
            with PixelFileWriter(out_path, exits_ok=True) as writer:
                writer.write_edgelist(edges_sub)
                writer.write_adata(adata)
                writer.write_proximity(precomputed)
                writer.write_metadata(meta)
            sample_paths.append(out_path)

        multi_ds = PNAPixelDataset.from_pxl_files(sample_paths)
        unfiltered = multi_ds.proximity(
            calculate_from_edgelist=True, add_marker_counts=True
        ).to_df()
        expected_filtered = _sort_by_key(
            filter_proximity_scores(
                unfiltered,
                background_threshold_count=20,
                background_threshold_pct=0.1,
            )
        )
        assert not expected_filtered.empty
        sa_markers = set(
            expected_filtered.loc[expected_filtered["sample"] == "sample_a", "marker_1"]
        ) | set(
            expected_filtered.loc[expected_filtered["sample"] == "sample_a", "marker_2"]
        )
        sb_markers = set(
            expected_filtered.loc[expected_filtered["sample"] == "sample_b", "marker_1"]
        ) | set(
            expected_filtered.loc[expected_filtered["sample"] == "sample_b", "marker_2"]
        )
        assert m_a in sa_markers and m_b not in sa_markers
        assert m_b in sb_markers and m_a not in sb_markers

        count_cols = [
            "marker_1_count",
            "marker_1_freq",
            "marker_2_count",
            "marker_2_freq",
            "min_count",
        ]
        for calc_from_edges in (True, False):
            prox = multi_ds.proximity(
                calculate_from_edgelist=calc_from_edges,
                min_marker_count=20,
                background_threshold_pct=0.1,
            )
            pushed = _sort_by_key(prox.to_df())
            assert len(prox) == len(pushed)
            assert_frame_equal(
                pushed[_KEY_COLS + _SCORE_COLS + count_cols],
                expected_filtered[_KEY_COLS + _SCORE_COLS + count_cols],
                rtol=1e-12,
                atol=1e-12,
            )


class TestV1AndV2PxlFormatCompatibility:
    """Verify full proximity compatibility on both v1.0.0+ and v2.0.0+ `.pxl` files."""

    def test_v1_and_v2_pxl_files_produce_identical_results(
        self, pna_pxl_file: Path, tmp_path: Path
    ):
        """v1.0.0+, v2.0.0+ (with proximity), and v2.0.0+ (no proximity table) match."""
        with duckdb.connect(str(pna_pxl_file), read_only=True) as con:
            v1_row = con.execute(
                "SELECT tags FROM duckdb_databases() WHERE internal = false"
            ).fetchone()
        assert v1_row is not None
        assert v1_row[0]["storage_version"] == "v1.0.0+"

        v2_copy = tmp_path / "v2_with_prox.pxl"
        copy_databases(pna_pxl_file, v2_copy)

        v1_ds = PNAPixelDataset.from_files(pna_pxl_file)
        v2_no_prox = tmp_path / "v2_no_prox.pxl"
        with PixelFileWriter(v2_no_prox, exits_ok=True) as writer:
            writer.write_edgelist(v1_ds.edgelist().to_polars().drop("sample"))
            writer.write_adata(
                v1_ds.adata(add_clr_transform=False, add_log1p_transform=False)
            )
            writer.write_metadata(next(iter(v1_ds.metadata().values())))

        for path in (v2_copy, v2_no_prox):
            with duckdb.connect(str(path), read_only=True) as con:
                row = con.execute(
                    "SELECT tags FROM duckdb_databases() WHERE internal = false"
                ).fetchone()
            assert row is not None
            assert row[0]["storage_version"].startswith("v2.")

        ref_prox = v1_ds.proximity(
            calculate_from_edgelist=True,
            min_marker_count=10,
            background_threshold_pct=0.001,
        )
        ref_df = _sort_by_key(ref_prox.to_df())

        for path in (v2_copy, v2_no_prox):
            ds = PNAPixelDataset.from_files(path)
            prox = ds.proximity(
                calculate_from_edgelist=True,
                min_marker_count=10,
                background_threshold_pct=0.001,
            )
            assert len(prox) == len(ref_df)
            assert_frame_equal(
                _sort_by_key(prox.to_df()), ref_df, rtol=1e-12, atol=1e-12
            )
