"""Module for constructing analytical proximity sql queries.

The expected join counts are calculated analytically under an edge-level null
model: the `marker_1` labels and the `marker_2` labels are independently shuffled
across the edges of each component, keeping the number of edges per marker on
each side fixed. Since the marker frequencies are taken over edges rather than
over nodes, markers whose nodes have a higher average degree get a
correspondingly higher expected join count.

Copyright © 2026 Pixelgen Technologies AB
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.special import erfc

from pixelator.common.duckdb_utils import quote_identifier
from pixelator.pna.utils.utils import normalize_input_to_list

DEFAULT_MIN_STD = 1.0
_INV_SQRT2 = 1.0 / np.sqrt(2.0)


def _where_in_or_eq(
    column: str,
    param_name: str,
    values: list[str] | None,
    params: dict[str, object],
) -> str:
    """Build a DuckDB filter predicate and bind its parameter when needed."""
    if values is None:
        return "TRUE"
    if not values:
        return "FALSE"
    if len(values) == 1:
        params[param_name] = values[0]
        return f"{column} = ${param_name}"
    params[param_name] = values
    return f"{column} IN ${param_name}"


def _ordered_pair_moments(side_1: str, side_2: str) -> tuple[str, str]:
    """Construct cancellation-free SQL expressions for ordered join count moments.

    The ordered join count N_XY is the number of edges where `marker_1` is X
    (taken from the `side_1` marker table alias) and `marker_2` is Y (taken
    from the `side_2` marker table alias).

    Under the edge-level permutation null, with E edges, of which e1 have
    `marker_1` X and e2 have `marker_2` Y, N_XY follows a Hypergeometric(E, e1, e2)
    distribution:

        E[N_XY]   = (e1 * e2) / E
        Var[N_XY] = (e1 * e2 * (E - e1) * (E - e2)) / (E^2 * (E - 1))

    Every factor in the numerator is non-negative, avoiding the catastrophic
    float64 cancellation of the expanded E*p*q + E*(E-1)*a*b - (E*p*q)^2 form.
    """
    mean = f"(({side_1}.e1 * {side_2}.e2) / cs.n_edges)"
    var = (
        f"(({side_1}.e1 * {side_2}.e2 "
        f"* (cs.n_edges - {side_1}.e1) * (cs.n_edges - {side_2}.e2)) "
        f"/ cs.var_denom)"
    )
    return mean, var


def directed_pair_counts_query(
    components: str | list[str] | set[str] | None = None,
) -> tuple[str, dict[str, object]]:
    """Construct a single-scan SQL query returning sparse directed pair counts.

    Aggregates `edgelist` by `(sample, component, marker_1, marker_2)`, which is
    the minimal sufficient statistic for exact edge-level analytical proximity
    statistics.

    Args:
        components: Optional component ID(s) to include.

    Returns:
        A tuple containing the SQL query string and a dictionary of parameters.
    """
    normalized_components = normalize_input_to_list(components)
    params: dict[str, object] = {}
    component_where = _where_in_or_eq(
        "component", "components", normalized_components, params
    )
    sql = f"""
    SELECT
        sample,
        component,
        marker_1,
        marker_2,
        CAST(COUNT(*) AS UBIGINT) AS cnt
    FROM edgelist
    WHERE {component_where}
    GROUP BY sample, component, marker_1, marker_2;
    """
    return sql, params


def jcs_with_analytical_stats(
    components: str | list[str] | set[str] | None = None,
    markers: str | list[str] | set[str] | None = None,
    min_std: float = DEFAULT_MIN_STD,
    passing_markers_table: str | None = None,
    passing_markers_has_sample: bool = False,
    add_log2_ratio: bool = False,
) -> tuple[str, dict[str, object]]:
    """Construct a SQL query for calculating proximity join counts with analytical statistics.

    The query expects an `edgelist` table and returns one row per sample, component
    and (unordered) marker pair with the columns: `sample`, `component`, `marker_1`,
    `marker_2`, `join_count`, `join_count_expected_mean`, `join_count_expected_sd`
    and `join_count_z` (plus `log2_ratio` when `add_log2_ratio=True`). Use
    `add_join_count_p` to add the p-values to the result.

    Total edge counts (`E`) and per-marker side counts (`e1`, `e2`) are always
    computed over the full component edgelist before any marker or
    `passing_markers_table` filter is applied prior to the `M x M` pair self-join.

    Args:
        components: A list of components to include in the analysis.
        markers: A list of marker names to include in the analysis.
        min_std: Minimum standard deviation used when calculating the z-scores.
        passing_markers_table: Optional name of a DuckDB table/view with
            `(component, marker)` (or `(sample, component, marker)`) columns
            used to filter markers via `SEMI JOIN` before the `M x M` self-join.
        passing_markers_has_sample: If True, also match `sample` in the
            `passing_markers_table` `SEMI JOIN` predicates.
        add_log2_ratio: If True, also compute `log2_ratio` in SQL.

    Returns:
        A tuple containing the SQL query string and a dictionary of parameters.
    """
    normalized_markers = normalize_input_to_list(markers)
    normalized_components = normalize_input_to_list(components)
    params: dict[str, object] = {"min_std": float(min_std)}

    component_where = _where_in_or_eq(
        "component", "components", normalized_components, params
    )
    marker_where = _where_in_or_eq("ms.marker", "markers", normalized_markers, params)
    if normalized_markers is None:
        observed_marker_where = "TRUE"
    elif not normalized_markers:
        observed_marker_where = "FALSE"
    elif len(normalized_markers) == 1:
        observed_marker_where = "dp.marker_1 = $markers AND dp.marker_2 = $markers"
    else:
        observed_marker_where = "dp.marker_1 IN $markers AND dp.marker_2 IN $markers"

    if passing_markers_table is not None:
        quoted_passing = quote_identifier(passing_markers_table)
        ms_sample_cond = (
            "ms.sample = pm.sample AND " if passing_markers_has_sample else ""
        )
        dp_sample_cond_1 = (
            "dp.sample = pm1.sample AND " if passing_markers_has_sample else ""
        )
        dp_sample_cond_2 = (
            "dp.sample = pm2.sample AND " if passing_markers_has_sample else ""
        )
        passing_marker_semi_join = (
            f"SEMI JOIN {quoted_passing} pm "
            f"ON {ms_sample_cond}ms.component = pm.component AND ms.marker = pm.marker"
        )
        observed_passing_semi_joins = (
            f"SEMI JOIN {quoted_passing} pm1 "
            f"ON {dp_sample_cond_1}dp.component = pm1.component "
            "AND dp.marker_1 = pm1.marker\n"
            f"            SEMI JOIN {quoted_passing} pm2 "
            f"ON {dp_sample_cond_2}dp.component = pm2.component "
            "AND dp.marker_2 = pm2.marker"
        )
    else:
        passing_marker_semi_join = ""
        observed_passing_semi_joins = ""

    cte_directed_pairs = f"""
        directed_pairs AS (
            SELECT
                sample,
                component,
                marker_1,
                marker_2,
                COUNT(*) AS cnt
            FROM edgelist
            WHERE {component_where}
            GROUP BY sample, component, marker_1, marker_2
        )"""

    cte_component_stats = """
        component_stats AS (
            SELECT
                sample,
                component,
                CAST(SUM(cnt) AS DOUBLE) AS n_edges,
                -- E^2 * (E - 1), clamped when E = 1 so division is safe (all
                -- variance/covariance numerators are identically zero when E = 1).
                CAST(SUM(cnt) AS DOUBLE)
                    * CAST(SUM(cnt) AS DOUBLE)
                    * GREATEST(CAST(SUM(cnt) AS DOUBLE) - 1.0, 1.0) AS var_denom
            FROM directed_pairs
            GROUP BY sample, component
        )"""

    cte_marker_stats = f"""
        marker_1_counts AS (
            SELECT sample, component, marker_1 AS marker, SUM(cnt) AS e1
            FROM directed_pairs
            GROUP BY sample, component, marker_1
        ),
        marker_2_counts AS (
            SELECT sample, component, marker_2 AS marker, SUM(cnt) AS e2
            FROM directed_pairs
            GROUP BY sample, component, marker_2
        ),
        marker_stats AS (
            SELECT
                COALESCE(m1.sample, m2.sample) AS sample,
                COALESCE(m1.component, m2.component) AS component,
                COALESCE(m1.marker, m2.marker) AS marker,
                CAST(COALESCE(m1.e1, 0) AS DOUBLE) AS e1,
                CAST(COALESCE(m2.e2, 0) AS DOUBLE) AS e2
            FROM marker_1_counts m1
            FULL OUTER JOIN marker_2_counts m2
                ON m1.sample = m2.sample
                AND m1.component = m2.component
                AND m1.marker = m2.marker
        ),
        filtered_marker_stats AS (
            SELECT ms.*
            FROM marker_stats ms
            {passing_marker_semi_join}
            WHERE {marker_where}
        )"""

    mean_ab, var_ab = _ordered_pair_moments("ma", "mb")
    mean_ba, var_ba = _ordered_pair_moments("mb", "ma")
    # Exact Hypergeometric covariance Cov(N_AB, N_BA) for A != B:
    # (e1_A * e1_B * e2_A * e2_B) / (E^2 * (E - 1)).
    cov_ab_ba = "((ma.e1 * mb.e1 * ma.e2 * mb.e2) / cs.var_denom)"

    cte_expected = f"""
        expected AS (
            SELECT
                ma.sample,
                ma.component,
                ma.marker AS marker_1,
                mb.marker AS marker_2,
                CASE WHEN ma.marker = mb.marker
                    THEN {mean_ab}
                    ELSE {mean_ab} + {mean_ba}
                END AS join_count_expected_mean,
                SQRT(GREATEST(
                    CASE WHEN ma.marker = mb.marker
                        THEN {var_ab}
                        ELSE {var_ab} + {var_ba} + 2.0 * {cov_ab_ba}
                    END,
                    0.0
                )) AS join_count_expected_sd
            FROM filtered_marker_stats ma
            JOIN filtered_marker_stats mb
                ON ma.sample = mb.sample
                AND ma.component = mb.component
                AND ma.marker <= mb.marker
            JOIN component_stats cs
                ON ma.sample = cs.sample AND ma.component = cs.component
        )"""

    cte_observed = f"""
        observed AS (
            SELECT
                dp.sample,
                dp.component,
                LEAST(dp.marker_1, dp.marker_2) AS marker_1,
                GREATEST(dp.marker_1, dp.marker_2) AS marker_2,
                SUM(dp.cnt) AS join_count
            FROM directed_pairs dp
            {observed_passing_semi_joins}
            WHERE {observed_marker_where}
            GROUP BY
                dp.sample,
                dp.component,
                LEAST(dp.marker_1, dp.marker_2),
                GREATEST(dp.marker_1, dp.marker_2)
        )"""

    log2_ratio_expr = (
        """,
                LOG2(
                    GREATEST(CAST(COALESCE(obs.join_count, 0) AS DOUBLE), 1.0)
                    / GREATEST(exp.join_count_expected_mean, 1.0)
                ) AS log2_ratio"""
        if add_log2_ratio
        else ""
    )

    cte_final_results = f"""
        res AS (
            SELECT
                exp.sample,
                exp.component,
                exp.marker_1,
                exp.marker_2,
                CAST(COALESCE(obs.join_count, 0) AS UINTEGER) AS join_count,
                exp.join_count_expected_mean,
                exp.join_count_expected_sd,
                (COALESCE(obs.join_count, 0) - exp.join_count_expected_mean)
                    / GREATEST(exp.join_count_expected_sd, $min_std) AS join_count_z{log2_ratio_expr}
            FROM expected exp
            LEFT JOIN observed obs
                ON obs.sample = exp.sample
                AND obs.component = exp.component
                AND obs.marker_1 = exp.marker_1
                AND obs.marker_2 = exp.marker_2
        )"""

    analysis_query = f"""
    WITH
    {cte_directed_pairs},
    {cte_component_stats},
    {cte_marker_stats},
    {cte_expected},
    {cte_observed},
    {cte_final_results}
    SELECT * FROM res;
    """

    return analysis_query, params


def add_join_count_p(proximity: pl.DataFrame) -> pl.DataFrame:
    """Add two-sided p-values (`join_count_p`) for the `join_count_z` scores.

    Args:
        proximity: A DataFrame with a `join_count_z` column.

    Returns:
        The DataFrame with an added `join_count_p` column.
    """
    z = proximity["join_count_z"].to_numpy()
    p_values = erfc(np.abs(z) * _INV_SQRT2)
    return proximity.with_columns(join_count_p=pl.Series(p_values, dtype=pl.Float64))
