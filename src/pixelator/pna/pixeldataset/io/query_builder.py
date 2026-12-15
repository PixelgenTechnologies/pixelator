"""Query building utilities for PXL-backed pixeldatasets.

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sized

from pixelator.common.duckdb_utils import qualified_name, quote_identifier
from pixelator.pna.analysis.analytical_proximity_query_helper import (
    directed_pair_counts_query,
    jcs_with_analytical_stats,
)


def marker_rename_expression(column: str, renames: Mapping[str, str]) -> str:
    """Return a ``REPLACE`` entry that renames the marker ids in ``column``."""

    def literal(value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    cases = " ".join(
        f"WHEN {literal(old)} THEN {literal(new)}" for old, new in renames.items()
    )
    column = quote_identifier(column)
    return f"CASE {column} {cases} ELSE {column} END AS {column}"


def _rename_columns(renames: Mapping[str, str] | None) -> str:
    """Return a ``RENAME`` clause for ``SELECT *``, empty when there is nothing to rename."""
    if not renames:
        return ""
    pairs = ", ".join(
        f"{quote_identifier(old)} AS {quote_identifier(new)}"
        for old, new in renames.items()
    )
    return f" RENAME ({pairs})"


@dataclass(frozen=True, slots=True)
class Query:
    """Encapsulate SQL text and bound parameters."""

    sql: str
    params: dict[str, object]


class QueryBuilder:
    """Build `Query` objects for pixeldataset read operations."""

    @staticmethod
    def _optimized_where_condition(
        column_name: str, param_name: str, values: Sized | None
    ) -> str:
        if not values:
            return "TRUE"
        if len(values) == 1:
            return f"{column_name} = ${param_name}"
        return f"{column_name} IN ${param_name}"

    @staticmethod
    def _normalize_list_param(
        param_name: str, values: list[str] | None
    ) -> dict[str, object]:
        if values is None:
            return {}
        return {param_name: values if len(values) > 1 else values[0]}

    @staticmethod
    def _optimized_component_where_condition(components: Sized | None) -> str:
        if not components:
            return "TRUE"
        if len(components) == 1:
            return "component = $components"
        return "component IN $components"

    @staticmethod
    def _normalize_components_param(
        components: list[str] | None,
    ) -> dict[str, object]:
        if components is None:
            return {}
        return {
            "components": components if len(components) > 1 else components[0],
        }

    def adata_X_query(
        self,
        db_name: str,
        components: list[str] | None = None,
        column_renames: Mapping[str, str] | None = None,
    ) -> Query:
        """Build AnnData X query for a single underlying sample DB.

        Note: marker filtering is intentionally not pushed down into SQL (column
        selection); consumers can filter markers in-memory after materialization.

        Args:
            db_name: The attached database of the sample.
            components: Components to keep, or None for all.
            column_renames: ``stored column -> new column``. Every stored column
                must exist in the table.
        """
        return Query(
            sql=f"""SELECT *{_rename_columns(column_renames)} FROM {db_name}.__adata__X
                    WHERE {self._optimized_where_condition("index", "components", components)}
                """,
            params=self._normalize_list_param("components", components),
        )

    def adata_obs_query(
        self,
        db_name: str,
        components: list[str] | None = None,
        column_renames: Mapping[str, str] | None = None,
    ) -> Query:
        """Build AnnData obs query for a single underlying sample DB.

        ``column_renames`` is ``stored column -> new column``, see :meth:`adata_X_query`.
        """
        return Query(
            sql=f"""SELECT *{_rename_columns(column_renames)} FROM {db_name}.__adata__obs
                    WHERE {self._optimized_where_condition("index", "components", components)}
                """,
            params=self._normalize_list_param("components", components),
        )

    def adata_var_query(
        self,
        db_name: str,
        markers: list[str] | None = None,
        marker_renames: Mapping[str, str] | None = None,
    ) -> Query:
        """Build AnnData var query for a single underlying sample DB.

        With ``marker_renames`` (``stored marker id -> new marker id``) the marker
        ids are renamed before ``markers`` is applied, so ``markers`` are new ids.
        """
        where = self._optimized_where_condition("index", "markers", markers)
        if marker_renames:
            var_table = (
                f"(SELECT * REPLACE ({marker_rename_expression('index', marker_renames)})"
                f" FROM {db_name}.__adata__var)"
            )
        else:
            var_table = f"{db_name}.__adata__var"
        return Query(
            sql=f"""SELECT * FROM {var_table}
                    WHERE {where}
                """,
            params=self._normalize_list_param("markers", markers),
        )

    def table_columns_query(self, *table: str) -> Query:
        """Build a query listing the column names of a table, as ``column_name``.

        Args:
            table: The parts of the table name, e.g. ``(db_name, "__adata__X")``.
                Each part is quoted.
        """
        return Query(
            sql=f"SELECT column_name FROM (DESCRIBE SELECT * FROM {qualified_name(*table)})",
            params={},
        )

    def panel_markers_query(self, db_name: str) -> Query:
        """Build a query for the stored panel markers of a single sample DB."""
        return Query(
            sql=f"SELECT * FROM {db_name}.panels ORDER BY row_nr",
            params={},
        )

    def adata_uns_query(self, db_name: str) -> Query:
        """Build AnnData uns query for a single underlying sample DB."""
        return Query(
            sql=f"SELECT * FROM {db_name}.__adata__uns",
            params={},
        )

    def adata_obsm_table_names_query(self, db_name: str) -> Query:
        """Build query listing available obsm tables for a sample DB."""
        return Query(
            sql="SHOW ALL TABLES",
            params={},
        )

    def adata_obsm_query(
        self,
        db_name: str,
        table_name: str,
        components: list[str] | None = None,
        column_renames: Mapping[str, str] | None = None,
        schema: str = "main",
    ) -> Query:
        """Build AnnData obsm query for a given obsm table in a sample DB.

        ``table_name`` and ``schema`` are single, unquoted names, as listed in
        the catalog. They are quoted here.

        ``column_renames`` is ``stored column -> new column``, see :meth:`adata_X_query`.
        """
        qualified = qualified_name(db_name, schema, table_name)
        return Query(
            sql=f"""SELECT *{_rename_columns(column_renames)} FROM {qualified}
                    WHERE {self._optimized_where_condition("index", "components", components)}
                """,
            params=self._normalize_list_param("components", components),
        )

    def edgelist_query(self, components: list[str] | None) -> Query:
        """Build an edgelist data query."""
        return Query(
            sql=f"""SELECT * FROM edgelist
                    WHERE {self._optimized_component_where_condition(components)}
                """,
            params=self._normalize_components_param(components),
        )

    def edgelist_len_query(self, components: list[str] | None) -> Query:
        """Build an edgelist count query."""
        return Query(
            sql=f"""SELECT COUNT(*) FROM edgelist
                    WHERE {self._optimized_component_where_condition(components)}
            """,
            params=self._normalize_components_param(components),
        )

    def layouts_query(
        self, components: list[str] | None, add_marker_counts: bool
    ) -> Query:
        """Build a layouts query, optionally including marker-count join data."""
        if add_marker_counts:
            return Query(
                sql=f"""
                WITH filtered_edgelist AS (
                    SELECT umi1 as umi, marker_1 as marker
                    FROM edgelist
                    WHERE {self._optimized_component_where_condition(components)}

                    UNION

                    SELECT umi2 as umi, marker_2 as marker
                    FROM edgelist
                    WHERE {self._optimized_component_where_condition(components)}
                )
                SELECT *
                FROM layouts
                LEFT JOIN filtered_edgelist as umi_and_markers
                ON layouts.index = umi_and_markers.umi
                WHERE {self._optimized_component_where_condition(components)}
            """,
                params=self._normalize_components_param(components),
            )
        return Query(
            sql=f"""SELECT * FROM layouts
                        WHERE {self._optimized_component_where_condition(components)}
                    """,
            params=self._normalize_components_param(components),
        )

    def layouts_len_query(self, components: list[str] | None) -> Query:
        """Build a layouts count query."""
        return Query(
            sql=f"""SELECT COUNT(*)
                    FROM layouts
                    WHERE {self._optimized_component_where_condition(components)}
                """,
            params=self._normalize_components_param(components),
        )

    def proximity_query(
        self,
        components: list[str] | None,
        markers: list[str] | None,
        calculate_from_edgelist: bool = False,
        passing_markers_table: str | None = None,
        passing_markers_has_sample: bool = False,
        add_log2_ratio: bool = False,
    ) -> Query:
        """Build a proximity data query."""
        params: dict[str, object]
        if calculate_from_edgelist:
            sql, params = jcs_with_analytical_stats(
                components=components,
                markers=markers,
                passing_markers_table=passing_markers_table,
                passing_markers_has_sample=passing_markers_has_sample,
                add_log2_ratio=add_log2_ratio,
            )
        else:
            if components is not None and len(components) == 0:
                comp_where = "FALSE"
                params = {}
            else:
                comp_where = self._optimized_component_where_condition(components)
                params = self._normalize_components_param(components)

            if markers is None:
                marker_where = "TRUE"
            elif not markers:
                marker_where = "FALSE"
            else:
                marker_where = "(marker_1 IN $markers AND marker_2 IN $markers)"
                params["markers"] = markers

            if passing_markers_table is not None:
                quoted_passing = quote_identifier(passing_markers_table)
                sample_cond_1 = (
                    "p.sample = pm1.sample AND " if passing_markers_has_sample else ""
                )
                sample_cond_2 = (
                    "p.sample = pm2.sample AND " if passing_markers_has_sample else ""
                )
                qualified_comp_where = (
                    f"p.{comp_where}"
                    if comp_where not in {"TRUE", "FALSE"}
                    else comp_where
                )
                qualified_marker_where = (
                    "(p.marker_1 IN $markers AND p.marker_2 IN $markers)"
                    if markers
                    else marker_where
                )
                sql = f"""SELECT p.* FROM proximity p
                        SEMI JOIN {quoted_passing} pm1
                            ON {sample_cond_1}p.component = pm1.component AND p.marker_1 = pm1.marker
                        SEMI JOIN {quoted_passing} pm2
                            ON {sample_cond_2}p.component = pm2.component AND p.marker_2 = pm2.marker
                        WHERE {qualified_comp_where} AND {qualified_marker_where};
                    """
            else:
                sql = f"""SELECT * FROM proximity
                        WHERE  {comp_where} AND
                                {marker_where};
                    """
        return Query(sql=sql, params=params)

    def proximity_directed_pairs_query(
        self,
        components: list[str] | None,
    ) -> Query:
        """Build a single-scan query for sparse directed pair counts from `edgelist`."""
        sql, params = directed_pair_counts_query(components=components)
        return Query(sql=sql, params=params)

    def proximity_len_query(
        self,
        components: list[str] | None,
        markers: list[str] | None,
        calculate_from_edgelist: bool = False,
        passing_markers_table: str | None = None,
        passing_markers_has_sample: bool = False,
    ) -> Query:
        """Build a proximity count query."""
        if calculate_from_edgelist:
            return self._calculate_proximity_length_from_edgelist(
                components,
                markers,
                passing_markers_table=passing_markers_table,
                passing_markers_has_sample=passing_markers_has_sample,
            )

        if components is not None and len(components) == 0:
            comp_where = "FALSE"
            params: dict[str, object] = {}
        else:
            comp_where = self._optimized_component_where_condition(components)
            params = self._normalize_components_param(components)

        if markers is None:
            marker_where = "TRUE"
        elif not markers:
            marker_where = "FALSE"
        else:
            marker_where = "(marker_1 IN $markers AND marker_2 IN $markers)"
            params["markers"] = markers

        if passing_markers_table is not None:
            quoted_passing = quote_identifier(passing_markers_table)
            sample_cond_1 = (
                "p.sample = pm1.sample AND " if passing_markers_has_sample else ""
            )
            sample_cond_2 = (
                "p.sample = pm2.sample AND " if passing_markers_has_sample else ""
            )
            qualified_comp_where = (
                f"p.{comp_where}" if comp_where not in {"TRUE", "FALSE"} else comp_where
            )
            qualified_marker_where = (
                "(p.marker_1 IN $markers AND p.marker_2 IN $markers)"
                if markers
                else marker_where
            )
            return Query(
                sql=f"""SELECT COUNT(*) FROM proximity p
                            SEMI JOIN {quoted_passing} pm1
                                ON {sample_cond_1}p.component = pm1.component AND p.marker_1 = pm1.marker
                            SEMI JOIN {quoted_passing} pm2
                                ON {sample_cond_2}p.component = pm2.component AND p.marker_2 = pm2.marker
                            WHERE {qualified_comp_where} AND {qualified_marker_where};
                    """,
                params=params,
            )

        return Query(
            sql=f"""SELECT COUNT(*) FROM proximity
                        WHERE {comp_where} AND
                            {marker_where};
                    """,
            params=params,
        )

    def _calculate_proximity_length_from_edgelist(
        self,
        components: list[str] | None,
        markers: list[str] | None,
        passing_markers_table: str | None = None,
        passing_markers_has_sample: bool = False,
    ) -> Query:
        if components is not None and len(components) == 0:
            comp_where = "FALSE"
            params: dict[str, object] = {}
        else:
            comp_where = self._optimized_component_where_condition(components)
            params = self._normalize_components_param(components)

        if markers is None:
            marker_where = "TRUE"
        elif not markers:
            marker_where = "FALSE"
        else:
            marker_where = "(m.marker IN $markers)"
            params["markers"] = markers

        if passing_markers_table is not None:
            quoted_passing = quote_identifier(passing_markers_table)
            sample_cond = (
                "m.sample = pm.sample AND " if passing_markers_has_sample else ""
            )
            passing_join = (
                f"SEMI JOIN {quoted_passing} pm "
                f"ON {sample_cond}m.component = pm.component AND m.marker = pm.marker"
            )
        else:
            passing_join = ""

        query = f"""
        SELECT COALESCE(CAST(SUM(marker_count * (marker_count + 1) / 2) AS BIGINT), 0) AS count
        FROM (
            SELECT m.sample, m.component, COUNT(DISTINCT m.marker) AS marker_count
            FROM (
                SELECT sample, component, marker_1 AS marker FROM edgelist WHERE {comp_where}
                UNION
                SELECT sample, component, marker_2 AS marker FROM edgelist WHERE {comp_where}
            ) m
            {passing_join}
            WHERE {marker_where}
            GROUP BY m.sample, m.component
        )
        """
        return Query(sql=query, params=params)
