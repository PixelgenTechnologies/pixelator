"""Query building utilities for PXL-backed pixeldatasets.

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from pixelator.common.duckdb_utils import (
    qualified_name,
    quote_identifier,
    where_in_or_eq,
)
from pixelator.pna.analysis.analytical_proximity_query_helper import (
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
        params: dict[str, object] = {}
        where = where_in_or_eq("index", "components", components, params)
        return Query(
            sql=f"""SELECT *{_rename_columns(column_renames)} FROM {db_name}.__adata__X
                    WHERE {where}
                """,
            params=params,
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
        params: dict[str, object] = {}
        where = where_in_or_eq("index", "components", components, params)
        return Query(
            sql=f"""SELECT *{_rename_columns(column_renames)} FROM {db_name}.__adata__obs
                    WHERE {where}
                """,
            params=params,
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
        params: dict[str, object] = {}
        where = where_in_or_eq("index", "markers", markers, params)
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
            params=params,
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
        params: dict[str, object] = {}
        where = where_in_or_eq("index", "components", components, params)
        return Query(
            sql=f"""SELECT *{_rename_columns(column_renames)} FROM {qualified}
                    WHERE {where}
                """,
            params=params,
        )

    def edgelist_query(self, components: list[str] | None) -> Query:
        """Build an edgelist data query."""
        params: dict[str, object] = {}
        where = where_in_or_eq("component", "components", components, params)
        return Query(
            sql=f"""SELECT * FROM edgelist
                    WHERE {where}
                """,
            params=params,
        )

    def edgelist_len_query(self, components: list[str] | None) -> Query:
        """Build an edgelist count query."""
        params: dict[str, object] = {}
        where = where_in_or_eq("component", "components", components, params)
        return Query(
            sql=f"""SELECT COUNT(*) FROM edgelist
                    WHERE {where}
            """,
            params=params,
        )

    def layouts_query(
        self, components: list[str] | None, add_marker_counts: bool
    ) -> Query:
        """Build a layouts query, optionally including marker-count join data."""
        params: dict[str, object] = {}
        comp_where = where_in_or_eq("component", "components", components, params)
        if add_marker_counts:
            return Query(
                sql=f"""
                WITH filtered_edgelist AS (
                    SELECT umi1 as umi, marker_1 as marker
                    FROM edgelist
                    WHERE {comp_where}

                    UNION

                    SELECT umi2 as umi, marker_2 as marker
                    FROM edgelist
                    WHERE {comp_where}
                )
                SELECT *
                FROM layouts
                LEFT JOIN filtered_edgelist as umi_and_markers
                ON layouts.index = umi_and_markers.umi
                WHERE {comp_where}
            """,
                params=params,
            )
        return Query(
            sql=f"""SELECT * FROM layouts
                        WHERE {comp_where}
                    """,
            params=params,
        )

    def layouts_len_query(self, components: list[str] | None) -> Query:
        """Build a layouts count query."""
        params: dict[str, object] = {}
        where = where_in_or_eq("component", "components", components, params)
        return Query(
            sql=f"""SELECT COUNT(*)
                    FROM layouts
                    WHERE {where}
                """,
            params=params,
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
            params = {}
            comp_where = where_in_or_eq("component", "components", components, params)
            m1_where = where_in_or_eq("marker_1", "markers", markers, params)
            m2_where = where_in_or_eq("marker_2", "markers", markers, params)
            marker_where = (
                m1_where
                if m1_where in ("TRUE", "FALSE")
                else f"({m1_where} AND {m2_where})"
            )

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

        params: dict[str, object] = {}
        comp_where = where_in_or_eq("component", "components", components, params)
        m1_where = where_in_or_eq("marker_1", "markers", markers, params)
        m2_where = where_in_or_eq("marker_2", "markers", markers, params)
        marker_where = (
            m1_where
            if m1_where in ("TRUE", "FALSE")
            else f"({m1_where} AND {m2_where})"
        )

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
        params: dict[str, object] = {}
        comp_where = where_in_or_eq("component", "components", components, params)
        marker_where = where_in_or_eq("m.marker", "markers", markers, params)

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
