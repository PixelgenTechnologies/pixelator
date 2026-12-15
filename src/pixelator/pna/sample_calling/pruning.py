"""Removal of incompatible hashing UMIs and of the pieces they leave behind.

Every step runs on a DuckDB connection with an ``edgelist`` view of the pool and
the ``hash_map`` and ``calls`` tables left by ``call_samples``:

1. ``remove_incompatible_edges`` finds the UMIs whose hashing antibody belongs
   to another sample than the component's called sample, and writes the edges
   that touch none of them to a parquet file sorted by component.
2. ``find_stranded_nodes`` runs pixelator-core connected components on the
   components that lost edges, in batches of whole components, and records the
   nodes outside the largest piece of each component.
3. ``final_edgelist`` and ``removal_stats`` give the remaining edges and the
   number of removed UMIs per component.

Copyright © 2026 Pixelgen Technologies AB.
"""

from pathlib import Path

import duckdb
import pixelator_core
import polars as pl

from pixelator.common.duckdb_utils import duckdb_escape_literal
from pixelator.pna.sample_calling.calling import CALLS_TABLE, HASH_MAP_TABLE
from pixelator.pna.utils.batching import DEFAULT_BATCH_EDGES, plan_component_batches

FINAL_EDGELIST_VIEW = "final_edgelist"

REMOVAL_COLUMNS = [
    "removed_incompatible_hashes",
    "removed_stranded_nodes",
    "total_removed_in_sample_calling",
]

_INCOMPATIBLE_TABLE = "incompatible_umis"
_STRANDED_TABLE = "stranded_umis"
_BATCH_COMPONENTS_TABLE = "batch_components"
_BATCH_EDGES_TABLE = "batch_edges"
_BATCH_PARTITIONS_TABLE = "batch_partitions"
_BATCH_TABLES = [_BATCH_COMPONENTS_TABLE, _BATCH_EDGES_TABLE, _BATCH_PARTITIONS_TABLE]
_STAGING_FRAME = "_staging_frame"


def _sql_path(path: Path) -> str:
    return f"'{duckdb_escape_literal(str(path))}'"


def remove_incompatible_edges(
    con: duckdb.DuckDBPyConnection,
    filtered_path: Path,
    undetermined_sample_name: str,
) -> None:
    """Write the edges without incompatible hashing UMIs to ``filtered_path``.

    A hashing UMI is incompatible when its antibody is mapped to another sample
    than the called sample of its component, or to no sample. Every edge
    touching one is dropped. Undetermined components keep all their edges.

    Leaves the table ``incompatible_umis(component, umi)`` on ``con``, with the
    incompatible UMIs of each component that has any.
    """
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {_INCOMPATIBLE_TABLE} AS
        SELECT e.component, e.umi1 AS umi
        FROM edgelist e
        JOIN {CALLS_TABLE} c USING (component)
        JOIN {HASH_MAP_TABLE} h ON e.marker_1 = h.marker
        WHERE c.called_sample <> $undetermined AND h.sample <> c.called_sample
        UNION
        SELECT e.component, e.umi2 AS umi
        FROM edgelist e
        JOIN {CALLS_TABLE} c USING (component)
        JOIN {HASH_MAP_TABLE} h ON e.marker_2 = h.marker
        WHERE c.called_sample <> $undetermined AND h.sample <> c.called_sample
        """,
        {"undetermined": undetermined_sample_name},
    )
    con.execute(
        f"""
        COPY (
            SELECT e.*
            FROM edgelist e
            WHERE NOT EXISTS (
                    SELECT 1 FROM {_INCOMPATIBLE_TABLE} i
                    WHERE i.component = e.component AND i.umi = e.umi1
                )
                AND NOT EXISTS (
                    SELECT 1 FROM {_INCOMPATIBLE_TABLE} i
                    WHERE i.component = e.component AND i.umi = e.umi2
                )
            ORDER BY e.component
        ) TO {_sql_path(filtered_path)} (FORMAT parquet)
        """
    )


def _replace_temp_table(
    con: duckdb.DuckDBPyConnection, name: str, frame: pl.DataFrame
) -> None:
    """Create or replace the temporary table ``name`` with the rows of ``frame``."""
    con.register(_STAGING_FRAME, frame)
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT * FROM {_STAGING_FRAME}"
    )
    con.unregister(_STAGING_FRAME)


def find_stranded_nodes(
    con: duckdb.DuckDBPyConnection,
    filtered_path: Path,
    batch_edges: int = DEFAULT_BATCH_EDGES,
) -> None:
    """Record the nodes outside the largest piece of each component that lost edges.

    Only components with incompatible UMIs can have split, so only they are
    searched. They are grouped into batches of about ``batch_edges`` edges, and
    each batch goes through ``pixelator_core.run_connected_components`` on its
    own, so memory follows the batch size rather than the pool size. Ties
    between equally large pieces go to the smallest partition id.

    Leaves the table ``stranded_umis(umi, component)`` on ``con``. The ``batch_*``
    tables it uses are replaced for each batch and dropped at the end.
    """
    filtered = f"read_parquet({_sql_path(filtered_path)})"
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {_STRANDED_TABLE} (umi UBIGINT, component VARCHAR)"
    )
    sizes = con.execute(
        f"""
        SELECT component, COUNT(*) FROM {filtered}
        WHERE component IN (SELECT component FROM {_INCOMPATIBLE_TABLE})
        GROUP BY component
        ORDER BY component
        """
    ).fetchall()
    for components in plan_component_batches(sizes, batch_edges):
        _replace_temp_table(
            con, _BATCH_COMPONENTS_TABLE, pl.DataFrame({"component": components})
        )
        # The range lets DuckDB skip row groups, the semi-join drops the
        # unaffected components that fall inside the range. pixelator-core
        # reads the UMIs as UInt64.
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE {_BATCH_EDGES_TABLE} AS
            SELECT umi1::UBIGINT AS umi1, umi2::UBIGINT AS umi2, component
            FROM {filtered}
            WHERE component BETWEEN $first AND $last
                AND component IN (SELECT component FROM {_BATCH_COMPONENTS_TABLE})
            """,
            {"first": components[0], "last": components[-1]},
        )
        edges = con.execute(f"SELECT umi1, umi2 FROM {_BATCH_EDGES_TABLE}").fetchnumpy()
        pieces = pixelator_core.run_connected_components(edges["umi1"], edges["umi2"])
        _replace_temp_table(con, _BATCH_PARTITIONS_TABLE, pl.DataFrame(pieces))
        con.execute(
            f"""
            INSERT INTO {_STRANDED_TABLE}
            WITH nodes AS (
                SELECT n.umi, n.component, p.components AS partition_id
                FROM (
                    SELECT umi1 AS umi, component FROM {_BATCH_EDGES_TABLE}
                    UNION
                    SELECT umi2 AS umi, component FROM {_BATCH_EDGES_TABLE}
                ) n
                JOIN {_BATCH_PARTITIONS_TABLE} p ON n.umi = p.umis
            ),
            kept AS (
                SELECT component, partition_id
                FROM nodes
                GROUP BY component, partition_id
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY component ORDER BY COUNT(*) DESC, partition_id
                ) = 1
            )
            SELECT umi, component FROM nodes
            ANTI JOIN kept USING (component, partition_id)
            """
        )
    for table in _BATCH_TABLES:
        con.execute(f"DROP TABLE IF EXISTS {table}")


def create_final_edgelist(con: duckdb.DuckDBPyConnection, filtered_path: Path) -> None:
    """Create the ``final_edgelist`` view: filtered edges without stranded nodes.

    Both ends of an edge are in the same piece, so checking ``umi1`` is enough.
    """
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW {FINAL_EDGELIST_VIEW} AS
        SELECT f.* FROM read_parquet({_sql_path(filtered_path)}) f
        ANTI JOIN {_STRANDED_TABLE} s ON f.umi1 = s.umi AND f.component = s.component
        """
    )


def removal_stats(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Return the number of removed UMIs of each component that lost any.

    ``removed_stranded_nodes`` covers every removed UMI that was not an
    incompatible hashing UMI: those outside the largest piece and those left
    without any edge.

    Returns:
        One row per component with incompatible UMIs, with ``component``,
        ``removed_incompatible_hashes``, ``removed_stranded_nodes`` and
        ``total_removed_in_sample_calling``.
    """
    return con.execute(
        f"""
        WITH incompatible AS (
            SELECT component, COUNT(*) AS n FROM {_INCOMPATIBLE_TABLE} GROUP BY component
        ),
        before AS (
            SELECT component, COUNT(DISTINCT umi1) + COUNT(DISTINCT umi2) AS n
            FROM edgelist
            WHERE component IN (SELECT component FROM {_INCOMPATIBLE_TABLE})
            GROUP BY component
        ),
        after AS (
            SELECT component, COUNT(DISTINCT umi1) + COUNT(DISTINCT umi2) AS n
            FROM {FINAL_EDGELIST_VIEW}
            WHERE component IN (SELECT component FROM {_INCOMPATIBLE_TABLE})
            GROUP BY component
        )
        SELECT
            b.component,
            i.n AS removed_incompatible_hashes,
            (b.n - COALESCE(a.n, 0) - i.n)::BIGINT AS removed_stranded_nodes,
            (b.n - COALESCE(a.n, 0))::BIGINT AS total_removed_in_sample_calling
        FROM before b
        JOIN incompatible i USING (component)
        LEFT JOIN after a USING (component)
        ORDER BY b.component
        """
    ).pl()


def prune_components(
    con: duckdb.DuckDBPyConnection,
    work_dir: Path,
    undetermined_sample_name: str,
    batch_edges: int = DEFAULT_BATCH_EDGES,
    remove_incompatible: bool = True,
) -> pl.DataFrame:
    """Remove incompatible hashing UMIs and the pieces they leave behind.

    Creates the ``final_edgelist`` view on ``con``. It reads a parquet file in
    ``work_dir``, which must outlive the view. Without ``remove_incompatible``
    the view holds every edge and nothing is removed.

    Returns:
        The ``removal_stats`` of the components that lost UMIs.
    """
    if not remove_incompatible:
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {FINAL_EDGELIST_VIEW} AS SELECT * FROM edgelist"
        )
        return pl.DataFrame(
            schema={"component": pl.String}
            | {column: pl.Int64 for column in REMOVAL_COLUMNS}
        )
    filtered_path = work_dir / "filtered_edgelist.parquet"
    remove_incompatible_edges(con, filtered_path, undetermined_sample_name)
    find_stranded_nodes(con, filtered_path, batch_edges)
    create_final_edgelist(con, filtered_path)
    return removal_stats(con)
