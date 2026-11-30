"""Utility functions for the graph stage.

Includes shared connected-component helpers (hashing, UMI-based naming, size filtering)
used by community detection and legacy graph code.

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

import itertools
import logging
import typing
from pathlib import Path

import numpy as np
import polars as pl
import xxhash
from pixelator_core import PyGraphProperties

from pixelator.common.annotate.cell_calling import find_component_size_limits
from pixelator.common.duckdb_utils import (
    connect_duckdb,
    duckdb_escape_literal,
    quote_identifier,
)
from pixelator.common.exceptions import PixelatorBaseException
from pixelator.pna.graph.constants import (
    DEFAULT_WORKING_DIR,
    MIN_PNA_COMPONENT_SIZE,
)
from pixelator.pna.graph.report import GraphStatistics

logger = logging.getLogger(__name__)

# Aggregate output columns that the graph step does not carry into the PXL file.
_DROPPED_INPUT_COLUMNS = ("marker_sequence_1", "marker_sequence_2")


def has_uei_count(con, relation: str) -> bool:
    """Return True if ``relation`` has a ``uei_count`` column."""
    return "uei_count" in {
        row[0] for row in con.execute(f"DESCRIBE {relation}").fetchall()
    }


def n_molecules_sql(has_uei_count: bool) -> str:
    """SQL expression for molecule count; defaults to edge count when absent."""
    return "SUM(uei_count)" if has_uei_count else "COUNT(*)"


def _union_all_parquet_sql(
    paths: typing.Sequence[Path], param_prefix: str
) -> tuple[str, dict[str, str]]:
    """Build ``SELECT * FROM read_parquet($...) UNION ALL ...`` with bound paths.

    Returns:
        The SQL text and the named parameters that hold the paths.
    """
    params = {f"{param_prefix}_{i}": str(path) for i, path in enumerate(paths)}
    sql = " UNION ALL ".join(f"SELECT * FROM read_parquet(${name})" for name in params)
    return sql, params


class ConnectedComponentException(PixelatorBaseException):
    """Raised when the data yields no cells during component recovery.

    This is a recoverable, data-caused error: the graph step should emit a
    null pxl file and continue. Unexpected exceptions are not wrapped in this
    type and must still fail the run.

    Attributes:
        statistics: Graph statistics gathered before the failure, when available.
    """

    def __init__(
        self,
        message: str,
        statistics: GraphStatistics | None = None,
    ) -> None:
        """Initialize the exception.

        Args:
            message: Why component recovery could not produce cells.
            statistics: Statistics collected before the failure.
        """
        super().__init__(message)
        self.statistics = statistics


def populate_component_stats_from_hybrid_detection(
    component_stats: GraphStatistics,
    pre_recovery_stats: PyGraphProperties,
    post_flp_stats: PyGraphProperties,
    post_recovery_stats: PyGraphProperties,
) -> None:
    """Fill graph statistics from hybrid (FLP + Leiden) community-detection outputs.

    Args:
        component_stats: Statistics object to update with filtering information.
        pre_recovery_stats: Pre recovery stats.
        post_flp_stats: Post flp stats.
        post_recovery_stats: Post recovery stats.
    """
    component_stats.component_count_pre_recovery = (
        pre_recovery_stats.n_connected_components
    )
    component_stats.fraction_nodes_in_largest_component_pre_recovery = (
        pre_recovery_stats.fraction_in_largest_component
    )
    component_stats.node_count_pre_recovery = pre_recovery_stats.node_count
    component_stats.edge_count_pre_recovery = pre_recovery_stats.edge_weight_sum
    component_stats.stranded_nodes_pre_recovery = pre_recovery_stats.stranded_nodes

    n_crossing_edges = (
        pre_recovery_stats.edge_weight_sum - post_recovery_stats.edge_weight_sum
    )
    component_stats.crossing_edges_removed_initial_stage = n_crossing_edges
    component_stats.crossing_edges_removed = n_crossing_edges
    component_stats.post_flp_community_sizes = (
        post_flp_stats.component_size_distribution
    )


def hash_component(component: set[int]) -> str:
    """Hash a component deterministically based on its nodes.

    Note: this preserves the historical hashing behavior used by the legacy pipeline.
    """
    hasher = xxhash.xxh3_64()
    for node in sorted(component):
        hasher.update(int(node).to_bytes(length=8, byteorder="little"))
    return hasher.hexdigest()


def name_components_with_umi_hashes(edgelist: pl.LazyFrame) -> pl.LazyFrame:
    """Map each ``component`` id to a stable hex hash from that component's UMIs.

    Groups rows by ``component``, takes the distinct ``umi1`` and ``umi2`` values per group,
    and replaces the ``component`` column with ``hash_component`` applied to their combined set.
    Two components with the same UMI multiset get the same name.

    Args:
        edgelist: Lazy edgelist with ``component``, ``umi1``, and ``umi2`` columns.

    Returns:
        The edgelist with ``component`` rewritten to UMI-derived hash strings.
    """
    comp_umis = (
        edgelist.group_by("component")
        .agg(pl.col("umi1").unique(), pl.col("umi2").unique())
        .collect()
    )
    comp_hashes: dict[object, str] = {}
    for comp, umi1, umi2 in comp_umis.rows():
        comp_hashes[comp] = hash_component(set(umi1 + umi2))

    return edgelist.with_columns(pl.col("component").replace_strict(comp_hashes))


def name_components_with_umi_hashes_from_parquet(
    input_edgelist_path: Path,
    working_dir: Path = DEFAULT_WORKING_DIR,
) -> Path:
    """Rewrite component ids to deterministic UMI-based hashes and write parquet."""
    output_path = working_dir / "edgelist_with_hashed_components.parquet"
    with connect_duckdb() as con:
        component_rows = con.execute(
            """
            SELECT
                component,
                LIST(DISTINCT umi1) AS umi1_values,
                LIST(DISTINCT umi2) AS umi2_values
            FROM read_parquet($input)
            GROUP BY component
            """,
            {"input": str(input_edgelist_path)},
        ).fetchall()

        component_hashes = [
            (component, hash_component(set(umi1_values + umi2_values)))
            for component, umi1_values, umi2_values in component_rows
        ]
        con.register(
            "component_hashes",
            pl.DataFrame(
                component_hashes,
                schema=["component", "component_hash"],
                orient="row",
            ).to_arrow(),
        )
        con.execute(
            f"""
            COPY (
                SELECT
                    e.* EXCLUDE (component),
                    c.component_hash AS component
                FROM read_parquet($input) e
                JOIN component_hashes c ON e.component = c.component
            ) TO '{duckdb_escape_literal(output_path)}' (FORMAT PARQUET)
            """,
            {"input": str(input_edgelist_path)},
        )
    return output_path


def initialize_graph_statistics(collapsed_edgelist_path: Path) -> GraphStatistics:
    """Initialize and return a GraphStatistics object with all fields set to zero."""
    component_stats = GraphStatistics()
    raw_stats = get_count_statistics(collapsed_edgelist_path)
    component_stats.molecules_input = raw_stats["n_molecules"]
    component_stats.reads_input = raw_stats["n_reads"]
    component_stats.umis_input = raw_stats["n_umi"]
    return component_stats


def get_count_statistics(edgelist_path: Path) -> dict:
    """Get count statistics from an edgelist Parquet file.

    This function reads an edgelist stored in a Parquet file and computes the total number of edges,
    as well as the total number of distinct UMIs present in the edgelist. It returns these
    statistics
    in a dictionary.

    Args:
        edgelist_path: Path to the input Parquet file containing the edgelist.

    Returns:
        dict: A dictionary containing the following keys: - 'n_edges': Total number of edges in the
        edgelist. - 'n_umi': Total number of distinct UMIs in the edgelist. - 'n_reads': Total
        number of reads in the edgelist. - 'n_molecules': Total number of molecules in the edgelist.
    """
    with connect_duckdb() as con:
        con.read_parquet(str(edgelist_path)).create_view("edgelist")
        n_molecules_expr = n_molecules_sql(has_uei_count(con, "edgelist"))
        n_edges, n_reads, n_molecules, n_umi = con.execute(f"""
            SELECT
                COUNT(*) AS n_edges,
                SUM(read_count) AS n_reads,
                {n_molecules_expr} AS n_molecules,
                (
                    SELECT COUNT(DISTINCT umi)
                    FROM (
                        SELECT umi1 AS umi FROM edgelist
                        UNION ALL
                        SELECT umi2 AS umi FROM edgelist
                    )
                ) AS n_umi
            FROM edgelist
        """).fetchone()  # type: ignore

    return {
        "n_edges": n_edges,
        "n_umi": n_umi,
        "n_reads": n_reads,
        "n_molecules": n_molecules,
    }


def write_hive_partitioned_edgelist_without_out_of_size_bound_components(
    input_edgelist_path: Path,
    min_component_size_to_prune: int,
    max_component_size_to_prune: int = np.iinfo(np.uint64).max,
    working_dir: Path = DEFAULT_WORKING_DIR,
) -> tuple[Path, pl.DataFrame]:
    """Remove components outside the specified size bounds and write a hive-partitioned edgelist..

    The per-component score matches hybrid community detection:
    ``COUNT(DISTINCT umi1) + COUNT(DISTINCT umi2)``. Rows from components that pass the
    threshold are written as Parquet with ``PARTITION_BY (component)``.

    Args:
        input_edgelist_path: Parquet file with component assignments (e.g. after hybrid detection).
        min_component_size_to_prune: Components with number of UMIs strictly below this are dropped.
        max_component_size_to_prune: Components with number of UMIs strictly above this are dropped.
        working_dir: Directory for a temporary DuckDB file and the hive-partition output. Defaults
            to ``DEFAULT_WORKING_DIR`` (``/tmp``).

    Returns:
        Path to the hive-partitioned output and a frame of discarded ``component`` / ``n_umi``.
    """
    hive_partitioned_edgelist_path = working_dir / "hive_partitioned_edgelist.parquet"
    min_sz = int(min_component_size_to_prune)
    max_sz = int(max_component_size_to_prune)
    logger.debug("Filtering out components outside size bounds from edge list")
    with connect_duckdb(working_dir / "temp_hivepartition.duckdb") as conn:
        input_params = {"input": str(input_edgelist_path)}
        conn.execute(
            """
            CREATE TEMP TABLE component_counts AS
                SELECT
                    component,
                    CAST(
                        COUNT(DISTINCT umi1) + COUNT(DISTINCT umi2)
                        AS UINT32
                    ) AS n_umi,
                    CAST(COUNT(*) AS UINT32) AS n_edges
                FROM read_parquet($input)
                GROUP BY component
            """,
            input_params,
        )
        conn.execute(f"""
            CREATE TABLE discarded_components AS
                SELECT component, n_umi, n_edges
                FROM component_counts
                WHERE n_umi < {min_sz} OR n_umi > {max_sz}
        """)
        conn.execute(
            f"""
            CREATE TABLE edgelist AS
                SELECT e.*
                FROM read_parquet($input) e
                JOIN component_counts c ON e.component = c.component
                WHERE c.n_umi >= {min_sz} AND c.n_umi <= {max_sz}
                ORDER BY e.component
            """,
            input_params,
        )
        conn.execute(f"""
            COPY edgelist TO '{duckdb_escape_literal(hive_partitioned_edgelist_path)}'
            (FORMAT PARQUET, PARTITION_BY (component), OVERWRITE_OR_IGNORE)
        """)
        discard_sizes = conn.execute("SELECT * FROM discarded_components").pl()
    return hive_partitioned_edgelist_path, discard_sizes


def find_clashing_umis(
    input_file: Path, component_stats: GraphStatistics
) -> tuple[pl.Series, GraphStatistics]:
    """Identify and save clashing Unique Molecular Identifiers (UMIs) from an input Parquet file.

    This function processes an edgelist stored in a Parquet file, where each row contains
    `umi1`, `umi2`, `marker_1`, and `marker_2`. It identifies UMIs that:
    1. Appear as `umi1` associated with multiple `marker_1` values.
    2. Appear as `umi2` associated with multiple `marker_2` values.
    3. Are present in both `umi1` and `umi2`.

    Args:
        input_file: Path to the input Parquet file containing the edgelist.
        component_stats: Statistics object to update with clash information.

    Returns:
        A tuple containing a Polars Series of clashing UMIs and the updated
        component statistics.
    """
    with connect_duckdb() as con:
        con.read_parquet(str(input_file)).create_view("edgelist")

        umi1_clashes = con.execute("""
            SELECT umi1 AS umi
            FROM edgelist
            GROUP BY umi1
            HAVING COUNT(DISTINCT marker_1) > 1
        """).pl()

        umi2_clashes = con.execute("""
            SELECT umi2 AS umi
            FROM edgelist
            GROUP BY umi2
            HAVING COUNT(DISTINCT marker_2) > 1
        """).pl()

        umi1_umi2_clashes = con.execute("""
            SELECT DISTINCT umi
            FROM (
                SELECT umi1 AS umi FROM edgelist
                INTERSECT
                SELECT umi2 AS umi FROM edgelist
            )
        """).pl()

    component_stats.umi1_clashes = umi1_clashes.shape[0]
    component_stats.umi2_clashes = umi2_clashes.shape[0]
    component_stats.umi1_umi2_clashes = umi1_umi2_clashes.shape[0]
    umi_clashes = pl.concat([umi1_clashes, umi2_clashes, umi1_umi2_clashes]).unique()

    return umi_clashes["umi"], component_stats


def remove_umis(
    input_edgelist_path: Path,
    umis_to_remove: pl.Series,
    working_dir: Path = DEFAULT_WORKING_DIR,
) -> Path:
    """Remove specified UMIs from an edgelist and write the filtered edgelist under ``working_dir``.

    The ``marker_sequence_1`` and ``marker_sequence_2`` columns, when present, are
    dropped so that they do not end up in the PXL file.

    Args:
        input_edgelist_path: Input Parquet edgelist.
        umis_to_remove: UMIs whose edges should be dropped.
        working_dir: Output directory; defaults to ``DEFAULT_WORKING_DIR`` (``/tmp``).

    Returns:
        Path to the written Parquet file (``no_clash_edgelist.parquet`` in ``working_dir``).
    """
    target_path = working_dir / "no_clash_edgelist.parquet"
    excluded = ", ".join(f"'{column}'" for column in _DROPPED_INPUT_COLUMNS)
    with connect_duckdb() as con:
        con.read_parquet(str(input_edgelist_path)).create_view("input_edgelist")
        # Unlike EXCLUDE, a COLUMNS lambda does not fail on missing columns.
        con.execute(f"""
            CREATE VIEW edgelist AS
            SELECT COLUMNS(c -> c NOT IN ({excluded}))
            FROM input_edgelist
        """)
        umis_to_remove_df = umis_to_remove.to_frame()
        con.execute("""
            CREATE VIEW filtered_edgelist AS
            SELECT * FROM edgelist
            WHERE umi1 NOT IN (SELECT umi FROM umis_to_remove_df)
            AND umi2 NOT IN (SELECT umi FROM umis_to_remove_df)
        """)

        con.execute(
            f"COPY (SELECT * FROM filtered_edgelist) TO '{duckdb_escape_literal(target_path)}' (FORMAT PARQUET)"
        )
    return target_path


def remove_clashing_umis(
    input_edgelist_path: Path,
    component_stats: GraphStatistics,
    working_dir: Path = DEFAULT_WORKING_DIR,
) -> tuple[Path, GraphStatistics]:
    """Remove clashing UMIs from an edgelist and save the filtered edgelist.

    This function identifies clashing UMIs in the edgelist and removes any edges that contain
    these UMIs. The filtered edgelist is written under ``working_dir``.

    Args:
        input_edgelist_path: Path to the input Parquet file containing the edgelist.
        component_stats: Statistics object to update with clash information.
        working_dir: Output directory; defaults to ``DEFAULT_WORKING_DIR`` (``/tmp``).

    Returns:
        Path to the filtered edgelist and updated component statistics.
    """
    umis_to_remove, updated_stats = find_clashing_umis(
        input_file=input_edgelist_path, component_stats=component_stats
    )

    no_clash_edgelist_path = remove_umis(
        input_edgelist_path=input_edgelist_path,
        umis_to_remove=umis_to_remove,
        working_dir=working_dir,
    )
    no_collision_stats = get_count_statistics(no_clash_edgelist_path)

    updated_stats.molecules_post_umi_collision_removal = no_collision_stats[
        "n_molecules"
    ]
    updated_stats.reads_post_umi_collision_removal = no_collision_stats["n_reads"]

    return no_clash_edgelist_path, updated_stats


def filter_edgelist_by_read_count(
    input_edgelist_path: Path,
    min_read_count: int,
    component_stats: GraphStatistics,
    working_dir: Path = DEFAULT_WORKING_DIR,
) -> tuple[Path, GraphStatistics]:
    """Filter edges in the edgelist by minimum read count.

    This function reads an edgelist from a Parquet file, filters out edges with read counts
    below a specified threshold, and saves the filtered edgelist under ``working_dir``.

    Args:
        input_edgelist_path: Path to the input Parquet file containing the edgelist.
        min_read_count: Minimum read count threshold for filtering edges.
        component_stats: Statistics object to update with filtering information.
        working_dir: Output directory; defaults to ``DEFAULT_WORKING_DIR`` (``/tmp``).

    Returns:
        Path to the filtered edgelist and updated graph statistics.
    """
    filtered_edgelist_path = working_dir / "filtered_edgelist.parquet"
    with connect_duckdb() as con:
        con.read_parquet(str(input_edgelist_path)).create_view("edgelist")
        con.execute(
            f"CREATE VIEW filtered_edgelist AS SELECT * FROM edgelist WHERE read_count >= {min_read_count}"
        )
        con.execute(
            f"COPY (SELECT * FROM filtered_edgelist) TO '{duckdb_escape_literal(filtered_edgelist_path)}' (FORMAT PARQUET)"
        )

    filtered_stats = get_count_statistics(filtered_edgelist_path)
    component_stats.molecules_post_read_count_filtering = filtered_stats["n_molecules"]
    component_stats.reads_post_read_count_filtering = filtered_stats["n_reads"]

    return filtered_edgelist_path, component_stats


def save_new_working_edgelist(
    input_working_edgelist_path: Path,
    new_assignments_path: Path,
    component_column_name: str,
    working_dir: Path = DEFAULT_WORKING_DIR,
) -> tuple[Path, dict[str, int]]:
    """Save a new working edgelist with updated component assignments.

    This function reads a working edgelist and new component assignments from Parquet files,
    merges them to update the component assignments in the edgelist, and saves the resulting
    edgelist under ``working_dir``. It also computes statistics about crossing vs remaining edges.

    Args:
        input_working_edgelist_path: Path to the input working edgelist Parquet file.
        new_assignments_path: Path to the Parquet file containing new component assignments.
        component_column_name: Name of the component column in the assignments file.
        working_dir: Output directory; defaults to ``DEFAULT_WORKING_DIR`` (``/tmp``).

    Returns:
        Path to the updated edgelist and a dict with ``n_crossing_edges`` and
        ``n_remaining_edges``.
    """
    output_path = working_dir / "working_edgelist_with_new_assignments.parquet"
    with connect_duckdb() as con:
        component_column = quote_identifier(component_column_name)
        c1 = quote_identifier(component_column_name + "_1")
        c2 = quote_identifier(component_column_name + "_2")
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE working_view AS
            SELECT
                e.*,
                a1.{component_column} AS {c1},
                a2.{component_column} AS {c2}
            FROM read_parquet($working) e
            JOIN read_parquet($assignments) a1 ON e.umi1 = a1.umi
            JOIN read_parquet($assignments) a2 ON e.umi2 = a2.umi
            """,
            {
                "working": str(input_working_edgelist_path),
                "assignments": str(new_assignments_path),
            },
        )

        stats = con.execute(f"""
        SELECT
            count(*) FILTER (WHERE {c1} != {c2}) as n_crossing,
            count(*) FILTER (WHERE {c1} = {c2}) as n_remaining
        FROM working_view
        """).fetchone()
        # Mypy cannot infer that `stats` is not None here
        stats = typing.cast(tuple[int, int], stats)
        n_crossing_edges = stats[0]
        n_remaining_edges = stats[1]

        con.execute(f"""
        COPY (
            SELECT
                * EXCLUDE ({c1}, {c2}),
                {c1} AS {component_column}
            FROM working_view
            WHERE {c1} = {c2}
        ) TO '{duckdb_escape_literal(output_path)}' (FORMAT PARQUET)
        """)

    return output_path, {
        "n_crossing_edges": n_crossing_edges,
        "n_remaining_edges": n_remaining_edges,
    }


def create_component_size_data_frame(
    input_edgelist_path: Path,
) -> pl.DataFrame:
    """Find component sizes from a parquet edgelist.

    Add pre-filtering connected component size statistics to the component stats.

    Args:
        input_edgelist_path: Path to the input parquet edgelist with ``component``, ``umi1``, and
        ``umi2`` columns.

    Returns:
        A Polars DataFrame with columns ``component`` and ``n_umi``, where ``n_umi`` is the count
        of distinct UMIs in that component (counting both ``umi1`` and ``umi2``).
    """
    with connect_duckdb() as con:
        component_sizes = con.execute(
            """
            SELECT
                component,
                CAST(
                    COUNT(DISTINCT umi1) + COUNT(DISTINCT umi2)
                    AS UINT32
                ) AS n_umi
            FROM read_parquet($input)
            GROUP BY component
            """,
            {"input": str(input_edgelist_path)},
        ).pl()
    return component_sizes


def filter_connected_components_by_size(
    input_edgelist_path: Path,
    component_size_threshold: bool | tuple[int, int],
    discard_sizes: pl.DataFrame,
    component_stats: GraphStatistics,
    dynamic_lowest_passable_bound=None,
    working_dir: Path = DEFAULT_WORKING_DIR,
) -> tuple[Path, GraphStatistics]:
    """Filter connected components by size and get statistics.

    This function filters connected components in an edgelist based on their sizes. It computes the
    sizes of each component,
    applies size thresholds (either dynamic or hard thresholds), and filters out components that do
    not meet the criteria.
    It also updates the component statistics with information about the filtering process.

    Args:
        input_edgelist_path: Path to the input parquet edgelist.
        component_size_threshold: Size threshold for filtering components. If True, dynamic
            thresholds are used. If False, no filtering is applied. If a tuple, it specifies
            (min_size, max_size) for hard thresholds.
        discard_sizes: DataFrame containing sizes of discarded components.
        component_stats: Statistics object to update with filtering information.
        dynamic_lowest_passable_bound: Lowest passable bound for dynamic thresholding. Defaults to
            None.
        working_dir: Directory for temporary parquet output.

    Returns:
        A tuple of the path to the filtered parquet edgelist and the updated
        component statistics.

    Raises:
        ConnectedComponentException: If no components remain after filtering.
    """
    component_sizes = create_component_size_data_frame(input_edgelist_path)
    component_sizes = pl.concat(
        [component_sizes, discard_sizes.select(["component", "n_umi"])],
        how="vertical",
    )

    unique, counts = np.unique(
        component_sizes["n_umi"].cast(pl.Int32), return_counts=True
    )
    component_stats.pre_filtering_component_sizes = dict(zip(unique, counts))
    component_stats.component_count_pre_component_size_filtering = (
        component_sizes.height
    )
    max_size: int | None = None
    if component_size_threshold is True:
        logger.debug("Filtering components by dynamic size thresholds")
        try:
            passing_components, min_size = filter_components_by_size_dynamic(
                component_sizes,
                lowest_passable_bound=dynamic_lowest_passable_bound,
            )
            component_stats.component_size_min_filtering_threshold = min_size
        except Exception as e:
            # This is a hack since the exception is not properly
            # by passed the spline interpolation package.
            if str(type(e)) == "<class 'dfitpack.error'>":
                msg = (
                    "Could not find component size filters, this probably means that no components (i.e. cells) were formed. "
                    "If you are running on the command line you can try to use --component-size-max-threshold and "
                    " --component-size-min-threshold to set hard thresholds, but most likely the problem is with the input data."
                )
                raise ConnectedComponentException(msg, statistics=component_stats)
            else:
                raise e
    else:
        if component_size_threshold is False:
            min_size = 0
            max_size = np.iinfo(np.uint64).max
        else:
            min_size, max_size = component_size_threshold
        component_stats.component_size_max_filtering_threshold = max_size
        component_stats.component_size_min_filtering_threshold = min_size
        logger.debug(
            "Filtering components by hard size thresholds, min: %s, max: %s",
            min_size,
            max_size,
        )
        passing_components = filter_components_by_size_hard_thresholds(
            component_sizes, min_size, max_size
        )

    n_below_min = (
        component_sizes.filter(pl.col("n_umi") < min_size).height
        if min_size is not None
        else 0
    )
    n_above_max = (
        component_sizes.filter(pl.col("n_umi") > max_size).height
        if max_size is not None
        else 0
    )
    logger.info(
        "Final component size filter kept %d of %d components. Removed %d below %s UMIs "
        "and %d above %s UMIs (these counts include components discarded earlier in the "
        "pipeline).",
        len(passing_components),
        component_sizes.height,
        n_below_min,
        min_size,
        n_above_max,
        max_size,
    )
    if len(passing_components) == 0:
        msg = (
            "No connected components found in the graph. Likely they were all filtered away for being to small. "
            "This indicates some serious issue with the data. Will not continue with the rest of the computations."
        )
        component_stats.component_count_post_component_size_filtering = 0
        raise ConnectedComponentException(msg, statistics=component_stats)

    component_stats.component_count_post_component_size_filtering = len(
        passing_components
    )

    filtered_edgelist_path = working_dir / "component_size_filtered_edgelist.parquet"
    with connect_duckdb() as con:
        con.register(
            "passing_components",
            passing_components.to_frame().to_arrow(),
        )
        con.execute(
            f"""
            COPY (
                SELECT e.*
                FROM read_parquet($input) e
                JOIN passing_components p
                ON e.component = p.component
            ) TO '{duckdb_escape_literal(filtered_edgelist_path)}' (FORMAT PARQUET)
            """,
            {"input": str(input_edgelist_path)},
        )

    return filtered_edgelist_path, component_stats


def filter_components_by_size_dynamic(
    component_sizes: pl.DataFrame,
    lowest_passable_bound: int | None = MIN_PNA_COMPONENT_SIZE,
) -> tuple[pl.Series, int | None]:
    """Filter components by size using dynamic thresholds.

    Args:
        component_sizes: DataFrame with columns `component` and `n_umi`.
        lowest_passable_bound: Lowest passable bound.

    Returns:
        Components that pass the filter, and the computed lower bound.
    """
    if lowest_passable_bound is None:
        lowest_passable_bound = MIN_PNA_COMPONENT_SIZE

    lower_bound = find_component_size_limits(
        component_sizes=component_sizes["n_umi"].to_numpy(), direction="lower"
    )
    if lower_bound is None or lower_bound < lowest_passable_bound:
        lower_bound = lowest_passable_bound
        logger.warning(
            "Could not find a lower bound for component size filtering, will "
            "set the lower bound to " + str(lowest_passable_bound),
        )
    return (
        component_sizes.filter(pl.col("n_umi") >= lower_bound)["component"],
        lower_bound,
    )


def filter_components_by_size_hard_thresholds(
    component_sizes: pl.DataFrame,
    lower_bound: int | None,
    higher_bound: int | None,
) -> pl.Series:
    """Filter components by size using hard thresholds.

    Args:
        component_sizes: DataFrame with columns `component` and `n_umi`.
        lower_bound: The lower bound for the component size.
        higher_bound: The higher bound for the component size.

    Returns:
        The `component` column for components that pass the filter.
    """
    if lower_bound is None:
        lower_bound = 0
    if higher_bound is None:
        higher_bound = np.iinfo(np.uint64).max
    return component_sizes.filter(
        (pl.col("n_umi") >= lower_bound) & (pl.col("n_umi") <= higher_bound)
    )["component"]


def peel_core1_nodes(
    input_edgelist_path: Path,
    working_dir: Path,
    stats: GraphStatistics,
    max_iterations: int | None = None,
) -> tuple[Path, Path, GraphStatistics]:
    """Peel the core-1 layer off an edgelist iteratively, leaving its 2-core.

    A UMI's core number is 1 if it is not part of the graph's 2-core -- equivalently, if it can
    be removed by repeatedly deleting whichever UMI currently has degree 1 (leaf pruning) until
    none remain. Each round removes every currently-degree-1 UMI's edges from the graph and adds
    them to the discard pile, then repeats on what's left, so a UMI that only becomes a leaf
    after one of its neighbors was itself pruned away in an earlier round is peeled too, rather
    than left in the graph. The loop always converges on its own -- each round strictly shrinks
    the graph, so it must eventually reach a fixed point.

    Removing the core-1 layer before fast label propagation and Leiden lets community detection
    run on the structurally unambiguous part of the graph: a core-1 UMI has exactly one edge and
    therefore no ambiguity about which component it belongs to once its single neighbor is
    resolved. ``absorb_core1_layer`` reattaches this layer once components have been resolved.

    Args:
        input_edgelist_path: Path to the edgelist to peel.
        working_dir: Directory to write intermediate parquet files to.
        stats: Statistics object to update.
        max_iterations: Maximum number of peeling rounds. ``None`` (the default) peels to full
            convergence, i.e. the true 2-core.

    Returns:
        Path to the retained 2-core edgelist, path to the core-1 discard pile (everything peeled,
        across all rounds), and updated statistics.

    """
    current_path = input_edgelist_path
    previous_intermediate_path: Path | None = None
    discard_chunks: list[Path] = []
    iterations_run = 0

    iteration_range = (
        itertools.count() if max_iterations is None else range(max_iterations)
    )

    with connect_duckdb() as con:
        for i in iteration_range:
            current_params = {"current": str(current_path)}
            con.execute(
                """
                CREATE OR REPLACE TEMP TABLE umi_degree AS
                SELECT umi, SUM(degree) AS degree FROM (
                    SELECT umi1 AS umi, COUNT(*) AS degree FROM read_parquet($current) GROUP BY umi1
                    UNION ALL
                    SELECT umi2 AS umi, COUNT(*) AS degree FROM read_parquet($current) GROUP BY umi2
                )
                GROUP BY umi
                """,
                current_params,
            )
            n_degree1 = con.execute(
                "SELECT COUNT(*) FROM umi_degree WHERE degree = 1"
            ).fetchone()[0]  # type: ignore[index]
            if n_degree1 == 0:
                break
            iterations_run += 1

            con.execute("""
                CREATE OR REPLACE TEMP TABLE degree1_umis AS
                SELECT umi FROM umi_degree WHERE degree = 1
            """)

            iter_kept_path = working_dir / f"core1_peel_kept_iter_{i}.parquet"
            iter_discard_path = working_dir / f"core1_peel_discard_iter_{i}.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT * FROM read_parquet($current)
                    WHERE umi1 IN (SELECT umi FROM degree1_umis)
                       OR umi2 IN (SELECT umi FROM degree1_umis)
                ) TO '{duckdb_escape_literal(iter_discard_path)}' (FORMAT PARQUET);
                """,
                current_params,
            )
            con.execute(
                f"""
                COPY (
                    SELECT * FROM read_parquet($current)
                    WHERE umi1 NOT IN (SELECT umi FROM degree1_umis)
                      AND umi2 NOT IN (SELECT umi FROM degree1_umis)
                ) TO '{duckdb_escape_literal(iter_kept_path)}' (FORMAT PARQUET);
                """,
                current_params,
            )

            discard_chunks.append(iter_discard_path)
            if previous_intermediate_path is not None:
                previous_intermediate_path.unlink(missing_ok=True)
            previous_intermediate_path = iter_kept_path
            current_path = iter_kept_path

        discard_path = working_dir / "core1_discard_pile.parquet"
        if discard_chunks:
            union_sql, union_params = _union_all_parquet_sql(discard_chunks, "chunk")
            con.execute(
                f"COPY ({union_sql}) TO '{duckdb_escape_literal(discard_path)}' (FORMAT PARQUET);",
                union_params,
            )
            for p in discard_chunks:
                p.unlink(missing_ok=True)
        else:
            con.execute(
                f"""
                COPY (SELECT * FROM read_parquet($input) WHERE FALSE)
                TO '{duckdb_escape_literal(discard_path)}' (FORMAT PARQUET);
                """,
                {"input": str(input_edgelist_path)},
            )

        n_discarded = con.execute(
            "SELECT COUNT(*) FROM read_parquet(?)", [str(discard_path)]
        ).fetchone()[0]  # type: ignore[index]
        n_kept = con.execute(
            "SELECT COUNT(*) FROM read_parquet(?)", [str(current_path)]
        ).fetchone()[0]  # type: ignore[index]

    stats.core1_peel_iterations_run = iterations_run
    stats.core1_layer_edges = int(n_discarded)
    stats.edges_post_core1_peel = int(n_kept)

    return current_path, discard_path, stats


def absorb_core1_layer(
    base_edgelist_path: Path,
    core1_discard_path: Path,
    working_dir: Path,
    stats: GraphStatistics,
) -> tuple[Path, GraphStatistics]:
    """Reattach the core-1 layer to the components resolved without it.

    A core-1 edge can be rescued if exactly one of its two UMIs already belongs to a known
    component (a "frontier" edge); the peeled UMI is then assigned to that component too. If the
    peeled UMI of a frontier edge would end up claiming more than one distinct component across
    different frontier edges in the same round, all those edges are instead treated as "fused"
    and discarded, since attaching them would silently merge two different components together.
    Edges whose two UMIs already map to two different components ("conflict") are discarded
    outright. This repeats, growing the known-component map each round, until it converges:
    either no core-1 edges remain unresolved, or a round assigns no new UMIs to a component (at
    which point no further round could make progress). The loop always terminates, since every
    round that does not stop it strictly grows the set of UMIs with a known component.

    A single piece of frontier evidence is enough to rescue an edge: a peeled UMI's path back to
    the known structure is a tree, not a graph with redundant paths, so there is usually no
    second independent piece of evidence to demand.

    Args:
        base_edgelist_path: Path to the edgelist with final ``component`` labels to absorb into.
        core1_discard_path: The core-1 discard pile produced by ``peel_core1_nodes``.
        working_dir: Directory to write intermediate parquet files to.
        stats: Statistics object to update.

    Returns:
        Path to the final edgelist (base edgelist plus every rescued core-1 edge), and updated
        statistics.

    """
    with connect_duckdb() as con:
        con.execute(
            """
            CREATE TEMP TABLE current_comps AS
            SELECT umi1 AS umi, component FROM read_parquet($base)
            UNION
            SELECT umi2 AS umi, component FROM read_parquet($base)
            """,
            {"base": str(base_edgelist_path)},
        )

        current_orphans_path = core1_discard_path
        labeled_chunks: list[Path] = []
        n_rescued_total = 0
        n_discarded_total = 0
        iterations_run = 0
        umis_absorbed_per_iteration: list[int] = []

        for i in itertools.count():
            n_orphans_remaining = con.execute(
                "SELECT COUNT(*) FROM read_parquet(?)", [str(current_orphans_path)]
            ).fetchone()[0]  # type: ignore[index]
            if n_orphans_remaining == 0:
                break

            iterations_run += 1
            iter_labeled_path = working_dir / f"core1_absorbed_iter_{i}.parquet"
            iter_still_orphaned_path = (
                working_dir / f"core1_still_orphaned_iter_{i}.parquet"
            )
            iter_discarded_path = working_dir / f"core1_discarded_iter_{i}.parquet"

            con.execute(
                """
                CREATE OR REPLACE TEMP TABLE tmp_staged_orphans AS
                SELECT
                    o.*,
                    m1.component AS comp1,
                    m2.component AS comp2,
                    COALESCE(m1.component, m2.component) AS component,
                    CASE
                        WHEN m1.component IS NOT NULL AND m2.component IS NOT NULL
                             AND m1.component = m2.component THEN 'labeled'
                        WHEN m1.component IS NULL AND m2.component IS NULL THEN 'orphan'
                        WHEN (m1.component IS NOT NULL AND m2.component IS NULL)
                          OR (m1.component IS NULL AND m2.component IS NOT NULL) THEN 'frontier'
                        ELSE 'conflict'
                    END AS edge_status
                FROM read_parquet($orphans) o
                LEFT JOIN current_comps m1 ON o.umi1 = m1.umi
                LEFT JOIN current_comps m2 ON o.umi2 = m2.umi;
                """,
                {"orphans": str(current_orphans_path)},
            )

            con.execute("""
                WITH fused_bridge_nodes AS (
                    SELECT
                        CASE WHEN comp1 IS NULL THEN umi1 ELSE umi2 END AS unmapped_umi,
                        CASE WHEN comp1 IS NULL THEN comp2 ELSE comp1 END AS claiming_component
                    FROM tmp_staged_orphans
                    WHERE edge_status = 'frontier'
                ),
                conflicting_nodes AS (
                    SELECT unmapped_umi
                    FROM fused_bridge_nodes
                    GROUP BY unmapped_umi
                    HAVING COUNT(DISTINCT claiming_component) > 1
                )
                UPDATE tmp_staged_orphans
                SET edge_status = 'fused'
                WHERE edge_status = 'frontier'
                  AND (
                      (comp1 IS NULL AND umi1 IN (SELECT unmapped_umi FROM conflicting_nodes)) OR
                      (comp2 IS NULL AND umi2 IN (SELECT unmapped_umi FROM conflicting_nodes))
                  );
            """)

            con.execute(f"""
                COPY (
                    SELECT * EXCLUDE (comp1, comp2, edge_status)
                    FROM tmp_staged_orphans
                    WHERE edge_status IN ('labeled', 'frontier')
                ) TO '{duckdb_escape_literal(iter_labeled_path)}' (FORMAT PARQUET);
            """)
            n_rescued = con.execute(
                "SELECT COUNT(*) FROM read_parquet(?)", [str(iter_labeled_path)]
            ).fetchone()[0]  # type: ignore[index]

            con.execute(f"""
                COPY (
                    SELECT * EXCLUDE (comp1, comp2, component, edge_status)
                    FROM tmp_staged_orphans WHERE edge_status IN ('conflict', 'fused')
                ) TO '{duckdb_escape_literal(iter_discarded_path)}' (FORMAT PARQUET);
            """)
            n_discarded = con.execute(
                "SELECT COUNT(*) FROM read_parquet(?)", [str(iter_discarded_path)]
            ).fetchone()[0]  # type: ignore[index]

            con.execute(f"""
                COPY (
                    SELECT * EXCLUDE (comp1, comp2, component, edge_status)
                    FROM tmp_staged_orphans WHERE edge_status = 'orphan'
                ) TO '{duckdb_escape_literal(iter_still_orphaned_path)}' (FORMAT PARQUET);
            """)

            n_umis_absorbed = con.execute("""
                INSERT INTO current_comps
                SELECT DISTINCT umi, component FROM (
                    SELECT umi1 AS umi, component FROM tmp_staged_orphans
                    WHERE edge_status IN ('labeled', 'frontier') AND comp1 IS NULL
                    UNION
                    SELECT umi2 AS umi, component FROM tmp_staged_orphans
                    WHERE edge_status IN ('labeled', 'frontier') AND comp2 IS NULL
                );
            """).fetchone()[0]  # type: ignore[index]

            labeled_chunks.append(iter_labeled_path)
            n_rescued_total += n_rescued
            n_discarded_total += n_discarded
            umis_absorbed_per_iteration.append(int(n_umis_absorbed))
            current_orphans_path = iter_still_orphaned_path

            if n_umis_absorbed == 0:
                logger.debug(
                    "No new UMIs absorbed in core-1 absorption iteration %d, converged",
                    i,
                )
                break

        n_still_orphaned = con.execute(
            "SELECT COUNT(*) FROM read_parquet(?)", [str(current_orphans_path)]
        ).fetchone()[0]  # type: ignore[index]

        final_path = working_dir / "edgelist_with_core1_absorbed.parquet"
        base_sql = "SELECT * FROM read_parquet($base)"
        full_params = {"base": str(base_edgelist_path)}
        if labeled_chunks:
            chunks_union_sql, chunk_params = _union_all_parquet_sql(
                labeled_chunks, "chunk"
            )
            full_sql = (
                f"{base_sql} UNION ALL BY NAME SELECT * FROM ({chunks_union_sql})"
            )
            full_params.update(chunk_params)
        else:
            full_sql = base_sql
        con.execute(
            f"COPY ({full_sql}) TO '{duckdb_escape_literal(final_path)}' (FORMAT PARQUET);",
            full_params,
        )

    stats.core1_absorption_iterations_run = iterations_run
    stats.core1_umis_absorbed_per_iteration = umis_absorbed_per_iteration
    stats.core1_edges_reabsorbed = int(n_rescued_total)
    stats.core1_edges_discarded = int(n_discarded_total + n_still_orphaned)

    return final_path, stats
