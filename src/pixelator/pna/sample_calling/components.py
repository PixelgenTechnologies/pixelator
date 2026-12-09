"""The table of components left after sample calling.

Copyright © 2026 Pixelgen Technologies AB.
"""

import duckdb
import polars as pl

from pixelator.pna.sample_calling.pruning import FINAL_EDGELIST_VIEW, REMOVAL_COLUMNS


def build_components(
    con: duckdb.DuckDBPyConnection, calls: pl.DataFrame, removal: pl.DataFrame
) -> pl.DataFrame:
    """Gather what sample calling decided about each component that has edges left.

    The reports, the ``obs`` of the output files and the files written all come
    from this table. A component whose edges were all removed is not in it, as
    it is in none of the output files.

    Args:
        con: A connection with an ``edgelist`` table and the ``final_edgelist`` view.
        calls: The ``calls`` of ``call_samples``.
        removal: The ``removal_stats`` of the components that lost UMIs.

    Returns:
        One row per component, sorted by sample and component, with
        ``component``, ``sample``, ``hash_enrichment_factor``, ``input_reads``,
        ``output_reads`` and the ``REMOVAL_COLUMNS`` (0 for a component that
        lost nothing).
    """
    reads = con.execute(
        f"""
        SELECT i.component, i.input_reads, o.output_reads
        FROM (
            SELECT component, SUM(read_count)::BIGINT AS input_reads
            FROM edgelist GROUP BY component
        ) i
        JOIN (
            SELECT component, SUM(read_count)::BIGINT AS output_reads
            FROM {FINAL_EDGELIST_VIEW} GROUP BY component
        ) o USING (component)
        """
    ).pl()
    return (
        calls.rename({"called_sample": "sample"})
        .join(reads, on="component")
        .join(removal.select("component", *REMOVAL_COLUMNS), on="component", how="left")
        .with_columns(pl.col(REMOVAL_COLUMNS).fill_null(0))
        .sort("sample", "component")
    )


def count_input_reads(con: duckdb.DuckDBPyConnection) -> int:
    """Return the reads of every component of the input, whether or not it is kept."""
    return int(
        con.execute("SELECT COALESCE(SUM(read_count), 0) FROM edgelist").fetchone()[0]
    )
