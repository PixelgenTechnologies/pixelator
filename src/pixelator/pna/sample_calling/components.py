"""The table of components left after sample calling.

Copyright © 2026 Pixelgen Technologies AB.
"""

import duckdb
import polars as pl

from pixelator.pna.config.panel import ORIGINAL_HASH_COUNTS_PREFIX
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


def count_original_hashes(
    con: duckdb.DuckDBPyConnection, calls: pl.DataFrame, hashing_antibodies: set[str]
) -> pl.DataFrame:
    """Count the UMIs of every hashing antibody in each component of the input.

    These are the counts as they were before sample calling, the number of
    distinct UMIs carrying each antibody, as in the count matrix.

    Args:
        con: A connection with an ``edgelist`` table.
        calls: The ``calls`` of ``call_samples``, which lists every component.
        hashing_antibodies: Every hashing antibody of the panel.

    Returns:
        One row per component, with ``component`` and one column
        ``original_hash_counts_<antibody>`` for each hashing antibody, sorted by
        antibody. The count is 0 for an antibody a component does not have.
    """
    con.register(
        "_hashing_antibodies",
        pl.DataFrame(
            {"marker": sorted(hashing_antibodies)}, schema={"marker": pl.String}
        ).to_arrow(),
    )
    counts = con.execute(
        """
        SELECT component, marker, SUM(n)::BIGINT AS n
        FROM (
            SELECT component, marker_1 AS marker, COUNT(DISTINCT umi1) AS n
            FROM edgelist
            WHERE marker_1 IN (SELECT marker FROM _hashing_antibodies)
            GROUP BY ALL
            UNION ALL
            SELECT component, marker_2 AS marker, COUNT(DISTINCT umi2) AS n
            FROM edgelist
            WHERE marker_2 IN (SELECT marker FROM _hashing_antibodies)
            GROUP BY ALL
        )
        GROUP BY component, marker
        """
    ).pl()
    con.unregister("_hashing_antibodies")
    wide = counts.pivot(on="marker", index="component", values="n")
    return (
        calls.select("component")
        .join(wide, on="component", how="left")
        .select(
            "component",
            *[
                (pl.col(antibody) if antibody in wide.columns else pl.lit(0))
                .fill_null(0)
                .cast(pl.UInt32)
                .alias(f"{ORIGINAL_HASH_COUNTS_PREFIX}{antibody}")
                for antibody in sorted(hashing_antibodies)
            ],
        )
    )
