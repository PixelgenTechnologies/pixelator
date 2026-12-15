"""Calling the sample of each component from its hashing antibody counts.

Copyright © 2026 Pixelgen Technologies AB.
"""

import duckdb
import polars as pl

from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping

HASH_UMIS_TABLE = "hash_umis"
CALLS_TABLE = "calls"


def call_samples(
    con: duckdb.DuckDBPyConnection,
    hashing_antibody_mapping: HashedAntibodyMapping,
    enrichment_threshold: float,
    undetermined_sample_name: str = "undetermined",
) -> pl.DataFrame:
    """Call the sample of every component of the ``edgelist`` view on ``con``.

    The hash count of a sample is the number of distinct UMIs carrying one of its
    hashing antibodies, as in the count matrix.
    Unmapped hashing antibodies count towards ``undetermined_sample_name``.

    A component is called as the sample with the highest hash count when its
    hash enrichment factor reaches ``enrichment_threshold``, and as
    ``undetermined_sample_name`` otherwise. The enrichment factor is the highest
    hash count divided by the second highest, which is taken as 1 when it is 0.
    It is 0 for a component without hashing UMIs.

    Leaves the tables ``hash_umis`` (component, umi, marker, sample), with one row
    per hashing UMI of each component, and ``calls`` on ``con``.

    Args:
        con: A connection with an ``edgelist`` table or view.
        hashing_antibody_mapping: Mapping of samples to hashing antibodies.
        enrichment_threshold: Minimum enrichment factor to call a sample.
        undetermined_sample_name: Name used for components that are not called.

    Returns:
        One row per component with ``component``, ``hash_enrichment_factor``
        and ``called_sample``, sorted by component.
    """
    con.register(
        "_hash_map_rows",
        hashing_antibody_mapping.to_marker_table(undetermined_sample_name),
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {HASH_UMIS_TABLE} AS
        -- A UMI carries its marker in marker_1 when it is a umi1 and in
        -- marker_2 when it is a umi2, so both sides are kept.
        SELECT DISTINCT e.component, e.umi1 AS umi, h.marker, h.sample
        FROM edgelist e JOIN _hash_map_rows h ON e.marker_1 = h.marker
        UNION ALL
        SELECT DISTINCT e.component, e.umi2 AS umi, h.marker, h.sample
        FROM edgelist e JOIN _hash_map_rows h ON e.marker_2 = h.marker
        """
    )
    con.unregister("_hash_map_rows")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {CALLS_TABLE} AS
        WITH hash_counts AS (
            SELECT component, sample, COUNT(*)::DOUBLE AS hash_count
            FROM {HASH_UMIS_TABLE}
            GROUP BY component, sample
        ),
        top2 AS (
            -- Ordering equal counts by sample only makes the pick repeatable:
            -- a tie gives an enrichment factor of 1, so the component is not
            -- called unless the threshold is 1 or less.
            SELECT component, sample AS top_sample, hash_count AS top_count,
                COALESCE(LEAD(hash_count) OVER w, 0) AS second_count
            FROM hash_counts
            WINDOW w AS (PARTITION BY component ORDER BY hash_count DESC, sample)
            QUALIFY ROW_NUMBER() OVER w = 1
        ),
        enrichment AS (
            SELECT c.component, t.top_sample,
                COALESCE(t.top_count / GREATEST(t.second_count, 1), 0.0)
                    AS hash_enrichment_factor
            FROM (SELECT DISTINCT component FROM edgelist) c
            LEFT JOIN top2 t USING (component)
        )
        SELECT component, hash_enrichment_factor,
            COALESCE(
                CASE WHEN hash_enrichment_factor >= $threshold THEN top_sample END,
                $undetermined
            ) AS called_sample
        FROM enrichment
        """,
        {"threshold": enrichment_threshold, "undetermined": undetermined_sample_name},
    )
    return con.execute(f"SELECT * FROM {CALLS_TABLE} ORDER BY component").pl()
