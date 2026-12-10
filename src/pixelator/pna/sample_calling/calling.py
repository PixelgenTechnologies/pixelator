"""Calling the sample of each component from its hashing antibody counts.

Copyright © 2026 Pixelgen Technologies AB.
"""

import duckdb
import polars as pl

from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping

HASH_MAP_TABLE = "hash_map"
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

    Leaves the tables ``hash_map`` (marker, sample) and ``calls`` on ``con``.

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
        f"CREATE OR REPLACE TEMP TABLE {HASH_MAP_TABLE} AS SELECT * FROM _hash_map_rows"
    )
    con.unregister("_hash_map_rows")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {CALLS_TABLE} AS
        WITH hash_umis AS (
            -- A UMI carries its marker in marker_1 when it is a umi1 and in
            -- marker_2 when it is a umi2, so both sides are counted and added.
            SELECT e.component, h.sample, COUNT(DISTINCT e.umi1) AS n
            FROM edgelist e JOIN {HASH_MAP_TABLE} h ON e.marker_1 = h.marker
            GROUP BY ALL
            UNION ALL
            SELECT e.component, h.sample, COUNT(DISTINCT e.umi2) AS n
            FROM edgelist e JOIN {HASH_MAP_TABLE} h ON e.marker_2 = h.marker
            GROUP BY ALL
        ),
        ranked AS (
            -- Ordering equal counts by sample only makes the ranking repeatable:
            -- a tie gives an enrichment factor of 1, so the component is not called
            -- unless the threshold is 1 or less.
            SELECT component, sample, SUM(n)::DOUBLE AS hash_count,
                ROW_NUMBER() OVER (
                    PARTITION BY component ORDER BY SUM(n) DESC, sample
                ) AS rnk
            FROM hash_umis
            GROUP BY component, sample
        ),
        top2 AS (
            SELECT component,
                ANY_VALUE(sample) FILTER (rnk = 1) AS top_sample,
                MAX(hash_count) FILTER (rnk = 1) AS top_count,
                COALESCE(MAX(hash_count) FILTER (rnk = 2), 0) AS second_count
            FROM ranked
            GROUP BY component
        ),
        enrichment AS (
            SELECT c.component, t.top_sample,
                CASE
                    WHEN t.top_count IS NULL THEN 0.0
                    ELSE t.top_count / GREATEST(t.second_count, 1)
                END AS hash_enrichment_factor
            FROM (SELECT DISTINCT component FROM edgelist) c
            LEFT JOIN top2 t USING (component)
        )
        SELECT component, hash_enrichment_factor,
            CASE
                WHEN top_sample IS NULL OR hash_enrichment_factor < $threshold
                    THEN $undetermined
                ELSE top_sample
            END AS called_sample
        FROM enrichment
        """,
        {"threshold": enrichment_threshold, "undetermined": undetermined_sample_name},
    )
    return con.execute(f"SELECT * FROM {CALLS_TABLE} ORDER BY component").pl()
