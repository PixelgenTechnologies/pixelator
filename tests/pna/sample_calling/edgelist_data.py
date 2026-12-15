"""Small edgelist fixtures shared by the sample calling unit tests.

Copyright © 2026 Pixelgen Technologies AB.
"""

import duckdb

from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping


def edgelist_connection(rows: list[tuple]) -> duckdb.DuckDBPyConnection:
    """A connection whose ``edgelist`` has rows of (umi1, umi2, marker_1, marker_2, component)."""
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE edgelist (umi1 UBIGINT, umi2 UBIGINT, marker_1 VARCHAR, "
        "marker_2 VARCHAR, component VARCHAR)"
    )
    con.executemany("INSERT INTO edgelist VALUES (?, ?, ?, ?, ?)", rows)
    return con


TWO_SAMPLES = HashedAntibodyMapping(
    {"A": ["H-1"], "B": ["H-2"]}, all_hashing_antibodies=["H-1", "H-2", "H-3"]
)
