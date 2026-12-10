"""Writing the pxl file of each sample.

The edges of each sample are first written to parquet files while the input is
open, and the pxl files are written once it is closed.

Copyright © 2026 Pixelgen Technologies AB.
"""

from pathlib import Path

import anndata
import duckdb
import pandas as pd
import polars as pl

from pixelator import __version__
from pixelator.common.duckdb_utils import duckdb_escape_literal
from pixelator.pna.anndata import pna_edgelist_to_anndata
from pixelator.pna.config.panel import (
    ORIGINAL_HASH_COUNTS_PREFIX,
    PNAAntibodyPanel,
    collapsed_hashing_marker_id,
)
from pixelator.pna.pixeldataset.io import PixelFileWriter
from pixelator.pna.sample_calling.calling import CALLS_TABLE
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.pruning import FINAL_EDGELIST_VIEW, REMOVAL_COLUMNS

_SAMPLE_EDGELIST_VIEW = "sample_edgelist"
_HASH_MARKER_MAP_TABLE = "hash_marker_map"


def write_sample_edgelists(
    con: duckdb.DuckDBPyConnection,
    samples: list[str],
    hashing_antibody_mapping: HashedAntibodyMapping,
    work_dir: Path,
) -> dict[str, Path]:
    """Write the final edges of each sample's components to ``work_dir``.

    Hashing antibody ids collapse to their base name (``B2M-1`` -> ``B2M``).
    Only known hashing antibodies are renamed, so a marker such as ``PD-1``
    keeps its name.

    Args:
        con: A connection with the ``final_edgelist`` view and the ``calls`` table.
        samples: The samples to write.
        hashing_antibody_mapping: Information about hashing antibodies.
        work_dir: The directory to write to.

    Returns:
        The parquet file of each sample.
    """
    hashed_markers = sorted(hashing_antibody_mapping.hashing_antibodies)
    con.register(
        "_hash_marker_rows",
        pl.DataFrame(
            {
                "hashed_marker": hashed_markers,
                "base_marker": [
                    collapsed_hashing_marker_id(marker) for marker in hashed_markers
                ],
            },
            schema={"hashed_marker": pl.String, "base_marker": pl.String},
        ).to_arrow(),
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE {_HASH_MARKER_MAP_TABLE} AS "
        "SELECT * FROM _hash_marker_rows"
    )
    con.unregister("_hash_marker_rows")
    edgelist_columns = {
        row[0] for row in con.execute(f"DESCRIBE {FINAL_EDGELIST_VIEW}").fetchall()
    }
    uei_count_sql = "e.uei_count, " if "uei_count" in edgelist_columns else ""
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW {_SAMPLE_EDGELIST_VIEW} AS
        SELECT
            e.umi1, e.umi2, e.read_count, {uei_count_sql}
            COALESCE(hm1.base_marker, e.marker_1) AS marker_1,
            COALESCE(hm2.base_marker, e.marker_2) AS marker_2,
            e.component, c.called_sample
        FROM {FINAL_EDGELIST_VIEW} e
        JOIN {CALLS_TABLE} c USING (component)
        LEFT JOIN {_HASH_MARKER_MAP_TABLE} hm1 ON e.marker_1 = hm1.hashed_marker
        LEFT JOIN {_HASH_MARKER_MAP_TABLE} hm2 ON e.marker_2 = hm2.hashed_marker
        """
    )
    paths = {}
    for sample in samples:
        paths[sample] = work_dir / f"{sample}.edgelist.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * EXCLUDE (called_sample) FROM {_SAMPLE_EDGELIST_VIEW}
                WHERE called_sample = $sample
            ) TO '{duckdb_escape_literal(str(paths[sample]))}' (FORMAT parquet)
            """,
            {"sample": sample},
        )
    return paths


def write_sample_pxl(
    target: Path,
    sample_name: str,
    edgelist: Path,
    input_adata: anndata.AnnData,
    components: pl.DataFrame,
    panel: PNAAntibodyPanel,
    hashing_antibody_mapping: HashedAntibodyMapping,
) -> None:
    """Write the pxl file of one sample.

    Args:
        target: The pxl file to write.
        sample_name: The sample to write.
        edgelist: The parquet file with the edges of the sample.
        input_adata: The AnnData of the input, with every component.
        components: The ``components`` table of the result.
        panel: The panel of the input.
        hashing_antibody_mapping: Information about hashing antibodies.
    """
    sample_components = components.filter(pl.col("sample") == sample_name)
    metadata = {
        "sample_name": sample_name,
        "version": __version__,
        "technology": "single-cell-pna",
    }
    with PixelFileWriter(target) as pxl_file_writer:
        pxl_file_writer.write_metadata(metadata)
        pxl_file_writer.write_panel(panel)
        pxl_file_writer.write_edgelist(edgelist)
        pxl_file_writer.write_adata(
            _build_sample_adata(
                pxl_file_writer.get_connection(),
                input_adata,
                sample_components,
                panel,
                hashing_antibody_mapping,
            )
        )


def _original_hash_counts(
    input_adata: anndata.AnnData, components: list[str], antibodies: set[str]
) -> pd.DataFrame:
    """Return the input counts of every hashing antibody for ``components``.

    The columns are ``original_hash_counts_<antibody>``, one for each of
    ``antibodies``. An antibody that is not in the input matrix counts 0.
    """
    present = [ab for ab in sorted(antibodies) if ab in input_adata.var_names]
    counts = input_adata[components, present].to_df()
    return pd.DataFrame(
        {
            f"{ORIGINAL_HASH_COUNTS_PREFIX}{ab}": counts[ab] if ab in present else 0
            for ab in sorted(antibodies)
        },
        index=pd.Index(components, name="component"),
    )


def _markers_after_hash_collapse(
    panel: PNAAntibodyPanel, hashing_antibodies: set[str]
) -> list[str]:
    """Return count-matrix markers after hashing ids collapse to their base name.

    Hashing clones are left out. Each collapsed base that is not already on the
    panel is appended in sorted order, so edgelist counts under that name are kept.
    """
    kept = [marker for marker in panel.markers if marker not in hashing_antibodies]
    bases = {collapsed_hashing_marker_id(marker) for marker in hashing_antibodies}
    return kept + sorted(bases - set(kept))


def _build_sample_adata(
    con: duckdb.DuckDBPyConnection,
    input_adata: anndata.AnnData,
    sample_components: pl.DataFrame,
    panel: PNAAntibodyPanel,
    hashing_antibody_mapping: HashedAntibodyMapping,
) -> anndata.AnnData:
    """Build the AnnData of one sample.

    The AnnData is rebuilt from the edges left for the sample, so the counts and
    the metrics derived from the edges (``n_umi``, ``reads_in_component``, ...)
    reflect what remains after sample calling. Hashing antibodies are not in
    ``var``: they are collapsed to their base name, and their counts before sample
    calling are in ``obs``. The columns that the edges cannot give are added to
    ``obs`` from other sources.

    Args:
        con: A connection whose ``edgelist`` holds the sample's edges after
            sample calling.
        input_adata: The AnnData of the input, with every component.
        sample_components: The rows of the sample in the ``components`` table.
        panel: Panel.
        hashing_antibody_mapping: Information about hashing antibodies, including a mapping from
            sample names to lists of hashed antibody names.
    """
    # The edgelist already uses collapsed hashing ids (B2M-1 -> B2M). Include
    # a collapsed base that the panel does not define, and leave the clones out.
    adata = pna_edgelist_to_anndata(
        con,
        panel,
        markers=_markers_after_hash_collapse(
            panel, hashing_antibody_mapping.hashing_antibodies
        ),
    )
    components = adata.obs.index.to_list()

    # What sample calling decided about each component.
    called = sample_components.select(
        "component", "hash_enrichment_factor", *REMOVAL_COLUMNS
    )
    # The hash counts as they were before sample calling.
    original_hash_counts = _original_hash_counts(
        input_adata, components, hashing_antibody_mapping.hashing_antibodies
    )
    # Columns of the input that the edges do not give. `sample` is a transient
    # column added when reading a multi-file view and names the original input
    # file(s), which are not this sample, so it is left out.
    carried_columns = [
        column
        for column in input_adata.obs.columns
        if column not in adata.obs.columns and column != "sample"
    ]
    carried = input_adata.obs.loc[components, carried_columns]

    adata.obs = adata.obs.join(
        [
            called.to_pandas().set_index("component"),
            original_hash_counts,
            carried,
        ],
        how="left",
    )
    return adata
