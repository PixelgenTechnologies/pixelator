"""Plugin for mapping components to samples in sample-hashed datasets.

Copyright © 2025 Pixelgen Technologies AB.
"""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import anndata
import duckdb
import numpy as np
import pandas as pd
import polars as pl

from pixelator import __version__
from pixelator.common.duckdb_utils import (
    duckdb_escape_literal,
    resolve_duckdb_temp_dir,
)
from pixelator.common.utils import validate_output_name
from pixelator.pna.anndata import add_missing_adata_info, pna_edgelist_to_anndata
from pixelator.pna.config.panel import (
    ORIGINAL_HASH_COUNTS_PREFIX,
    PNAAntibodyPanel,
    collapsed_hashing_marker_id,
)
from pixelator.pna.pixeldataset import PNAPixelDataset
from pixelator.pna.pixeldataset.io import PixelFileWriter
from pixelator.pna.sample_calling.calling import CALLS_TABLE, call_samples
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.pruning import FINAL_EDGELIST_VIEW, prune_components
from pixelator.pna.sample_calling.report import (
    SampleCallingSampleReport,
    SampleCallingTotalReport,
)
from pixelator.pna.utils.batching import DEFAULT_BATCH_EDGES

logger = logging.getLogger(__name__)


def _add_original_hash_counts_to_obs(
    old_adata: anndata.AnnData, antibodies_for_obs: set[str]
) -> None:
    """Add original_hash_counts_* to old_adata.obs for every panel hashing antibody.

    Antibodies present in the adata matrix get their counts; those not present
    (e.g. not in samplesheet or zero counts) get 0 so all panel hashing antibodies
    are represented in obs.
    """
    old_anndata_counts = old_adata.to_df()
    for ab in sorted(list(antibodies_for_obs)):
        if ab in old_anndata_counts.columns:
            old_adata.obs[f"{ORIGINAL_HASH_COUNTS_PREFIX}{ab}"] = old_anndata_counts[
                ab
            ].values
        else:
            old_adata.obs[f"{ORIGINAL_HASH_COUNTS_PREFIX}{ab}"] = 0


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


REMOVAL_COLUMNS = [
    "removed_incompatible_hashes",
    "removed_stranded_nodes",
    "total_removed_in_sample_calling",
]


def _build_post_sample_calling_anndata(
    con: duckdb.DuckDBPyConnection,
    old_adata: anndata.AnnData,
    calls: pl.DataFrame,
    removal: pl.DataFrame,
    panel: PNAAntibodyPanel,
    hashing_antibody_mapping: HashedAntibodyMapping,
) -> anndata.AnnData:
    """Build AnnData object after sample calling.

    The new AnnData object has no panel hashing markers in var,
    instead hashing antibodies are added to obs.

    Args:
        con: A connection whose ``edgelist`` holds the sample's edges after
            sample calling.
        old_adata: The input AnnData, restricted to the sample's components.
        calls: The ``calls`` of ``call_samples``.
        removal: The ``removal_stats`` of the components that lost UMIs.
        panel: Panel.
        hashing_antibody_mapping: Information about hashing antibodies, including a mapping from
            sample names to lists of hashed antibody names.
    """
    _add_original_hash_counts_to_obs(
        old_adata, hashing_antibody_mapping.hashing_antibodies
    )

    # The edgelist already uses collapsed hashing ids (B2M-1 -> B2M). Include
    # a collapsed base that the panel does not define, and leave the clones out.
    new_adata = pna_edgelist_to_anndata(
        con,
        panel,
        markers=_markers_after_hash_collapse(
            panel, hashing_antibody_mapping.hashing_antibodies
        ),
    )

    new_adata = add_missing_adata_info(new_adata, old_adata)
    # `sample` is a reserved, transient column added when reading a
    # multi-file view (see AnnDataHelper) and reflects the *original*
    # physical input file(s) i.e. pool(s) names, which may no longer match the single
    # dehashed `sample_name` this output file represents. Drop it here
    # so each written PXL file only ever contains a single sample.
    new_adata.obs = new_adata.obs.drop(columns=["sample"], errors="ignore")
    per_component = (
        calls.select("component", "hash_enrichment_factor")
        .join(removal.select("component", *REMOVAL_COLUMNS), on="component", how="left")
        .with_columns(pl.col(REMOVAL_COLUMNS).fill_null(0))
    )
    new_adata.obs = new_adata.obs.join(
        per_component.to_pandas().set_index("component", drop=True), how="left"
    )
    return new_adata


def _write_sample_edgelist(
    con: duckdb.DuckDBPyConnection,
    sample_name: str,
    hashing_antibody_mapping: HashedAntibodyMapping,
    target: Path,
) -> None:
    """Write the final edges of ``sample_name``'s components to ``target``.

    Hashing antibody ids collapse to their base name (``B2M-1`` -> ``B2M``).
    Only known hashing antibodies are renamed, so a marker such as ``PD-1``
    keeps its name.
    """
    hashed_markers = sorted(hashing_antibody_mapping.hashing_antibodies)
    con.register(
        "hash_marker_map",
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
    edgelist_columns = {
        row[0] for row in con.execute(f"DESCRIBE {FINAL_EDGELIST_VIEW}").fetchall()
    }
    uei_count_sql = "e.uei_count, " if "uei_count" in edgelist_columns else ""
    con.execute(
        f"""
        COPY (
            SELECT
                e.umi1, e.umi2, e.read_count, {uei_count_sql}
                COALESCE(hm1.base_marker, e.marker_1) AS marker_1,
                COALESCE(hm2.base_marker, e.marker_2) AS marker_2,
                e.component
            FROM {FINAL_EDGELIST_VIEW} e
            JOIN {CALLS_TABLE} c USING (component)
            LEFT JOIN hash_marker_map hm1 ON e.marker_1 = hm1.hashed_marker
            LEFT JOIN hash_marker_map hm2 ON e.marker_2 = hm2.hashed_marker
            WHERE c.called_sample = $sample
        ) TO '{duckdb_escape_literal(str(target))}' (FORMAT parquet)
        """,
        {"sample": sample_name},
    )
    con.unregister("hash_marker_map")


@dataclass
class SampleCallingResult:
    """The output of ``sample_calling``.

    Attributes:
        output_files: The pxl file written for each sample.
        components: One row per component left after sample calling, written
            or not, with ``component``, ``sample``, ``hash_enrichment_factor``,
            ``input_reads``, ``output_reads`` and ``removed_incompatible_hashes``.
        input_reads: The reads of all components of the input.
    """

    output_files: dict[str, Path]
    components: pl.DataFrame
    input_reads: int


def _component_rows(
    sample_name: str,
    obs: pd.DataFrame,
    input_reads: pd.Series,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "component": obs.index.to_list(),
            "sample": [sample_name] * len(obs),
            "hash_enrichment_factor": obs["hash_enrichment_factor"].to_numpy(
                dtype=float
            ),
            "input_reads": input_reads.loc[obs.index].to_numpy(dtype=np.int64),
            "output_reads": obs["reads_in_component"].to_numpy(dtype=np.int64),
            "removed_incompatible_hashes": obs["removed_incompatible_hashes"].to_numpy(
                dtype=np.int64
            ),
        }
    )


def sample_calling(
    input_pxl: PNAPixelDataset,
    hashing_antibody_mapping: HashedAntibodyMapping,
    output_folder: Path,
    enrichment_threshold: float = 10.0,
    remove_incompatible: bool = True,
    undetermined_sample_name: str = "undetermined",
    memory_limit: int | None = None,
    batch_edges: int = DEFAULT_BATCH_EDGES,
    write_undetermined: bool = True,
) -> SampleCallingResult:
    """Split components of a pixel dataset by their sample.

    Splits components of a pixel dataset by their sample and writes out
    separate pxl files for each sample. Samples are called with
    ``call_samples``. With ``remove_incompatible``, hashing UMIs of another
    sample and the pieces of a component they leave disconnected are removed
    (see ``pruning``). With ``write_undetermined``, a file is also written for
    undetermined components (under the name "{undetermined_sample_name}.dehashed.pxl").

    Args:
        input_pxl: The input pixel dataset to be split by sample.
        hashing_antibody_mapping: Information about hashing antibodies, including a mapping from
            sample names to lists of hashed antibody names.
        output_folder: Directory where output pxl files will be written.
        enrichment_threshold: Minimum hash enrichment factor required to assign a component to a
            sample. The enrichment factor is the highest hash count divided by the second highest
            hash count. Defaults to 10.0.
        remove_incompatible: Whether to remove hashing UMIs incompatible with the called sample,
            and the nodes they leave outside the largest piece of a component. Defaults to True.
        undetermined_sample_name: Name to use for undetermined components. Defaults to
            "undetermined".
        memory_limit: Soft memory limit in bytes for the DuckDB connection that
            writes each output file. Wrap the call in
            ``pixelator.common.duckdb_utils.duckdb_memory_limit`` to also cap the
            connections that read the input.
        batch_edges: Number of edges a batch of components is filled to when
            searching for connected components.
        write_undetermined: Whether to write a file for undetermined components.
            They are part of the result either way.

    Returns:
        The files written and the components left after sample calling.

    Raises:
        ValueError: If a sample name or ``undetermined_sample_name`` is not a
            plain file name (see ``validate_output_name``).
    """
    for name in [*hashing_antibody_mapping.keys(), undetermined_sample_name]:
        validate_output_name(name)

    panel = PNAAntibodyPanel.from_pxl_dataset(input_pxl)
    output_files: dict[str, Path] = {}
    component_rows: list[pl.DataFrame] = []
    # The pool's edges go through this directory, so it lives where DuckDB spills.
    spill_dir = resolve_duckdb_temp_dir()
    spill_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="sample_calling_", dir=spill_dir
    ) as work_dir_name:
        work_dir = Path(work_dir_name)
        # All edges are prepared with the input session, and the session is
        # closed before any output file is opened.
        with input_pxl.view.open() as session:
            con = session.get_connection()
            calls = call_samples(
                con,
                hashing_antibody_mapping,
                enrichment_threshold,
                undetermined_sample_name,
            )
            if remove_incompatible:
                removal = prune_components(
                    con, work_dir, undetermined_sample_name, batch_edges
                )
            else:
                con.execute(
                    f"CREATE OR REPLACE TEMP VIEW {FINAL_EDGELIST_VIEW} AS "
                    "SELECT * FROM edgelist"
                )
                removal = pl.DataFrame(
                    schema={"component": pl.String}
                    | {column: pl.Int64 for column in REMOVAL_COLUMNS}
                )
            sample_names = sorted(calls["called_sample"].unique().to_list())
            written_samples = [
                name
                for name in sample_names
                if write_undetermined or name != undetermined_sample_name
            ]
            for sample_name in written_samples:
                _write_sample_edgelist(
                    con,
                    sample_name,
                    hashing_antibody_mapping,
                    work_dir / f"{sample_name}.edgelist.parquet",
                )

        input_adata = input_pxl.adata(
            add_log1p_transform=False, add_clr_transform=False
        )
        input_reads = input_adata.obs["reads_in_component"]
        for sample_name in sample_names:
            sample_calls = calls.filter(pl.col("called_sample") == sample_name)
            if sample_name not in written_samples:
                # Undetermined components are never pruned, so they are left as they are.
                obs = (
                    sample_calls.to_pandas()
                    .set_index("component")
                    .assign(
                        reads_in_component=input_reads,
                        removed_incompatible_hashes=0,
                    )
                )
                component_rows.append(_component_rows(sample_name, obs, input_reads))
                continue

            logger.info("Writing sample calling output for sample: %s", sample_name)
            old_adata = input_adata[sample_calls["component"].to_list()].copy()
            target_path = output_folder / (sample_name + ".dehashed.pxl")
            metadata = {
                "sample_name": sample_name,
                "version": __version__,
                "technology": "single-cell-pna",
            }
            with PixelFileWriter(
                target_path, memory_limit=memory_limit
            ) as pxl_file_writer:
                pxl_file_writer.write_metadata(metadata)
                pxl_file_writer.write_panel(panel)
                pxl_file_writer.write_edgelist(
                    work_dir / f"{sample_name}.edgelist.parquet"
                )
                adata = _build_post_sample_calling_anndata(
                    pxl_file_writer.get_connection(),
                    old_adata,
                    calls,
                    removal,
                    panel,
                    hashing_antibody_mapping,
                )
                pxl_file_writer.write_adata(adata)
            output_files[sample_name] = target_path
            component_rows.append(_component_rows(sample_name, adata.obs, input_reads))

    return SampleCallingResult(
        output_files=output_files,
        components=pl.concat(component_rows).sort("sample", "component"),
        input_reads=int(input_reads.sum()),
    )


def create_sample_report(
    components: pl.DataFrame, sample_name: str
) -> SampleCallingSampleReport:
    """Create the report of one sample from the ``components`` of a ``SampleCallingResult``.

    Args:
        components: One row per component left after sample calling.
        sample_name: The sample to report on.

    Returns:
        The sample's report.
    """
    rows = components.filter(pl.col("sample") == sample_name)
    return SampleCallingSampleReport(
        sample_id=sample_name,
        product_id="single-cell-pna",
        number_of_components=rows.height,
        number_of_incompatible_hashes_removed=int(
            rows["removed_incompatible_hashes"].sum()
        ),
        input_reads=int(rows["input_reads"].sum()),
        output_reads=int(rows["output_reads"].sum()),
    )


def create_final_report(
    components: pl.DataFrame,
    input_reads: int,
    undetermined_sample_name: str = "undetermined",
) -> SampleCallingTotalReport:
    """Create the final report for the sample calling.

    Args:
        components: One row per component left after sample calling, with
            ``component``, ``sample``, ``hash_enrichment_factor`` and
            ``output_reads``, undetermined components included.
        input_reads: Total number of reads across all samples before sample calling.
        undetermined_sample_name: Name to use for undetermined components. Defaults to
            "undetermined".

    Returns:
        SampleCallingTotalReport: The final report for the sample calling.
    """
    n_components = components.height
    if n_components == 0:
        raise ValueError(
            "The final dataset has no components. This is likely due to an error in the samplesheet."
        )

    is_undetermined = pl.col("sample") == undetermined_sample_name
    n_undetermined_components = components.filter(is_undetermined).height
    hash_enrichment_factors_per_sample = {
        sample: factors
        for sample, factors in components.sort("sample", "component")
        .group_by("sample", maintain_order=True)
        .agg("hash_enrichment_factor")
        .rows()
    }
    return SampleCallingTotalReport(
        sample_id="all",
        product_id="single-cell-pna",
        number_of_components=n_components,
        percentage_of_components_successfully_called=1.0
        - n_undetermined_components / n_components,
        hash_enrichment_factors_per_sample=hash_enrichment_factors_per_sample,
        input_reads=input_reads,
        output_reads=int(components.filter(~is_undetermined)["output_reads"].sum()),
    )


def warn_if_undetermined_has_high_enrichment(
    undetermined_enrichment_factors: pd.Series | np.ndarray,
    enrichment_threshold: float,
    undetermined_sample_name: str = "undetermined",
) -> None:
    """Warn if the undetermined sample has a high hash enrichment factor.

    A high enrichment factor in undetermined components means they are clearly
    dominated by one hash, suggesting the samplesheet may have wrong sample indices.

    Args:
        undetermined_enrichment_factors: Hash enrichment factors for undetermined components.
        enrichment_threshold: Minimum hash enrichment factor required to assign a component to a
            sample.
        undetermined_sample_name: Name to use for undetermined components. Defaults to
            "undetermined".
    """
    if (
        np.sum(undetermined_enrichment_factors > enrichment_threshold)
        / len(undetermined_enrichment_factors)
        > 0.05
    ):
        logger.warning(
            f"There are more than 5% of components in {undetermined_sample_name} that have a high hash enrichment factor. "
            "This may indicate that the samplesheet has the wrong sample indices."
        )


__all__ = [
    "SampleCallingResult",
    "sample_calling",
    "create_sample_report",
    "create_final_report",
    "warn_if_undetermined_has_high_enrichment",
]
