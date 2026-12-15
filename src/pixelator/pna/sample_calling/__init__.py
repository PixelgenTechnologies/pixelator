"""Plugin for mapping components to samples in sample-hashed datasets.

Copyright © 2025 Pixelgen Technologies AB.
"""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from pixelator.common.duckdb_utils import (
    duckdb_memory_limit,
    resolve_duckdb_temp_dir,
)
from pixelator.common.utils import validate_output_name
from pixelator.pna.config.panel import PNAAntibodyPanel
from pixelator.pna.pixeldataset import PNAPixelDataset
from pixelator.pna.pixeldataset.io import write_null_pxl
from pixelator.pna.sample_calling.calling import call_samples
from pixelator.pna.sample_calling.components import (
    build_components,
    count_input_reads,
    count_original_hashes,
)
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.output import (
    write_sample_edgelists,
    write_sample_pxl,
)
from pixelator.pna.sample_calling.pruning import prune_components
from pixelator.pna.sample_calling.report import (
    create_final_report,
    create_null_final_report,
    create_null_sample_report,
    create_sample_report,
    create_sample_reports,
    warn_if_undetermined_has_high_enrichment,
)
from pixelator.pna.utils.batching import DEFAULT_BATCH_EDGES

logger = logging.getLogger(__name__)


@dataclass
class SampleCallingResult:
    """The output of ``sample_calling``.

    Attributes:
        output_files: The pxl file written for each sample. A sample of the
            samplesheet that has no components gets a null pxl file.
        components: One row per component left after sample calling, written
            or not (see ``build_components``).
        input_reads: The reads of all components of the input.
        null_reasons: Why each sample with a null pxl file has no components.
    """

    output_files: dict[str, Path]
    components: pl.DataFrame
    input_reads: int
    null_reasons: dict[str, str]


def sample_calling(
    input_pxl: PNAPixelDataset,
    hashing_antibody_mapping: HashedAntibodyMapping,
    output_folder: Path,
    enrichment_threshold: float = 10.0,
    remove_incompatible: bool = True,
    undetermined_sample_name: str = "undetermined",
    memory_limit: int | None = None,
    batch_edges: int = DEFAULT_BATCH_EDGES,
    save_undetermined: bool = True,
    pool_metadata: dict | None = None,
) -> SampleCallingResult:
    """Split components of a pixel dataset by their sample.

    Splits components of a pixel dataset by their sample and writes out
    separate pxl files for each sample. Samples are called with
    ``call_samples``. With ``remove_incompatible``, hashing UMIs of another
    sample and the pieces of a component they leave disconnected are removed
    (see ``pruning``). With ``save_undetermined``, a file is also written for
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
        memory_limit: Soft memory limit in bytes for every DuckDB connection the
            function opens, those that read the input and those that write the
            output files. No limit when ``None``.
        batch_edges: Number of edges a batch of components is filled to when
            searching for connected components.
        save_undetermined: Whether to save a file for undetermined components.
            They are part of the result either way.
        pool_metadata: The metadata of the input pxl file, which is copied onto the
            null pxl file of a sample that has no components.

    Returns:
        The files written and the components left after sample calling. Every
        sample of the samplesheet has a file, null or not.

    Raises:
        ValueError: If a sample name or ``undetermined_sample_name`` is not a
            plain file name (see ``validate_output_name``).
    """
    for name in [*hashing_antibody_mapping.samples, undetermined_sample_name]:
        validate_output_name(name)

    # The pool's edges go through this directory, so it lives where DuckDB spills.
    spill_dir = resolve_duckdb_temp_dir()
    spill_dir.mkdir(parents=True, exist_ok=True)
    with (
        duckdb_memory_limit(memory_limit),
        tempfile.TemporaryDirectory(
            prefix="sample_calling_", dir=spill_dir
        ) as work_dir_name,
    ):
        panel = PNAAntibodyPanel.from_pxl_dataset(input_pxl)
        work_dir = Path(work_dir_name)
        # Everything is decided and every edgelist is written with the input
        # session, and the session is closed before any output file is opened.
        with input_pxl.view.open() as session:
            con = session.get_connection()
            calls = call_samples(
                con,
                hashing_antibody_mapping,
                enrichment_threshold,
                undetermined_sample_name,
            )
            removal = prune_components(
                con,
                work_dir,
                undetermined_sample_name,
                batch_edges,
                remove_incompatible,
            )
            components = build_components(con, calls, removal)
            original_hash_counts = count_original_hashes(
                con, calls, hashing_antibody_mapping.hashing_antibodies
            )
            input_reads = count_input_reads(con)
            samples = [
                sample
                for sample in components["sample"].unique(maintain_order=True)
                if save_undetermined or sample != undetermined_sample_name
            ]
            edgelists = write_sample_edgelists(
                con, samples, hashing_antibody_mapping.hashing_antibodies, work_dir
            )

        output_files = {}
        for sample in samples:
            logger.info("Writing sample calling output for sample: %s", sample)
            output_files[sample] = output_folder / f"{sample}.dehashed.pxl"
            write_sample_pxl(
                output_files[sample],
                sample,
                edgelists[sample],
                components,
                original_hash_counts,
                panel,
                hashing_antibody_mapping.hashing_antibodies,
            )

        null_reasons = {}
        for sample in hashing_antibody_mapping.samples:
            if sample in output_files:
                continue
            null_reasons[sample] = (
                f"All edges of the components called for sample '{sample}' were removed."
                if sample in calls["called_sample"]
                else f"No components were called for sample '{sample}'."
            )
            logger.warning("%s Writing a null pxl file.", null_reasons[sample])
            output_files[sample] = output_folder / f"{sample}.dehashed.pxl"
            write_null_pxl(
                output_files[sample],
                sample_name=sample,
                reason=null_reasons[sample],
                source_metadata=pool_metadata,
            )

    return SampleCallingResult(output_files, components, input_reads, null_reasons)


__all__ = [
    "SampleCallingResult",
    "sample_calling",
    "create_sample_report",
    "create_null_sample_report",
    "create_null_final_report",
    "create_sample_reports",
    "create_final_report",
    "warn_if_undetermined_has_high_enrichment",
]
