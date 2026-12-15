"""Console script for sample calling in antibody-hashed datasets.

Copyright © 2025 Pixelgen Technologies AB.
"""

import logging
from pathlib import Path

import click
import polars as pl

from pixelator.common.duckdb_utils import duckdb_memory_limit
from pixelator.common.utils import (
    create_output_stage_dir,
    get_sample_name,
    log_step_start,
    sanity_check_inputs,
    timer,
    write_parameters_file,
)
from pixelator.pna import read
from pixelator.pna.cli.common import memory_option, output_option
from pixelator.pna.config.panel import PNAAntibodyPanel
from pixelator.pna.pixeldataset import NullPxlFileError, PNAPixelDataset
from pixelator.pna.pixeldataset.io import PxlFile, write_null_pxl
from pixelator.pna.sample_calling import (
    create_final_report,
    create_null_final_report,
    create_null_sample_report,
    create_sample_reports,
    sample_calling,
    warn_if_undetermined_has_high_enrichment,
)
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.report import (
    SampleCallingSampleReport,
    SampleCallingTotalReport,
)
from pixelator.pna.sample_calling.samplesheet import read_samplesheet

logger = logging.getLogger(__name__)


@click.command(
    "sample-calling",
    short_help=("Map components to samples in antibody-hashed datasets."),
    options_metavar="<options>",
)
@click.argument(
    "input_pxl_file",
    required=True,
    type=click.Path(exists=True),
    metavar="INPUT_PXL_FILE",
)
@click.option(
    "--samplesheet",
    required=True,
    type=click.Path(),
    help="Path to a samplesheet file with a hash_index column.",
)
@click.option(
    "--remove-incompatible",
    is_flag=True,
    default=False,
    help=(
        "Remove hashing UMIs that belong to another sample than their component's "
        "called sample, and the nodes this leaves outside the largest connected "
        "piece of the component."
    ),
)
@click.option(
    "--save-undetermined",
    is_flag=True,
    default=False,
    help=(
        "Save components that could not be confidently assigned to any sample. "
        "They are included in the reports either way."
    ),
)
@click.option(
    "--enrichment-threshold",
    required=False,
    type=float,
    default=10.0,
    help="Hash enrichment threshold for sample calling. "
    "Components with a hash enrichment factor below this threshold will be considered undetermined. "
    "Hash enrichment is calculated as the ratio between highest hash count and the second highest hash count. "
    "Default is 10.0.",
)
@output_option
@memory_option
@click.pass_context
@timer
def sample_calling_cli(
    ctx,
    input_pxl_file: str,
    samplesheet: str,
    remove_incompatible: bool,
    save_undetermined: bool,
    enrichment_threshold: float,
    output,
    memory: int | None,
):
    """Map components to samples in sample-hashed datasets."""
    log_step_start(
        "sample-calling",
        input_files=input_pxl_file,
        samplesheet=samplesheet,
        output=output,
        remove_incompatible=remove_incompatible,
        save_undetermined=save_undetermined,
        enrichment_threshold=enrichment_threshold,
        memory=memory,
    )
    # some basic sanity check on the input files
    sanity_check_inputs(input_files=input_pxl_file, allowed_extensions=("pxl",))

    sample_calling_output = create_output_stage_dir(output, "sample_calling")

    pool_name = get_sample_name(input_pxl_file)
    undetermined_sample_name = f"{pool_name}_undetermined"

    # Every DuckDB connection of the step, including those that read the input,
    # is capped by --memory.
    with duckdb_memory_limit(memory):
        pool_metadata = PxlFile(Path(input_pxl_file)).metadata()
        samplesheet_df = read_samplesheet(
            samplesheet,
            pool_name=pool_name,
            undetermined_sample_name=undetermined_sample_name,
        )
        try:
            input_pxl_dataset = read(Path(input_pxl_file))
        except NullPxlFileError as exc:
            logger.warning("%s", exc)
            sample_reports, total_report = _write_null_pool(
                samplesheet_df["sample"].to_list(),
                exc.reason,
                sample_calling_output,
                pool_metadata,
            )
        else:
            sample_reports, total_report = _call_pool(
                input_pxl_dataset,
                samplesheet_df,
                sample_calling_output=sample_calling_output,
                undetermined_sample_name=undetermined_sample_name,
                remove_incompatible=remove_incompatible,
                save_undetermined=save_undetermined,
                enrichment_threshold=enrichment_threshold,
                pool_metadata=pool_metadata,
            )

    for report in sample_reports:
        _write_sample_outputs(ctx, sample_calling_output, report)
    total_report.write_json_file(
        sample_calling_output / f"{pool_name}.sample_calling.report.json", indent=4
    )


def _write_null_pool(
    sample_names: list[str],
    null_reason: str,
    sample_calling_output: Path,
    pool_metadata: dict,
) -> tuple[list[SampleCallingSampleReport], SampleCallingTotalReport]:
    """Write a null pxl for each of the given samples of this pool.

    Samples that the samplesheet names are kept so they show up downstream.
    Panel metadata from the pool file is copied onto each null file.

    Returns:
        The report of each sample and the total report of the pool.
    """
    for sample_name in sample_names:
        write_null_pxl(
            sample_calling_output / f"{sample_name}.dehashed.pxl",
            sample_name=sample_name,
            reason=null_reason,
            source_metadata=pool_metadata,
        )
    sample_reports = [
        create_null_sample_report(sample_name, null_reason)
        for sample_name in sample_names
    ]
    return sample_reports, create_null_final_report(null_reason)


def _call_pool(
    input_pxl_dataset: PNAPixelDataset,
    samplesheet_df: pl.DataFrame,
    *,
    sample_calling_output: Path,
    undetermined_sample_name: str,
    remove_incompatible: bool,
    save_undetermined: bool,
    enrichment_threshold: float,
    pool_metadata: dict,
) -> tuple[list[SampleCallingSampleReport], SampleCallingTotalReport]:
    """Call the samples of a pool and write one pxl file for each of them.

    Returns:
        The report of each sample, sorted by sample name, and the total report of
        the pool. The undetermined sample is reported whether or not its file is
        saved.
    """
    panel_info = PNAAntibodyPanel.from_pxl_dataset(input_pxl_dataset)
    hashed_antibodies = HashedAntibodyMapping.from_samplesheet(
        samplesheet_df, all_hashing_antibodies=panel_info.hashing_marker_ids
    )
    result = sample_calling(
        input_pxl=input_pxl_dataset,
        hashing_antibody_mapping=hashed_antibodies,
        output_folder=sample_calling_output,
        remove_incompatible=remove_incompatible,
        enrichment_threshold=enrichment_threshold,
        undetermined_sample_name=undetermined_sample_name,
        save_undetermined=save_undetermined,
        pool_metadata=pool_metadata,
    )
    warn_if_undetermined_has_high_enrichment(
        result.components, enrichment_threshold, undetermined_sample_name
    )
    sample_reports = list(
        create_sample_reports(result.components, result.null_reasons).values()
    )
    total_report = create_final_report(
        components=result.components,
        input_reads=result.input_reads,
        undetermined_sample_name=undetermined_sample_name,
    )
    return sample_reports, total_report


def _write_sample_outputs(
    ctx,
    sample_calling_output: Path,
    report: SampleCallingSampleReport,
) -> None:
    """Write the parameters file and the report of one sample."""
    write_parameters_file(
        ctx,
        sample_calling_output / f"{report.sample_id}.meta.json",
        command_path="pixelator single-cell-pna sample-calling",
    )
    report.write_json_file(
        sample_calling_output / f"{report.sample_id}.report.json", indent=4
    )
