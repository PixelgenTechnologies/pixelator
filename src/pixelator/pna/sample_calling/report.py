"""Plugin for sample-calling report format.

Copyright © 2025 Pixelgen Technologies AB.
"""

import logging
from typing import cast

import polars as pl

from pixelator.pna.report.models.base import SampleReport

logger = logging.getLogger(__name__)


class SampleCallingSampleReport(SampleReport):
    """Model for report data returned by the single-cell sample-calling stage."""

    report_type: str = "sample_calling"
    number_of_components: int
    number_of_incompatible_hashes_removed: int
    input_reads: int
    output_reads: int


class SampleCallingTotalReport(SampleReport):
    """Model for report data for all samples returned by the single-cell sample-calling stage."""

    report_type: str = "sample_calling_total"
    number_of_components: int
    percentage_of_components_successfully_called: float
    hash_enrichment_factors_per_sample: dict[str, list[float]]
    input_reads: int
    output_reads: int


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


def create_null_sample_report(
    sample_name: str, null_reason: str
) -> SampleCallingSampleReport:
    """Create the report of a sample that got a null pxl file.

    Args:
        sample_name: The sample the null file stands in for.
        null_reason: Why the sample has no components.

    Returns:
        A failed report with no components and no reads.
    """
    return SampleCallingSampleReport(
        sample_id=sample_name,
        product_id="single-cell-pna",
        number_of_components=0,
        number_of_incompatible_hashes_removed=0,
        input_reads=0,
        output_reads=0,
        status="failed",
        null_reason=null_reason,
    )


def create_sample_reports(
    components: pl.DataFrame, null_reasons: dict[str, str]
) -> dict[str, SampleCallingSampleReport]:
    """Create the report of every sample, sorted by sample name.

    A sample gets a report when it has components (undetermined included,
    whether or not its file was saved) or a null pxl file.

    Args:
        components: One row per component left after sample calling.
        null_reasons: Why each sample with a null pxl file has no components.

    Returns:
        The report of each sample, keyed by sample name.
    """
    samples = sorted({*components["sample"], *null_reasons})
    return {
        sample: create_null_sample_report(sample, null_reasons[sample])
        if sample in null_reasons
        else create_sample_report(components, sample)
        for sample in samples
    }


def create_null_final_report(null_reason: str) -> SampleCallingTotalReport:
    """Create the final report of a pool whose input pxl file is null.

    Args:
        null_reason: Why the pool has no components.

    Returns:
        A failed report with no components and no reads.
    """
    return SampleCallingTotalReport(
        sample_id="all",
        product_id="single-cell-pna",
        number_of_components=0,
        percentage_of_components_successfully_called=0.0,
        hash_enrichment_factors_per_sample={},
        input_reads=0,
        output_reads=0,
        status="failed",
        null_reason=null_reason,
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
    components: pl.DataFrame,
    enrichment_threshold: float,
    undetermined_sample_name: str = "undetermined",
) -> None:
    """Warn if the undetermined sample has a high hash enrichment factor.

    A high enrichment factor in undetermined components means they are clearly
    dominated by one hash, suggesting the samplesheet may have wrong sample indices.

    Args:
        components: One row per component left after sample calling, with
            ``sample`` and ``hash_enrichment_factor``.
        enrichment_threshold: Minimum hash enrichment factor required to assign a component to a
            sample.
        undetermined_sample_name: Name to use for undetermined components. Defaults to
            "undetermined".
    """
    factors = components.filter(pl.col("sample") == undetermined_sample_name)[
        "hash_enrichment_factor"
    ]
    if factors.is_empty():
        return
    high_fraction = cast(float, (factors > enrichment_threshold).mean())
    if high_fraction > 0.05:
        logger.warning(
            f"There are more than 5% of components in {undetermined_sample_name} that have a high hash enrichment factor. "
            "This may indicate that the samplesheet has the wrong sample indices."
        )
