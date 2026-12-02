"""Model for report data returned by the single-cell analysis stage.

Copyright © 2023 Pixelgen Technologies AB.
"""

from __future__ import annotations

import pydantic

from pixelator.pna.report.models.base import SampleReport


class ProximityReport(pydantic.BaseModel):
    """Model for report data returned by the proximity analysis."""

    pass


class KCoreReport(pydantic.BaseModel):
    """Model for report data returned by the k-core analysis."""

    median_average_k_core: float


class DegreeReport(pydantic.BaseModel):
    """Model for report data returned by the node degree analysis."""

    umi1_degree_distribution: dict[int, int] = pydantic.Field(
        ...,
        description="The number of umi1 nodes per degree, summed over all components.",
    )
    umi2_degree_distribution: dict[int, int] = pydantic.Field(
        ...,
        description="The number of umi2 nodes per degree, summed over all components.",
    )
    median_umi1_mean_degree: float = pydantic.Field(
        ..., description="The median across components of the mean umi1 node degree."
    )
    median_umi2_mean_degree: float = pydantic.Field(
        ..., description="The median across components of the mean umi2 node degree."
    )


class SvdReport(pydantic.BaseModel):
    """Model for report data returned by the k-core analysis."""

    median_variance_explained_3d: float


class AnalysisSampleReport(SampleReport):
    """Model for report data returned by the single-cell analysis stage."""

    report_type: str = "analysis"

    proximity: ProximityReport | None
    k_cores: KCoreReport | None
    node_degrees: DegreeReport | None = None
    svd: SvdReport | None


class DenoiseSampleReport(SampleReport):
    """Model for report data returned by the single-cell denoise stage."""

    report_type: str = "denoise"
    number_of_umis_removed: int | None
    ratio_of_umis_removed: float | None
    input_reads: int
    output_reads: int
