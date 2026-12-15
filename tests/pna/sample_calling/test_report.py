"""Tests for the reports of the sample calling module.

Copyright © 2026 Pixelgen Technologies AB.
"""

import logging

import polars as pl
import pytest

from pixelator.pna.sample_calling import (
    create_final_report,
    create_null_final_report,
    create_null_sample_report,
    create_sample_report,
    create_sample_reports,
    warn_if_undetermined_has_high_enrichment,
)


def _components(rows: list[tuple[str, str, float, int]]) -> pl.DataFrame:
    """Components of a sample calling result: (component, sample, enrichment, reads)."""
    return pl.DataFrame(
        rows,
        schema=["component", "sample", "hash_enrichment_factor", "output_reads"],
        orient="row",
    ).with_columns(
        input_reads=pl.col("output_reads") + 1,
        removed_incompatible_hashes=pl.lit(2),
    )


def test_create_final_report_works_when_no_undetermined_sample():
    """When ``undetermined`` is not a sample, the success rate is 100% and all reads count as output."""
    components = _components(
        [
            ("c1", "PBMC", 10.0, 30),
            ("c2", "PBMC", 9.5, 20),
            ("c3", "Raji", 8.0, 15),
        ]
    )
    report = create_final_report(components, input_reads=30 + 20 + 15)

    assert report.sample_id == "all"
    assert report.product_id == "single-cell-pna"
    assert report.report_type == "sample_calling_total"
    assert report.number_of_components == 3
    assert report.percentage_of_components_successfully_called == 1.0
    assert report.hash_enrichment_factors_per_sample == {
        "PBMC": [10.0, 9.5],
        "Raji": [8.0],
    }
    assert report.input_reads == 30 + 20 + 15
    assert report.output_reads == 30 + 20 + 15


def test_create_final_report_percentage_excludes_undetermined_components():
    """Success rate is 1 minus the fraction of undetermined components.

    Reads in the undetermined sample must not count toward output_reads.
    """
    components = _components(
        [
            ("a", "PBMC", 10.0, 10),
            ("b", "PBMC", 10.0, 20),
            ("c", "PBMC", 10.0, 30),
            ("d", "undetermined", 1.2, 100),
        ]
    )
    report = create_final_report(components, input_reads=10 + 20 + 30 + 100)

    assert report.number_of_components == 4
    assert report.percentage_of_components_successfully_called == pytest.approx(0.75)
    assert report.hash_enrichment_factors_per_sample["PBMC"] == [10.0, 10.0, 10.0]
    assert report.hash_enrichment_factors_per_sample["undetermined"] == [1.2]
    assert report.input_reads == 10 + 20 + 30 + 100
    assert report.output_reads == 10 + 20 + 30


def test_create_final_report_zero_success_when_all_components_undetermined():
    """When every component is undetermined, the success rate and output reads are 0."""
    components = _components(
        [("x", "undetermined", 1.1, 500), ("y", "undetermined", 1.2, 700)]
    )
    report = create_final_report(components, input_reads=1200)

    assert report.number_of_components == 2
    assert report.percentage_of_components_successfully_called == 0.0
    assert report.hash_enrichment_factors_per_sample["undetermined"] == [1.1, 1.2]
    assert report.input_reads == 1200
    # Every read ended up in undetermined, so none count as output.
    assert report.output_reads == 0


def test_create_final_report_raises_without_components():
    """An empty result points at the samplesheet."""
    with pytest.raises(ValueError, match="no components"):
        create_final_report(_components([]), input_reads=0)


def test_create_sample_report_sums_the_sample_components():
    """A sample report counts and sums only that sample's components."""
    components = _components(
        [("a", "PBMC", 10.0, 10), ("b", "PBMC", 12.0, 20), ("c", "Raji", 11.0, 5)]
    )
    report = create_sample_report(components, "PBMC")
    assert report.sample_id == "PBMC"
    assert report.number_of_components == 2
    assert report.number_of_incompatible_hashes_removed == 4
    assert report.input_reads == 32
    assert report.output_reads == 30


def test_create_null_sample_report_is_failed_with_no_counts():
    """A null sample report carries its reason and zero counts."""
    report = create_null_sample_report("S", "why")
    assert report.sample_id == "S"
    assert report.status == "failed"
    assert report.null_reason == "why"
    assert report.number_of_components == 0
    assert report.number_of_incompatible_hashes_removed == 0
    assert report.input_reads == 0
    assert report.output_reads == 0


def test_create_null_final_report_is_failed_for_the_whole_pool():
    """A null final report is failed, covers all samples and carries its reason."""
    report = create_null_final_report("why")
    assert report.sample_id == "all"
    assert report.status == "failed"
    assert report.null_reason == "why"
    assert report.number_of_components == 0
    assert report.hash_enrichment_factors_per_sample == {}


def test_create_sample_reports_covers_components_and_null_samples_sorted():
    """Every sample with components or a null file gets a report, sorted by name."""
    components = _components([("a", "Raji", 10.0, 10), ("b", "undetermined", 1.2, 5)])
    reports = create_sample_reports(components, {"PBMC": "why"})

    assert list(reports) == ["PBMC", "Raji", "undetermined"]
    assert reports["PBMC"].status == "failed"
    assert reports["PBMC"].null_reason == "why"
    assert reports["Raji"].number_of_components == 1
    assert reports["undetermined"].status == "passed"
    assert reports["undetermined"].number_of_components == 1


def test_create_final_report_sorts_the_enrichment_factors_by_component():
    """The factors of a sample follow the component order, whatever the row order."""
    components = _components([("c2", "PBMC", 9.5, 20), ("c1", "PBMC", 10.0, 30)])
    report = create_final_report(components, input_reads=50)
    assert report.hash_enrichment_factors_per_sample["PBMC"] == [10.0, 9.5]


def _undetermined(factors: list[float]) -> pl.DataFrame:
    """Components that are all undetermined, with the given enrichment factors."""
    return _components(
        [(f"c{i}", "undetermined", factor, 1) for i, factor in enumerate(factors)]
    )


@pytest.mark.parametrize(
    ("factors", "expected_warnings"),
    [
        # More than 5% strictly above the threshold warns.
        ([10.5] * 6 + [1.5] * 94, 1),
        # The check uses ``> 0.05``, so exactly 5% above the threshold must not warn.
        ([10.5] * 5 + [1.5] * 95, 0),
        # Values equal to the threshold are not high enrichment (strict ``>``).
        ([10.0] * 50, 0),
        ([1.5, 2.5, 5.0], 0),
        # One component above the threshold is 100% of the undetermined set.
        ([10.5], 1),
    ],
    ids=[
        "above_5pct",
        "exactly_5pct",
        "at_threshold",
        "below_threshold",
        "single_high",
    ],
)
def test_warn_if_undetermined_has_high_enrichment_warns_above_five_percent(
    caplog, factors, expected_warnings
):
    """A warning about the samplesheet is logged when over 5% of undetermined components are enriched."""
    with caplog.at_level(logging.WARNING, logger="pixelator.pna.sample_calling"):
        warn_if_undetermined_has_high_enrichment(
            _undetermined(factors), enrichment_threshold=10.0
        )
    assert len(caplog.records) == expected_warnings
    if expected_warnings:
        assert caplog.records[0].levelname == "WARNING"
        assert "samplesheet" in caplog.text


def test_warn_if_undetermined_has_high_enrichment_no_log_without_undetermined(caplog):
    """A table with no undetermined rows logs nothing, whatever the other samples hold.

    Args:
        caplog: Caplog.
    """
    with caplog.at_level(logging.WARNING, logger="pixelator.pna.sample_calling"):
        warn_if_undetermined_has_high_enrichment(
            _components([("a", "PBMC", 50.0, 10)]),
            enrichment_threshold=10.0,
        )
    assert caplog.records == []
