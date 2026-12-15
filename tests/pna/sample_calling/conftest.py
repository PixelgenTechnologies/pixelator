"""Shared fixtures for the sample calling tests.

Copyright © 2026 Pixelgen Technologies AB.
"""

import pytest
from click.testing import CliRunner

from pixelator import cli
from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.samplesheet import read_samplesheet
from tests.pna.sample_calling.synthetic_data import (
    ALL_HASHING_ANTIBODIES,
    POOL_NAME,
    write_synthetic_hashed_pxl,
    write_synthetic_samplesheet,
)


@pytest.fixture(name="synthetic_hashed_pxl", scope="module")
def synthetic_hashed_pxl_fixture(tmp_path_factory):
    """Path to a small synthetic hashed pool pxl file."""
    return write_synthetic_hashed_pxl(tmp_path_factory.mktemp("synthetic_pool"))


@pytest.fixture(name="synthetic_samplesheet", scope="module")
def synthetic_samplesheet_fixture(tmp_path_factory):
    """Path to a samplesheet mapping three samples of the synthetic pool."""
    return write_synthetic_samplesheet(tmp_path_factory.mktemp("synthetic_sheet"))


@pytest.fixture(name="synthetic_hashing_mapping")
def synthetic_hashing_mapping_fixture(synthetic_samplesheet):
    """Hashing antibody mapping for the synthetic pool."""
    return HashedAntibodyMapping.from_samplesheet(
        read_samplesheet(
            synthetic_samplesheet,
            pool_name=POOL_NAME,
            undetermined_sample_name=f"{POOL_NAME}_undetermined",
        ),
        all_hashing_antibodies=ALL_HASHING_ANTIBODIES,
    )


@pytest.fixture(name="run_sample_calling")
def run_sample_calling_fixture():
    """Callable that invokes the sample-calling command and returns the click result."""

    def run(pxl, samplesheet, output, *extra_args):
        return CliRunner().invoke(
            cli.main_cli,
            [
                "--cores",
                "1",
                "single-cell-pna",
                "sample-calling",
                str(pxl),
                "--samplesheet",
                str(samplesheet),
                "--output",
                str(output),
                *extra_args,
            ],
        )

    return run


@pytest.fixture(name="samplesheet_with_empty_sample")
def samplesheet_with_empty_sample_fixture(tmp_path, synthetic_samplesheet):
    """Samplesheet of the synthetic pool plus a sample that gets no components."""
    samplesheet = tmp_path / "samplesheet_with_empty_sample.csv"
    # Hash index 9 has no hashing antibodies on the panel, so no components.
    samplesheet.write_text(synthetic_samplesheet.read_text() + f"{POOL_NAME},Empty,9\n")
    return samplesheet
