"""Tests for the mapping of samples to hashing antibodies.

Copyright © 2026 Pixelgen Technologies AB.
"""

import polars as pl
import pytest

from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping


def test_from_samplesheet_maps_hash_index_suffixes():
    """Each sample gets the hashing antibodies ending in its hash index."""
    rows = pl.DataFrame({"sample": ["PBMC", "Raji"], "hash_index": [1, 2]})
    all_hashing = {"B2M-1", "B2M-2", "B2M-3", "CD29-1", "CD29-2", "CD29-3"}
    mapping = HashedAntibodyMapping.from_samplesheet(
        rows, all_hashing_antibodies=all_hashing
    )
    assert mapping == {"PBMC": ["B2M-1", "CD29-1"], "Raji": ["B2M-2", "CD29-2"]}
    assert mapping.hashing_antibodies == all_hashing
    assert mapping.unmapped_hashing_antibodies == {"B2M-3", "CD29-3"}


def test_hashed_antibody_mapping_raises_when_antibody_in_multiple_samples():
    """The same antibody cannot be assigned to two samples."""
    with pytest.raises(
        ValueError, match="Antibody hash 'h1' is assigned to multiple samples"
    ):
        HashedAntibodyMapping(
            mapping={"A": ["h1"], "B": ["h1"]},
            all_hashing_antibodies=["h1"],
        )
