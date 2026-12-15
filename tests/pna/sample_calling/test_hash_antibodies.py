"""Tests for the hashing antibody mapping of sample calling.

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
    assert mapping.antibodies_by_sample == {
        "PBMC": ("B2M-1", "CD29-1"),
        "Raji": ("B2M-2", "CD29-2"),
    }
    assert mapping.samples == ["PBMC", "Raji"]
    assert mapping.hashing_antibodies == all_hashing
    assert mapping.unmapped_hashing_antibodies == {"B2M-3", "CD29-3"}


def test_from_samplesheet_matches_whole_index():
    """An index is matched whole, and base names may contain dashes."""
    rows = pl.DataFrame({"sample": ["A", "B"], "hash_index": [1, 2]})
    mapping = HashedAntibodyMapping.from_samplesheet(
        rows, all_hashing_antibodies={"X-1", "X-11", "PD-L1-2", "Y-3"}
    )
    assert mapping.antibodies_by_sample == {"A": ("X-1",), "B": ("PD-L1-2",)}
    assert mapping.unmapped_hashing_antibodies == {"X-11", "Y-3"}


def test_from_samplesheet_keeps_sample_without_antibodies():
    """A sample whose hash index has no antibody on the panel is still a sample."""
    rows = pl.DataFrame({"sample": ["A", "B"], "hash_index": [1, 5]})
    mapping = HashedAntibodyMapping.from_samplesheet(
        rows, all_hashing_antibodies=["X-1", "X-2"]
    )
    assert mapping.antibodies_by_sample == {"A": ("X-1",), "B": ()}
    assert mapping.samples == ["A", "B"]


def test_from_samplesheet_requires_hashing_antibodies():
    """A panel without hashing antibodies cannot be used for sample calling."""
    rows = pl.DataFrame({"sample": ["A"], "hash_index": [1]})
    with pytest.raises(ValueError, match="requires hashing markers on the panel"):
        HashedAntibodyMapping.from_samplesheet(rows, all_hashing_antibodies=set())


def test_to_marker_table_assigns_unmapped_to_undetermined():
    """Every hashing antibody gets one row, unmapped ones go to the undetermined sample."""
    mapping = HashedAntibodyMapping(
        {"A": ["H-1"]}, all_hashing_antibodies=["H-1", "H-2"]
    )
    assert mapping.to_marker_table("und").equals(
        pl.DataFrame({"marker": ["H-1", "H-2"], "sample": ["A", "und"]})
    )


def test_hashed_antibody_mapping_raises_when_antibody_in_multiple_samples():
    """The same antibody cannot be assigned to two samples."""
    with pytest.raises(
        ValueError, match="Antibody hash 'h1' is assigned to multiple samples"
    ):
        HashedAntibodyMapping(
            mapping={"A": ["h1"], "B": ["h1"]},
            all_hashing_antibodies=["h1"],
        )


def test_hashed_antibody_mapping_raises_when_antibody_is_not_a_hashing_antibody():
    """A mapped antibody must be one of the hashing antibodies of the panel."""
    with pytest.raises(ValueError, match=r"\['h2'\] are mapped to a sample"):
        HashedAntibodyMapping(
            mapping={"A": ["h1", "h2"]},
            all_hashing_antibodies=["h1"],
        )


def test_hashed_antibody_mapping_is_immutable():
    """The mapping cannot be changed after the checks of the constructor."""
    mapping = HashedAntibodyMapping({"A": ["h1"]}, all_hashing_antibodies=["h1"])
    with pytest.raises(TypeError):
        mapping.antibodies_by_sample["B"] = ("h1",)  # type: ignore[index]
