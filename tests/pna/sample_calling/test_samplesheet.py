"""Tests for reading and validating the sample calling samplesheet.

Copyright © 2026 Pixelgen Technologies AB.
"""

import polars as pl
import pytest

from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping
from pixelator.pna.sample_calling.samplesheet import read_samplesheet


def _write(tmp_path, text: str):
    path = tmp_path / "samplesheet.csv"
    path.write_text(text)
    return path


def _read(path, pool_name: str = "p"):
    return read_samplesheet(
        path, pool_name=pool_name, undetermined_sample_name=f"{pool_name}_undetermined"
    )


def test_read_samplesheet_returns_the_rows_of_the_pool(tmp_path):
    """Only the pool's rows are kept, with string sample names and integer indices."""
    path = _write(
        tmp_path,
        "pool,sample,hash_index,extra\np,A,1,x\np,2,2,y\nother,C,1,z\n",
    )
    rows = _read(path)
    assert rows.to_dicts() == [
        {"sample": "A", "hash_index": 1},
        {"sample": "2", "hash_index": 2},
    ]
    assert rows.schema["sample"] == pl.String


def test_read_samplesheet_reads_numeric_pool_names_as_text(tmp_path):
    """A pool named with digits still matches the pool name from the file name."""
    path = _write(tmp_path, "pool,sample,hash_index\n001,A,1\n")
    assert _read(path, pool_name="001")["sample"].to_list() == ["A"]


@pytest.mark.parametrize(
    ("header", "row", "message"),
    [
        ("pool,sample", "p,A", "missing the 'hash_index' column"),
        ("sample,hash_index", "A,1", "missing the 'pool' column"),
        ("pool,hash_index", "p,1", "missing the 'sample' column"),
    ],
)
def test_read_samplesheet_raises_when_a_column_is_missing(
    tmp_path, header, row, message
):
    """Each of pool, sample and hash_index is required."""
    path = _write(tmp_path, f"{header}\n{row}\n")
    with pytest.raises(ValueError, match=message):
        _read(path)


@pytest.mark.parametrize("hash_index", ["1.0", "one", "0", "-1", ""])
def test_read_samplesheet_raises_when_hash_index_is_not_a_positive_integer(
    tmp_path, hash_index
):
    """Decimals, text, zero, negative numbers and empty cells are rejected."""
    path = _write(tmp_path, f"pool,sample,hash_index\np,A,{hash_index}\np,B,2\n")
    with pytest.raises(ValueError, match="positive whole number"):
        _read(path)


def test_read_samplesheet_raises_when_pool_has_no_matching_rows(tmp_path):
    """A pool absent from the sheet fails clearly."""
    path = _write(tmp_path, "pool,sample,hash_index\nother_pool,A,1\n")
    with pytest.raises(
        ValueError, match="No matching entries found in samplesheet for pool"
    ):
        _read(path, pool_name="wanted_pool")


@pytest.mark.parametrize("reserved", ["undetermined", "p_undetermined"])
def test_read_samplesheet_raises_on_reserved_sample_names(tmp_path, reserved):
    """Names reserved for undetermined components are rejected."""
    path = _write(tmp_path, f"pool,sample,hash_index\np,{reserved},1\np,B,2\n")
    with pytest.raises(ValueError, match="not allowed in the samplesheet"):
        _read(path)


@pytest.mark.parametrize("sample", ["../escape", "nested/name", ".hidden"])
def test_read_samplesheet_raises_on_sample_names_that_are_not_file_names(
    tmp_path, sample
):
    """A sample name must be usable as the start of an output file name."""
    path = _write(tmp_path, f"pool,sample,hash_index\np,{sample},1\n")
    with pytest.raises(ValueError, match="samplesheet sample name"):
        _read(path)


def test_read_samplesheet_merges_repeated_rows_of_a_resequenced_sample(tmp_path):
    """Rows that only differ in other columns, such as a file path, count once."""
    path = _write(
        tmp_path,
        "pool,sample,hash_index,path\n"
        "p,A,1,run1.fastq.gz\np,A,1,run2.fastq.gz\np,B,2,run1.fastq.gz\n",
    )
    assert _read(path).rows() == [("A", 1), ("B", 2)]


def test_read_samplesheet_raises_on_sample_with_two_hash_indices(tmp_path):
    """A sample listed with different hash indices is rejected instead of silently overwritten."""
    path = _write(tmp_path, "pool,sample,hash_index\np,A,1\np,A,2\n")
    with pytest.raises(ValueError, match="repeats the sample value"):
        _read(path)


def test_read_samplesheet_raises_on_hash_index_shared_by_two_samples(tmp_path):
    """Two samples of a pool cannot share a hash_index."""
    path = _write(tmp_path, "pool,sample,hash_index\np,A,1\np,B,1\n")
    with pytest.raises(ValueError, match="repeats the hash_index value"):
        _read(path)


def test_read_samplesheet_allows_the_same_values_in_other_pools(tmp_path):
    """Sample names and indices only need to be unique within one pool."""
    path = _write(tmp_path, "pool,sample,hash_index\np,A,1\nq,A,1\n")
    assert _read(path)["sample"].to_list() == ["A"]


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
