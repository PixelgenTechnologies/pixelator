"""Reading and validation of the sample calling samplesheet.

Copyright © 2026 Pixelgen Technologies AB.
"""

from pathlib import Path

import polars as pl

from pixelator.common.utils import validate_output_name


def read_samplesheet(
    path: Path | str, *, pool_name: str, undetermined_sample_name: str
) -> pl.DataFrame:
    """Read the samplesheet and return the validated rows of one pool.

    Every check on the samplesheet happens here, so a bad samplesheet fails
    before anything is written, whether or not the input pxl file is null.

    Args:
        path: Path to a CSV file with the columns ``pool``, ``sample`` and
            ``hash_index``.
        pool_name: The pool to keep rows for.
        undetermined_sample_name: Name used for components that are not called.
            It cannot be used as a sample name.

    Returns:
        The distinct ``(sample, hash_index)`` rows of ``pool_name``, with the
        columns ``sample`` (string) and ``hash_index`` (positive integer). A
        sample that appears on several rows with the same ``hash_index``, as
        when it is resequenced, is returned once.

    Raises:
        ValueError: If a column is missing, a ``hash_index`` is not a positive
            integer, a sample name cannot be used as an output file name or is
            reserved, the pool has no rows, a sample has more than one
            ``hash_index``, or a ``hash_index`` belongs to more than one sample.
    """
    samplesheet = pl.read_csv(
        path, schema_overrides={"pool": pl.String, "sample": pl.String}
    )
    _check_columns(samplesheet)
    _check_hash_index(samplesheet["hash_index"])
    _check_sample_names(samplesheet["sample"].to_list(), undetermined_sample_name)

    # Resequenced samples repeat their row with another file path, so rows are
    # compared on the columns that matter here.
    pool_rows = (
        samplesheet.filter(pl.col("pool") == pool_name)
        .select("sample", "hash_index")
        .unique(maintain_order=True)
    )
    if pool_rows.is_empty():
        raise ValueError(
            f"No matching entries found in samplesheet for pool '{pool_name}'. "
            "Please make sure that the pool column in the samplesheet matches the pool name "
            "derived from the input file."
        )
    for column in ("sample", "hash_index"):
        repeated = pool_rows.filter(pl.col(column).is_duplicated())[column]
        if not repeated.is_empty():
            raise ValueError(
                f"The samplesheet repeats the {column} value(s) "
                f"{sorted(set(repeated.to_list()))} in pool '{pool_name}' with "
                f"different values in the other column. Each sample in a pool needs "
                f"a single hash_index, and each hash_index a single sample."
            )
    return pool_rows


def _check_columns(samplesheet: pl.DataFrame) -> None:
    if "hash_index" not in samplesheet.columns:
        raise ValueError(
            "The samplesheet is missing the 'hash_index' column. "
            "Add a column with that exact name and put one number per row (1, 2, 3, ...) "
            "so each row matches the numeric suffix on hashing antibody names in your panel "
            "(for example names ending in -1, -2)."
        )
    if "pool" not in samplesheet.columns:
        raise ValueError(
            "The samplesheet is missing the 'pool' column. "
            "Add a column named exactly 'pool' and fill it with the pool identifier for each row; "
            "those values must include the pool name used for your run (the same pool you pass "
            "or that is inferred from the input file)."
        )
    if "sample" not in samplesheet.columns:
        raise ValueError(
            "The samplesheet is missing the 'sample' column. "
            "Add a column named exactly 'sample' and put the sample name for each row there."
        )


def _check_hash_index(hash_index: pl.Series) -> None:
    if not (
        hash_index.dtype.is_integer()
        and hash_index.null_count() == 0
        and bool((hash_index > 0).all())
    ):
        raise ValueError(
            "The 'hash_index' column must hold a positive whole number (1, 2, 3, etc, "
            "not decimals, text or empty cells) on every row. Fix your spreadsheet or CSV "
            "so values are plain integers (no decimal points)."
        )


def _check_sample_names(sample_names: list, undetermined_sample_name: str) -> None:
    for sample_name in sample_names:
        validate_output_name(sample_name, kind="samplesheet sample name")
    for reserved in ("undetermined", undetermined_sample_name):
        if reserved in sample_names:
            raise ValueError(
                f"The sample '{reserved}' is not allowed in the samplesheet as it "
                "is reserved for undetermined components. Please edit your "
                "samplesheet to use a different sample name."
            )
