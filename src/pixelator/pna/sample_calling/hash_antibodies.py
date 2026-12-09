"""Hash antibody mapping for sample calling.

Copyright © 2025 Pixelgen Technologies AB.
"""

from collections import defaultdict

import polars as pl
from polars.datatypes import IntegerType


def _verify_no_antibody_in_multiple_samples(mapping: dict[str, list[str]]) -> None:
    """Raise ValueError if any antibody is assigned to more than one sample.

    Args:
        mapping: Sample name -> list of hashed antibody names for that sample.
    """
    antibody_to_samples: dict[str, list[str]] = defaultdict(list)
    for sample, antibodies in mapping.items():
        for ab in antibodies:
            antibody_to_samples[ab].append(sample)
    for ab, samples in antibody_to_samples.items():
        if len(samples) > 1:
            raise ValueError(
                f"Antibody hash '{ab}' is assigned to multiple samples: {samples}. "
                "Please ensure each antibody hash is unique to a sample."
            )


class HashedAntibodyMapping(dict[str, list[str]]):
    """Mapping of samples to hashing antibodies.

    Also stores information about all hashing antibodies, including those that are not mapped to any
    sample.
    """

    def __init__(
        self,
        mapping: dict[str, list[str]],
        *,
        all_hashing_antibodies: list[str] | set[str],
    ):
        """Initialize the HashedAntibodyMapping.

        Args:
            mapping: Sample name -> list of hashed antibody names for that sample.
            all_hashing_antibodies: Full list of all hashing antibodies (e.g. from panel). Required.

        Raises:
            ValueError: If any antibody is assigned to more than one sample.
        """
        _verify_no_antibody_in_multiple_samples(mapping)
        self._hashing_antibodies = set(all_hashing_antibodies)
        super().__init__(mapping)

    @classmethod
    def from_samplesheet(
        cls,
        samplesheet: pl.DataFrame,
        all_hashing_antibodies: list[str] | set[str],
    ) -> "HashedAntibodyMapping":
        """Create a HashedAntibodyMapping from validated samplesheet rows.

        Each sample gets the hashing antibodies whose name ends in ``-<hash_index>``.

        Args:
            samplesheet: The rows of one pool, with the columns ``sample`` and
                ``hash_index``, as returned by ``read_samplesheet``.
            all_hashing_antibodies: Full list/set of hashing antibodies (e.g. from panel).
        """
        hash_antibodies = set(all_hashing_antibodies)
        mapping = {
            str(row["sample"]): sorted(
                ab for ab in hash_antibodies if ab.endswith(f"-{row['hash_index']}")
            )
            for row in samplesheet.select("sample", "hash_index").iter_rows(named=True)
        }
        return cls(mapping, all_hashing_antibodies=sorted(hash_antibodies))

    @property
    def hashing_antibodies(self) -> set[str]:
        """All hashing antibodies (regardless of whether they are mapped to a sample)."""
        return self._hashing_antibodies

    @property
    def unmapped_hashing_antibodies(self) -> set[str]:
        """Hashing antibodies that are not mapped to any sample."""
        mapped = {ab for ab_list in self.values() for ab in ab_list}
        return self._hashing_antibodies - mapped

    def to_marker_table(self, undetermined_sample_name: str) -> pl.DataFrame:
        """Return one ``(marker, sample)`` row per hashing antibody.

        Hashing antibodies that are not mapped to a sample get
        ``undetermined_sample_name``, so their counts compete as one more sample.

        Args:
            undetermined_sample_name: Sample name for the unmapped antibodies.
        """
        rows = [(ab, sample) for sample, abs_ in self.items() for ab in abs_]
        rows += [
            (ab, undetermined_sample_name)
            for ab in sorted(self.unmapped_hashing_antibodies)
        ]
        return pl.DataFrame(
            rows, schema={"marker": pl.String, "sample": pl.String}, orient="row"
        )
