"""Hash antibody mapping for sample calling.

Copyright © 2025 Pixelgen Technologies AB.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from types import MappingProxyType

import polars as pl

from pixelator.pna.config.panel.hashing import split_hashing_marker_id


def _verify_no_antibody_in_multiple_samples(
    mapping: Mapping[str, Iterable[str]],
) -> None:
    """Raise ValueError if any antibody is assigned to more than one sample.

    Args:
        mapping: Sample name -> hashed antibody names for that sample.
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


def _verify_mapped_antibodies_are_hashing(
    mapping: Mapping[str, Iterable[str]], hashing_antibodies: frozenset[str]
) -> None:
    """Raise ValueError if a mapped antibody is not one of the hashing antibodies.

    Args:
        mapping: Sample name -> hashed antibody names for that sample.
        hashing_antibodies: All hashing antibodies of the panel.
    """
    unknown = sorted(
        {ab for antibodies in mapping.values() for ab in antibodies}
        - hashing_antibodies
    )
    if unknown:
        raise ValueError(
            f"Antibody hash(es) {unknown} are mapped to a sample but are not "
            "hashing antibodies of the panel."
        )


class HashedAntibodyMapping:
    """Immutable mapping of samples to hashing antibodies.

    Also stores information about all hashing antibodies, including those that are not mapped to any
    sample.
    """

    def __init__(
        self,
        mapping: Mapping[str, Iterable[str]],
        *,
        all_hashing_antibodies: Iterable[str],
    ):
        """Initialize the HashedAntibodyMapping.

        Args:
            mapping: Sample name -> hashed antibody names for that sample.
            all_hashing_antibodies: Full list of all hashing antibodies (e.g. from panel). Required.

        Raises:
            ValueError: If any antibody is assigned to more than one sample, or is not one of
                ``all_hashing_antibodies``.
        """
        antibodies_by_sample = {
            sample: tuple(antibodies) for sample, antibodies in mapping.items()
        }
        hashing_antibodies = frozenset(all_hashing_antibodies)
        _verify_no_antibody_in_multiple_samples(antibodies_by_sample)
        _verify_mapped_antibodies_are_hashing(antibodies_by_sample, hashing_antibodies)
        self._antibodies_by_sample = MappingProxyType(antibodies_by_sample)
        self._hashing_antibodies = hashing_antibodies

    @classmethod
    def from_samplesheet(
        cls,
        samplesheet: pl.DataFrame,
        all_hashing_antibodies: list[str] | set[str],
    ) -> "HashedAntibodyMapping":
        """Create a HashedAntibodyMapping from validated samplesheet rows.

        Each sample gets the hashing antibodies whose id ends in ``-<hash_index>``, following the
        panel's hashing id convention (``<base>-<index>``).

        Args:
            samplesheet: The rows of one pool, with the columns ``sample`` and
                ``hash_index``, as returned by ``read_samplesheet``.
            all_hashing_antibodies: Full list/set of hashing antibodies (e.g. from panel).

        Raises:
            ValueError: If ``all_hashing_antibodies`` is empty, or as for ``__init__``.
        """
        if not all_hashing_antibodies:
            raise ValueError(
                "Sample calling requires hashing markers on the panel. "
                "No marker is flagged in the sample_hashing column."
            )
        sample_by_index = {
            str(hash_index): str(sample)
            for sample, hash_index in samplesheet.select(
                "sample", "hash_index"
            ).iter_rows()
        }
        mapping: dict[str, list[str]] = {
            sample: [] for sample in sample_by_index.values()
        }
        for ab in sorted(set(all_hashing_antibodies)):
            parts = split_hashing_marker_id(ab)
            if parts is not None and parts[1] in sample_by_index:
                mapping[sample_by_index[parts[1]]].append(ab)
        return cls(mapping, all_hashing_antibodies=all_hashing_antibodies)

    @property
    def samples(self) -> list[str]:
        """The sample names, in the order they were given."""
        return list(self._antibodies_by_sample)

    @property
    def antibodies_by_sample(self) -> Mapping[str, tuple[str, ...]]:
        """Read-only mapping of sample name to the hashing antibodies of that sample."""
        return self._antibodies_by_sample

    @property
    def hashing_antibodies(self) -> frozenset[str]:
        """All hashing antibodies (regardless of whether they are mapped to a sample)."""
        return self._hashing_antibodies

    @property
    def unmapped_hashing_antibodies(self) -> frozenset[str]:
        """Hashing antibodies that are not mapped to any sample."""
        mapped = {ab for abs_ in self._antibodies_by_sample.values() for ab in abs_}
        return self._hashing_antibodies - mapped

    def to_marker_table(self, undetermined_sample_name: str) -> pl.DataFrame:
        """Return one ``(marker, sample)`` row per hashing antibody.

        Hashing antibodies that are not mapped to a sample get
        ``undetermined_sample_name``, so their counts compete as one more sample.

        Args:
            undetermined_sample_name: Sample name for the unmapped antibodies.
        """
        rows = [
            (ab, sample)
            for sample, abs_ in self._antibodies_by_sample.items()
            for ab in abs_
        ]
        rows += [
            (ab, undetermined_sample_name)
            for ab in sorted(self.unmapped_hashing_antibodies)
        ]
        return pl.DataFrame(
            rows, schema={"marker": pl.String, "sample": pl.String}, orient="row"
        )
