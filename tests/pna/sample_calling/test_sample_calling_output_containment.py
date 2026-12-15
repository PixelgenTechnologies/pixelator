"""Sample names from a samplesheet must not choose paths outside sample calling.

The sample column is joined onto the sample-calling output directory and used
as the basename of the ``.dehashed.pxl`` file, the parameter JSON, and the
report JSON. These tests require that command to refuse a sample name that is
not a plain file name, and to leave the filesystem unchanged outside the stage
directory (and write no partial stage outputs) when a sample name is refused.
The name rule itself is ``validate_output_name``, which ``read_samplesheet``
applies before the input is opened: these tests only pin that a refused
samplesheet leaves no trace, for a null and for a real input.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import NamedTuple

import pytest

from pixelator.pna.pixeldataset.io import write_null_pxl
from tests.pna.sample_calling.synthetic_data import POOL_NAME

_NULL_REASON = "No cells above the component size threshold."
_SENTINEL = b"sentinel-do-not-replace\n"
_SUFFIXES = (".dehashed.pxl", ".meta.json", ".report.json")


def _write_samplesheet(path: Path, pool: str, rows: list[tuple[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pool", "sample", "hash_index"])
        for sample, hash_index in rows:
            writer.writerow([pool, sample, hash_index])


def _snapshot(root: Path) -> dict[Path, tuple]:
    """Record every file and directory under ``root`` without following links."""
    recorded: dict[Path, tuple] = {}
    if not root.exists():
        return recorded
    for path in root.rglob("*"):
        if path.is_symlink():
            recorded[path] = ("symlink", os.readlink(path))
        elif path.is_file():
            stat = path.stat()
            recorded[path] = ("file", stat.st_mtime_ns, stat.st_size, path.read_bytes())
        elif path.is_dir():
            recorded[path] = ("dir",)
    return recorded


def _assert_confined(
    before: dict[Path, tuple], root: Path, output: Path, result
) -> None:
    """Fail if the command created or modified anything outside its stage dir.

    The chosen ``--output`` directory itself may be created. Everything else
    new or changed must stay inside ``<output>/sample_calling``. Links are
    resolved, so a write through a link that leaves the stage is a failure
    even when the lexical path looks contained.
    """
    stage = (output / "sample_calling").resolve()
    output_dir = output.resolve()
    leaked = []
    for path, digest in _snapshot(root).items():
        if before.get(path) == digest:
            continue
        resolved = path.resolve()
        if resolved == output_dir or resolved.is_relative_to(stage):
            continue
        leaked.append(f"{path} -> {resolved}")
    assert not leaked, (
        "sample-calling changed paths outside its output directory:\n"
        + "\n".join(leaked)
        + f"\nexit={result.exit_code}\n{result.output}"
    )


def _assert_no_stage_outputs(output: Path) -> None:
    """Fail if the stage directory contains a dataset, parameter file, or report."""
    stage = output / "sample_calling"
    if not stage.exists():
        return
    written = [
        path for path in stage.rglob("*") if path.is_file() and not path.is_symlink()
    ]
    assert written == [], f"sample calling wrote {written}"


class HostileTree(NamedTuple):
    """Directories around ``--output`` that a bad sample name could reach."""

    output: Path
    stage: Path
    outside: Path
    sentinels: dict[Path, bytes]


@pytest.fixture(name="hostile_tree")
def hostile_tree_fixture(tmp_path) -> HostileTree:
    """A tree with sentinel files outside the stage and a symlink out of it.

    ``outside/planted.*`` and ``out_evil/escaped.*`` hold sentinel files.
    ``out_evil`` shares the ``out`` prefix, so a string-prefix containment check
    accepts it. ``out/sample_calling/hop`` is a symlink to ``outside``.
    """
    output = tmp_path / "out"
    stage = output / "sample_calling"
    outside = tmp_path / "outside"
    stage.mkdir(parents=True)
    outside.mkdir()
    (stage / "hop").symlink_to(outside, target_is_directory=True)
    (tmp_path / "out_evil").mkdir()
    sentinels = {}
    for directory, name in ((outside, "planted"), (tmp_path / "out_evil", "escaped")):
        for suffix in _SUFFIXES:
            path = directory / f"{name}{suffix}"
            sentinels[path] = _SENTINEL + suffix.encode()
            path.write_bytes(sentinels[path])
    return HostileTree(output, stage, outside, sentinels)


def _assert_refused_without_writes(
    tree: HostileTree, tmp_path: Path, before: dict, result
) -> None:
    assert result.exit_code != 0, result.output
    for path, payload in tree.sentinels.items():
        assert path.read_bytes() == payload, f"{path} was replaced"
    assert (tree.stage / "hop").is_symlink()
    _assert_confined(before, tmp_path, tree.output, result)
    _assert_no_stage_outputs(tree.output)


@pytest.mark.parametrize(
    ("sample", "hash_index", "message"),
    [
        ("<absolute>", 2, "is not allowed"),
        ("../../out_evil/escaped", 2, "is not allowed"),
        ("<relative>", 2, "is not allowed"),
        ("nested/sample", 2, "is not allowed"),
        ("hop/planted", 2, "is not allowed"),
        ("hop/../planted", 2, "is not allowed"),
        ("undetermined", 2, "not allowed in the samplesheet"),
        ("poolA_undetermined", 2, "not allowed in the samplesheet"),
        ("sample1", 1.5, "positive whole number"),
    ],
)
def test_refuses_bad_samplesheet_before_any_write(
    tmp_path, hostile_tree, run_sample_calling, sample, hash_index, message
):
    """A bad sample name or hash index is refused before anything is written.

    This holds for a null input too. A name that points out of the stage must
    not change or create anything outside it.
    """
    if sample == "<absolute>":
        sample = str(hostile_tree.outside / "planted")
    elif sample == "<relative>":
        sample = os.path.relpath(
            hostile_tree.outside / "nested" / "planted", hostile_tree.stage
        )
    source = write_null_pxl(
        tmp_path / "poolA.graph.pxl", sample_name="poolA", reason=_NULL_REASON
    ).path
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("kept", 1), (sample, hash_index)])
    before = _snapshot(tmp_path)

    result = run_sample_calling(source, samplesheet, hostile_tree.output)

    _assert_refused_without_writes(hostile_tree, tmp_path, before, result)
    assert message in result.output + str(result.exception)
    assert not (hostile_tree.outside / "nested").exists()


def test_real_pxl_refuses_path_like_sample_name(
    synthetic_hashed_pxl, tmp_path, hostile_tree, run_sample_calling
):
    """The refusal also comes before any write when the input is a real pool."""
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet,
        POOL_NAME,
        [("../../out_evil/escaped", 1), ("Raji", 2), ("Jurkat", 3)],
    )
    before = _snapshot(tmp_path)

    result = run_sample_calling(synthetic_hashed_pxl, samplesheet, hostile_tree.output)

    _assert_refused_without_writes(hostile_tree, tmp_path, before, result)
