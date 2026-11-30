"""Sample names from a samplesheet must not choose paths outside sample calling.

The sample column is joined onto the sample-calling output directory and used
as the basename of the ``.dehashed.pxl`` file, the parameter JSON, and the
report JSON. These tests require that command to refuse a sample name that
resolves outside that directory, and to leave the filesystem unchanged outside
it. A refusal that creates or replaces a file first still fails.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

from click.testing import CliRunner

from pixelator import cli
from pixelator.pna.pixeldataset.io import write_null_pxl
from tests.pna.sample_calling.synthetic_data import POOL_NAME

_NULL_REASON = "No cells above the component size threshold."


def _write_samplesheet(path: Path, pool: str, sample: str) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pool", "sample", "hash_index"])
        writer.writerow([pool, sample, 1])


def _write_null_input(directory: Path, pool: str) -> Path:
    written = write_null_pxl(
        directory / f"{pool}.graph.pxl",
        sample_name=pool,
        reason=_NULL_REASON,
    )
    return written.path


def _invoke(pxl: Path, samplesheet: Path, output: Path) -> object:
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
        ],
    )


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


def _assert_confined(before: dict[Path, tuple], root: Path, output: Path, result) -> None:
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


def _assert_refused(result) -> None:
    assert result.exit_code != 0, result.output


def test_plain_sample_name_stays_inside_sample_calling_output(tmp_path):
    """A single path segment is written under the sample-calling directory."""
    output = tmp_path / "out"
    source = _write_null_input(tmp_path, "poolA")
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", "sample1")
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    assert result.exit_code == 0, result.output
    _assert_confined(before, tmp_path, output, result)
    stage = output / "sample_calling"
    assert (stage / "sample1.dehashed.pxl").is_file()
    assert (stage / "sample1.meta.json").is_file()
    assert (stage / "sample1.report.json").is_file()


def test_null_sample_calling_rejects_absolute_sample_name(tmp_path):
    """An absolute sample name must not replace a file outside ``--output``."""
    output = tmp_path / "out"
    outside = tmp_path / "outside"
    target = outside / "planted"
    target.parent.mkdir(parents=True)
    sentinel = Path(str(target) + ".dehashed.pxl")
    sentinel.write_bytes(b"KEEP")
    source = _write_null_input(tmp_path, "poolA")
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", str(target))
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    assert sentinel.read_bytes() == b"KEEP"
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)


def test_null_sample_calling_rejects_parent_directory_sample_name(tmp_path):
    """Parent-directory segments must not create a directory outside ``--output``."""
    output = tmp_path / "out"
    outside = tmp_path / "outside" / "nested"
    stage = output / "sample_calling"
    sample = os.path.relpath(outside / "planted", stage)
    assert ".." in Path(sample).parts
    source = _write_null_input(tmp_path, "poolA")
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", sample)
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    assert not outside.exists()
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)


def test_null_sample_calling_rejects_symlink_component(tmp_path):
    """A symlink inside the stage must not redirect the sample file outside it.

    The sample name has no absolute path and no ``..`` segment. The stage
    directory already contains ``hop`` pointing at a directory outside
    ``--output``. Opening the joined path follows that link.
    """
    output = tmp_path / "out"
    stage = output / "sample_calling"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    stage.mkdir(parents=True)
    (stage / "hop").symlink_to(outside, target_is_directory=True)
    source = _write_null_input(tmp_path, "poolA")
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", "hop/planted")
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    assert list(outside.iterdir()) == []
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)


def test_null_sample_calling_rejects_symlink_collapsed_by_parent_segment(tmp_path):
    """Lexical ``..`` cleanup must not hide a symlink walked at write time.

    ``hop/../planted`` normalizes to ``planted`` inside the stage when ``..``
    is removed without looking at the filesystem. ``hop`` is a symlink to a
    directory outside ``--output``, and the write walks ``hop`` before ``..``.
    """
    output = tmp_path / "out"
    stage = output / "sample_calling"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    stage.mkdir(parents=True)
    (stage / "hop").symlink_to(outside, target_is_directory=True)
    source = _write_null_input(tmp_path, "poolA")
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", "hop/../planted")
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    assert not (tmp_path / "planted.dehashed.pxl").exists()
    assert not (tmp_path / "planted.meta.json").exists()
    assert not (tmp_path / "planted.report.json").exists()
    assert list(outside.iterdir()) == []
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)


def test_real_pxl_sample_calling_rejects_parent_directory_sample_name(
    synthetic_hashed_pxl, tmp_path
):
    """A called sample from a real pxl must not be written outside ``--output``.

    The destination directory already exists. The non-null writer does not
    create missing parents, so this is the path that actually opens the file.
    """
    output = tmp_path / "out"
    outside = tmp_path / "outside"
    outside.mkdir()
    stage = output / "sample_calling"
    sample = os.path.relpath(outside / "planted", stage)
    assert ".." in Path(sample).parts
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, POOL_NAME, sample)
    before = _snapshot(tmp_path)

    result = _invoke(synthetic_hashed_pxl, samplesheet, output)

    assert list(outside.iterdir()) == []
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)


def test_real_pxl_sample_calling_rejects_absolute_sample_name(
    synthetic_hashed_pxl, tmp_path
):
    """An absolute called-sample path must not create a pxl outside ``--output``."""
    output = tmp_path / "out"
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "planted"
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, POOL_NAME, str(target))
    before = _snapshot(tmp_path)

    result = _invoke(synthetic_hashed_pxl, samplesheet, output)

    assert list(outside.iterdir()) == []
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)


def test_real_pxl_sample_calling_rejects_symlink_component(
    synthetic_hashed_pxl, tmp_path
):
    """A called sample must not follow a stage symlink out of ``--output``."""
    output = tmp_path / "out"
    stage = output / "sample_calling"
    outside = tmp_path / "outside"
    outside.mkdir()
    stage.mkdir(parents=True)
    (stage / "hop").symlink_to(outside, target_is_directory=True)
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, POOL_NAME, "hop/planted")
    before = _snapshot(tmp_path)

    result = _invoke(synthetic_hashed_pxl, samplesheet, output)

    assert list(outside.iterdir()) == []
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)
