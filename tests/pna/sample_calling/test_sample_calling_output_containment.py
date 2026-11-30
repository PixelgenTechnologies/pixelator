"""Sample names from a samplesheet must not choose paths outside sample calling.

The sample column is joined onto the sample-calling output directory and used
as the basename of the ``.dehashed.pxl`` file, the parameter JSON, and the
report JSON. These tests require that command to refuse a sample name that is
not a plain file name, and to leave the filesystem unchanged outside the stage
directory (and write no partial stage outputs) when a sample name is refused.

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
_SENTINEL = b"sentinel-do-not-replace\n"
_SUFFIXES = (".dehashed.pxl", ".meta.json", ".report.json")


def _write_samplesheet(
    path: Path, pool: str, samples: str | list[tuple[str, int]]
) -> None:
    rows = [(samples, 1)] if isinstance(samples, str) else samples
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pool", "sample", "hash_index"])
        for sample, hash_index in rows:
            writer.writerow([pool, sample, hash_index])


def _write_null_input(directory: Path, pool: str = "poolA") -> Path:
    written = write_null_pxl(
        directory / f"{pool}.graph.pxl",
        sample_name=pool,
        reason=_NULL_REASON,
    )
    return written.path


def _invoke(pxl: Path, samplesheet: Path, output: Path):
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


def _assert_refused(result) -> None:
    assert result.exit_code != 0, result.output


def _assert_no_stage_outputs(output: Path) -> None:
    """Fail if the stage directory contains a dataset, parameter file, or report."""
    stage = output / "sample_calling"
    if not stage.exists():
        return
    written = [
        path for path in stage.rglob("*") if path.is_file() and not path.is_symlink()
    ]
    assert written == [], f"sample calling wrote {written}"


def _plant_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _assert_unchanged(path: Path, payload: bytes) -> None:
    assert path.is_file(), f"{path} was removed"
    assert path.read_bytes() == payload, f"{path} was replaced"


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
    payloads = {
        Path(f"{target}{suffix}"): _SENTINEL + suffix.encode() for suffix in _SUFFIXES
    }
    for path, payload in payloads.items():
        _plant_bytes(path, payload)
    source = _write_null_input(tmp_path, "poolA")
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("kept", 1), (str(target), 2)])
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    for path, payload in payloads.items():
        _assert_unchanged(path, payload)
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)
    _assert_no_stage_outputs(output)


def test_null_sample_calling_rejects_parent_directory_sample_name(tmp_path):
    """Parent-directory segments must not create a directory outside ``--output``."""
    output = tmp_path / "out"
    outside = tmp_path / "outside" / "nested"
    stage = output / "sample_calling"
    sample = os.path.relpath(outside / "planted", stage)
    assert ".." in Path(sample).parts
    source = _write_null_input(tmp_path, "poolA")
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("kept", 1), (sample, 2)])
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    assert not outside.exists()
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)
    _assert_no_stage_outputs(output)


def test_null_sample_calling_does_not_write_parent_segments_outside_output(tmp_path):
    """A parent-directory sample name must not write beside a same-prefix directory.

    ``out_evil`` shares the ``out`` prefix, so a string-prefix containment check
    accepts it. The resolved path is still outside the output directory.
    """
    output = tmp_path / "out"
    victim_dir = tmp_path / "out_evil"
    sample = "../../out_evil/escaped"
    payloads = {
        victim_dir / f"escaped{suffix}": _SENTINEL + suffix.encode()
        for suffix in _SUFFIXES
    }
    for path, payload in payloads.items():
        _plant_bytes(path, payload)

    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("kept", 1), (sample, 2)])
    source = _write_null_input(tmp_path, "poolA")
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    _assert_refused(result)
    for path, payload in payloads.items():
        _assert_unchanged(path, payload)
    _assert_confined(before, tmp_path, output, result)
    _assert_no_stage_outputs(output)


def test_null_sample_calling_rejects_a_path_separator_in_the_sample_name(tmp_path):
    """A sample name with a path separator must be refused before any write."""
    output = tmp_path / "out"
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("kept", 1), ("nested/sample", 2)])
    source = _write_null_input(tmp_path, "poolA")

    result = _invoke(source, samplesheet, output)

    _assert_refused(result)
    assert not (output / "sample_calling" / "nested").exists()
    _assert_no_stage_outputs(output)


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
    payloads = {
        outside / f"planted{suffix}": _SENTINEL + suffix.encode()
        for suffix in _SUFFIXES
    }
    for path, payload in payloads.items():
        _plant_bytes(path, payload)
    source = _write_null_input(tmp_path, "poolA")
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", "hop/planted")
    before = _snapshot(tmp_path)

    result = _invoke(source, samplesheet, output)

    for path, payload in payloads.items():
        _assert_unchanged(path, payload)
    assert (stage / "hop").is_symlink()
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)
    _assert_no_stage_outputs(output)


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

    ``out_evil`` shares the ``out`` prefix, so a string-prefix containment check
    accepts the resolved path. The file is still outside the output directory.
    """
    output = tmp_path / "out"
    outside = tmp_path / "out_evil"
    outside.mkdir()
    sample = "../../out_evil/escaped"
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet, POOL_NAME, [(sample, 1), ("Raji", 2), ("Jurkat", 3)]
    )
    before = _snapshot(tmp_path)

    result = _invoke(synthetic_hashed_pxl, samplesheet, output)

    assert list(outside.iterdir()) == []
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)
    _assert_no_stage_outputs(output)


def test_real_pxl_sample_calling_rejects_absolute_sample_name(
    synthetic_hashed_pxl, tmp_path
):
    """An absolute called-sample path must not create a pxl outside ``--output``."""
    output = tmp_path / "out"
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "planted"
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet, POOL_NAME, [(str(target), 1), ("Raji", 2), ("Jurkat", 3)]
    )
    before = _snapshot(tmp_path)

    result = _invoke(synthetic_hashed_pxl, samplesheet, output)

    assert list(outside.iterdir()) == []
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)
    _assert_no_stage_outputs(output)


def test_real_pxl_sample_calling_rejects_a_path_separator_in_the_sample_name(
    synthetic_hashed_pxl, tmp_path
):
    """A called sample with a path separator must be refused before any write."""
    output = tmp_path / "out"
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet, POOL_NAME, [("nested/called", 1), ("Raji", 2), ("Jurkat", 3)]
    )

    result = _invoke(synthetic_hashed_pxl, samplesheet, output)

    _assert_refused(result)
    assert not (output / "sample_calling" / "nested").exists()
    _assert_no_stage_outputs(output)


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
    _write_samplesheet(
        samplesheet, POOL_NAME, [("hop/planted", 1), ("Raji", 2), ("Jurkat", 3)]
    )
    before = _snapshot(tmp_path)

    result = _invoke(synthetic_hashed_pxl, samplesheet, output)

    assert list(outside.iterdir()) == []
    assert (stage / "hop").is_symlink()
    _assert_confined(before, tmp_path, output, result)
    _assert_refused(result)
    _assert_no_stage_outputs(output)
