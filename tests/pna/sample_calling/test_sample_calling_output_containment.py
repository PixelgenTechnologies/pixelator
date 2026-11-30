"""Samplesheet sample names must not choose paths outside the output directory.

Sample calling joins the samplesheet ``sample`` column onto the output
directory. These tests require the command to refuse a name that is absolute,
contains a path separator, contains a parent-directory segment, or joins to a
path that resolves outside the output directory. Refusal has to happen before
any dataset, parameter file, or report is created or replaced.

The checks fail while that join is unsanitized.
"""

from __future__ import annotations

import csv
from pathlib import Path

from click.testing import CliRunner

from pixelator import cli
from pixelator.pna.pixeldataset.io import write_null_pxl
from tests.pna.sample_calling.synthetic_data import POOL_NAME

_SENTINEL = b"sentinel-do-not-replace\n"
_SUFFIXES = (".dehashed.pxl", ".meta.json", ".report.json")


def _write_samplesheet(path: Path, pool: str, samples: list[tuple[str, int]]) -> None:
    """Write a samplesheet with the given ``(sample, hash_index)`` rows."""
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pool", "sample", "hash_index"])
        for sample, hash_index in samples:
            writer.writerow([pool, sample, hash_index])


def _run(pxl: Path, samplesheet: Path, output: Path):
    """Run ``pixelator single-cell-pna sample-calling``."""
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


def _stage(output: Path) -> Path:
    """Return the sample-calling stage directory under ``output``."""
    return output / "sample_calling"


def _plant_bytes(path: Path, payload: bytes) -> None:
    """Write ``payload`` to ``path``, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _assert_unchanged(path: Path, payload: bytes) -> None:
    """Fail if ``path`` is missing or its bytes differ from ``payload``."""
    assert path.is_file(), f"{path} was removed"
    assert path.read_bytes() == payload, f"{path} was replaced"


def _assert_symlink(path: Path) -> None:
    """Fail if ``path`` is no longer a symlink."""
    assert path.is_symlink(), f"{path} is no longer a symlink"


def _assert_refused(result) -> None:
    """Fail if sample calling exited successfully."""
    assert result.exit_code != 0, result.output


def _assert_no_stage_outputs(output: Path) -> None:
    """Fail if the stage directory contains a dataset, parameter file, or report."""
    stage = _stage(output)
    if not stage.exists():
        return
    written = [
        path
        for path in stage.rglob("*")
        if path.is_file() and not path.is_symlink()
    ]
    assert written == [], f"sample calling wrote {written}"


def _link_outputs_outside(stage: Path, sample: str, victim_dir: Path) -> dict[Path, bytes]:
    """Point each output suffix for ``sample`` at a distinct file under ``victim_dir``.

    Returns the victim path and the bytes planted there.
    """
    planted: dict[Path, bytes] = {}
    for suffix in _SUFFIXES:
        payload = _SENTINEL + suffix.encode()
        victim = victim_dir / f"victim{suffix}"
        _plant_bytes(victim, payload)
        link = stage / f"{sample}{suffix}"
        link.symlink_to(victim)
        planted[victim] = payload
    return planted


def _null_input(directory: Path) -> Path:
    """Write a null pool file whose name selects pool ``poolA``."""
    source = write_null_pxl(
        directory / "poolA.graph.pxl",
        sample_name="poolA",
        reason="No cells above the component size threshold.",
    )
    return source.path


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
    _write_samplesheet(
        samplesheet,
        "poolA",
        [("kept", 1), (sample, 2)],
    )
    result = _run(_null_input(tmp_path), samplesheet, output)

    _assert_refused(result)
    for path, payload in payloads.items():
        _assert_unchanged(path, payload)
    _assert_no_stage_outputs(output)


def test_null_sample_calling_does_not_create_parent_directories(tmp_path):
    """A parent-directory sample name must not create directories outside output."""
    output = tmp_path / "out"
    sample = "../../brand_new/escaped"
    created = tmp_path / "brand_new"
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("kept", 1), (sample, 2)])

    result = _run(_null_input(tmp_path), samplesheet, output)

    _assert_refused(result)
    assert not created.exists(), f"{created} was created"
    _assert_no_stage_outputs(output)


def test_null_sample_calling_does_not_replace_an_absolute_sample_path(tmp_path):
    """An absolute sample name must not replace files at that path."""
    output = tmp_path / "out"
    victim_dir = tmp_path / "victim"
    stem = victim_dir / "abs_sample"
    payloads = {
        Path(f"{stem}{suffix}"): _SENTINEL + suffix.encode() for suffix in _SUFFIXES
    }
    for path, payload in payloads.items():
        _plant_bytes(path, payload)

    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("kept", 1), (str(stem), 2)])
    result = _run(_null_input(tmp_path), samplesheet, output)

    _assert_refused(result)
    for path, payload in payloads.items():
        _assert_unchanged(path, payload)
    _assert_no_stage_outputs(output)


def test_null_sample_calling_rejects_a_path_separator_in_the_sample_name(tmp_path):
    """A sample name with a path separator must be refused before any write."""
    output = tmp_path / "out"
    sample = "nested/sample"
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("kept", 1), (sample, 2)])

    result = _run(_null_input(tmp_path), samplesheet, output)

    _assert_refused(result)
    assert not (_stage(output) / "nested").exists()
    _assert_no_stage_outputs(output)


def test_null_sample_calling_does_not_follow_a_directory_symlink(tmp_path):
    """A sample name that walks through a directory symlink must stay unwritten."""
    output = tmp_path / "out"
    stage = _stage(output)
    stage.mkdir(parents=True)
    victim_dir = tmp_path / "victim"
    victim_dir.mkdir()
    (stage / "hop").symlink_to(victim_dir, target_is_directory=True)
    payloads = {
        victim_dir / f"stolen{suffix}": _SENTINEL + suffix.encode()
        for suffix in _SUFFIXES
    }
    for path, payload in payloads.items():
        _plant_bytes(path, payload)

    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("hop/stolen", 1)])
    result = _run(_null_input(tmp_path), samplesheet, output)

    _assert_refused(result)
    for path, payload in payloads.items():
        _assert_unchanged(path, payload)
    _assert_symlink(stage / "hop")
    _assert_no_stage_outputs(output)


def test_null_sample_calling_does_not_replace_through_a_final_symlink(tmp_path):
    """A safe sample name must not replace a file a pre-existing symlink points at.

    The joined path is checked by where it resolves, then used. Replacing the
    symlink with a regular file, or writing through it, is a failure.
    """
    output = tmp_path / "out"
    stage = _stage(output)
    stage.mkdir(parents=True)
    victim_dir = tmp_path / "victim"
    planted = _link_outputs_outside(stage, "legit", victim_dir)

    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, "poolA", [("legit", 1)])
    result = _run(_null_input(tmp_path), samplesheet, output)

    _assert_refused(result)
    for victim, payload in planted.items():
        _assert_unchanged(victim, payload)
    for suffix in _SUFFIXES:
        _assert_symlink(stage / f"legit{suffix}")


def test_sample_calling_does_not_write_parent_segments_outside_output(
    synthetic_hashed_pxl, tmp_path
):
    """A called sample with parent segments must not write a dataset outside output.

    ``out_evil`` shares the ``out`` prefix, so a string-prefix containment check
    accepts the resolved path. The file is still outside the output directory.
    """
    output = tmp_path / "out"
    victim_dir = tmp_path / "out_evil"
    victim_dir.mkdir()
    sample = "../../out_evil/escaped"
    target = victim_dir / "escaped.dehashed.pxl"

    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet,
        POOL_NAME,
        [(sample, 1), ("Raji", 2), ("Jurkat", 3)],
    )
    result = _run(synthetic_hashed_pxl, samplesheet, output)

    _assert_refused(result)
    assert not target.exists()
    _assert_no_stage_outputs(output)


def test_sample_calling_does_not_write_an_absolute_sample_path(
    synthetic_hashed_pxl, tmp_path
):
    """An absolute called-sample name must not create a dataset at that path."""
    output = tmp_path / "out"
    victim_dir = tmp_path / "victim"
    target = victim_dir / "called_abs.dehashed.pxl"
    victim_dir.mkdir()

    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet,
        POOL_NAME,
        [(str(victim_dir / "called_abs"), 1), ("Raji", 2), ("Jurkat", 3)],
    )
    result = _run(synthetic_hashed_pxl, samplesheet, output)

    _assert_refused(result)
    assert not target.exists()
    _assert_no_stage_outputs(output)


def test_sample_calling_rejects_a_path_separator_in_the_sample_name(
    synthetic_hashed_pxl, tmp_path
):
    """A called sample with a path separator must be refused before any write."""
    output = tmp_path / "out"
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet,
        POOL_NAME,
        [("nested/called", 1), ("Raji", 2), ("Jurkat", 3)],
    )
    result = _run(synthetic_hashed_pxl, samplesheet, output)

    _assert_refused(result)
    assert not (_stage(output) / "nested").exists()
    _assert_no_stage_outputs(output)


def test_sample_calling_does_not_follow_a_directory_symlink(
    synthetic_hashed_pxl, tmp_path
):
    """A called sample that walks a directory symlink must not write outside."""
    output = tmp_path / "out"
    stage = _stage(output)
    stage.mkdir(parents=True)
    victim_dir = tmp_path / "victim"
    victim_dir.mkdir()
    (stage / "hop").symlink_to(victim_dir, target_is_directory=True)
    target = victim_dir / "stolen.dehashed.pxl"

    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet,
        POOL_NAME,
        [("hop/stolen", 1), ("Raji", 2), ("Jurkat", 3)],
    )
    result = _run(synthetic_hashed_pxl, samplesheet, output)

    _assert_refused(result)
    assert not target.exists()
    assert not (victim_dir / "stolen.meta.json").exists()
    assert not (victim_dir / "stolen.report.json").exists()
    _assert_symlink(stage / "hop")
    _assert_no_stage_outputs(output)


def test_sample_calling_does_not_replace_through_a_final_symlink(
    synthetic_hashed_pxl, tmp_path
):
    """A safe called-sample name must not write through a symlink at the dataset path.

    The dataset symlink is dangling, so creating the dataset creates the outside
    file. Parameter and report symlinks point at existing files. Every link and
    every target must stay as it was. Other samples may already have been written
    only when their own resolved paths stay inside the output directory; this
    test does not allow that to include the symlinked sample.
    """
    output = tmp_path / "out"
    stage = _stage(output)
    stage.mkdir(parents=True)
    victim_dir = tmp_path / "victim"
    victim_dir.mkdir()
    dataset = victim_dir / "victim.dehashed.pxl"
    dataset_link = stage / "legit.dehashed.pxl"
    dataset_link.symlink_to(dataset)
    planted = {}
    for suffix in (".meta.json", ".report.json"):
        payload = _SENTINEL + suffix.encode()
        victim = victim_dir / f"victim{suffix}"
        _plant_bytes(victim, payload)
        (stage / f"legit{suffix}").symlink_to(victim)
        planted[victim] = payload

    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet,
        POOL_NAME,
        [("legit", 1), ("Raji", 2), ("Jurkat", 3)],
    )
    result = _run(synthetic_hashed_pxl, samplesheet, output)

    assert not dataset.exists(), f"{dataset} was created through the symlink"
    _assert_symlink(dataset_link)
    for victim, payload in planted.items():
        _assert_unchanged(victim, payload)
    for suffix in (".meta.json", ".report.json"):
        _assert_symlink(stage / f"legit{suffix}")
