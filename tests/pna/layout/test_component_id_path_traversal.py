"""Component ids from a pxl file must not choose a path outside the layout work directory.

These tests fail while layout generation uses the component id as a path segment.
A component id that is absolute, or that contains a parent segment, is written
to ``{component_id}_layout.parquet`` and that file is then removed. Both the
write and the removal are outside the temporary work directory.

Copyright © 2026 Pixelgen Technologies AB.
"""

import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
from anndata import AnnData
from click.testing import CliRunner

from pixelator import __version__, cli
from pixelator.pna.analysis_engine import AnalysisManager
from pixelator.pna.layout import CreateLayout
from pixelator.pna.pixeldataset import read
from pixelator.pna.pixeldataset.io import PixelFileWriter, PxlFile

_SENTINEL = b"layout-path-sentinel"
_EDGES = (
    (1, 10),
    (2, 10),
    (2, 11),
    (3, 11),
    (3, 12),
    (4, 12),
)


def _write_pxl(path: Path, component_id: str) -> Path:
    edgelist = pl.DataFrame(
        {
            "umi1": [left for left, _ in _EDGES],
            "umi2": [right for _, right in _EDGES],
            "marker_1": ["CD3"] * len(_EDGES),
            "marker_2": ["CD19"] * len(_EDGES),
            "component": [component_id] * len(_EDGES),
            "read_count": [1] * len(_EDGES),
        }
    )
    obs = pd.DataFrame(
        {"n_edges": [len(_EDGES)]},
        index=pd.Index([component_id], name="component"),
    )
    var = pd.DataFrame(index=pd.Index(["CD3", "CD19"], name="marker_id"))
    adata = AnnData(X=np.zeros((1, 2), dtype=np.uint32), obs=obs, var=var)
    with PixelFileWriter(path) as writer:
        writer.write_metadata(
            {
                "sample_name": "component_id_path",
                "version": __version__,
                "technology": "single-cell-pna",
            }
        )
        writer.write_edgelist(edgelist)
        writer.write_adata(adata)
    return path


def _snapshot(directory: Path) -> dict[Path, bytes]:
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def _assert_directory_unchanged(directory: Path, before: dict[Path, bytes]) -> None:
    after = _snapshot(directory)
    assert after == before, (
        "layout creation changed a file outside the layout work directory"
    )


def _invoke_layout(pxl: Path, output: Path, algorithm: str | None = "pmds"):
    args = [
        "--cores",
        "1",
        "single-cell-pna",
        "layout",
        str(pxl),
        "--output",
        str(output),
    ]
    if algorithm is not None:
        args.extend(["--layout-algorithm", algorithm])
    return CliRunner().invoke(cli.main_cli, args)


def _run_manager(pxl: Path, target: Path, *, from_path: bool, n_cores: int | None):
    manager = AnalysisManager([CreateLayout(["pmds"])], n_cores=n_cores)
    if from_path:
        manager.execute_from_path(pxl, PxlFile(target))
    else:
        manager.execute(read(pxl), PxlFile(target))


@pytest.fixture
def private_temp(monkeypatch, tmp_path: Path) -> Path:
    """Directory ``tempfile.mkdtemp`` uses, so parent-segment ids escape into it."""
    directory = tmp_path / "layout-temp"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    return directory


def test_cli_rejects_absolute_component_id(tmp_path: Path):
    """An absolute component id must not overwrite or remove a file outside the work directory."""
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "victim_layout.parquet"
    sentinel.write_bytes(_SENTINEL)
    before = _snapshot(outside)
    pxl = _write_pxl(tmp_path / "absolute.pxl", str(outside / "victim"))

    result = _invoke_layout(pxl, tmp_path / "out")

    _assert_directory_unchanged(outside, before)
    assert result.exit_code != 0
    assert result.exception is not None


def test_cli_rejects_parent_segment_component_id(private_temp: Path, tmp_path: Path):
    """A ``..`` segment in the component id must not escape the layout work directory."""
    token = uuid.uuid4().hex
    sentinel = private_temp / f"{token}_layout.parquet"
    sentinel.write_bytes(_SENTINEL)
    before = _snapshot(private_temp)
    pxl = _write_pxl(tmp_path / "parent.pxl", f"../{token}")

    result = _invoke_layout(pxl, tmp_path / "out")

    _assert_directory_unchanged(private_temp, before)
    assert result.exit_code != 0
    assert result.exception is not None


def test_cli_rejects_dot_slash_parent_component_id(private_temp: Path, tmp_path: Path):
    """A component id of ``./../<name>`` must not escape the layout work directory."""
    token = uuid.uuid4().hex
    sentinel = private_temp / f"{token}_layout.parquet"
    sentinel.write_bytes(_SENTINEL)
    before = _snapshot(private_temp)
    pxl = _write_pxl(tmp_path / "dotparent.pxl", f"./../{token}")

    result = _invoke_layout(pxl, tmp_path / "out", algorithm=None)

    _assert_directory_unchanged(private_temp, before)
    assert result.exit_code != 0
    assert result.exception is not None


def test_execute_from_path_rejects_absolute_component_id(tmp_path: Path):
    """``execute_from_path`` must refuse an absolute component id before writing."""
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "victim_layout.parquet"
    sentinel.write_bytes(_SENTINEL)
    before = _snapshot(outside)
    pxl = _write_pxl(tmp_path / "from_path.pxl", str(outside / "victim"))
    target = PxlFile.copy_pxl_file(PxlFile(pxl), tmp_path / "from_path.layout.pxl")

    refused = False
    try:
        _run_manager(pxl, target.path, from_path=True, n_cores=None)
    except Exception:
        refused = True

    _assert_directory_unchanged(outside, before)
    assert refused


def test_execute_rejects_parent_segment_component_id(
    private_temp: Path, tmp_path: Path
):
    """``execute`` must refuse a parent-segment component id before writing."""
    token = uuid.uuid4().hex
    sentinel = private_temp / f"{token}_layout.parquet"
    sentinel.write_bytes(_SENTINEL)
    before = _snapshot(private_temp)
    pxl = _write_pxl(tmp_path / "execute.pxl", f"../{token}")
    target = PxlFile.copy_pxl_file(PxlFile(pxl), tmp_path / "execute.layout.pxl")

    refused = False
    try:
        _run_manager(pxl, target.path, from_path=False, n_cores=1)
    except Exception:
        refused = True

    _assert_directory_unchanged(private_temp, before)
    assert refused


def test_cli_accepts_single_segment_component_id(private_temp: Path, tmp_path: Path):
    """A component id that is one path segment is still laid out."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "untouched_layout.parquet").write_bytes(_SENTINEL)
    before = _snapshot(outside)
    pxl = _write_pxl(tmp_path / "safe.pxl", "cell0001")
    output = tmp_path / "out"

    result = _invoke_layout(pxl, output)

    assert result.exit_code == 0, result.output
    written = list((output / "layout").glob("*.layout.pxl"))
    assert len(written) == 1
    dataset = read(written[0])
    assert dataset.components() == {"cell0001"}
    assert not dataset.precomputed_layouts().is_empty()
    _assert_directory_unchanged(outside, before)
    assert _snapshot(private_temp) == {}
