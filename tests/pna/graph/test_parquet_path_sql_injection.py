"""Parquet paths must stay data when graph building builds DuckDB SQL.

These tests fail while a caller-supplied path is spliced into a single-quoted
SQL string. They pass when that path can no longer change which statements
DuckDB runs. A rejection of the path, or binding it as a value, both pass.
Resolving a symlink and then splicing the resolved path does not.
"""

from pathlib import Path

import polars as pl
import pytest
from click.testing import CliRunner

from pixelator import cli
from pixelator.pna.graph.community_detection import (
    RefinementOptions,
    refine_component,
)
from pixelator.pna.graph.component_recovery_utils import (
    absorb_core1_layer,
    create_component_size_data_frame,
    filter_connected_components_by_size,
    filter_edgelist_by_read_count,
    find_clashing_umis,
    get_count_statistics,
    initialize_graph_statistics,
    name_components_with_umi_hashes_from_parquet,
    peel_core1_nodes,
    remove_clashing_umis,
    remove_umis,
    save_new_working_edgelist,
    write_hive_partitioned_edgelist_without_out_of_size_bound_components,
)
from pixelator.pna.graph.report import GraphStatistics

# Text that is not part of any path. It only shows up if injected SQL reads it.
_SENTINEL_TEXT = "NOT_AN_INT"
# Body of a separate file. Injected COPY reproduces it outside the parquet path.
_SECRET_TEXT = "SAMPLE-SECRET-MARKER\n"
_PANEL = "proxiome-v1-immuno-155-v1.1"


class _Paths:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.work = root / "work"
        self.work.mkdir()
        self.decoy = root / "incoming" / "decoy.parquet"
        self.decoy.parent.mkdir()
        self.edgelist = pl.DataFrame(
            {
                "umi1": [1, 2],
                "umi2": [3, 4],
                "read_count": [5, 6],
                "uei_count": [1, 1],
                "marker_1": ["m", "m"],
                "marker_2": ["n", "n"],
                "component": ["c1", "c1"],
            }
        )
        self.edgelist.write_parquet(self.decoy)
        self.sentinel = root / "sentinel.txt"
        self.sentinel.write_text(_SENTINEL_TEXT)
        self.secret = root / "private" / "other_sample.txt"
        self.secret.parent.mkdir()
        self.secret.write_text(_SECRET_TEXT)
        self.stolen = root / "copied.txt"
        self.assignments = root / "assignments.parquet"
        pl.DataFrame(
            {"umi": [1, 2, 3, 4], "component": ["c1", "c1", "c1", "c1"]}
        ).write_parquet(self.assignments)

    def _place(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A fixed reader opens this path as parquet. The bytes are a real table.
        # The attack is the name, which also passes the non-empty .parquet check.
        self.edgelist.write_parquet(path)
        return path

    def copy_break(self) -> Path:
        """Close the quoted path, copy another file, and comment out the rest."""
        quoted_secret = str(self.secret).replace("'", "''")
        quoted_stolen = str(self.stolen).replace("'", "''")
        return self._place(
            Path(
                f"{self.decoy}'); "
                f"COPY (SELECT content FROM read_text('{quoted_secret}')) "
                f"TO '{quoted_stolen}' (FORMAT CSV); --.parquet"
            )
        )

    def join_break(self) -> Path:
        """Keep following JOIN or GROUP BY lines and force a read of the sentinel."""
        subquery = (
            "(SELECT CAST(content AS INTEGER) AS bad "
            f"FROM read_text('{self.sentinel}'))"
        )
        return self._place(
            Path(
                f"{self.decoy}') e INNER JOIN {subquery} leak "
                "ON leak.bad = leak.bad --.parquet"
            )
        )

    def same_line_break(self) -> Path:
        """Inject before a GROUP BY that shares the path's line."""
        return self._place(
            Path(
                f"{self.decoy}') WHERE (SELECT CAST(content AS INTEGER) "
                f"FROM read_text('{self.sentinel}')) = 1 AND ('x.parquet"
            )
        )


def _run(fn) -> BaseException | None:
    try:
        fn()
    except Exception as exc:
        return exc
    return None


def _assert_path_was_data(fn, stolen: Path) -> None:
    error = _run(fn)
    message = "" if error is None else str(error)
    assert _SENTINEL_TEXT not in message
    assert not stolen.exists()


def test_graph_cli_does_not_run_sql_from_the_parquet_path(tmp_path: Path) -> None:
    """The graph command accepts the attacker's file, then must not run its name."""
    paths = _Paths(tmp_path)
    malicious = paths.copy_break()
    result = CliRunner().invoke(
        cli.main_cli,
        [
            "--cores",
            "1",
            "single-cell-pna",
            "graph",
            str(malicious),
            "--panel",
            _PANEL,
            "--output",
            str(paths.root / "out"),
        ],
    )
    output = result.output or ""
    exception = "" if result.exception is None else str(result.exception)
    assert _SENTINEL_TEXT not in output
    assert _SENTINEL_TEXT not in exception
    assert not paths.stolen.exists()


def test_symlink_to_a_quoted_path_is_not_resolved_into_sql(tmp_path: Path) -> None:
    """A clean symlink name must not be replaced by a target path that contains SQL."""
    paths = _Paths(tmp_path)
    target = paths.copy_break()
    link = paths.root / "incoming" / "sample.parquet"
    link.symlink_to(target)
    _assert_path_was_data(lambda: get_count_statistics(link), paths.stolen)


@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(
            lambda paths, malicious: get_count_statistics(malicious),
            id="get_count_statistics",
        ),
        pytest.param(
            lambda paths, malicious: initialize_graph_statistics(malicious),
            id="initialize_graph_statistics",
        ),
        pytest.param(
            lambda paths, malicious: find_clashing_umis(malicious, GraphStatistics()),
            id="find_clashing_umis",
        ),
        pytest.param(
            lambda paths, malicious: remove_umis(
                malicious,
                pl.Series("umi", [], dtype=pl.Int64),
                working_dir=paths.work,
            ),
            id="remove_umis",
        ),
        pytest.param(
            lambda paths, malicious: remove_clashing_umis(
                malicious, GraphStatistics(), working_dir=paths.work
            ),
            id="remove_clashing_umis",
        ),
        pytest.param(
            lambda paths, malicious: filter_edgelist_by_read_count(
                malicious, 1, GraphStatistics(), working_dir=paths.work
            ),
            id="filter_edgelist_by_read_count",
        ),
        pytest.param(
            lambda paths, malicious: refine_component(
                "c1", malicious, RefinementOptions()
            ),
            id="refine_component",
        ),
    ],
)
def test_copy_statement_in_the_path_does_not_run(tmp_path: Path, caller) -> None:
    paths = _Paths(tmp_path)
    malicious = paths.copy_break()
    _assert_path_was_data(lambda: caller(paths, malicious), paths.stolen)


@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(
            lambda paths, malicious: name_components_with_umi_hashes_from_parquet(
                malicious, working_dir=paths.work
            ),
            id="name_components_with_umi_hashes_from_parquet",
        ),
        pytest.param(
            lambda paths, malicious: (
                write_hive_partitioned_edgelist_without_out_of_size_bound_components(
                    malicious, 1, working_dir=paths.work
                )
            ),
            id="write_hive_partitioned_edgelist",
        ),
        pytest.param(
            lambda paths, malicious: create_component_size_data_frame(malicious),
            id="create_component_size_data_frame",
        ),
        pytest.param(
            lambda paths, malicious: filter_connected_components_by_size(
                malicious,
                (1, 10**9),
                pl.DataFrame(
                    {"component": [], "n_umi": []},
                    schema={"component": pl.Utf8, "n_umi": pl.UInt32},
                ),
                GraphStatistics(),
                working_dir=paths.work,
            ),
            id="filter_connected_components_by_size",
        ),
        pytest.param(
            lambda paths, malicious: absorb_core1_layer(
                malicious, paths.decoy, paths.work, GraphStatistics()
            ),
            id="absorb_core1_layer",
        ),
        pytest.param(
            lambda paths, malicious: save_new_working_edgelist(
                malicious, paths.assignments, "component", working_dir=paths.work
            ),
            id="save_new_working_edgelist",
        ),
    ],
)
def test_joined_sql_does_not_read_a_file_named_by_the_path(
    tmp_path: Path, caller
) -> None:
    paths = _Paths(tmp_path)
    malicious = paths.join_break()
    _assert_path_was_data(lambda: caller(paths, malicious), paths.stolen)


def test_peel_core1_nodes_does_not_read_a_file_named_by_the_path(
    tmp_path: Path,
) -> None:
    paths = _Paths(tmp_path)
    malicious = paths.same_line_break()
    _assert_path_was_data(
        lambda: peel_core1_nodes(malicious, paths.work, GraphStatistics()),
        paths.stolen,
    )
