"""Copyright © 2026 Pixelgen Technologies AB."""

import os
from pathlib import Path

import polars as pl
import psutil
import pytest
from joblib.externals.loky import get_reusable_executor, process_executor

from pixelator.common.duckdb_utils import connect_duckdb
from pixelator.pna.analysis_engine import (
    _LOKY_MAX_MEMORY_LEAK_SIZE,
    AnalysisManager,
    PerComponentTask,
)
from pixelator.pna.pixeldataset import PixelDatasetSaver, PNAPixelDataset


class ThreadProbeTask(PerComponentTask):
    """A task that reports the thread configuration of the worker it runs in."""

    TASK_NAME = "thread_probe_task"

    def run_from_component_id(self, component_id: str):
        """Run from component id.

        Args:
            component_id: Component id.
        """
        pl.DataFrame({"a": [1, 2, 3]}).group_by("a").len()
        with connect_duckdb() as con:
            duckdb_threads = con.execute(
                "SELECT current_setting('threads')"
            ).fetchone()[0]  # type: ignore
        return {
            "pid": os.getpid(),
            "polars_pool": pl.thread_pool_size(),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "duckdb_threads": duckdb_threads,
            "loky_max_memory_leak_size": process_executor._MAX_MEMORY_LEAK_SIZE,
        }


@pytest.mark.parametrize("previous_polars_max_threads", [None, "7"])
def test_parallel_workers_use_one_thread(monkeypatch, previous_polars_max_threads):
    """Verify each loky worker gets one Polars thread and one BLAS thread."""
    get_reusable_executor().shutdown(wait=True)
    monkeypatch.delenv("PIXELATOR_DUCKDB_THREADS", raising=False)
    if previous_polars_max_threads is None:
        monkeypatch.delenv("POLARS_MAX_THREADS", raising=False)
    else:
        monkeypatch.setenv("POLARS_MAX_THREADS", previous_polars_max_threads)
    parent_pool_size = pl.thread_pool_size()

    manager = AnalysisManager([ThreadProbeTask()], n_cores=2)  # type: ignore
    results = manager._execute_computations_in_parallel(
        [f"component{i}" for i in range(8)]
    )
    probes = [probe for _, probe in results]

    assert len(probes) == 8
    assert all(probe["pid"] != os.getpid() for probe in probes)
    assert len({probe["pid"] for probe in probes}) <= 2
    assert all(probe["polars_pool"] == 1 for probe in probes)
    assert all(probe["omp_num_threads"] == "1" for probe in probes)
    assert all(probe["duckdb_threads"] == 1 for probe in probes)
    assert all(
        probe["loky_max_memory_leak_size"] == _LOKY_MAX_MEMORY_LEAK_SIZE
        for probe in probes
    )
    assert "PIXELATOR_DUCKDB_THREADS" not in os.environ
    assert pl.thread_pool_size() == parent_pool_size
    assert os.environ.get("POLARS_MAX_THREADS") == previous_polars_max_threads


@pytest.mark.parametrize("previous_duckdb_threads", [None, "4"])
def test_single_job_does_not_leak_duckdb_threads_to_parent(
    monkeypatch, previous_duckdb_threads
):
    """With one job, joblib runs in the parent; the DuckDB pin must not outlive it."""
    if previous_duckdb_threads is None:
        monkeypatch.delenv("PIXELATOR_DUCKDB_THREADS", raising=False)
    else:
        monkeypatch.setenv("PIXELATOR_DUCKDB_THREADS", previous_duckdb_threads)
    # n_cores=None takes the parallel path with n_jobs from the available CPU count.
    monkeypatch.setattr(
        "pixelator.pna.analysis_engine.get_available_cpu_count", lambda: 1
    )

    manager = AnalysisManager([ThreadProbeTask()], n_cores=None)  # type: ignore
    results = manager._execute_computations_in_parallel(
        [f"component{i}" for i in range(4)]
    )
    probes = [probe for _, probe in results]

    assert len(probes) == 4
    assert all(probe["pid"] == os.getpid() for probe in probes)
    assert all(probe["duckdb_threads"] == 1 for probe in probes)
    assert os.environ.get("PIXELATOR_DUCKDB_THREADS") == previous_duckdb_threads


def test_parallel_workers_shut_down_when_generator_exits():
    """Loky workers are terminated once _execute_computations_in_parallel finishes."""
    manager = AnalysisManager([ThreadProbeTask()], n_cores=2)  # type: ignore

    first_run_pids = {
        probe["pid"]
        for _, probe in manager._execute_computations_in_parallel(
            [f"component{i}" for i in range(4)]
        )
    }
    assert all(pid != os.getpid() for pid in first_run_pids)
    assert not any(psutil.pid_exists(pid) for pid in first_run_pids)

    second_run_pids = {
        probe["pid"]
        for _, probe in manager._execute_computations_in_parallel(
            [f"component{i}" for i in range(4)]
        )
    }
    assert second_run_pids.isdisjoint(first_run_pids)
    assert not any(psutil.pid_exists(pid) for pid in second_run_pids)


class _MemoryErrorTask(PerComponentTask):
    """A task that simulates an out-of-memory error in a worker."""

    TASK_NAME = "memory_error_task"

    def run_from_component_id(self, component_id: str):
        """Raise MemoryError for the component."""
        raise MemoryError("simulated worker OOM")


def test_worker_shutdown_error_does_not_mask_resource_failure(monkeypatch):
    """A failing loky shutdown must not mask MemoryError or leak POLARS_MAX_THREADS."""
    from joblib.executor import MemmappingExecutor

    monkeypatch.setenv("POLARS_MAX_THREADS", "7")

    original_terminate = MemmappingExecutor.terminate

    def broken_terminate(self, kill_workers=False):
        if not kill_workers:
            raise RuntimeError("simulated shutdown error")
        return original_terminate(self, kill_workers=kill_workers)

    monkeypatch.setattr(MemmappingExecutor, "terminate", broken_terminate)

    manager = AnalysisManager([_MemoryErrorTask()], n_cores=2)  # type: ignore
    try:
        with pytest.raises(MemoryError, match="simulated worker OOM"):
            list(
                manager._execute_computations_in_parallel(
                    [f"component{i}" for i in range(4)]
                )
            )
        assert os.environ.get("POLARS_MAX_THREADS") == "7"
    finally:
        monkeypatch.setattr(MemmappingExecutor, "terminate", original_terminate)
        get_reusable_executor().shutdown(wait=True)


class FailingTask(PerComponentTask):
    """A task that simulates failure during execution."""

    TASK_NAME = "failing_task"

    def __init__(self, work_folder: Path | None = None):
        """Initialize the instance.

        Args:
            work_folder: Work folder.
        """
        super().__init__()
        self._setup_was_called = False
        self._teardown_was_called = False

    def setup(self) -> None:
        """Provide setup for tests.

        Returns:
            Result (None).
        """
        self._setup_was_called = True

    def teardown(self) -> None:
        """Provide teardown for tests.

        Returns:
            Result (None).
        """
        self._teardown_was_called = True

    def run_from_component_id(self, component_id: str):
        """Run from component id.

        Args:
            component_id: Component id.
        """
        raise RuntimeError("Simulated failure")


def test_tempfile_cleanup_on_failure(
    synthetic_analysis_pxl_dataset: PNAPixelDataset, tmp_path
):
    """Verify tempfile cleanup on failure.

    Args:
        tmp_path: tmp path.
        synthetic_analysis_pxl_dataset: Synthetic analysis pxl dataset.
    """
    mock_task = FailingTask()  # type: ignore
    # Setup and teardown run in the main process, so no worker pool is needed.
    manager = AnalysisManager([mock_task], n_cores=1)
    pna_pixel_filtered = synthetic_analysis_pxl_dataset.filter(
        components=synthetic_analysis_pxl_dataset.adata().obs.index[:2]
    )

    pxl_file_target = PixelDatasetSaver(pxl_dataset=pna_pixel_filtered).save(
        "PNA055_Sample07_S7", Path(tmp_path) / "layout.pxl"
    )
    try:
        dataset = manager.execute_from_path(pxl_file_target.path, pxl_file_target)
    except RuntimeError as e:
        assert mock_task._setup_was_called, "Setup was not called before failure."
        assert mock_task._teardown_was_called, "Teardown was not called after failure"
