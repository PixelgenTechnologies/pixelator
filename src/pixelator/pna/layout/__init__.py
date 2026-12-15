"""Generate layouts for components in a Pixel dataset.

Copyright © 2024 Pixelgen Technologies AB.
"""

import itertools
import os
import tempfile
from pathlib import Path, PurePath
from typing import Iterable

import pandas as pd
import polars as pl
import pyarrow as pa

from pixelator.common.graph.backends.protocol import SupportedLayoutAlgorithm
from pixelator.pna import read
from pixelator.pna.analysis_engine import (
    PerComponentTask,
)
from pixelator.pna.graph import PNAGraph
from pixelator.pna.layout.qc import (
    compute_layout_qc,
    filter_components_by_layout_qc,
    layout_passes_qc,
    summarize_layout_qc,
)
from pixelator.pna.pixeldataset import PNAPixelDataset
from pixelator.pna.pixeldataset.io import PixelFileWriter, PxlFile

_LAYOUT_FILE_SUFFIX = "_layout.parquet"


def _layout_file_name(component_id: str) -> str:
    """Return the work folder file name used for the layout of ``component_id``.

    The component id is read from the input pxl file, so it must be a single
    plain path segment for the file to stay inside the work folder.

    Raises:
        ValueError: If the component id is not a single plain path segment.
    """
    separators = {"/", os.sep} | ({os.altsep} if os.altsep else set())
    if (
        not isinstance(component_id, str)
        or component_id in {"", ".", ".."}
        or "\x00" in component_id
        or any(sep in component_id for sep in separators)
    ):
        raise ValueError(
            f"Invalid component id {component_id!r}: component ids must be a "
            "single path segment without path separators."
        )
    file_name = f"{component_id}{_LAYOUT_FILE_SUFFIX}"
    pure_name = PurePath(file_name)
    if pure_name.anchor or pure_name.parts != (file_name,):
        raise ValueError(
            f"Invalid component id {component_id!r}: component ids must be a "
            "single path segment without path separators."
        )
    return file_name


class CreateLayout(PerComponentTask):
    """Run one or more layout algorithms on a component."""

    TASK_NAME = "layout"

    def __init__(
        self,
        layout_algorithms: list[SupportedLayoutAlgorithm],
        algorithm_kwargs: dict | None = None,
    ) -> None:
        """Create a new CreateLayout instance.

        Args:
            layout_algorithms: The layout algorithms to run.
            algorithm_kwargs: Additional keyword arguments to pass to the layout algorithms.
        """
        super().__init__()
        self._layout_algorithms = layout_algorithms
        self._algorithm_kwargs = algorithm_kwargs or {}
        self.pxl_dataset: PNAPixelDataset | None = None
        self._work_folder: Path | None = None

    def setup(self) -> None:
        """Setup the analysis before running on any components."""  # noqa: D401
        self._work_folder = Path(tempfile.mkdtemp(prefix="pixelator_layout_work_"))

    def teardown(self) -> None:
        """Teardown the analysis after running on all components."""
        if self._work_folder and self._work_folder.exists():
            for file in self._work_folder.iterdir():
                file.unlink()
            self._work_folder.rmdir()

    def get_work_folder(self) -> Path | None:
        """Get the work folder used for temporary files during analysis."""
        return self._work_folder

    def set_dataset(self, pxl_file_path: Path):
        """Specify a dataset to enable analysis being run directly from component IDs."""
        self.pxl_dataset = read(pxl_file_path)

    def run_from_component_id(self, component_id: str):
        """Run the layout on a component specified by its ID.

        This only works when the pxl_dataset is set so that components
        are directly accessible through their IDs.

        Args:
            component_id: The id of the component.

        Returns:
            a LazyFrame containing the layout data.
        """
        edgelist = (
            self.pxl_dataset.filter(components=[component_id])  # type: ignore
            .edgelist()
            .to_record_batches()
        )
        res = self.run_on_component_edgelist(edgelist, component_id)
        return res

    def run_on_component_graph(
        self, component: PNAGraph, component_id: str
    ) -> list[str]:
        """Run the layout on a component.

        Args:
            component: The component graph to run the analysis on.
            component_id: The id of the component.

        Returns:
            Name of the parquet file containing the layout data.

        Raises:
            TypeError: If the component is not a Graph or a LazyFrame.
            ValueError: If the component id is not a single plain path segment.
        """
        file_name = _layout_file_name(component_id)
        if self._work_folder is None:
            raise RuntimeError(
                "Work folder is not set up. Clean call setup before running the task."
            )
        tmp_file_path = self._work_folder / file_name

        results = []
        for algo in self._layout_algorithms:
            # TODO to get things working working with setting a different
            # k for pmgs w need to pass the weights from here, or change
            # the code in pixelator to have that as a parameter
            layout = component.layout_coordinates(
                algo,
                get_node_marker_matrix=False,
                **self._algorithm_kwargs,
            )
            layout["component"] = component_id
            layout["graph_projection"] = "full"
            layout["layout"] = algo
            results.append(layout)

        concatenated = pd.concat(results, axis=0).reset_index(drop=True)
        concatenated.to_parquet(tmp_file_path)

        return [str(tmp_file_path)]

    def run_on_component_edgelist(
        self, component: pa.RecordBatch | pl.LazyFrame, component_id: str
    ) -> list[str]:
        """Run the layout on a component.

        Args:
            component: The component to run the analysis on. Either a Graph or a LazyFrame.
            component_id: The id of the component.

        Returns:
            Name of the parquet file containing the layout data.
        """
        if isinstance(component, pl.LazyFrame):
            graph = PNAGraph.from_edgelist(component)
        else:
            graph = PNAGraph.from_record_batches(component)
        result = self.run_on_component_graph(graph, component_id)

        return result

    def concatenate_data(self, data: Iterable[str]) -> list[str]:
        """Concatenate the data. Override this if you need custom concatenation behavior."""
        return list(itertools.chain.from_iterable(data))

    def add_to_pixel_file(self, data: list[str], pxl_file_target: PxlFile) -> None:
        """Add the data in the right place in the pxl_dataset."""
        paths = [Path(fname) for fname in data]
        with PixelFileWriter(pxl_file_target.path) as writer:
            writer.write_layouts(paths)

        for fname in data:
            os.remove(Path(fname))


__all__ = [
    "CreateLayout",
    "compute_layout_qc",
    "filter_components_by_layout_qc",
    "layout_passes_qc",
    "summarize_layout_qc",
]
