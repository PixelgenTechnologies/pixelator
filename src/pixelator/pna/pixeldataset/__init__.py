"""PNA Pixel Dataset.

This package defines the high-level
:class:`~pixelator.pna.pixeldataset.dataset.PNAPixelDataset` API and the
modality helpers (:class:`~pixelator.pna.pixeldataset.edgelist.Edgelist`,
:class:`~pixelator.pna.pixeldataset.proximity.Proximity`,
:class:`~pixelator.pna.pixeldataset.layouts.Layouts`)
used to read filtered views of data stored in ``.pxl`` DuckDB files.

:class:`~pixelator.pna.pixeldataset.precomputed_layouts.PreComputedLayouts`
(from :meth:`~pixelator.pna.pixeldataset.PNAPixelDataset.precomputed_layouts`)
is deprecated; use :meth:`~pixelator.pna.pixeldataset.PNAPixelDataset.layouts`
instead.

Low-level access to those files (``PxlFile``, ``Query``, ``PixelDataViewer``, writers, and
:class:`~pixelator.pna.pixeldataset.io.anndata_helper.AnnDataHelper`) lives under
``pixelator.pna.pixeldataset.io``; see that package’s module documentation for the IO-layer
diagrams.

.. rubric:: Architecture (dataset layer)

:class:`~pixelator.pna.pixeldataset.dataset.PNAPixelDataset` is the façade: it holds a
:class:`~pixelator.pna.pixeldataset.io.pixel_data_viewer.PixelDataViewer` that maps sample
names to on-disk ``PxlFile`` instances, and it constructs an
:class:`~pixelator.pna.pixeldataset.io.anndata_helper.AnnDataHelper` that shares that viewer.

- ``read()`` / ``from_pxl_files()`` build a ``PixelDataViewer`` from paths or ``PxlFile``
  objects, then wrap it in ``PNAPixelDataset``.
- ``adata()`` delegates to ``AnnDataHelper.read_adata()`` (which opens the viewer’s DuckDB
  session and runs queries built via ``QueryBuilder`` in the IO package).
- ``edgelist()``, ``proximity()``, and ``layouts()`` take the same ``view`` and
  reuse the dataset’s ``AnnDataHelper`` so AnnData-backed joins stay consistent with the
  active filters. ``precomputed_layouts()`` is deprecated.
- ``metadata()`` queries DuckDB through ``view.open()`` and ``Query`` directly.
- ``filter()`` returns a new ``PNAPixelDataset`` with a narrowed ``PixelDataViewer`` (when
  filtering samples) and updated active components/markers, rebuilding ``AnnDataHelper``
  accordingly.

.. rubric:: Combining files with different panel patches

When a dataset spans several ``.pxl`` files whose antibody panels differ only in patch
version (for example a marker renamed from ``CD3`` to ``CD3E``), the viewer aligns them with
:func:`~pixelator.pna.config.panel.align.align_panels`. Marker ids in ``edgelist()``,
``proximity()`` and ``adata()`` (``var`` index, ``X`` columns, ``obsm`` columns and the
``original_hash_counts_*`` columns of ``obs``) take the newest name, and the panel columns
of ``adata().var`` take the newest panel values. ``adata().uns`` has no ``panel_metadata``,
as files written by newer versions do not store it there. Files are left as stored, with a warning, when a panel is missing or cannot be
read, or when the panels cannot be aligned.

Panels that disagree on a marker cannot be combined safely: a marker id with different
sequences, or a sequence pair with different marker ids in panels of different products.
Loading such files raises :class:`~pixelator.pna.config.panel.align.PanelConflictError`.
Pass ``force=True`` to ``read()`` or
:meth:`~pixelator.pna.pixeldataset.dataset.PNAPixelDataset.from_pxl_files` to load them
with a warning anyway, with markers matched on their sequences. ``adata()`` keeps only
the markers that are in all samples, and warns about the ones it drops.

.. rubric:: Dependency overview (ASCII)

.. code-block:: none

    pixeldataset
    ┌────────────────────┐         ┌────────────────────┐
    │ PNAPixelDataset    ├─owns───▶│ PixelDataViewer    │
    └─────────┬──────────┘         └─────────┬──────────┘
              │                              │
              │ builds                       │ maps to PxlFile; open() → session
              ▼                              │
    ┌────────────────────┐                   │
    │ AnnDataHelper      ├─uses──────────────┘
    └────────────────────┘

    ┌────────────────────┐
    │ Edgelist           ├──┐
    │ Proximity          │  ├── view + shared AnnDataHelper (from PNAPixelDataset)
    │ Layouts            │  │
    │ PreComputedLayouts ├──┘  (deprecated; use Layouts)
    └────────────────────┘

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

from pathlib import Path

from pixelator.pna.pixeldataset.config import PixelDatasetConfig
from pixelator.pna.pixeldataset.dataset import PNAPixelDataset
from pixelator.pna.pixeldataset.edgelist import Edgelist
from pixelator.pna.pixeldataset.io import NullPxlFileError, PxlFile, reject_null_pxl
from pixelator.pna.pixeldataset.layouts import Layouts
from pixelator.pna.pixeldataset.precomputed_layouts import PreComputedLayouts
from pixelator.pna.pixeldataset.proximity import Proximity, ProximityTensor
from pixelator.pna.pixeldataset.saver import PixelDatasetSaver
from pixelator.pna.pixeldataset.types import Component


def read(
    paths: Path | list[Path] | str | list[str], force: bool = False
) -> PNAPixelDataset:
    """Read data from one or more ``.pxl`` files.

    Args:
        paths: One or more paths to ``.pxl`` files. A single path or a list of
            paths may be passed. Each path may be a ``pathlib.Path`` or ``str``.
        force: Load files whose antibody panels have conflicting markers, with a
            warning, instead of raising.

    Returns:
        The data from the ``.pxl`` file(s).

    Raises:
        duckdb.IOException: If a file is not a DuckDB database file.
        NullPxlFileError: If a file is a null pxl file. The message includes the
            stored reason. An upstream step produced no usable data for that sample.
        ValueError: If a file is not a valid ``.pxl`` file, if a sample name cannot
            be determined from file metadata, or if a null file has no reason.
        FileNotFoundError: If any path does not exist on disk.
        PanelConflictError: If the antibody panels of the files have conflicting
            markers and ``force`` is not set.
    """
    if not paths:
        raise ValueError(
            "No paths provided to read function, did you pass an empty list?"
        )
    if not isinstance(paths, list):
        paths = [paths]  # type: ignore
    normalized_paths = [Path(p) for p in paths]  # type: ignore
    for path in normalized_paths:
        reject_null_pxl(PxlFile(path))
    return PNAPixelDataset.from_pxl_files(normalized_paths, force=force)


__all__ = [
    "Component",
    "Edgelist",
    "Layouts",
    "NullPxlFileError",
    "PixelDatasetConfig",
    "PixelDatasetSaver",
    "PNAPixelDataset",
    "PreComputedLayouts",
    "Proximity",
    "ProximityTensor",
]
