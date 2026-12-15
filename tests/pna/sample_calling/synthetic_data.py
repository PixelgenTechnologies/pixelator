"""Synthetic hashed pool used by the sample calling tests.

The pool has ``N_CELLS`` cells spread evenly over four hashing indices. Only
indices 1-3 are mapped to samples, so the cells with index 4 are undetermined
by construction.

Copyright © 2026 Pixelgen Technologies AB.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl

from pixelator import __version__
from pixelator.common.config import AntibodyPanelMetadata
from pixelator.pna.anndata import pna_edgelist_to_anndata
from pixelator.pna.config.panel import PNAAntibodyPanel
from pixelator.pna.pixeldataset.io import PixelFileWriter
from pixelator.testing import generate_edgelist

POOL_NAME = "synthetic_pool"
SAMPLE_NAMES = ["PBMC", "Raji", "Jurkat"]
HASH_INDICES = [1, 2, 3, 4]
HASHING_BASES = ["B2M", "CD29"]
ALL_HASHING_ANTIBODIES = {
    f"{base}-{index}" for base in HASHING_BASES for index in HASH_INDICES
}

N_PER_INDEX = 4
N_CELLS = N_PER_INDEX * len(HASH_INDICES)
N_UNDETERMINED = N_PER_INDEX
ENRICHMENT_THRESHOLD = 10.0

_REGULAR_MARKERS = ["B2M", "CD29", "MarkerA", "MarkerB", "MarkerC", "MarkerD"]


def _dna(i: int, prefix: str) -> str:
    """Build a unique length-10 dna sequence from an integer."""
    suffix = "".join("ACGT"[(i >> (2 * k)) & 3] for k in range(3))
    return f"{prefix}{suffix}"


def build_panel(
    marker_ids: list[str], hashing: set[str], name: str = "hashing"
) -> PNAAntibodyPanel:
    """Build a panel of the given markers, flagging those in ``hashing`` as hashing."""
    panel_df = pd.DataFrame(
        {
            "marker_id": marker_ids,
            "control": [False] * len(marker_ids),
            "sequence_1": [_dna(i, "ACGTACG") for i in range(len(marker_ids))],
            "sequence_2": [_dna(i, "TGCATGC") for i in range(len(marker_ids))],
            "sample_hashing": ["yes" if m in hashing else "no" for m in marker_ids],
        }
    ).set_index("marker_id")
    return PNAAntibodyPanel.from_metadata(
        df=panel_df,
        metadata=AntibodyPanelMetadata(name=name, version="0.1.0"),
    )


def build_hashing_panel() -> PNAAntibodyPanel:
    """Build a panel with regular markers and indexed hashing markers."""
    hashing_ids = [
        f"{base}-{index}" for base in HASHING_BASES for index in HASH_INDICES
    ]
    return build_panel(
        [*_REGULAR_MARKERS, *hashing_ids], set(hashing_ids), name="test-hashing-panel"
    )


def write_pxl(
    path: Path, edgelist: pl.DataFrame, panel: PNAAntibodyPanel, metadata: dict
) -> Path:
    """Write a pxl file with the edgelist, panel, metadata and the count matrix they give."""
    with PixelFileWriter(path) as writer:
        writer.write_metadata(metadata)
        writer.write_edgelist(edgelist)
        writer.write_panel(panel)
        writer.write_adata(pna_edgelist_to_anndata(writer.get_connection(), panel))
    return path


def write_input_pxl(
    path: Path,
    edges: list[tuple],
    panel: PNAAntibodyPanel,
    *,
    uei_count: bool = False,
) -> Path:
    """Write a pool of (umi1, umi2, marker_1, marker_2, component) edges as an input pxl.

    Every edge has one read, and one UEI when ``uei_count`` is set.
    """
    edgelist = pl.DataFrame(
        edges,
        schema=["umi1", "umi2", "marker_1", "marker_2", "component"],
        orient="row",
    ).with_columns(
        pl.col("umi1", "umi2").cast(pl.UInt64),
        read_count=pl.lit(1, dtype=pl.UInt32),
    )
    if uei_count:
        edgelist = edgelist.with_columns(uei_count=pl.lit(1, dtype=pl.UInt32))
    return write_pxl(
        path, edgelist, panel, {"sample_name": "input", "version": "0.1.0"}
    )


def write_synthetic_hashed_pxl(directory: Path) -> Path:
    """Write the synthetic pool pxl file to ``directory``."""
    panel = build_hashing_panel()
    edgelist = generate_edgelist(
        n_cells=N_CELLS,
        n_nodes=300,
        n_edges=1200,
        min_neighbors=20,
        panel=panel,
        n_crossing_edges=0,
        hashing_fraction=0.8,
        rng=0,
    )
    edgelist = edgelist.with_columns(uei_count=pl.lit(1, dtype=pl.UInt32)).select(
        "umi1", "umi2", "read_count", "uei_count", "marker_1", "marker_2", "component"
    )
    return write_pxl(
        directory / f"{POOL_NAME}.pxl",
        edgelist,
        panel,
        {
            "sample_name": POOL_NAME,
            "version": __version__,
            "technology": "single-cell-pna",
            "panel_name": panel.name,
            "panel_version": panel.version,
        },
    )


def write_synthetic_samplesheet(directory: Path) -> Path:
    """Write a samplesheet mapping the first three hash indices to samples."""
    path = directory / "samplesheet.csv"
    rows = [
        f"{POOL_NAME},{sample},{index}"
        for sample, index in zip(SAMPLE_NAMES, HASH_INDICES)
    ]
    path.write_text("pool,sample,hash_index\n" + "\n".join(rows) + "\n")
    return path
