"""Tests for cell type annotation.

Copyright © 2026 Pixelgen Technologies AB.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from scipy import sparse

from pixelator.common.annotate.annotate_celltype import (
    _load_default_reference,
    annotate_cells,
)

DATA_ROOT = Path(__file__).parent / "data"


def test_annotate_cells():
    adata = sc.read_h5ad(DATA_ROOT / "pbmc_test_celltype_annotations.h5ad")
    annotated_adata = annotate_cells(adata)

    # Note: the test fixture has Non-classical Mono cells labeled as "DC" in reference_celltype_1,
    # which the sub-clustered NNLS classifier correctly assigns to "Mono" (~88.2% overall, >93% excluding those).
    assert (
        annotated_adata.obs["reference_celltype_1"]
        == annotated_adata.obs["celltype_l1"]
    ).mean() > 0.85
    assert "celltype_l1_score" in annotated_adata.obs.columns
    assert "celltype_l2_score" in annotated_adata.obs.columns
    assert (annotated_adata.obs["celltype_l1_score"] >= 0).all()
    assert (annotated_adata.obs["celltype_l1_score"] <= 1).all()


def test_annotate_cells_preserves_all_features_and_counts():
    adata = sc.read_h5ad(DATA_ROOT / "pbmc_test_celltype_annotations.h5ad")
    extra_var = pd.DataFrame(index=["NON_SHARED_MARKER"])
    extra_X = np.zeros((adata.n_obs, 1), dtype=adata.X.dtype)
    adata_with_extra = AnnData(
        X=np.hstack([adata.X, extra_X]),
        obs=adata.obs.copy(),
        var=pd.concat([adata.var, extra_var]),
    )

    annotated = annotate_cells(
        adata_with_extra, reference_groups=["celltype_l1"], method="nnls"
    )
    assert list(annotated.var_names) == list(adata_with_extra.var_names)
    assert np.array_equal(annotated.X, adata_with_extra.X)


def test_annotate_cells_nmf_alias_and_threshold():
    adata = sc.read_h5ad(DATA_ROOT / "pbmc_test_celltype_annotations.h5ad")
    res_nnls = annotate_cells(adata, method="nnls", reference_groups=["celltype_l1"])
    res_nmf = annotate_cells(adata, method="nmf", reference_groups=["celltype_l1"])

    assert (res_nnls.obs["celltype_l1"] == res_nmf.obs["celltype_l1"]).all()
    assert np.allclose(
        res_nnls.obs["celltype_l1_score"], res_nmf.obs["celltype_l1_score"]
    )

    res_thresh = annotate_cells(
        adata,
        method="nnls",
        reference_groups=["celltype_l1"],
        min_prediction_score=0.8,
    )
    low_mask = res_thresh.obs["celltype_l1_score"] < 0.8
    assert (res_thresh.obs.loc[low_mask, "celltype_l1"] == "Unknown").all()


def test_annotate_cells_subtype_separation():
    ref = _load_default_reference()
    subtypes = ["CD4 TCM", "CD4 TEM", "Naive CD4 T"]
    query_sub = ref[ref.obs["celltype_l2"].isin(subtypes)].copy()
    annotated = annotate_cells(
        query_sub,
        reference=ref,
        reference_groups=["celltype_l1", "celltype_l2"],
        method="nnls",
    )
    accuracy = (
        annotated.obs["celltype_l2"].astype(str).to_numpy()
        == query_sub.obs["celltype_l2"].astype(str).to_numpy()
    ).mean()
    assert accuracy > 0.80


def test_annotate_cells_doublet_prediction():
    ref = _load_default_reference()
    cd4_idx = np.where(ref.obs["celltype_l1"] == "CD4 T")[0][0]
    mono_idx = np.where(ref.obs["celltype_l1"] == "Mono")[0][0]
    b_idx = np.where(ref.obs["celltype_l1"] == "B")[0][0]

    X_ref = ref.X.toarray() if sparse.issparse(ref.X) else np.asarray(ref.X)
    sim_X = np.vstack(
        [
            X_ref[cd4_idx],
            X_ref[mono_idx],
            X_ref[cd4_idx] + X_ref[mono_idx],
            X_ref[b_idx] + X_ref[cd4_idx],
        ]
    )
    query_dbl = AnnData(
        X=sim_X,
        obs=pd.DataFrame(
            index=[
                "singlet_cd4",
                "singlet_mono",
                "doublet_cd4_mono",
                "doublet_b_cd4",
            ]
        ),
        var=ref.var.copy(),
    )

    res = annotate_cells(
        query_dbl,
        reference=ref,
        reference_groups=["celltype_l1", "celltype_l2"],
        method="nnls",
        predict_doublets=True,
        min_doublet_score=0.4,
    )

    assert "doublet_score" in res.obs.columns
    assert "doublet_pair" in res.obs.columns
    assert pd.isna(res.obs.loc["singlet_cd4", "doublet_pair"])
    assert pd.isna(res.obs.loc["singlet_mono", "doublet_pair"])
    assert pd.notna(res.obs.loc["doublet_cd4_mono", "doublet_pair"])
    assert pd.notna(res.obs.loc["doublet_b_cd4", "doublet_pair"])
    assert res.obs.loc["doublet_cd4_mono", "doublet_score"] > 0.4
    assert res.obs.loc["doublet_b_cd4", "doublet_score"] > 0.4


def test_annotate_cells_doublets_scanpy_raises():
    ref = _load_default_reference()
    with pytest.raises(ValueError, match="predict_doublets"):
        annotate_cells(
            ref.copy(),
            reference=ref,
            method="scanpy",
            predict_doublets=True,
        )


def test_annotate_cells_scanpy_centers_query_by_reference_mean():
    ref = _load_default_reference()
    annotated = annotate_cells(
        ref.copy(),
        reference=ref.copy(),
        method="scanpy",
        reference_groups=["celltype_l1"],
        skip_normalization=True,
    )
    accuracy = (
        annotated.obs["celltype_l1"].astype(str).to_numpy()
        == ref.obs["celltype_l1"].astype(str).to_numpy()
    ).mean()
    assert accuracy > 0.99
    assert "celltype_l1_score" in annotated.obs.columns


def test_annotate_cells_scanpy_sparse_matches_dense():
    rng = np.random.default_rng(42)
    n_per_group = 40
    n_vars = 20
    offset = 100.0
    group_a = rng.normal(loc=offset + 0.0, scale=0.5, size=(n_per_group, n_vars))
    group_b = rng.normal(loc=offset + 3.0, scale=0.5, size=(n_per_group, n_vars))
    X = np.vstack([group_a, group_b]).astype(np.float32)
    obs = pd.DataFrame(
        {"celltype": ["A"] * n_per_group + ["B"] * n_per_group},
        index=[f"c{i}" for i in range(2 * n_per_group)],
    )
    var = pd.DataFrame(index=[f"m{j}" for j in range(n_vars)])

    ref_dense = AnnData(X=X.copy(), obs=obs.copy(), var=var.copy())
    query_dense = AnnData(X=X.copy(), obs=pd.DataFrame(index=obs.index), var=var.copy())
    res_dense = annotate_cells(
        query_dense,
        reference=ref_dense,
        method="scanpy",
        reference_groups=["celltype"],
        skip_normalization=True,
    )

    ref_sparse = AnnData(X=sparse.csr_matrix(X.copy()), obs=obs.copy(), var=var.copy())
    query_sparse = AnnData(
        X=sparse.csr_matrix(X.copy()),
        obs=pd.DataFrame(index=obs.index),
        var=var.copy(),
    )
    res_sparse = annotate_cells(
        query_sparse,
        reference=ref_sparse,
        method="scanpy",
        reference_groups=["celltype"],
        skip_normalization=True,
    )

    expected = obs["celltype"].to_numpy()
    assert (res_dense.obs["celltype"].to_numpy() == expected).all()
    assert (res_sparse.obs["celltype"].to_numpy() == expected).all()
