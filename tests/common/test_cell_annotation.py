"""Tests for cell type annotation.

Copyright © 2026 Pixelgen Technologies AB.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from scipy import sparse
from sklearn.model_selection import StratifiedKFold

from pixelator.common.annotate.annotate_celltype import (
    _load_default_reference,
    annotate_cells,
)

DATA_ROOT = Path(__file__).parent / "data"


def test_annotate_cells():
    adata = sc.read_h5ad(DATA_ROOT / "pbmc_test_celltype_annotations.h5ad")
    annotated_adata = annotate_cells(adata)

    expected = annotated_adata.obs["reference_celltype_1"].astype(str)
    correct = expected == annotated_adata.obs["celltype_l1"].astype(str)
    assert correct.mean() > 0.90
    # DCs are few and easily confused with monocytes, so check them separately. Those
    # labeled "DC" in reference_celltype_2 are activated DCs without a resolved subtype.
    assert correct[expected == "DC"].mean() > 0.80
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


# Granulocytes have fewer cells than there are folds, which is fine here
@pytest.mark.filterwarnings("ignore:The least populated class:UserWarning")
def test_annotate_cells_held_out_accuracy():
    """Annotate each reference cell using a reference that does not contain it."""
    ref = _load_default_reference()
    groups = ["celltype_l1", "celltype_l2"]
    truth = ref.obs[groups].astype(str)
    predicted = pd.DataFrame(index=ref.obs_names, columns=groups, dtype=object)

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for train_idx, test_idx in folds.split(ref.X, truth["celltype_l1"]):
        annotated = annotate_cells(
            ref[test_idx].copy(),
            reference=ref[train_idx].copy(),
            reference_groups=groups,
        )
        predicted.iloc[test_idx] = annotated.obs[groups].astype(str).to_numpy()

    accuracy = (predicted == truth).mean()
    assert accuracy["celltype_l1"] > 0.93
    assert accuracy["celltype_l2"] > 0.80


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


@pytest.mark.parametrize("min_doublet_score, any_pairs", [(0.4, True), (1.0, False)])
def test_annotate_cells_doublets_can_be_saved(tmp_path, min_doublet_score, any_pairs):
    adata = sc.read_h5ad(DATA_ROOT / "pbmc_test_celltype_annotations.h5ad")
    annotated = annotate_cells(
        adata,
        reference_groups=["celltype_l1"],
        predict_doublets=True,
        min_doublet_score=min_doublet_score,
    )
    assert annotated.obs["doublet_pair"].notna().any() == any_pairs

    annotated.write_h5ad(tmp_path / "annotated.h5ad")
    saved = sc.read_h5ad(tmp_path / "annotated.h5ad")
    pd.testing.assert_series_equal(
        saved.obs["doublet_pair"].isna(), annotated.obs["doublet_pair"].isna()
    )


@pytest.mark.parametrize(
    "normalization_method, warns", [("CLR", False), ("LogNormalize", True)]
)
def test_annotate_cells_doublets_normalization_warning(
    caplog, normalization_method, warns
):
    adata = sc.read_h5ad(DATA_ROOT / "pbmc_test_celltype_annotations.h5ad")
    with caplog.at_level(logging.WARNING):
        annotate_cells(
            adata[:10].copy(),
            reference_groups=["celltype_l1"],
            normalization_method=normalization_method,
            predict_doublets=True,
        )
    assert ("calibrated for CLR-normalized data" in caplog.text) == warns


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


def test_annotate_cells_empty_query_and_no_shared_features():
    ref = _load_default_reference()

    empty_query = ref[:0].copy()
    annotated_empty = annotate_cells(
        empty_query,
        reference=ref,
        reference_groups=["celltype_l1"],
        predict_doublets=True,
    )
    assert annotated_empty.n_obs == 0
    assert list(annotated_empty.obs.columns[-4:]) == [
        "celltype_l1",
        "celltype_l1_score",
        "doublet_score",
        "doublet_pair",
    ]

    disjoint_query = ref[:5].copy()
    disjoint_query.var_names = [f"unmatched_{i}" for i in range(disjoint_query.n_vars)]
    with pytest.raises(ValueError, match="No overlapping features"):
        annotate_cells(disjoint_query, reference=ref, reference_groups=["celltype_l1"])
