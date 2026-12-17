"""Functions for annotating cell types.

Copyright © 2026 Pixelgen Technologies AB.
"""

from importlib import resources
from typing import List, Literal

import numpy as np
import pandas as pd
import scanpy as sc
import scipy
from anndata import AnnData
from scipy.stats import trim_mean
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier

from pixelator.common.statistics import clr_transformation
from pixelator.common.utils import logger

_DEFAULT_REFERENCE_PACKAGE = "pixelator.common"
_DEFAULT_REFERENCE_RESOURCE = "resources/pbmc_reference_celltype_annotations.h5ad"


def _load_default_reference() -> AnnData:
    """Load the bundled default PBMC reference AnnData from package resources."""
    resource = resources.files(_DEFAULT_REFERENCE_PACKAGE).joinpath(
        _DEFAULT_REFERENCE_RESOURCE
    )
    if not resource.is_file():
        raise FileNotFoundError(
            "Default cell type reference resource "
            f"'{_DEFAULT_REFERENCE_RESOURCE}' was not found in package "
            f"'{_DEFAULT_REFERENCE_PACKAGE}'. Ensure package data files are bundled "
            "correctly."
        )

    with resources.as_file(resource) as resource_path:
        return sc.read_h5ad(resource_path)


def annotate_cells(
    query: AnnData | pd.DataFrame,
    reference: AnnData | None = None,
    summarize_by_column: str | None = None,
    reference_groups: List[str] = ["celltype_l1", "celltype_l2"],
    method: Literal["nnls", "nmf", "scanpy"] = "nnls",
    min_prediction_score: float = 0.0,
    min_cells_per_celltype: int | None = None,
    n_cells_per_group: int | None = None,
    skip_normalization: bool = False,
    nmf_seed: int = 123,
    normalization_method: Literal["CLR", "LogNormalize"] = "CLR",
    predict_doublets: bool = False,
    min_doublet_score: float = 0.4,
) -> AnnData:
    """Annotate cell types transferring labels from a reference to a query.

    Transfers cell type annotations from an annotated reference
    :class:`~anndata.AnnData` to a query dataset using either two-stage
    feature-weighted non-negative least squares (``"nnls"``, default; ``"nmf"``
    is an alias) or PCA + KNN label transfer (``"scanpy"``). For each column in ``reference_groups``, a
    predicted label column ``<group>`` and a per-cell confidence column
    ``<group>_score`` (in ``[0, 1]``) are added to ``.obs`` on a copy of the
    input query containing all original features and counts.

    When ``skip_normalization=False``, both ``query`` and ``reference`` are
    normalized across all features before subsetting to shared markers:

    - ``"CLR"`` (default): Non-negative per-cell centered log-ratio
      transformation (:func:`pixelator.common.statistics.clr_transformation`
      with ``axis=1, non_negative=True``), matching Seurat's
      ``NormalizeData(..., normalization.method = "CLR", margin = 2)``.
    - ``"LogNormalize"``: Library-size normalization to ``1e4`` followed by
      ``log1p``.

    With ``method="nnls"`` (or ``"nmf"``), annotation proceeds in two stages:

    1. **Reference profile construction**: Up to ``n_cells_per_group`` cells
       per group are sampled from ``reference`` (groups with fewer than
       ``min_cells_per_celltype`` cells are excluded). Large groups (at least
       24 cells) are split into up to 3 k-means sub-clusters (merging clusters
       with fewer than 5 cells) so heterogeneous lineages are represented by
       their constituent modes. Sub-group centroids are estimated using a 15%
       trimmed mean, and markers are weighted by global root-F ratios
       (``sqrt(between_var / (within_var + 0.05))``, capped at the 95th
       percentile) before L2-normalizing each column of ``W``.
    2. **Stage 1 projection & Stage 2 fine-tuning**: Query profiles scaled by
       the global feature weights are projected onto ``W`` using L1-regularized
       NNLS (``L1 = 0.05``) via coordinate descent. Cells with negligible total
       projection (``< 1e-2``) are labeled ``"Unknown"`` with score ``0.0``.
       For remaining cells, projections are summed by parent group to obtain
       Stage 1 proportions ``prop``, and the top-2 candidate parent groups (if
       the runner-up has at least 25% of the top Stage 1 score) are compared
       using local root-F feature weights (capped at the 90th percentile) and
       a weighted dot product.
    3. **Prediction score**: Each cell's ``<group>_score`` combines its top
       Stage 1 proportion with its non-negative Pearson correlation ``r_fit``
       to the winning sub-centroid (``max(prop) * max(0, r_fit)``). When
       Stage 2 selects the runner-up, ``max(prop)`` is still the proportion of
       the top Stage 1 candidate rather than of the reported label. Cells
       scoring below ``min_prediction_score`` (when ``> 0``) are labeled
       ``"Unknown"``.
    4. **Doublet scoring** (optional, ``predict_doublets=True``): Evaluates
       heterotypic doublets on the first group in ``reference_groups`` by
       combining the weighted 1-centroid vs. 2-centroid ``R^2`` improvement
       between the top-2 parent sub-centroids with co-expression of up to 6
       mutually exclusive markers per candidate, adding ``doublet_score`` and
       ``doublet_pair`` (missing below ``min_doublet_score``). The marker
       expression cut-offs are calibrated for CLR-normalized data.

    With ``method="scanpy"``, PCA is fit on ``reference``, ``query`` is
    projected into the reference PCA space (centered by the reference mean),
    and labels are transferred with a distance-weighted 30-nearest-neighbor
    classifier using the L1 metric.

    Args:
        query: The unannotated target dataset.
        reference: The annotated reference dataset. If None, loads the bundled
            PBMC reference.
        summarize_by_column: If provided, summarizes annotations to the most
            common label per cluster/factor in this column, adding
            ``<group>_summary`` columns to ``.obs``.
        reference_groups: The columns in ``reference.obs`` containing the
            ground truth labels.
        normalization_method: Normalization method applied prior to annotation
            when ``skip_normalization=False``. Defaults to ``"CLR"``.
        method: Either ``"nnls"`` (two-stage F-weighted NNLS; ``"nmf"`` is an
            alias) or ``"scanpy"`` (PCA + KNN).
        min_prediction_score: Cells with prediction scores below this value
            (when ``> 0``) are labeled ``"Unknown"``.
        predict_doublets: If True and ``method`` is ``"nnls"``/``"nmf"``,
            compute heterotypic doublet scores and candidate pairs using the
            first group in ``reference_groups``, adding ``doublet_score`` and
            ``doublet_pair`` (categorical) columns to ``.obs``. Intended for
            CLR-normalized data; other normalizations can inflate the number
            of predicted doublets.
        min_doublet_score: Minimum doublet score required to report a candidate
            pair in ``doublet_pair``.
        min_cells_per_celltype: Minimum number of cells required in the
            reference data per cell type for annotation. Defaults to 5 for
            ``"nnls"``/``"nmf"``.
        n_cells_per_group: Maximum number of cells to sample per group for
            annotation. Defaults to 500 for ``"nnls"``/``"nmf"``.
        skip_normalization: If True, skips normalization prior to annotation.
        nmf_seed: Random seed for reproducibility in NNLS/NMF method.

    Returns:
        A copy of the query object with added ``<group>``, ``<group>_score``,
        and optional summary/doublet columns in ``.obs``.

    """
    if reference is None:
        reference = _load_default_reference()

    if not isinstance(reference, AnnData):
        raise TypeError("reference must be an AnnData object.")

    if isinstance(query, pd.DataFrame):
        query = AnnData(
            X=query.values,
            obs=pd.DataFrame(index=query.index),
            var=pd.DataFrame(index=query.columns),
        )

    if not isinstance(query, AnnData):
        raise TypeError("query must be an AnnData object or a Pandas DataFrame.")

    if not 0 <= min_prediction_score <= 1:
        raise ValueError("min_prediction_score must be between 0 and 1.")

    if not 0 <= min_doublet_score <= 1:
        raise ValueError("min_doublet_score must be between 0 and 1.")

    if method == "nmf":
        method = "nnls"

    if method not in ("nnls", "scanpy"):
        raise ValueError(
            f"Unsupported method: {method}. Supported methods are 'nnls', 'nmf', and 'scanpy'."
        )

    if predict_doublets and method == "scanpy":
        raise ValueError(
            "predict_doublets is only supported when method is 'nnls' (or 'nmf')."
        )

    if (
        predict_doublets
        and not skip_normalization
        and normalization_method == "LogNormalize"
    ):
        logger.warning(
            "Doublet prediction is calibrated for CLR-normalized data. Using it with "
            "normalization_method='LogNormalize' can inflate the number of predicted doublets."
        )

    for ref_group in reference_groups:
        if ref_group not in reference.obs.columns:
            raise KeyError(f"Column '{ref_group}' not found in reference.obs")

    reference_var_names = set(reference.var_names)
    shared_features = [
        feature for feature in query.var_names if feature in reference_var_names
    ]
    if not shared_features:
        raise ValueError("No overlapping features found between query and reference.")

    logger.debug(f"Found {len(shared_features)} overlapping features.")

    query_out = query.copy()
    query_tmp = query.copy()
    ref_tmp = reference.copy()

    if not skip_normalization:
        match normalization_method:
            case "CLR":
                logger.debug("Applying CLR normalization.")
                query_tmp.X = _apply_clr(query_tmp)
                ref_tmp.X = _apply_clr(ref_tmp)
            case "LogNormalize":
                logger.debug("Applying LogNormalize.")
                sc.pp.normalize_total(query_tmp, target_sum=1e4)
                sc.pp.log1p(query_tmp)
                sc.pp.normalize_total(ref_tmp, target_sum=1e4)
                sc.pp.log1p(ref_tmp)
            case _:
                raise ValueError(
                    f"Unsupported normalization_method: {normalization_method}. "
                    "Supported methods are 'CLR' and 'LogNormalize'."
                )

    query_tmp = query_tmp[:, shared_features].copy()
    ref_tmp = ref_tmp[:, shared_features].copy()

    match method:
        case "scanpy":
            if min_cells_per_celltype is not None:
                logger.warning(
                    "min_cells_per_celltype is not applicable for 'scanpy' method and will be ignored."
                )
            if n_cells_per_group is not None:
                logger.warning(
                    "n_cells_per_group is not applicable for 'scanpy' method and will be ignored."
                )
            annotated = _scanpy_annotation(
                query=query_tmp,
                reference=ref_tmp,
                groups=reference_groups,
                min_prediction_score=min_prediction_score,
            )
        case "nnls":
            if n_cells_per_group is None:
                n_cells_per_group = 500
            if min_cells_per_celltype is None:
                min_cells_per_celltype = 5
            annotated = _nnls_annotation(
                query=query_tmp,
                reference=ref_tmp,
                groups=reference_groups,
                min_prediction_score=min_prediction_score,
                predict_doublets=predict_doublets,
                min_doublet_score=min_doublet_score,
                n_cells_per_group=n_cells_per_group,
                min_cells_per_celltype=min_cells_per_celltype,
                seed=nmf_seed,
            )

    cols_to_copy = [
        *reference_groups,
        *(f"{group}_score" for group in reference_groups),
        *(["doublet_score", "doublet_pair"] if predict_doublets else []),
    ]
    for col in cols_to_copy:
        # Assign by position (obs_names may be duplicated) while keeping the dtype
        query_out.obs[col] = annotated.obs[col].array

    if summarize_by_column is not None:
        if summarize_by_column not in query_out.obs.columns:
            raise KeyError(f"Column '{summarize_by_column}' not found in query.obs")

        for ref_group in reference_groups:
            summary_df = (
                query_out.obs.groupby([summarize_by_column, ref_group], observed=False)
                .size()
                .reset_index(name="n")
            )
            summary_df = summary_df.sort_values("n", ascending=False).drop_duplicates(
                subset=[summarize_by_column]
            )

            mapping_dict = dict(
                zip(summary_df[summarize_by_column], summary_df[ref_group])
            )
            summary_col_name = f"{ref_group}_summary"
            query_out.obs[summary_col_name] = query_out.obs[summarize_by_column].map(
                mapping_dict
            )

    return query_out


def _apply_clr(adata: AnnData) -> np.ndarray:
    """Apply non-negative per-cell CLR normalization matching Seurat (margin = 2)."""
    X = adata.X.toarray() if scipy.sparse.issparse(adata.X) else np.asarray(adata.X)
    df = pd.DataFrame(X)
    return clr_transformation(df, axis=1, non_negative=True).to_numpy(dtype=np.float64)


def _scanpy_annotation(query, reference, groups, min_prediction_score):
    """Mimic Seurat's integration and label transfer (PCA + KNN)."""
    logger.debug("Running PCA and mapping query to reference space.")
    sc.tl.pca(reference, svd_solver="arpack")

    X_ref_pca = reference.obsm["X_pca"]
    pcs = reference.varm["PCs"]
    ref_mean = np.asarray(reference.X.mean(axis=0)).ravel()

    X_query_pca = np.asarray(query.X.dot(pcs)) - ref_mean.dot(pcs)

    for group in groups:
        logger.debug(f"Transferring labels for '{group}'.")

        knn = KNeighborsClassifier(n_neighbors=30, weights="distance", metric="l1")
        knn.fit(X_ref_pca, reference.obs[group].astype(str))

        predicted_labels = knn.predict(X_query_pca).astype(object)
        probs = knn.predict_proba(X_query_pca)
        max_probs = probs.max(axis=1)

        if min_prediction_score > 0:
            predicted_labels[max_probs < min_prediction_score] = "Unknown"

        query.obs[group] = predicted_labels.astype(str)
        query.obs[f"{group}_score"] = max_probs

    return query


def _project_nnls_l1(
    target: np.ndarray,
    W: np.ndarray,
    l1_penalty: float = 0.05,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> np.ndarray:
    """Solve non-negative least squares with L1 penalty via coordinate descent.

    Minimizes 0.5 * ||W h - y||_2^2 + l1_penalty * sum(h) subject to h >= 0
    for every column y of `target`, matching `RcppML::project(..., L1 = l1_penalty)`.

    Args:
        target: Matrix of shape (Features, Cells).
        W: Matrix of shape (Features, Subgroups).
        l1_penalty: L1 regularization penalty.
        max_iter: Maximum coordinate descent sweeps.
        tol: Convergence tolerance on max coefficient update.

    Returns:
        np.ndarray of shape (Subgroups, Cells).
    """
    G = W.T @ W
    B = W.T @ target - l1_penalty
    k, n = B.shape
    H = np.zeros((k, n), dtype=np.float64)
    if k == 0 or n == 0:
        return H
    diag = np.diag(G).copy()
    diag[diag == 0] = 1.0

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(k):
            grad = G[j, :] @ H - B[j, :]
            h_new = np.maximum(0.0, H[j, :] - grad / diag[j])
            delta = np.max(np.abs(h_new - H[j, :]))
            if delta > max_delta:
                max_delta = delta
            H[j, :] = h_new
        if max_delta < tol:
            break

    return H


def _nnls_annotation(
    query: AnnData,
    reference: AnnData,
    groups: List[str],
    min_prediction_score: float,
    predict_doublets: bool = False,
    min_doublet_score: float = 0.4,
    n_cells_per_group: int = 500,
    min_cells_per_celltype: int = 5,
    seed: int = 123,
) -> AnnData:
    """Two-stage F-weighted NNLS cell type annotation with optional doublet scoring."""
    ref_data = (
        reference.X.toarray()
        if scipy.sparse.issparse(reference.X)
        else np.asarray(reference.X)
    ).astype(np.float64)
    target_data = (
        query.X.toarray() if scipy.sparse.issparse(query.X) else np.asarray(query.X)
    ).astype(np.float64)

    # Transpose to Features x Cells to match R orientation
    ref_mat = ref_data.T
    q_mat = target_data.T
    n_cells = q_mat.shape[1]
    if n_cells == 0:
        for idx_group, group in enumerate(groups):
            query.obs[group] = np.empty(0, dtype=str)
            query.obs[f"{group}_score"] = np.empty(0, dtype=np.float64)
            if predict_doublets and idx_group == 0:
                query.obs["doublet_score"] = np.empty(0, dtype=np.float64)
                query.obs["doublet_pair"] = pd.Categorical([])
        return query

    # Pre-compute centered, L2-normalized query profiles for Pearson correlation `r_fit`
    q_centered = q_mat - q_mat.mean(axis=0, keepdims=True)
    q_centered = q_centered / (
        np.sqrt(np.sum(q_centered**2, axis=0, keepdims=True)) + 1e-8
    )

    for idx_group, group in enumerate(groups):
        logger.debug(f"Running NNLS annotation for '{group}'.")

        labels = reference.obs[group].astype(str).to_numpy()
        w_res = _get_w_matrix(
            ref_data=ref_mat,
            groups=labels,
            n_cells_per_group=n_cells_per_group,
            min_cells_per_celltype=min_cells_per_celltype,
            seed=seed,
        )

        W = w_res["W"]
        rm = w_res["row_means"]
        w_var = w_res["within_var"]
        fw = w_res["feature_weights"]
        parent_map = w_res["parent_map"]
        sub_names = w_res["sub_names"]
        u_parents = list(dict.fromkeys(parent_map[s] for s in sub_names))

        # Scale query features by global root-F weights and run Stage 1 NNLS
        weighted_target = q_mat * fw[:, None]
        proj_expr = _project_nnls_l1(weighted_target, W, l1_penalty=0.05)

        failed_cells = proj_expr.sum(axis=0) < 1e-2
        proj_expr[:, failed_cells] += 1e-8

        # Aggregate Stage 1 projections by parent group
        parent_to_sub_idx = {
            p: [i for i, s in enumerate(sub_names) if parent_map[s] == p]
            for p in u_parents
        }
        parent_proj = np.vstack(
            [proj_expr[parent_to_sub_idx[p], :].sum(axis=0) for p in u_parents]
        )

        col_sums = parent_proj.sum(axis=0, keepdims=True)
        col_sums[col_sums == 0] = 1.0
        prop = parent_proj / col_sums

        # Pre-compute centered, L2-normalized reference sub-centroids for `r_fit`
        rm_centered = rm - rm.mean(axis=0, keepdims=True)
        rm_centered = rm_centered / (
            np.sqrt(np.sum(rm_centered**2, axis=0, keepdims=True)) + 1e-8
        )
        cor_sub_mat = rm_centered.T @ q_centered

        # Stage 2: Pairwise local fine-tuning on top-2 candidate parent groups per cell
        k_cands = min(2, len(u_parents))
        min_rel_score = 0.25
        win_sub_indices = np.empty(n_cells, dtype=int)

        for i in range(n_cells):
            scores_i = proj_expr[:, i]
            if k_cands <= 1:
                win_sub_indices[i] = int(np.argmax(scores_i))
                continue

            best_sub_idx = np.array(
                [
                    idxs[0] if len(idxs) == 1 else idxs[int(np.argmax(scores_i[idxs]))]
                    for idxs in (parent_to_sub_idx[p] for p in u_parents)
                ],
                dtype=int,
            )
            parent_scores = parent_proj[:, i]
            ord_idx = np.argsort(-parent_scores, kind="mergesort")
            top_k = ord_idx[:k_cands]
            top_k = top_k[
                parent_scores[top_k] >= parent_scores[top_k[0]] * min_rel_score
            ]
            if len(top_k) <= 1:
                win_sub_indices[i] = int(best_sub_idx[ord_idx[0]])
                continue

            cand_sub_idx = best_sub_idx[top_k]
            sub_rm = rm[:, cand_sub_idx]

            local_b_var = np.var(sub_rm, axis=1, ddof=1)
            local_fw = np.sqrt(local_b_var / w_var)
            pos_mask = local_fw > 0
            if not np.any(pos_mask):
                win_sub_indices[i] = int(best_sub_idx[top_k[0]])
                continue

            cap_val = np.quantile(local_fw[pos_mask], 0.90)
            local_fw = np.minimum(local_fw, cap_val)

            sub_W = sub_rm * local_fw[:, None]
            sub_W = sub_W / (np.sqrt(np.sum(sub_W**2, axis=0, keepdims=True)) + 1e-8)
            sub_q = local_fw * q_mat[:, i]
            win_idx = int(np.argmax(sub_W.T @ sub_q))
            win_sub_indices[i] = int(best_sub_idx[top_k[win_idx]])

        predicted_labels = np.array(
            [parent_map[sub_names[idx]] for idx in win_sub_indices], dtype=object
        )

        prop_score = prop.max(axis=0)
        r_fit = np.maximum(0.0, cor_sub_mat[win_sub_indices, np.arange(n_cells)])
        prediction_score = prop_score * r_fit
        prediction_score[failed_cells] = 0.0

        if min_prediction_score > 0:
            predicted_labels[prediction_score < min_prediction_score] = "Unknown"
        predicted_labels[failed_cells] = "Unknown"

        query.obs[group] = predicted_labels.astype(str)
        query.obs[f"{group}_score"] = prediction_score

        if predict_doublets and idx_group == 0:
            doublet_scores, doublet_pairs = _compute_nnls_doublets(
                q_mat=q_mat,
                rm=rm,
                fw=fw,
                proj_expr=proj_expr,
                prop=prop,
                u_parents=u_parents,
                parent_to_sub_idx=parent_to_sub_idx,
                failed_cells=failed_cells,
                min_doublet_score=min_doublet_score,
            )
            query.obs["doublet_score"] = doublet_scores
            # Categorical, since an all-None object column cannot be written to h5ad
            query.obs["doublet_pair"] = pd.Categorical(doublet_pairs)

    return query


def _compute_nnls_doublets(
    q_mat: np.ndarray,
    rm: np.ndarray,
    fw: np.ndarray,
    proj_expr: np.ndarray,
    prop: np.ndarray,
    u_parents: List[str],
    parent_to_sub_idx: dict[str, List[int]],
    failed_cells: np.ndarray,
    min_doublet_score: float = 0.4,
) -> tuple[np.ndarray, List[str | None]]:
    """Compute heterotypic doublet scores and candidate cell type pairs."""
    n_cells = q_mat.shape[1]
    doublet_scores = np.zeros(n_cells, dtype=np.float64)
    doublet_pairs: List[str | None] = [None] * n_cells

    if len(u_parents) < 2:
        return doublet_scores, doublet_pairs

    for i in range(n_cells):
        if failed_cells[i]:
            continue

        scores_i = proj_expr[:, i]
        best_sub_idx = {
            p: (idxs[0] if len(idxs) == 1 else idxs[int(np.argmax(scores_i[idxs]))])
            for p, idxs in parent_to_sub_idx.items()
        }

        p_scores = prop[:, i]
        ord_p = np.argsort(-p_scores, kind="mergesort")
        p1 = u_parents[int(ord_p[0])]
        p2 = u_parents[int(ord_p[1])]
        prop2 = float(p_scores[int(ord_p[1])])

        if prop2 <= 0:
            continue

        sub1 = best_sub_idx[p1]
        sub2 = best_sub_idx[p2]

        # Weighted 1-centroid vs 2-centroid fit improvement
        y = fw * q_mat[:, i]
        x1 = fw * rm[:, sub1]
        x2 = fw * rm[:, sub2]
        b1 = max(0.0, float(np.sum(x1 * y) / (np.sum(x1**2) + 1e-8)))
        b2 = max(0.0, float(np.sum(x2 * y) / (np.sum(x2**2) + 1e-8)))
        rss1 = min(float(np.sum((y - b1 * x1) ** 2)), float(np.sum((y - b2 * x2) ** 2)))
        tss = float(np.sum((y - np.mean(y)) ** 2)) + 1e-8

        X = np.column_stack([x1, x2])
        XtX = X.T @ X
        Xty = X.T @ y
        det_XtX = XtX[0, 0] * XtX[1, 1] - XtX[0, 1] ** 2
        if det_XtX > 1e-8:
            w_2 = np.linalg.solve(XtX, Xty)
        else:
            w_2 = np.array([b1, 0.0])
        if w_2[0] < 0:
            w_2 = np.array([0.0, b2])
        if w_2[1] < 0:
            w_2 = np.array([b1, 0.0])
        rss2 = float(np.sum((y - X @ w_2) ** 2))
        delta_r2 = max(0.0, (rss1 - rss2) / tss)

        # Top-6 markers exclusive to sub1 over sub2 and vice versa
        rm1 = rm[:, sub1]
        rm2 = rm[:, sub2]
        m1_cands = np.where((rm1 > 1.5) & (rm2 < 1.1) & ((rm1 - rm2) > 1.2))[0]
        m2_cands = np.where((rm2 > 1.5) & (rm1 < 1.1) & ((rm2 - rm1) > 1.2))[0]

        if len(m1_cands) > 6:
            order1 = np.argsort(-((rm1[m1_cands] - rm2[m1_cands]) * fw[m1_cands]))
            m1_cands = m1_cands[order1[:6]]
        if len(m2_cands) > 6:
            order2 = np.argsort(-((rm2[m2_cands] - rm1[m2_cands]) * fw[m2_cands]))
            m2_cands = m2_cands[order2[:6]]

        if len(m1_cands) >= 4:
            r1 = np.clip(
                (q_mat[m1_cands, i] - rm2[m1_cands] - 0.3)
                / (rm1[m1_cands] - rm2[m1_cands]),
                0.0,
                1.5,
            )
            coexpr1 = float(np.mean(r1)) if np.sum(r1 > 0.15) >= 4 else 0.0
        else:
            coexpr1 = 0.0

        if len(m2_cands) >= 4:
            r2 = np.clip(
                (q_mat[m2_cands, i] - rm1[m2_cands] - 0.3)
                / (rm2[m2_cands] - rm1[m2_cands]),
                0.0,
                1.5,
            )
            coexpr2 = float(np.mean(r2)) if np.sum(r2 > 0.15) >= 4 else 0.0
        else:
            coexpr2 = 0.0

        coexpr_min = min(coexpr1, coexpr2)
        score_i = float(
            np.sqrt(min(1.0, 2.0 * prop2) * coexpr_min)
            * np.sqrt(min(1.0, delta_r2 / 0.12))
        )
        doublet_scores[i] = score_i
        if score_i >= min_doublet_score:
            doublet_pairs[i] = f"{p1} + {p2}"

    return doublet_scores, doublet_pairs


def _get_abundance_profiles(
    x: np.ndarray,
    groups: np.ndarray,
    max_subclusters: int = 3,
    min_subcluster_size: int = 12,
    seed: int = 123,
) -> dict:
    """Compute feature-weighted sub-clustered reference profiles for NNLS annotation."""
    groups = np.asarray(groups, dtype=str)
    ugroups = list(dict.fromkeys(groups))

    sub_groups = np.empty(len(groups), dtype=object)
    parent_map: dict[str, str] = {}

    for grp in ugroups:
        idx = np.where(groups == grp)[0]
        n_grp = len(idx)
        if n_grp >= min_subcluster_size * 2 and max_subclusters > 1:
            k = min(max_subclusters, n_grp // min_subcluster_size)
            sub_x = x[:, idx]
            try:
                km = KMeans(n_clusters=k, n_init=5, max_iter=20, random_state=seed)
                cl = km.fit_predict(sub_x.T) + 1
            except Exception:
                cl = np.ones(n_grp, dtype=int)

            unique_cl, counts_cl = np.unique(cl, return_counts=True)
            largest_cl = int(unique_cl[np.argmax(counts_cl)])
            for c_val, cnt in zip(unique_cl, counts_cl):
                if cnt < 5:
                    cl[cl == c_val] = largest_cl

            if len(np.unique(cl)) > 1:
                sub_ids = [f"{grp}__sub{c}" for c in cl]
                sub_groups[idx] = sub_ids
                for sid in dict.fromkeys(sub_ids):
                    parent_map[sid] = grp
            else:
                sub_groups[idx] = grp
                parent_map[grp] = grp
        else:
            sub_groups[idx] = grp
            parent_map[grp] = grp

    usub = list(dict.fromkeys(sub_groups))

    # 15% trimmed mean centroids
    row_means = np.column_stack(
        [
            trim_mean(x[:, sub_groups == sid], proportiontocut=0.15, axis=1)
            for sid in usub
        ]
    )

    # Pooled within-sub-group variance per marker
    within_vars = []
    for sid in usub:
        sub_x = x[:, sub_groups == sid]
        n_s = sub_x.shape[1]
        if n_s <= 1:
            within_vars.append(np.zeros(x.shape[0], dtype=np.float64))
        else:
            grp_mean = sub_x.mean(axis=1)
            var_s = np.maximum(
                0.0,
                (np.sum(sub_x**2, axis=1) - n_s * grp_mean**2) / (n_s - 1),
            )
            within_vars.append(var_s)

    within_var = np.nanmean(np.column_stack(within_vars), axis=1) + 0.05

    # Between-group variance and global root-F feature weights (capped at 95th percentile)
    if row_means.shape[1] > 1:
        between_var = np.var(row_means, axis=1, ddof=1)
    else:
        between_var = np.ones(row_means.shape[0], dtype=np.float64)

    feature_weights = np.sqrt(between_var / within_var)
    pos_mask = feature_weights > 0
    if not np.any(pos_mask):
        feature_weights = np.ones(row_means.shape[0], dtype=np.float64)
    else:
        cap_fw = np.quantile(feature_weights[pos_mask], 0.95)
        feature_weights = np.minimum(feature_weights, cap_fw)

    W = row_means * feature_weights[:, None]
    W = W / (np.sqrt(np.sum(W**2, axis=0, keepdims=True)) + 1e-8)

    return {
        "W": W,
        "row_means": row_means,
        "within_var": within_var,
        "feature_weights": feature_weights,
        "parent_map": parent_map,
        "sub_names": usub,
    }


def _get_w_matrix(
    ref_data: np.ndarray,
    groups: np.ndarray,
    n_cells_per_group: int = 500,
    min_cells_per_celltype: int = 5,
    seed: int = 123,
) -> dict:
    """Sample reference cells per group and compute feature-weighted abundance profiles.

    Args:
        ref_data: Reference data matrix (Features x Cells).
        groups: Array of group labels for each cell.
        n_cells_per_group: Maximum number of cells to sample per group.
        min_cells_per_celltype: Minimum number of cells required per group.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary returned by `_get_abundance_profiles`.
    """
    rng = np.random.default_rng(seed)
    df_groups = pd.DataFrame({"group": groups})

    counts = df_groups["group"].value_counts()
    valid_groups = counts[counts >= min_cells_per_celltype].index

    if len(valid_groups) == 0:
        raise ValueError(
            f"No groups have at least {min_cells_per_celltype} cells. Cannot perform annotation."
        )

    for excluded_group in set(counts.index) - set(valid_groups):
        logger.debug(
            f"Excluding group '{excluded_group}' with only {counts[excluded_group]} cells. "
            f"Minimum required number of cells is {min_cells_per_celltype}."
        )

    sampled_indices: list[int] = []
    for g in valid_groups:
        idx = df_groups[df_groups["group"] == g].index.to_numpy()
        sampled = rng.choice(idx, min(len(idx), n_cells_per_group), replace=False)
        sampled_indices.extend(int(i) for i in sampled)

    sampled_idx_arr = np.asarray(sampled_indices, dtype=int)
    sampled_data = ref_data[:, sampled_idx_arr]
    sampled_groups = df_groups.iloc[sampled_idx_arr]["group"].to_numpy()

    return _get_abundance_profiles(
        x=sampled_data,
        groups=sampled_groups,
        seed=seed,
    )
