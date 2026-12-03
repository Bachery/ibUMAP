# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, the ibUMAP authors.
#
# Parts of this file are adapted from umap-learn (BSD-3-Clause,
# Copyright (c) 2017, Leland McInnes). See THIRD_PARTY_NOTICES.md.

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from warnings import warn

import numpy as np
from scipy.sparse import issparse
from sklearn.metrics import pairwise_distances
from sklearn.utils import check_random_state
from umap.umap_ import DISCONNECTION_DISTANCES, fuzzy_simplicial_set, nearest_neighbors

import umap.distances as dist
import umap.sparse as umap_sparse
from pynndescent.distances import named_distances as pynn_named_distances
from pynndescent.sparse import sparse_named_distances as pynn_sparse_named_distances


# umap-learn's ``UMAP.fit`` computes all pairwise distances instead of running
# NN-Descent when ``X.shape[0] < 4096`` and ``force_approximation_algorithm`` is
# false (strict ``<``; umap-learn 0.5.x).
EXACT_KNN_MAX_SAMPLES_EXCLUSIVE = 4096
CPU_KNN_METHOD_EXACT = "exact"
CPU_KNN_METHOD_NN_DESCENT = "nn_descent"


def resolve_cpu_knn_method(
    n_samples: int, force_approximation_algorithm: bool = False
) -> str:
    """Return the nearest-neighbor branch that umap-learn's ``UMAP.fit`` takes.

    ``"exact"`` (full pairwise distance matrix) for fewer than 4,096 samples
    unless ``force_approximation_algorithm`` is set, ``"nn_descent"`` otherwise.
    """
    if (
        int(n_samples) < EXACT_KNN_MAX_SAMPLES_EXCLUSIVE
        and not bool(force_approximation_algorithm)
    ):
        return CPU_KNN_METHOD_EXACT
    return CPU_KNN_METHOD_NN_DESCENT


def _input_distance_func(X, metric, sparse_data: bool, input_distance_func=None):
    """Resolve the distance function as ``UMAP._validate_parameters`` does."""
    if input_distance_func is not None:
        return input_distance_func
    if callable(metric):
        return metric
    if metric == "hellinger" and X.min() < 0:
        raise ValueError("Metric 'hellinger' does not support negative values")
    if metric in dist.named_distances:
        if sparse_data:
            if metric in umap_sparse.sparse_named_distances:
                return umap_sparse.sparse_named_distances[metric]
            raise ValueError(f"Metric {metric} is not supported for sparse data")
        return dist.named_distances[metric]
    if metric in pynn_named_distances:
        if sparse_data:
            if metric in pynn_sparse_named_distances:
                return pynn_sparse_named_distances[metric]
            raise ValueError(f"Metric {metric} is not supported for sparse data")
        return pynn_named_distances[metric]
    raise ValueError("metric is neither callable nor a recognised string")


def _exact_distance_matrix(X, metric, metric_kwds, sparse_data: bool, distance_func):
    """Full distance matrix, computed exactly as umap-learn's small-data branch."""
    try:
        # sklearn pairwise_distances fails for callable metric on sparse data
        _m = metric if sparse_data else distance_func
        dmat = pairwise_distances(X, metric=_m, **metric_kwds)
    except (ValueError, TypeError):
        # metric is numba.jit'd or not supported by sklearn
        if sparse_data:
            if not callable(metric):
                dmat = dist.pairwise_special_metric(
                    X.toarray(),
                    metric=dist.named_distances[metric],
                    kwds=metric_kwds,
                )
            else:
                dmat = dist.pairwise_special_metric(
                    X, metric=distance_func, kwds=metric_kwds
                )
        else:
            dmat = dist.pairwise_special_metric(
                X, metric=distance_func, kwds=metric_kwds
            )
    return dmat


def _build_exact_cpu_graph(
    X,
    n_neighbors: int,
    metric,
    metric_kwds: Dict[str, Any],
    rs,
    angular_rp_forest: bool,
    verbose: bool,
    set_op_mix_ratio: float,
    local_connectivity: float,
    densmap_or_output_dens: bool,
    input_distance_func,
    sparse_data: bool,
):
    """Mirror the ``X.shape[0] < 4096`` branch of umap-learn's ``UMAP.fit``.

    The fuzzy graph is bitwise identical to ``umap.UMAP(...).fit(X).graph_`` for
    the same input. No random numbers are drawn, so a shared ``RandomState`` is
    left untouched for initialization and sampling, as in umap-learn.
    """
    n_samples = X.shape[0]
    if n_samples <= n_neighbors:
        if n_samples < 2:
            raise ValueError("at least two samples are required to build a graph")
        warn(
            "n_neighbors is larger than the dataset size; truncating to "
            "X.shape[0] - 1"
        )
        n_neighbors = n_samples - 1

    distance_func = _input_distance_func(X, metric, sparse_data, input_distance_func)
    dmat = _exact_distance_matrix(X, metric, metric_kwds, sparse_data, distance_func)
    disconnection_distance = DISCONNECTION_DISTANCES.get(metric, np.inf)
    dmat[dmat >= disconnection_distance] = np.inf

    # fuzzy_simplicial_set would run this same call internally (the precomputed
    # branch draws no random numbers); calling it here also returns the KNN.
    knn_indices, knn_dists, _ = nearest_neighbors(
        dmat,
        n_neighbors,
        "precomputed",
        metric_kwds,
        angular_rp_forest,
        rs,
        verbose=verbose,
    )
    graph, _, _, _ = fuzzy_simplicial_set(
        dmat,
        n_neighbors,
        rs,
        "precomputed",
        metric_kwds,
        knn_indices,
        knn_dists,
        angular_rp_forest,
        set_op_mix_ratio,
        local_connectivity,
        True,
        verbose,
        densmap_or_output_dens,
    )
    return graph, knn_indices, knn_dists


def build_cpu_graph(
    X,
    n_neighbors: int,
    metric: str,
    metric_kwds: Optional[Dict[str, Any]],
    random_state,
    angular_rp_forest: bool,
    low_memory: bool,
    n_jobs: int,
    verbose: bool,
    set_op_mix_ratio: float,
    local_connectivity: float,
    densmap_or_output_dens: bool,
    input_distance_func=None,
    sparse_data: bool = False,
    preserve_edge_order: bool = False,
    force_approximation_algorithm: bool = False,
) -> Tuple[Any, np.ndarray, np.ndarray, Any]:
    """Build the UMAP fuzzy graph on CPU with umap-learn's KNN rule.

    Below 4,096 samples (unless ``force_approximation_algorithm``) the KNN comes
    from the full pairwise distance matrix, as in ``umap.UMAP.fit``; otherwise
    from NN-Descent. See :func:`resolve_cpu_knn_method`. In the exact branch the
    returned search index is ``None``.
    """
    metric_kwds = metric_kwds or {}
    rs = check_random_state(random_state)

    if (
        resolve_cpu_knn_method(X.shape[0], force_approximation_algorithm)
        == CPU_KNN_METHOD_EXACT
    ):
        graph, knn_indices, knn_dists = _build_exact_cpu_graph(
            X,
            n_neighbors,
            metric,
            metric_kwds,
            rs,
            angular_rp_forest,
            verbose,
            set_op_mix_ratio,
            local_connectivity,
            densmap_or_output_dens,
            input_distance_func,
            sparse_data,
        )
        if not preserve_edge_order:
            graph = graph.tocsr()
        return graph, knn_indices, knn_dists, None

    if sparse_data and metric in pynn_sparse_named_distances:
        nn_metric = metric
    elif (not sparse_data) and metric in pynn_named_distances:
        nn_metric = metric
    else:
        nn_metric = input_distance_func if input_distance_func is not None else metric

    knn_indices, knn_dists, knn_search_index = nearest_neighbors(
        X,
        n_neighbors,
        nn_metric,
        metric_kwds,
        angular_rp_forest,
        rs,
        low_memory,
        use_pynndescent=True,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    graph, _, _, _ = fuzzy_simplicial_set(
        X,
        n_neighbors,
        rs,
        nn_metric,
        metric_kwds,
        knn_indices,
        knn_dists,
        angular_rp_forest,
        set_op_mix_ratio,
        local_connectivity,
        True,
        verbose,
        densmap_or_output_dens,
    )
    if not preserve_edge_order:
        graph = graph.tocsr()
    return graph, knn_indices, knn_dists, knn_search_index


def build_cpu_graph_from_knn(
    X,
    n_neighbors: int,
    metric: str,
    metric_kwds: Optional[Dict[str, Any]],
    random_state,
    knn_indices,
    knn_dists,
    angular_rp_forest: bool,
    set_op_mix_ratio: float,
    local_connectivity: float,
    densmap_or_output_dens: bool,
    verbose: bool,
    input_distance_func=None,
    dtype=np.float32,
    preserve_edge_order: bool = False,
):
    """Build a UMAP fuzzy graph from caller-provided nearest neighbors."""
    metric_kwds = metric_kwds or {}
    rs = check_random_state(random_state)

    knn_indices = np.asarray(knn_indices, dtype=np.int64, order="C")
    knn_dists = np.asarray(knn_dists, dtype=dtype, order="C")
    if knn_indices.ndim != 2:
        raise ValueError("knn_indices must be a 2D array")
    if knn_dists.shape != knn_indices.shape:
        raise ValueError("knn_distances must have the same shape as knn_indices")
    if knn_indices.shape[0] != X.shape[0]:
        raise ValueError("knn_indices first dimension must match X")
    if knn_indices.shape[1] != n_neighbors:
        raise ValueError("knn_indices second dimension must match n_neighbors")

    if issparse(X) and metric in pynn_sparse_named_distances:
        nn_metric = metric
    elif (not issparse(X)) and metric in pynn_named_distances:
        nn_metric = metric
    else:
        nn_metric = input_distance_func if input_distance_func is not None else metric

    graph, _, _, _ = fuzzy_simplicial_set(
        X,
        n_neighbors,
        rs,
        nn_metric,
        metric_kwds,
        knn_indices,
        knn_dists,
        angular_rp_forest,
        set_op_mix_ratio,
        local_connectivity,
        True,
        verbose,
        densmap_or_output_dens,
    )
    return graph if preserve_edge_order else graph.tocsr()
