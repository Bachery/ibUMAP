"""The CPU spectral initialization reproduces ``umap.UMAP.fit``'s, also with
several connected components.

``UMAP.fit`` hands its Numba distance function (``_input_distance_func``), not
the metric name, to the spectral layout, so the component centroid distances
use scikit-learn's callable path. Components are laid out at random only below
``2 * dim`` vertices (or at most ``dim + 1``), and SciPy caps the Lanczos count
umap-learn passes at the component size.
"""

from pathlib import Path
import sys
from unittest.mock import patch
import warnings

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import umap
from umap import distances as umap_distances
from umap.sparse import sparse_named_distances
from umap.spectral import spectral_layout as umap_spectral_layout

from ibumap import IBUMAP
from ibumap.init import _spectral_cpu_impl
from ibumap.init._spectral_cpu_impl import (
    _umap_fit_distance_metric,
    spectral_layout_cpu,
)


def _cycles(sizes, seed=0):
    # Cycles with random symmetric weights plus one chord each. Uniform cycles
    # have repeated eigenvalues; ARPACK then restarts from its process-global
    # random seed, so even umap-learn does not repeat itself bitwise.
    rng = np.random.RandomState(100 + seed)
    rows, cols, data = [], [], []
    offset = 0
    for size in sizes:
        edges = [(i, (i + 1) % size) for i in range(size)] + [(0, size // 2)]
        for i, j in edges:
            w = rng.uniform(0.2, 1.0)
            rows += [offset + i, offset + j]
            cols += [offset + j, offset + i]
            data += [w, w]
        offset += size
    graph = sparse.coo_matrix(
        (np.asarray(data, dtype=np.float32), (rows, cols)), shape=(offset, offset)
    )
    graph.sum_duplicates()
    return graph.tocsr()


def _data_for(sizes, spacing, seed=0):
    rng = np.random.RandomState(seed)
    centers = rng.normal(scale=spacing, size=(len(sizes), 6))
    return np.vstack(
        [center + rng.normal(scale=0.01, size=(size, 6)) for center, size in zip(centers, sizes)]
    ).astype(np.float32)


def test_named_metrics_resolve_to_umap_learn_distance_functions():
    X = np.zeros((3, 2), dtype=np.float32)
    assert _umap_fit_distance_metric("euclidean", X) is umap_distances.named_distances["euclidean"]
    assert _umap_fit_distance_metric("cosine", X) is umap_distances.named_distances["cosine"]
    assert (
        _umap_fit_distance_metric("euclidean", sparse.csr_matrix(X))
        is sparse_named_distances["euclidean"]
    )
    assert _umap_fit_distance_metric("precomputed", X) == "precomputed"
    assert _umap_fit_distance_metric("euclidean", None) == "euclidean"
    custom = umap_distances.named_distances["manhattan"]
    assert _umap_fit_distance_metric(custom, X) is custom


def test_many_components_match_umap_layout_with_fit_metric():
    sizes = (40, 25, 30, 18, 22, 35)  # > 2 * dim: centroid meta layout
    graph = _cycles(sizes)
    X = _data_for(sizes, spacing=1.0)
    for seed in (0, 3):
        ours = spectral_layout_cpu(X, graph, 2, np.random.RandomState(seed), auto_defaults=False)
        expected = umap_spectral_layout(
            X, graph.tocoo(), 2, np.random.RandomState(seed),
            metric=umap_distances.named_distances["euclidean"], metric_kwds={},
        )
        np.testing.assert_array_equal(ours, expected)


def test_component_layout_receives_the_fit_distance_function():
    sizes = (40, 25, 30, 18, 22, 35)
    graph = _cycles(sizes)
    X = _data_for(sizes, spacing=1.0)
    original = _spectral_cpu_impl.component_layout_cpu
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["metric"])
        return original(*args, **kwargs)

    with patch.object(_spectral_cpu_impl, "component_layout_cpu", side_effect=spy):
        spectral_layout_cpu(X, graph, 2, np.random.RandomState(0), metric="euclidean")
    assert seen == [umap_distances.named_distances["euclidean"]]


def test_small_components_follow_umap_size_rule_and_ncv():
    sizes = (4, 5, 30)  # size 4 is laid out spectrally by umap-learn
    graph = _cycles(sizes)
    X = _data_for(sizes, spacing=1.0, seed=1)
    for seed in (2, 9):
        ours = spectral_layout_cpu(X, graph, 2, np.random.RandomState(seed), auto_defaults=False)
        expected = umap_spectral_layout(X, graph.tocoo(), 2, np.random.RandomState(seed))
        np.testing.assert_array_equal(ours, expected)


def test_prepared_init_matches_umap_learn_fit_with_many_components():
    # Six separated blobs: six graph components, exact KNN branch (n < 4096).
    sizes = (300, 280, 320, 260, 310, 290)
    rng = np.random.RandomState(4)
    centers = rng.uniform(-6, 6, size=(len(sizes), 5))
    X = np.vstack(
        [c + rng.normal(scale=0.2, size=(s, 5)) for c, s in zip(centers, sizes)]
    ).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = umap.UMAP(
            n_neighbors=15, random_state=42, n_epochs=[0, 200], init="spectral"
        ).fit(X)
        prepared = IBUMAP(
            algorithm="umap", deterministic=True, rng_lifecycle="shared_rng",
            random_state=42, n_neighbors=15, n_epochs=200, n_jobs=1,
            init="spectral", spectral_auto_defaults=False, spectral_scale_policy="umap",
        ).prepare_fixed_inputs(X, host_output=True)
    assert prepared.diagnostics["initialization"]["spectral_connected_components"] > 4
    np.testing.assert_array_equal(prepared.init_embedding, reference.embedding_list_[0])
