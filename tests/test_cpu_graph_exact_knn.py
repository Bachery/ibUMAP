"""CPU graph construction follows umap-learn's small-data exact-KNN rule (D4).

umap-learn's ``UMAP.fit`` builds the KNN from the full pairwise distance matrix
when ``X.shape[0] < 4096`` and ``force_approximation_algorithm`` is false, and
runs NN-Descent otherwise. ``build_cpu_graph`` must take the same branch and,
in the exact branch, return a fuzzy graph bitwise identical to
``umap.UMAP(...).fit(X).graph_``.
"""

from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.utils import check_random_state

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import umap
from umap.umap_ import fuzzy_simplicial_set, nearest_neighbors

from ibumap import GraphConfig, IBUMAP
from ibumap.graph import (
    EXACT_KNN_MAX_SAMPLES_EXCLUSIVE,
    build_cpu_graph,
    resolve_cpu_knn_method,
)
from ibumap.parameter_usage import build_parameter_usage_registry


def _ours(
    X,
    *,
    n_neighbors=15,
    metric="euclidean",
    random_state=42,
    force_approximation_algorithm=False,
    set_op_mix_ratio=1.0,
    local_connectivity=1.0,
    n_jobs=1,
):
    graph, knn_indices, knn_dists, search_index = build_cpu_graph(
        X,
        n_neighbors=n_neighbors,
        metric=metric,
        metric_kwds=None,
        random_state=random_state,
        angular_rp_forest=False,
        low_memory=True,
        n_jobs=n_jobs,
        verbose=False,
        set_op_mix_ratio=set_op_mix_ratio,
        local_connectivity=local_connectivity,
        densmap_or_output_dens=False,
        preserve_edge_order=True,
        force_approximation_algorithm=force_approximation_algorithm,
    )
    return graph, knn_indices, knn_dists, search_index


def _umap_learn_graph(X, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return umap.UMAP(transform_mode="graph", **kwargs).fit(X).graph_


def _assert_same_coo(testcase, actual, expected):
    actual = actual.tocoo()
    expected = expected.tocoo()
    testcase.assertEqual(actual.shape, expected.shape)
    testcase.assertEqual(actual.data.dtype, expected.data.dtype)
    np.testing.assert_array_equal(actual.row, expected.row)
    np.testing.assert_array_equal(actual.col, expected.col)
    np.testing.assert_array_equal(actual.data, expected.data)


class ResolveCPUKNNMethodTest(unittest.TestCase):
    def test_threshold_is_strict_and_matches_umap_learn(self):
        self.assertEqual(EXACT_KNN_MAX_SAMPLES_EXCLUSIVE, 4096)
        self.assertEqual(resolve_cpu_knn_method(2), "exact")
        self.assertEqual(resolve_cpu_knn_method(4095), "exact")
        self.assertEqual(resolve_cpu_knn_method(4096), "nn_descent")
        self.assertEqual(resolve_cpu_knn_method(1_000_000), "nn_descent")

    def test_force_approximation_algorithm_selects_nn_descent(self):
        self.assertEqual(resolve_cpu_knn_method(100, True), "nn_descent")
        self.assertEqual(resolve_cpu_knn_method(4096, True), "nn_descent")


class ExactBranchMatchesUmapLearnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.digits = load_digits().data.astype(np.float32)
        cls.gaussian = rng.normal(size=(300, 10)).astype(np.float32)
        # Exact duplicates exercise tie-breaking in the KNN sort.
        cls.duplicates = np.repeat(rng.normal(size=(60, 5)), 3, axis=0).astype(
            np.float32
        )

    def test_graph_is_bitwise_identical_seeded_and_unseeded(self):
        cases = (
            ("digits", self.digits, {}),
            ("gaussian", self.gaussian, {}),
            ("duplicates", self.duplicates, {}),
            ("cosine", self.gaussian, {"metric": "cosine"}),
            (
                "graph_options",
                self.gaussian,
                {"n_neighbors": 30, "set_op_mix_ratio": 0.5, "local_connectivity": 2.0},
            ),
        )
        for name, X, options in cases:
            for random_state in (42, None):
                with self.subTest(case=name, random_state=random_state):
                    graph, knn_indices, knn_dists, search_index = _ours(
                        X, random_state=random_state, **options
                    )
                    expected = _umap_learn_graph(
                        X, random_state=random_state, **options
                    )
                    _assert_same_coo(self, graph, expected)
                    self.assertIsNone(search_index)
                    n_neighbors = options.get("n_neighbors", 15)
                    self.assertEqual(knn_indices.shape, (X.shape[0], n_neighbors))
                    self.assertEqual(knn_dists.shape, (X.shape[0], n_neighbors))
                    self.assertTrue(np.all(np.diff(knn_dists, axis=1) >= 0))

    def test_exact_branch_draws_no_random_numbers(self):
        random_state = np.random.RandomState(7)
        before = random_state.get_state()[1].copy(), random_state.get_state()[2]
        _ours(self.gaussian, random_state=random_state)
        after = random_state.get_state()[1], random_state.get_state()[2]
        np.testing.assert_array_equal(before[0], after[0])
        self.assertEqual(before[1], after[1])

    def test_unordered_output_is_csr_of_the_same_graph(self):
        graph = build_cpu_graph(
            self.gaussian,
            n_neighbors=15,
            metric="euclidean",
            metric_kwds=None,
            random_state=0,
            angular_rp_forest=False,
            low_memory=True,
            n_jobs=1,
            verbose=False,
            set_op_mix_ratio=1.0,
            local_connectivity=1.0,
            densmap_or_output_dens=False,
        )[0]
        self.assertEqual(graph.format, "csr")
        expected = _umap_learn_graph(self.gaussian, random_state=0).tocsr()
        np.testing.assert_array_equal(graph.indptr, expected.indptr)
        np.testing.assert_array_equal(graph.indices, expected.indices)
        np.testing.assert_array_equal(graph.data, expected.data)


class NNDescentBranchUnchangedTest(unittest.TestCase):
    """The NN-Descent branch must be the pre-D4 code path, call for call."""

    @staticmethod
    def _pre_d4_graph(X, random_state, n_neighbors=15):
        rs = check_random_state(random_state)
        knn_indices, knn_dists, _ = nearest_neighbors(
            X,
            n_neighbors,
            "euclidean",
            {},
            False,
            rs,
            True,
            use_pynndescent=True,
            n_jobs=1,
            verbose=False,
        )
        graph, _, _, _ = fuzzy_simplicial_set(
            X,
            n_neighbors,
            rs,
            "euclidean",
            {},
            knn_indices,
            knn_dists,
            False,
            1.0,
            1.0,
            True,
            False,
            False,
        )
        return graph, knn_indices, knn_dists

    def _check(self, X, *, force):
        graph, knn_indices, knn_dists, search_index = _ours(
            X, random_state=42, force_approximation_algorithm=force
        )
        expected_graph, expected_indices, expected_dists = self._pre_d4_graph(X, 42)
        _assert_same_coo(self, graph, expected_graph)
        np.testing.assert_array_equal(knn_indices, expected_indices)
        np.testing.assert_array_equal(knn_dists, expected_dists)
        self.assertIsNotNone(search_index)

    def test_forced_small_input_uses_the_previous_path(self):
        X = np.random.default_rng(3).normal(size=(500, 8)).astype(np.float32)
        self._check(X, force=True)

    def test_threshold_size_uses_the_previous_path(self):
        X = np.random.default_rng(4).normal(size=(4096, 8)).astype(np.float32)
        self._check(X, force=False)
        # Seeded umap-learn takes the same NN-Descent branch at n = 4096.
        graph = _ours(X, random_state=42)[0]
        _assert_same_coo(self, graph, _umap_learn_graph(X, random_state=42))


class ModelPlumbingTest(unittest.TestCase):
    def setUp(self):
        self.X = np.random.default_rng(5).normal(size=(200, 6)).astype(np.float32)

    def test_flat_and_grouped_configuration(self):
        self.assertFalse(IBUMAP().config.graph.force_approximation_algorithm)
        flat = IBUMAP(force_approximation_algorithm=True)
        self.assertTrue(flat.config.graph.force_approximation_algorithm)
        self.assertTrue(flat.force_approximation_algorithm)
        grouped = IBUMAP(graph=GraphConfig(force_approximation_algorithm=True))
        self.assertTrue(grouped.force_approximation_algorithm)

    def test_registry_entry(self):
        by_name = {
            record["name"]: record for record in build_parameter_usage_registry()
        }
        record = by_name["force_approximation_algorithm"]
        self.assertEqual(record["canonical_name"], "graph.force_approximation_algorithm")
        self.assertEqual(record["status"], "supported")
        self.assertTrue(record["affects_result_by_default"])
        self.assertIn("ibumap_cpu", record["used_by"])
        self.assertNotIn("ibumap_cuda", record["used_by"])

    def test_fit_records_branch_and_matches_umap_learn_graph(self):
        for force, expected_method in ((False, "exact"), (True, "nn_descent")):
            with self.subTest(force_approximation_algorithm=force):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = IBUMAP(
                        algorithm="umap",
                        n_neighbors=15,
                        n_epochs=2,
                        random_state=42,
                        deterministic=True,
                        force_approximation_algorithm=force,
                    ).fit(self.X)
                self.assertEqual(
                    model.get_time_costs()["graph_knn_method"], expected_method
                )

    def test_prepare_fixed_inputs_uses_the_exact_branch(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prepared = IBUMAP(
                algorithm="ibumap", n_neighbors=15, random_state=42
            ).prepare_fixed_inputs(self.X, return_init=False)
        self.assertEqual(prepared.diagnostics["knn_backend"], "umap_learn.exact_pairwise")
        _assert_same_coo(
            self,
            prepared.fuzzy_graph,
            _umap_learn_graph(self.X, n_neighbors=15, random_state=42).tocsr(),
        )
        # Exact KNN: each point is its own nearest neighbor, distances are the
        # true Euclidean distances in ascending order.
        np.testing.assert_array_equal(prepared.knn_indices[:, 0], np.arange(len(self.X)))
        X64 = self.X.astype(np.float64)
        true_dists = np.linalg.norm(
            X64[:, None, :] - X64[prepared.knn_indices], axis=-1
        )
        np.testing.assert_allclose(prepared.knn_distances, true_dists, rtol=1e-6, atol=1e-6)
        self.assertTrue(np.all(np.diff(prepared.knn_distances, axis=1) >= 0))
        all_dists = np.sort(
            np.linalg.norm(X64[:, None, :] - X64[None, :, :], axis=-1), axis=1
        )[:, :15]
        np.testing.assert_allclose(prepared.knn_distances, all_dists, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
