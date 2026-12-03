"""spectral_scale_policy names, the umap-learn-compatible policies, and C6 (ncv)."""
import warnings
from unittest.mock import patch

import numpy as np
import pytest
from scipy import sparse

import umap.umap_ as umap_impl
from umap.spectral import spectral_layout as umap_spectral_layout

from ibumap import IBUMAP
from ibumap._spectral_scale_policy import (
    ACCEPTED_SPECTRAL_SCALE_POLICIES,
    DEPRECATED_SPECTRAL_SCALE_POLICY_ALIASES,
    canonical_spectral_scale_policy,
)
from ibumap.config import InitializationConfig
from ibumap.init._spectral_cpu_impl import spectral_layout_cpu
from ibumap.init._spectral_defaults import (
    auto_ncv,
    resolve_component_ncv,
    umap_learn_ncv,
)
from ibumap.init.cpu_init import initialize_embedding_cpu


def _cycle_graph(n):
    local = np.arange(n, dtype=np.int64)
    nxt = np.roll(local, -1)
    rows = np.concatenate([local, nxt])
    cols = np.concatenate([nxt, local])
    return sparse.csr_matrix((np.ones(rows.size, dtype=np.float32), (rows, cols)), shape=(n, n))


def _umap_learn_postprocess(coords, random_state):
    # umap.umap_.simplicial_set_embedding for init="spectral", umap-learn 0.5.
    embedding = umap_impl.noisy_scale_coords(coords, random_state, max_coord=10, noise=0.0001)
    return (
        10.0 * (embedding - np.min(embedding, 0)) / (np.max(embedding, 0) - np.min(embedding, 0))
    ).astype(np.float32, order="C")


def _init_with_layout(layout, policy, seed, diagnostics=None, **kwargs):
    graph = _cycle_graph(layout.shape[0])
    data = np.zeros((layout.shape[0], 2), dtype=np.float32)
    with patch("ibumap.init.cpu_init.spectral_layout_cpu", return_value=layout):
        return initialize_embedding_cpu(
            data, graph, 2, "spectral", np.random.RandomState(seed), "euclidean", {},
            spectral_scale_policy=policy, init_diagnostics=diagnostics, **kwargs,
        )


def _layout(seed=0, n=64, scale=0.03):
    rng = np.random.RandomState(seed)
    return (rng.normal(size=(n, 2)) * np.array([scale, scale / 5])).astype(np.float64)


# Names ---------------------------------------------------------------------------------------

def test_auto_resolves_to_umap_for_every_algorithm():
    config = InitializationConfig()
    assert config.spectral_scale_policy == "auto"
    for algorithm in ("ibumap", "hybrid", "umap", "tfdp"):
        assert config.resolve_spectral_scale_policy(algorithm) == "umap"
    assert IBUMAP().config.initialization.resolve_spectral_scale_policy("ibumap") == "umap"
    assert canonical_spectral_scale_policy("auto") == "umap"


@pytest.mark.parametrize("old, new", sorted(DEPRECATED_SPECTRAL_SCALE_POLICY_ALIASES.items()))
def test_deprecated_names_warn_and_resolve_to_v010_policies(old, new):
    with pytest.warns(DeprecationWarning, match=new):
        config = InitializationConfig(spectral_scale_policy=old)
    # The requested name round-trips; the initializers receive the canonical one.
    assert config.spectral_scale_policy == old
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert config.resolve_spectral_scale_policy("ibumap") == new


@pytest.mark.parametrize("old, new", sorted(DEPRECATED_SPECTRAL_SCALE_POLICY_ALIASES.items()))
def test_deprecated_names_reproduce_v010_policies_bitwise(old, new):
    layout = _layout(seed=3)
    expected_diag, alias_diag = {}, {}
    expected = _init_with_layout(layout, new, 11, expected_diag)
    with pytest.warns(DeprecationWarning):
        aliased = _init_with_layout(layout, old, 11, alias_diag)
    np.testing.assert_array_equal(aliased, expected)
    assert alias_diag["init_spectral_scale_policy"] == new
    assert alias_diag["init_spectral_scale_policy_requested"] == old


def test_new_names_do_not_warn_and_unknown_names_are_rejected():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for name in ("auto", "umap", "umap_centered", "raw", "v010_compact", "v010_box10",
                     "v010_box10_unoriented"):
            InitializationConfig(spectral_scale_policy=name)
            assert name in ACCEPTED_SPECTRAL_SCALE_POLICIES
    with pytest.raises(ValueError, match="spectral_scale_policy"):
        InitializationConfig(spectral_scale_policy="box10")
    with pytest.raises(ValueError, match="spectral_scale_policy"):
        _init_with_layout(_layout(), "compact", 0)


def test_umap_is_the_direct_call_default():
    layout = _layout(seed=5)
    np.testing.assert_array_equal(
        _init_with_layout(layout, "umap", 9),
        _init_with_layout(layout, "auto", 9),
    )
    graph = _cycle_graph(layout.shape[0])
    data = np.zeros((layout.shape[0], 2), dtype=np.float32)
    with patch("ibumap.init.cpu_init.spectral_layout_cpu", return_value=layout):
        default = initialize_embedding_cpu(
            data, graph, 2, "spectral", np.random.RandomState(9), "euclidean", {})
    np.testing.assert_array_equal(default, _init_with_layout(layout, "umap", 9))


# umap / umap_centered ------------------------------------------------------------------------

@pytest.mark.parametrize("layout_dtype", [np.float64, np.float32])
def test_umap_policy_matches_umap_learn_postprocessing_bitwise(layout_dtype):
    for seed in (0, 42):
        layout = _layout(seed=seed, n=200).astype(layout_dtype)
        diagnostics = {}
        ours = _init_with_layout(layout, "umap", seed, diagnostics)
        reference = _umap_learn_postprocess(layout.copy(), np.random.RandomState(seed))
        np.testing.assert_array_equal(ours, reference)
        assert ours.dtype == np.float32 and ours.flags.c_contiguous
        assert diagnostics["init_spectral_scale_policy"] == "umap"
        assert diagnostics["init_final_jitter_scale"] == 1e-4
        assert diagnostics["init_jitter_stage"] == "before_normalization"
        assert "init_axis_orientation_reflected" not in diagnostics


def _blobs_graph(n, centers, std, seed):
    # Keep centers <= 4 (= 2 * dim). With more components, umap-learn lays out
    # the component centroids with sklearn SpectralEmbedding; for well-separated
    # blobs the centroid affinity underflows to the identity, the eigenproblem
    # is fully degenerate, and ARPACK picks the basis from a process-global
    # restart seed that random_state does not control. umap-learn then differs
    # from itself across calls with the same seed, so no bitwise reference exists.
    from sklearn.datasets import make_blobs

    x = make_blobs(n, 8, centers=centers, cluster_std=std, center_box=(-40, 40),
                   random_state=seed)[0].astype(np.float32)
    graph, _, _ = umap_impl.fuzzy_simplicial_set(x, 15, np.random.RandomState(0), "euclidean")
    graph = graph.tocoo()
    graph.sum_duplicates()
    graph.data[graph.data < graph.data.max() / 500.0] = 0.0
    graph.eliminate_zeros()
    return x, graph.tocsr()


def _umap_learn_init(x, graph, seed):
    random_state = np.random.RandomState(seed)
    raw = umap_spectral_layout(x, graph, 2, random_state, metric="euclidean", metric_kwds={})
    return _umap_learn_postprocess(raw, random_state)


@pytest.mark.parametrize("n, centers, std", [(400, 3, 4.0), (400, 4, 0.3)])
def test_default_init_matches_umap_learn_end_to_end(n, centers, std):
    # Default policies ("auto" -> "umap" post-processing, "auto" -> "umap"
    # Laplacian precision): bitwise equal to umap-learn on the same float32
    # graph, whether it arrives as CSR or COO. The second case has four
    # connected components (deterministic meta layout; see _blobs_graph).
    x, graph = _blobs_graph(n, centers, std, seed=centers)
    assert graph.dtype == np.float32
    for seed in (1, 7):
        diagnostics = {}
        ours = initialize_embedding_cpu(
            x, graph, 2, "spectral", np.random.RandomState(seed), "euclidean", {},
            init_diagnostics=diagnostics)
        np.testing.assert_array_equal(ours, _umap_learn_init(x, graph, seed))
        np.testing.assert_array_equal(ours, _umap_learn_init(x, graph.tocoo(), seed))
        assert diagnostics["spectral_laplacian_precision"] == "umap"
        assert diagnostics["spectral_graph_dtype"] == "float32"


def test_float64_laplacian_matches_umap_learn_on_a_float64_graph():
    x, graph = _blobs_graph(400, 4, 0.3, seed=4)
    ours = initialize_embedding_cpu(
        x, graph, 2, "spectral", np.random.RandomState(3), "euclidean", {},
        spectral_scale_policy="umap", spectral_laplacian_precision="float64")
    np.testing.assert_array_equal(
        ours, _umap_learn_init(x, sparse.csr_matrix(graph, dtype=np.float64), 3))


def test_laplacian_precision_auto_follows_the_scale_policy():
    x, graph = _blobs_graph(300, 3, 4.0, seed=3)
    for policy, expected in (("umap", "umap"), ("umap_centered", "umap"), ("raw", "umap"),
                             ("v010_compact", "float64"), ("v010_box10", "float64"),
                             ("v010_box10_unoriented", "float64")):
        diagnostics = {}
        initialize_embedding_cpu(
            x, graph, 2, "spectral", np.random.RandomState(0), "euclidean", {},
            spectral_scale_policy=policy, init_diagnostics=diagnostics)
        assert diagnostics["spectral_laplacian_precision"] == expected, policy
    with pytest.warns(DeprecationWarning):
        diagnostics = {}
        initialize_embedding_cpu(
            x, graph, 2, "spectral", np.random.RandomState(0), "euclidean", {},
            spectral_scale_policy="fft_compact", init_diagnostics=diagnostics)
    assert diagnostics["spectral_laplacian_precision"] == "float64"
    diagnostics = {}
    initialize_embedding_cpu(
        x, graph, 2, "spectral", np.random.RandomState(0), "euclidean", {},
        spectral_scale_policy="v010_box10", spectral_laplacian_precision="umap",
        init_diagnostics=diagnostics)
    assert diagnostics["spectral_laplacian_precision"] == "umap"


def test_laplacian_precision_is_validated_and_exposed():
    assert InitializationConfig().spectral_laplacian_precision == "auto"
    assert IBUMAP(spectral_laplacian_precision="float64").config.initialization \
        .spectral_laplacian_precision == "float64"
    with pytest.raises(ValueError, match="spectral_laplacian_precision"):
        InitializationConfig(spectral_laplacian_precision="float32")


def test_umap_centered_is_umap_translated_by_five():
    layout = _layout(seed=8, n=300)
    base = _init_with_layout(layout, "umap", 4)
    diagnostics = {}
    centered = _init_with_layout(layout, "umap_centered", 4, diagnostics)
    np.testing.assert_allclose(centered, base - 5.0, rtol=0.0, atol=np.spacing(np.float32(5.0)))
    np.testing.assert_allclose(centered.min(0), [-5.0, -5.0], atol=1e-6)
    np.testing.assert_allclose(centered.max(0), [5.0, 5.0], atol=1e-6)
    assert diagnostics["init_spectral_scale_policy"] == "umap_centered"


def test_umap_policy_differs_from_v010_box10_only_by_noise_order():
    layout = _layout(seed=6, n=300)
    umap_init = _init_with_layout(layout, "umap", 2)
    unoriented = _init_with_layout(layout, "v010_box10_unoriented", 2)
    # Same noise draws; umap-learn adds them before the [0, 10] normalization.
    assert np.max(np.abs(umap_init - unoriented)) < 5e-3


def test_umap_policy_rejects_a_constant_axis():
    layout = np.column_stack([np.linspace(-1, 1, 10), np.zeros(10)])
    with patch("ibumap._spectral_scale_policy.UMAP_NOISE_SCALE", 0.0), \
            pytest.raises(FloatingPointError, match="constant axis"):
        _init_with_layout(layout, "umap", 0)


# C6: Lanczos vector count without the automatic defaults --------------------------------------

def test_umap_learn_ncv_rule_applies_when_auto_defaults_are_off():
    assert umap_learn_ncv(15, 3) == 7
    assert umap_learn_ncv(60_000, 3) == 244
    assert auto_ncv(60_000, 3) == 64
    assert resolve_component_ncv(component_n=60_000, k=3, user_ncv=None) == 64
    assert resolve_component_ncv(component_n=60_000, k=3, user_ncv=None, auto_defaults=True) == 64
    assert resolve_component_ncv(component_n=60_000, k=3, user_ncv=None, auto_defaults=False) == 244
    assert resolve_component_ncv(component_n=60_000, k=3, user_ncv=32, auto_defaults=False) == 32
    # Below 50,000 points both rules agree.
    for n in (10, 999, 49_999):
        assert resolve_component_ncv(component_n=n, k=3, user_ncv=None, auto_defaults=False) == \
            resolve_component_ncv(component_n=n, k=3, user_ncv=None, auto_defaults=True)


@pytest.mark.parametrize("auto_defaults, expected", [(True, 64), (False, int(np.sqrt(60_000)))])
def test_cpu_spectral_layout_passes_ncv_rule_to_eigsh(auto_defaults, expected):
    seen = {}

    def fake_eigsh(matrix, k, **kwargs):
        seen["ncv"] = kwargs["ncv"]
        vectors = np.random.RandomState(0).normal(size=(matrix.shape[0], k))
        return np.arange(k, dtype=np.float64), vectors

    diagnostics = {}
    with patch("scipy.sparse.linalg.eigsh", side_effect=fake_eigsh):
        spectral_layout_cpu(None, _cycle_graph(60_000), 2, np.random.RandomState(0),
                            auto_defaults=auto_defaults, diagnostics=diagnostics)
    assert seen["ncv"] == expected
    assert diagnostics["spectral_ncv"] == expected
