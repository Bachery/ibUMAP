"""Optional oneTBB layout kernels (ibumap.kernels.cpu.native_layout)."""

import numpy as np
import pytest

from ibumap import IBUMAP
from ibumap.config import RuntimeConfig
from ibumap.kernels.cpu import ibfft
from ibumap.kernels.cpu import native_layout as native
from ibumap.optimizers import ibumap_optimizer as optimizer


def _bits(array):
    return np.ascontiguousarray(array).view(np.uint8).tobytes()


requires_extension = pytest.mark.skipif(
    not native.extension_available(),
    reason=f"_tbb_layout extension not built: {native.extension_import_error()}",
)


def _shared_runtime_problem():
    return native.tbb_runtime_problem() if native.extension_available() else "extension_unavailable"


requires_shared_runtime = pytest.mark.skipif(
    _shared_runtime_problem() is not None,
    reason="the extension cannot share Numba's oneTBB runtime here",
)


# ---------------------------------------------------------------------------
# Configuration and resolution
# ---------------------------------------------------------------------------


def test_defaults_keep_numba_kernels_and_default_leave_policy():
    model = IBUMAP()
    assert model.optimizer_kernels == "numba"
    assert model.optimizer_tbb_leave_policy == "default"
    assert RuntimeConfig().optimizer_kernels == "numba"
    assert RuntimeConfig().optimizer_tbb_leave_policy == "default"


def test_flat_and_canonical_options_merge_and_validate():
    model = IBUMAP(optimizer_kernels="auto", optimizer_tbb_leave_policy="fast")
    assert model.config.runtime.optimizer_kernels == "auto"
    assert model.config.runtime.optimizer_tbb_leave_policy == "fast"
    model = IBUMAP(runtime=RuntimeConfig(optimizer_kernels="native"))
    assert model.optimizer_kernels == "native"
    with pytest.raises(ValueError, match="Conflicting.*optimizer_kernels"):
        IBUMAP(runtime=RuntimeConfig(optimizer_kernels="native"), optimizer_kernels="numba")
    with pytest.raises(ValueError, match="optimizer_kernels"):
        IBUMAP(optimizer_kernels="cpp")
    with pytest.raises(ValueError, match="optimizer_tbb_leave_policy"):
        RuntimeConfig(optimizer_tbb_leave_policy="always")


def test_numba_default_resolution_does_not_probe_the_extension(monkeypatch):
    def fail():
        raise AssertionError("tbb_runtime_problem must not run for the default")

    monkeypatch.setattr(native, "tbb_runtime_problem", fail)
    resolution = native.resolve_native_layout(
        "numba", "default", numeric_dtype=np.float32, threads=4
    )
    assert (resolution.kernels, resolution.leave_policy) == ("numba", "default")
    assert resolution.make_layout() is None
    summary = resolution.summary()
    assert summary["optimizer_kernels"] == "numba"
    assert summary["native_attraction_calls"] == 0


def test_missing_extension_falls_back_for_auto_and_raises_for_explicit(monkeypatch):
    monkeypatch.setattr(native, "_extension", None)
    resolution = native.resolve_native_layout(
        "auto", "auto", numeric_dtype=np.float32, threads=4
    )
    assert resolution.kernels == "numba"
    assert resolution.kernels_reason == "extension_unavailable"
    assert resolution.leave_policy == "default"
    assert resolution.leave_policy_reason == "extension_unavailable"
    with pytest.raises(RuntimeError, match="optimizer_kernels='native'"):
        native.resolve_native_layout("native", "default", numeric_dtype=np.float32, threads=4)
    with pytest.raises(RuntimeError, match="optimizer_tbb_leave_policy='fast'"):
        native.resolve_native_layout("numba", "fast", numeric_dtype=np.float32, threads=4)


def test_float64_layouts_and_other_threading_layers_keep_numba(monkeypatch):
    monkeypatch.setattr(native, "tbb_runtime_problem", lambda: None)
    monkeypatch.setattr(native, "runtime_info", lambda: {"fast_leave_supported": True,
                                                         "tbb_runtime_version": "test"})
    resolution = native.resolve_native_layout(
        "auto", "auto", numeric_dtype=np.float64, threads=2
    )
    assert (resolution.kernels, resolution.kernels_reason) == ("numba", "float64_layout")
    assert resolution.leave_policy == "fast"
    with pytest.raises(RuntimeError, match="float64_layout"):
        native.resolve_native_layout("native", "default", numeric_dtype=np.float64, threads=2)

    monkeypatch.setattr(native, "tbb_runtime_problem", lambda: "numba_threading_layer_omp")
    resolution = native.resolve_native_layout(
        "auto", "default", numeric_dtype=np.float32, threads=2
    )
    assert resolution.kernels_reason == "numba_threading_layer_omp"


@requires_extension
def test_two_tbb_runtimes_block_the_native_path(monkeypatch):
    import numba

    monkeypatch.setattr(numba, "threading_layer", lambda: "tbb")
    monkeypatch.setattr(native, "loaded_tbb_runtimes", lambda: ["/a/libtbb.so.12", "/b/libtbb.so.12"])
    assert native.tbb_runtime_problem() == "multiple_tbb_runtimes"


@requires_extension
def test_fast_leave_scope_is_reference_counted():
    info = native.runtime_info()
    if not info["fast_leave_supported"]:
        pytest.skip("oneTBB runtime without the fast leave preview")
    extension = native._extension
    assert not extension.fast_leave_active()
    with native.tbb_leave_policy("fast"):
        assert extension.fast_leave_active()
        with native.tbb_leave_policy("fast"):
            assert extension.fast_leave_active()
        assert extension.fast_leave_active()
    assert not extension.fast_leave_active()
    with pytest.raises(RuntimeError):
        extension.release_fast_leave()
    with native.tbb_leave_policy("default"):
        assert not extension.fast_leave_active()


# ---------------------------------------------------------------------------
# Kernels: bitwise agreement with the Numba kernels
# ---------------------------------------------------------------------------


def _graph(rng, rows, index_dtype):
    degrees = rng.integers(0, 18, rows)
    offsets = np.r_[0, np.cumsum(degrees)].astype(index_dtype)
    targets = rng.integers(0, rows, int(offsets[-1])).astype(index_dtype)
    intervals = rng.uniform(1.0, 9.0, targets.size)
    return offsets, targets, intervals


@requires_extension
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("schedule", ["constant", "event", "ramp_global"])
@pytest.mark.parametrize("fast", [False, True])
def test_attraction_matches_numba_bitwise(index_dtype, schedule, fast):
    if fast and not native.runtime_info()["fast_leave_supported"]:
        pytest.skip("oneTBB runtime without the fast leave preview")
    rng = np.random.default_rng(11)
    rows = 3001
    embedding = rng.normal(0.0, 3.0, (rows, 2)).astype(np.float32)
    embedding[7] = embedding[8]  # a zero-distance edge exercises dist == 0
    offsets, targets, intervals = _graph(rng, rows, index_dtype)
    targets[offsets[8]:offsets[9]] = 7
    known = np.zeros(rows, dtype=np.bool_)
    positions = np.empty((0, 2), dtype=np.float32)
    reverse = np.full(rows, -1, dtype=np.int32)
    unit = np.float32(2.5 / rows)
    layout = native.NativeLayout(threads=3, fast_leave=fast)
    expected, actual = np.empty_like(embedding), np.empty_like(embedding)
    expected_next, actual_next = intervals.copy(), intervals.copy()
    counted = schedule != "constant"
    write_weights = schedule == "event"
    counts = [np.zeros(rows, np.int32), np.zeros(rows, np.int32)]
    weights = [np.zeros(rows, np.float32), np.zeros(rows, np.float32)]
    for epoch in range(14):
        alpha = 1.0 - epoch / 14.0
        if counted:
            total = optimizer.UMAP_AttrForce_sampling_counted(
                expected, embedding, offsets, targets, rows, 1.5769, 0.8951, alpha,
                epoch, intervals, expected_next, known, positions, reverse, False, 0.1,
                counts[0], weights[0], unit, write_weights,
            )
            native_total = layout.attraction(
                actual, embedding, offsets, targets, 1.5769, 0.8951, alpha, epoch,
                intervals, actual_next, counts[1], weights[1] if write_weights else None,
                unit,
            )
            assert native_total == total
            assert np.array_equal(counts[1], counts[0])
            assert _bits(weights[1]) == _bits(weights[0])
        else:
            optimizer.UMAP_AttrForce_sampling(
                expected, embedding, offsets, targets, rows, 1.5769, 0.8951, alpha,
                epoch, intervals, expected_next, known, positions, reverse,
            )
            layout.attraction(
                actual, embedding, offsets, targets, 1.5769, 0.8951, alpha, epoch,
                intervals, actual_next,
            )
        assert _bits(actual_next) == _bits(expected_next)
        assert _bits(actual) == _bits(expected)
    assert layout.calls["attraction"] == 14


@requires_extension
def test_attraction_rejects_mismatched_arrays():
    layout = native.NativeLayout(threads=2)
    rows = 10
    embedding = np.zeros((rows, 2), np.float32)
    offsets = np.zeros(rows + 1, np.int32)
    targets = np.zeros(0, np.int32)
    intervals = np.zeros(0)
    with pytest.raises(ValueError):
        layout.attraction(np.zeros((rows - 1, 2), np.float32), embedding, offsets, targets,
                          1.0, 1.0, 1.0, 0, intervals, intervals.copy())
    bad_offsets = offsets.copy()
    bad_offsets[-1] = 5
    with pytest.raises(ValueError, match="edgesrc"):
        layout.attraction(np.zeros_like(embedding), embedding, bad_offsets, targets,
                          1.0, 1.0, 1.0, 0, intervals, intervals.copy())
    assert not layout.can_attract(np.zeros_like(embedding), embedding.astype(np.float64),
                                  offsets, targets, intervals, intervals)


@requires_extension
def test_bounds_box_and_fused_update_match_numba_bitwise():
    rng = np.random.default_rng(23)
    layout = native.NativeLayout(threads=3)
    rows, boxes, chunk = 70_001, 54, 4_096
    points = rng.standard_normal((rows, 2), dtype=np.float32) * np.float32(7.0)
    with_nonfinite = points.copy()
    with_nonfinite[0] = (np.inf, np.nan)
    with_nonfinite[-1, 1] = -np.inf
    chunks = (with_nonfinite.size + chunk - 1) // chunk
    expected = (np.empty(chunks, np.float32), np.empty(chunks, np.float32), np.empty(chunks, np.int64))
    actual = tuple(np.empty_like(array) for array in expected)
    ibfft._bounds_finite_partials(with_nonfinite, chunk, *expected)
    layout.bounds(with_nonfinite, chunk, *actual)
    for left, right in zip(actual, expected):
        assert _bits(left) == _bits(right)

    workspace_numba, workspace_native = {}, {}
    assert ibfft._fused_bounds_finite(points, workspace_numba)[:3] == \
        ibfft._fused_bounds_finite(points, workspace_native, layout)[:3]

    low = np.float32(points.min())
    width = np.float32((points.max() - low) / boxes)
    expected_index = np.empty((rows + 5, 2), np.int32)
    actual_index = np.full((rows + 5, 2), -1, np.int32)
    ibfft.Box_idx(expected_index, points, width, low, boxes, rows)
    assert layout.can_box(actual_index, points, width, low)
    layout.box(actual_index, points, width, low, boxes, rows)
    assert np.array_equal(actual_index[:rows], expected_index[:rows])
    assert np.all(actual_index[rows:] == -1)

    attraction = rng.standard_normal((rows, 2), dtype=np.float32)
    mesh = rng.standard_normal((3, 2 * boxes, 2 * boxes), dtype=np.float32)
    neg_effects = rng.uniform(0.0, 1.0, rows).astype(np.float32)
    for clip_enabled, clip_norm in ((False, 0.0), (True, 0.2), (True, 1e6)):
        normal, fast = points.copy(), points.copy()
        ibfft.NegF_p1_fused_update(
            normal, attraction, expected_index, normal, mesh, boxes, rows, 0.7,
            neg_effects, clip_enabled, clip_norm,
        )
        assert layout.can_update(fast, attraction, actual_index, mesh, neg_effects)
        layout.fused_update(
            fast, attraction, actual_index, mesh, boxes, rows, 0.7, neg_effects,
            clip_enabled, clip_norm,
        )
        assert _bits(fast) == _bits(normal)
    assert layout.calls == {"attraction": 0, "bounds": 2, "box": 1, "fused_update": 3}


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


@requires_shared_runtime
def test_native_layout_is_bitwise_identical_end_to_end():
    from sklearn.datasets import load_digits

    data = load_digits().data[:600].astype(np.float32)
    model = IBUMAP(algorithm="ibumap", device="cpu", deterministic=True,
                    random_state=7, n_epochs=40)
    prepared = model.prepare_fixed_inputs(data)
    graph, init = prepared.optimizer_graph, prepared.init_embedding
    results = {}
    for kernels, leave in (("numba", "default"), ("native", "default"), ("auto", "auto")):
        fitted = IBUMAP(algorithm="ibumap", device="cpu", deterministic=True,
                         random_state=7, n_epochs=40, optimizer_kernels=kernels,
                         optimizer_tbb_leave_policy=leave)
        embedding = fitted.optimize_from_prepared_graph(graph, init)
        results[(kernels, leave)] = (_bits(embedding), fitted.get_time_costs())
    reference = results[("numba", "default")][0]
    for (kernels, _leave), (bits, costs) in results.items():
        assert bits == reference, kernels
        if kernels == "numba":
            assert costs["optimizer_kernels"] == "numba"
            assert costs["native_attraction_calls"] == 0
        else:
            assert costs["optimizer_kernels"] == "native"
            assert costs["native_attraction_calls"] == 40
            assert costs["native_box_calls"] == 40
            assert costs["native_fused_update_calls"] == 40
    if native.runtime_info()["fast_leave_supported"]:
        assert results[("auto", "auto")][1]["optimizer_tbb_leave_policy"] == "fast"
    assert not native._extension.fast_leave_active()
