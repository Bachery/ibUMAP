"""repulsion_schedule: names, validation, activation counts and invariants."""

from pathlib import Path
import sys
import warnings

import numpy as np
import pytest
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ibumap import IBUMAP
from ibumap._repulsion_schedule import REPULSION_SCHEDULES, resolve_repulsion_schedule
from ibumap.config import IBUMAPConfig
from ibumap.graph import build_cpu_graph_from_knn
from ibumap.optimizers.ibumap_optimizer import (
    UMAP_AttrForce_sampling,
    UMAP_AttrForce_sampling_counted,
    _RepulsionScheduleState,
    _build_sampling_attraction_calendar,
    _build_sampling_attraction_periodic,
    _count_due_entries_calendar,
    _count_due_entries_periodic,
    _count_due_entries_row_scan,
)
from ibumap.utils import make_epochs_per_sample

N_SAMPLES = 160
N_NEIGHBORS = 10
M = 5.0


def _gpu_available():
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


requires_gpu = pytest.mark.skipif(not _gpu_available(), reason="cupy/CUDA GPU is unavailable")


def _data_graph_init():
    rng = np.random.RandomState(7)
    centers = rng.normal(scale=6.0, size=(3, 8))
    X = (centers[rng.randint(0, 3, N_SAMPLES)] + rng.normal(size=(N_SAMPLES, 8))).astype(np.float32)
    nn = NearestNeighbors(n_neighbors=N_NEIGHBORS).fit(X)
    dists, indices = nn.kneighbors(X)
    graph = build_cpu_graph_from_knn(
        X, n_neighbors=N_NEIGHBORS, metric="euclidean", metric_kwds={},
        random_state=42, knn_indices=indices, knn_dists=dists,
        angular_rp_forest=False, set_op_mix_ratio=1.0, local_connectivity=1.0,
        densmap_or_output_dens=False, verbose=False,
    )
    init = rng.uniform(0.0, 10.0, size=(N_SAMPLES, 2)).astype(np.float32)
    return X, sparse.csr_matrix(graph, dtype=np.float32), init


def _graph_and_init():
    _, graph, init = _data_graph_init()
    return graph, init


def _fit(graph, init, n_epochs=12, device="cpu", X=None, **params):
    model = IBUMAP(
        algorithm="ibumap", device=device, n_neighbors=N_NEIGHBORS,
        n_epochs=n_epochs, min_dist=0.1, random_state=42, deterministic=True,
        **params,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if X is None:
            embedding = model.optimize_from_graph(graph, init.copy())
        else:
            embedding = model.optimize_from_graph(X, graph, init.copy())
    return np.asarray(embedding), model.get_time_costs()


def _calendar(n_rows=40, seed=3):
    rng = np.random.RandomState(seed)
    degrees = rng.randint(0, 9, size=n_rows)
    edgesrc = np.concatenate([[0], np.cumsum(degrees)]).astype(np.int64)
    weights = rng.uniform(0.02, 1.0, size=int(edgesrc[-1])).astype(np.float32)
    weights[rng.randint(0, weights.size)] = 1.0
    return edgesrc, make_epochs_per_sample(weights, 50)


def _reference_counts(edgesrc, epochs_per_sample, n_epochs):
    """Replay the row-scan calendar in pure Python."""
    next_sample = epochs_per_sample.copy()
    counts = np.zeros((n_epochs, edgesrc.size - 1), dtype=np.int64)
    for t in range(n_epochs):
        for i in range(edgesrc.size - 1):
            for k in range(edgesrc[i], edgesrc[i + 1]):
                if next_sample[k] <= t:
                    next_sample[k] += epochs_per_sample[k]
                    counts[t, i] += 1
    return counts


def test_names_and_default():
    assert REPULSION_SCHEDULES == ("constant", "skip0", "event", "ramp_global")
    assert IBUMAPConfig().repulsion_schedule == "auto"
    assert IBUMAP(algorithm="ibumap").repulsion_schedule == "auto"
    assert IBUMAP(algorithm="umap").repulsion_schedule == "auto"
    for name in REPULSION_SCHEDULES:
        model = IBUMAP(algorithm="ibumap", repulsion_schedule=name)
        assert model.config.ibumap.repulsion_schedule == name
        assert model.repulsion_schedule == name


def test_auto_resolution():
    assert resolve_repulsion_schedule("auto") == "event"
    assert resolve_repulsion_schedule("auto", algorithm="hybrid", device="cuda") == "event"
    for kwargs in ({"algorithm": "umap"}, {"algorithm": "tfdp"}, {"device": "metal"},
                   {"attraction_mode": "true_loss"}, {"repulsion_mode": "sampling"}):
        assert resolve_repulsion_schedule("auto", **kwargs) == "constant"
    for name in REPULSION_SCHEDULES:
        assert resolve_repulsion_schedule(name) == name
    # auto never conflicts with the force formulation.
    IBUMAPConfig(attraction_mode="true_loss", repulsion_schedule="auto")
    IBUMAP(algorithm="umap", repulsion_schedule="auto")


def test_default_runs_event_and_constant_reproduces_v010():
    graph, init = _graph_and_init()
    default, costs = _fit(graph, init)
    event, _ = _fit(graph, init, repulsion_schedule="event")
    np.testing.assert_array_equal(default, event)
    assert costs["repulsion_schedule"] == "event"
    constant, constant_costs = _fit(graph, init, repulsion_schedule="constant")
    assert constant_costs["repulsion_schedule"] == "constant"
    assert not np.array_equal(default, constant)
    _, true_loss_costs = _fit(graph, init, attraction_mode="true_loss")
    assert true_loss_costs["repulsion_schedule"] == "constant"


def test_validation():
    with pytest.raises(ValueError, match="repulsion_schedule must be one of"):
        IBUMAPConfig(repulsion_schedule="ramp")
    with pytest.raises(ValueError, match="attraction_mode='sampling'"):
        IBUMAPConfig(attraction_mode="true_loss", repulsion_schedule="event")
    with pytest.raises(ValueError, match="repulsion_mode='true_loss'"):
        IBUMAPConfig(repulsion_mode="sampling", repulsion_schedule="skip0")
    IBUMAPConfig(attraction_mode="true_loss", repulsion_schedule="constant")
    with pytest.raises(ValueError, match="only configurable for algorithm='ibumap'"):
        IBUMAP(algorithm="umap", repulsion_schedule="event")
    with pytest.raises(ValueError, match="Conflicting values"):
        IBUMAP(
            algorithm="ibumap",
            repulsion_schedule="event",
            ibumap=IBUMAPConfig(repulsion_schedule="skip0"),
        )
    assert IBUMAP(
        algorithm="ibumap", ibumap=IBUMAPConfig(repulsion_schedule="ramp_global")
    ).repulsion_schedule == "ramp_global"


def test_metal_rejects_non_constant_schedules():
    from ibumap.runtime.metal import MetalCapabilityError, validate_metal_config

    model = IBUMAP(algorithm="ibumap", repulsion_schedule="event")
    config = model.config
    config.runtime.device = "metal"
    with pytest.raises(MetalCapabilityError, match="repulsion_schedule"):
        validate_metal_config(config)


def test_counters_match_the_row_scan_calendar():
    edgesrc, epochs_per_sample = _calendar()
    n_epochs = 50
    expected = _reference_counts(edgesrc, epochs_per_sample, n_epochs)
    assert expected[0].sum() == 0

    next_sample = epochs_per_sample.copy()
    counts = np.zeros(edgesrc.size - 1, dtype=np.int32)
    for t in range(n_epochs):
        _count_due_entries_row_scan(edgesrc, next_sample, t, counts)
        np.testing.assert_array_equal(counts, expected[t])
        due = next_sample <= t
        next_sample[due] += epochs_per_sample[due]

    epoch_offsets, calendar_rows, calendar_edge_offsets, _, _ = (
        _build_sampling_attraction_calendar(edgesrc, epochs_per_sample, n_epochs)
    )
    for t in range(n_epochs):
        _count_due_entries_calendar(
            calendar_rows, calendar_edge_offsets,
            epoch_offsets[t], epoch_offsets[t + 1], counts,
        )
        np.testing.assert_array_equal(counts, expected[t])

    bucket_offsets, _, bucket_sources, due_epochs, _ = (
        _build_sampling_attraction_periodic(edgesrc, epochs_per_sample, n_epochs)
    )
    for t in range(n_epochs):
        _count_due_entries_periodic(bucket_offsets, bucket_sources, due_epochs, t, counts)
        np.testing.assert_array_equal(counts, expected[t])


@pytest.mark.parametrize("write_weights", [False, True])
@pytest.mark.parametrize("soft_constraint", [False, True])
def test_counted_attraction_kernel_matches_kernel_plus_counter(soft_constraint, write_weights):
    # The fused kernel must give the same forces, the same calendar advance and
    # the counts of the separate counter, epoch after epoch.
    edgesrc, epochs_per_sample = _calendar()
    n = edgesrc.size - 1
    rng = np.random.RandomState(5)
    edgetgt = rng.randint(0, n, size=int(edgesrc[-1])).astype(np.int64)
    embedding = rng.uniform(0, 10, size=(n, 2)).astype(np.float32)
    known = np.zeros(n, dtype=np.bool_)
    known[::7] = True
    reverse = np.full(n, -1, dtype=np.int64)
    reverse[known] = np.arange(int(known.sum()))
    positions = rng.uniform(0, 10, size=(int(known.sum()), 2)).astype(np.float32)
    next_plain = epochs_per_sample.copy()
    next_counted = epochs_per_sample.copy()
    next_reference = epochs_per_sample.copy()
    reference_counts = np.zeros(n, dtype=np.int32)
    counts = np.full(n, -1, dtype=np.int32)
    weights = np.full(n, -1.0, dtype=np.float32)
    unit = np.float32(0.5 * M / n)
    for t in range(30):
        _count_due_entries_row_scan(edgesrc, next_reference, t, reference_counts)
        due = next_reference <= t
        next_reference[due] += epochs_per_sample[due]
        force_plain = np.zeros_like(embedding)
        force_counted = np.zeros_like(embedding)
        args = (n, 1.58, 0.9, 0.7, t, epochs_per_sample)
        tail = (known, positions, reverse, soft_constraint, 0.1)
        UMAP_AttrForce_sampling(force_plain, embedding, edgesrc, edgetgt, *args, next_plain, *tail)
        total = UMAP_AttrForce_sampling_counted(force_counted, embedding, edgesrc, edgetgt, *args, next_counted,
                                                *tail, counts, weights, unit, write_weights)
        np.testing.assert_array_equal(force_counted, force_plain)
        np.testing.assert_array_equal(next_counted, next_plain)
        np.testing.assert_array_equal(counts, reference_counts)
        assert total == int(reference_counts.sum())
        if write_weights:
            # Same value as the NumPy path float32(counts) * float32(unit).
            np.testing.assert_array_equal(weights, reference_counts.astype(np.float32) * unit)
        else:
            assert np.all(weights == -1.0)


def test_state_weights():
    edgesrc, epochs_per_sample = _calendar()
    n = edgesrc.size - 1
    base = np.linspace(0.1, 1.0, n).astype(np.float32)
    expected = _reference_counts(edgesrc, epochs_per_sample, 20)
    unit = np.float32(0.5 * M / n)
    rates = np.zeros(n)
    for i in range(n):
        rates[i] = np.sum(1.0 / epochs_per_sample[edgesrc[i]:edgesrc[i + 1]])

    states = {
        name: _RepulsionScheduleState(
            name, is_gpu=False, base_neg_effects=base, edgesrc=edgesrc,
            epochs_per_sample=epochs_per_sample, n_vertices=n,
            negative_sample_rate=M, numeric_dtype=np.float32,
        )
        for name in REPULSION_SCHEDULES
    }
    next_sample = epochs_per_sample.copy()
    for t in range(20):
        for state in states.values():
            state.count_row_scan(edgesrc, next_sample, t)
        due = next_sample <= t
        next_sample[due] += epochs_per_sample[due]
        constant = states["constant"].neg_effects_for_epoch(t)
        assert constant is base
        skip0 = states["skip0"].neg_effects_for_epoch(t)
        if t == 0:
            assert not skip0.any()
        else:
            assert skip0 is base
        event = states["event"].neg_effects_for_epoch(t).copy()
        np.testing.assert_array_equal(event, expected[t].astype(np.float32) * unit)
        ramp = states["ramp_global"].neg_effects_for_epoch(t).copy()
        assert ramp.dtype == np.float32
        # Same epoch total as event; split in proportion to the activation rates.
        np.testing.assert_allclose(ramp.sum(), event.sum(), rtol=1e-5, atol=1e-12)
        np.testing.assert_allclose(
            ramp, rates * (0.5 * M / n) * expected[t].sum() / rates.sum(), rtol=1e-6
        )
    assert states["event"].summary()["repulsion_schedule_zero_epochs"] == 1




@pytest.mark.parametrize("schedule", ["skip0", "event", "ramp_global"])
@pytest.mark.parametrize("fused", [True, False])
def test_first_epoch_is_a_no_op(schedule, fused, tmp_path):
    graph, init = _graph_and_init()
    extra = {} if fused else {"diagnostics_path": str(tmp_path / "diag.csv")}
    embedding, costs = _fit(graph, init, n_epochs=1, repulsion_schedule=schedule, **extra)
    np.testing.assert_array_equal(embedding, init)
    assert costs["fused_m2p_update_epochs"] == (1 if fused else 0)
    constant, _ = _fit(graph, init, n_epochs=1, repulsion_schedule="constant", **extra)
    assert not np.array_equal(constant, init)


@pytest.mark.parametrize("schedule", ["skip0", "event", "ramp_global"])
def test_schedules_change_the_trajectory_and_stay_finite(schedule):
    graph, init = _graph_and_init()
    constant, _ = _fit(graph, init, repulsion_schedule="constant")
    embedding, costs = _fit(graph, init, repulsion_schedule=schedule)
    assert np.isfinite(embedding).all()
    assert not np.array_equal(embedding, constant)
    assert costs["repulsion_schedule"] == schedule


@pytest.mark.parametrize("mode", ["active_edge_calendar"])
@pytest.mark.parametrize("schedule", ["event", "ramp_global"])
def test_calendar_attraction_mode_matches_row_scan(schedule, mode):
    graph, init = _graph_and_init()
    row_scan, _ = _fit(graph, init, repulsion_schedule=schedule)
    calendar, _ = _fit(graph, init, repulsion_schedule=schedule, attraction_schedule_mode=mode)
    np.testing.assert_array_equal(calendar, row_scan)


@pytest.mark.parametrize("schedule", ["event", "ramp_global"])
def test_counting_schedules_ignore_the_graph_weight_scale(schedule):
    # C1: activation counts and rates use w / w_max, so scaling every weight by
    # a power of two leaves the run unchanged. The constant schedule uses the
    # raw weighted degree and does change.
    graph, init = _graph_and_init()
    scaled = graph.copy()
    scaled.data *= np.float32(0.5)
    reference, _ = _fit(graph, init, repulsion_schedule=schedule)
    embedding, _ = _fit(scaled, init, repulsion_schedule=schedule)
    np.testing.assert_array_equal(embedding, reference)
    constant, _ = _fit(graph, init, repulsion_schedule="constant")
    constant_scaled, _ = _fit(scaled, init, repulsion_schedule="constant")
    assert not np.array_equal(constant, constant_scaled)


# --- CUDA (skipped without a GPU) -------------------------------------------

@requires_gpu
def test_cuda_counter_matches_the_cpu_counter():
    import cupy as cp
    from ibumap.kernels.gpu.cupy_sparse import count_due_csr_entries_cupy

    edgesrc, epochs_per_sample = _calendar()
    # CUDA calendars are float32 (C5); compare both counters on the same one.
    epochs32 = epochs_per_sample.astype(np.float32)
    next_cpu = epochs32.copy()
    next_gpu = cp.asarray(epochs32)
    indptr_gpu = cp.asarray(edgesrc, dtype=cp.int32)
    counts_cpu = np.zeros(edgesrc.size - 1, dtype=np.int32)
    counts_gpu = cp.zeros(edgesrc.size - 1, dtype=cp.int32)
    epochs32_gpu = cp.asarray(epochs32)
    for t in range(50):
        _count_due_entries_row_scan(edgesrc, next_cpu, t, counts_cpu)
        count_due_csr_entries_cupy(indptr_gpu, next_gpu, t, counts_gpu)
        np.testing.assert_array_equal(cp.asnumpy(counts_gpu), counts_cpu)
        due = next_cpu <= t
        next_cpu[due] += epochs32[due]
        due_gpu = next_gpu <= t
        next_gpu[due_gpu] += epochs32_gpu[due_gpu]


@requires_gpu
@pytest.mark.parametrize("schedule", ["skip0", "event", "ramp_global"])
def test_cuda_first_epoch_is_a_no_op(schedule):
    X, graph, init = _data_graph_init()
    embedding, costs = _fit(graph, init, n_epochs=1, device="cuda", X=X, repulsion_schedule=schedule)
    np.testing.assert_array_equal(embedding, init)
    assert costs["repulsion_schedule"] == schedule
    constant, _ = _fit(graph, init, n_epochs=1, device="cuda", X=X, repulsion_schedule="constant")
    assert not np.array_equal(constant, init)


@requires_gpu
@pytest.mark.parametrize("schedule", ["skip0", "event", "ramp_global"])
def test_cuda_schedules_change_the_trajectory_and_stay_finite(schedule):
    X, graph, init = _data_graph_init()
    constant, _ = _fit(graph, init, device="cuda", X=X, repulsion_schedule="constant")
    embedding, _ = _fit(graph, init, device="cuda", X=X, repulsion_schedule=schedule)
    assert np.isfinite(embedding).all()
    assert not np.array_equal(embedding, constant)


@requires_gpu
@pytest.mark.parametrize("kernel", ["thread_per_row", "warp_per_row"])
def test_cuda_counted_attraction_kernels_match_plain_kernels(kernel):
    import cupy as cp
    import ibumap.optimizers.ibumap_optimizer as module
    from ibumap.kernels.gpu.cupy_ibfft import point_launch
    from ibumap.kernels.gpu.cupy_sparse import count_due_csr_entries_cupy

    edgesrc, epochs_per_sample = _calendar()
    n = edgesrc.size - 1
    rng = np.random.RandomState(5)
    edgetgt = cp.asarray(rng.randint(0, n, size=int(edgesrc[-1])), dtype=cp.int32)
    embedding = cp.asarray(rng.uniform(0, 10, size=(n, 2)), dtype=cp.float32)
    indptr = cp.asarray(edgesrc, dtype=cp.int32)
    epochs = cp.asarray(epochs_per_sample, dtype=cp.float32)
    next_plain, next_counted, next_reference = epochs.copy(), epochs.copy(), epochs.copy()
    reference_counts = cp.zeros(n, dtype=cp.int32)
    counts = cp.full(n, -1, dtype=cp.int32)
    weights = cp.full(n, -1.0, dtype=cp.float32)
    unit = np.float32(0.5 * M / n)
    if kernel == "warp_per_row":
        grid, block = module._warp_per_row_launch(n)
        plain, counted = (module.UMAP_AttrForce_sampling_warp_per_row_cu,
                          module.UMAP_AttrForce_sampling_warp_per_row_counted_cu)
    else:
        grid, block = point_launch(n)
        plain, counted = module.UMAP_AttrForce_sampling_cu, module.UMAP_AttrForce_sampling_counted_cu
    for t in range(30):
        count_due_csr_entries_cupy(indptr, next_reference, t, reference_counts)
        due = next_reference <= t
        next_reference[due] += epochs[due]
        force_plain = cp.zeros((n, 2), dtype=cp.float32)
        force_counted = cp.zeros((n, 2), dtype=cp.float32)
        head = (embedding, indptr, edgetgt, cp.int32(n), cp.float32(1.58), cp.float32(0.9), cp.float32(0.7),
                cp.int32(t), epochs)
        plain(grid, block, (force_plain, *head, next_plain))
        counted(grid, block, (force_counted, *head, next_counted, counts, weights, cp.float32(unit),
                              cp.int32(t % 2)))
        np.testing.assert_array_equal(cp.asnumpy(force_counted), cp.asnumpy(force_plain))
        np.testing.assert_array_equal(cp.asnumpy(next_counted), cp.asnumpy(next_plain))
        np.testing.assert_array_equal(cp.asnumpy(counts), cp.asnumpy(reference_counts))
        if t % 2:
            np.testing.assert_array_equal(cp.asnumpy(weights),
                                          cp.asnumpy(reference_counts).astype(np.float32) * unit)


@requires_gpu
def test_cuda_ramp_weights_kernel_matches_cupy_operations():
    import cupy as cp
    from ibumap.optimizers.ibumap_optimizer import _ramp_weights_cupy

    rng = np.random.RandomState(3)
    base = cp.asarray(rng.uniform(0, 1e-3, size=1000), dtype=cp.float32)
    counts = cp.asarray(rng.randint(0, 9, size=1000), dtype=cp.int32)
    rate_total = 1234.5678
    out = cp.empty_like(base)
    _ramp_weights_cupy()(base, counts.sum(dtype=cp.int64).reshape(1), rate_total, out)
    scale = (counts.sum(dtype=cp.int64).astype(cp.float64) / rate_total).astype(cp.float32)
    np.testing.assert_array_equal(cp.asnumpy(out), cp.asnumpy(base * scale))
