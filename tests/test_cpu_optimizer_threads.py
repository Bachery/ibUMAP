from types import SimpleNamespace

import pytest

from ibumap.runtime import cpu_optimizer_threads as policy


@pytest.fixture
def linux_runtime(monkeypatch, tmp_path):
    monkeypatch.setattr(policy, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(policy, "numba", SimpleNamespace(threading_layer=lambda: "tbb"))
    monkeypatch.setattr(policy, "pyfftw", SimpleNamespace(_threading_type="PTHREADS"))
    runtime = SimpleNamespace(allowed=set(range(16)), cpu_budget=16)
    monkeypatch.setattr(policy, "os", SimpleNamespace(sched_getaffinity=lambda _: runtime.allowed))
    monkeypatch.setattr(policy, "cpu_count", lambda: runtime.cpu_budget)
    monkeypatch.setattr(policy, "_CPU_SYSFS", tmp_path)
    for cpu in range(16):
        topology = tmp_path / f"cpu{cpu}/topology"
        topology.mkdir(parents=True)
        core = cpu % 8
        (topology / "thread_siblings_list").write_text(f"{core},{core + 8}\n")
    return runtime


@pytest.mark.parametrize(("n", "expected"), [(499_999, 8), (500_000, 16), (500_001, 16)])
def test_auto_uses_16_threads_from_500_000_points(linux_runtime, n, expected):
    assert policy.resolve_auto_optimizer_threads(n, 16) == expected


def test_auto_counts_only_cores_in_the_cpu_affinity(linux_runtime):
    linux_runtime.allowed = {0, 1, 8, 9}
    assert policy.resolve_auto_optimizer_threads(499_999, 16) == 2
    assert policy.resolve_auto_optimizer_threads(500_000, 16) == 4


def test_auto_respects_the_cpu_budget_and_caller_mask(linux_runtime):
    linux_runtime.cpu_budget = 6
    assert policy.resolve_auto_optimizer_threads(499_999, 16) == 6
    assert policy.resolve_auto_optimizer_threads(500_000, 16) == 6
    assert policy.resolve_auto_optimizer_threads(500_000, 4) == 4


def test_auto_inherits_the_mask_if_topology_is_missing(linux_runtime):
    (policy._CPU_SYSFS / "cpu0/topology/thread_siblings_list").unlink()
    assert policy.resolve_auto_optimizer_threads(499_999, 16) == 16


@pytest.mark.parametrize(
    ("platform", "layer", "fftw"),
    [("darwin", "tbb", "PTHREADS"), ("linux", "workqueue", "PTHREADS"), ("linux", "tbb", "OMP")],
)
def test_auto_inherits_the_mask_on_other_runtimes(linux_runtime, platform, layer, fftw):
    policy.sys.platform = platform
    policy.numba.threading_layer = lambda: layer
    policy.pyfftw._threading_type = fftw
    assert policy.resolve_auto_optimizer_threads(499_999, 16) == 16
