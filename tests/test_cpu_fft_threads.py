"""FFTW plan thread policy for CPU ibFFT."""

import warnings

import numba
import numpy as np
import pytest

from ibumap import FFTConfig, IBUMAP
from ibumap.kernels.cpu import ibfft
from ibumap.runtime import cpu_fft_threads as policy


@pytest.fixture
def fft_runtime(monkeypatch):
    state = {"passive": True, "cpus": 16}
    monkeypatch.delenv(policy.FFT_THREADS_ENV, raising=False)
    monkeypatch.setattr(policy._openmp_wait, "bundled_openmp_fftw_passive", lambda: state["passive"])
    monkeypatch.setattr(policy, "available_cpu_count", lambda: state["cpus"])
    policy._reset_warning_for_tests()
    yield state
    policy._reset_warning_for_tests()


@pytest.mark.parametrize(("cpus", "expected"), [(16, 8), (8, 8), (6, 6), (1, 1)])
def test_default_is_eight_threads_within_the_cpu_budget(fft_runtime, cpus, expected):
    fft_runtime["cpus"] = cpus
    assert policy.resolve_cpu_fft_threads() == policy.FFTThreadChoice(expected, "default")


def test_explicit_threads_win_over_environment_and_budget(fft_runtime, monkeypatch):
    monkeypatch.setenv(policy.FFT_THREADS_ENV, "4")
    fft_runtime["cpus"] = 2
    assert policy.resolve_cpu_fft_threads(12) == policy.FFTThreadChoice(12, "explicit")
    assert policy.resolve_cpu_fft_threads() == policy.FFTThreadChoice(4, "env")
    assert ibfft._resolve_fft_threads(None) == 4


@pytest.mark.parametrize("raw", ["0", "-2", "eight"])
def test_invalid_environment_value_is_rejected(fft_runtime, monkeypatch, raw):
    monkeypatch.setenv(policy.FFT_THREADS_ENV, raw)
    with pytest.raises(ValueError, match=policy.FFT_THREADS_ENV):
        policy.resolve_cpu_fft_threads()


def test_blank_environment_value_uses_the_default(fft_runtime, monkeypatch):
    monkeypatch.setenv(policy.FFT_THREADS_ENV, " ")
    assert policy.resolve_cpu_fft_threads().source == "default"


def test_spinning_openmp_fftw_falls_back_to_one_thread_and_warns_once(fft_runtime):
    fft_runtime["passive"] = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = policy.resolve_cpu_fft_threads()
        second = policy.resolve_cpu_fft_threads()
    assert first == second == policy.FFTThreadChoice(1, "openmp_fallback")
    assert [w.category for w in caught] == [RuntimeWarning]
    assert "conda-forge" in str(caught[0].message)


def test_explicit_threads_are_honored_without_warning_under_fallback(fft_runtime, monkeypatch):
    fft_runtime["passive"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert policy.resolve_cpu_fft_threads(8) == policy.FFTThreadChoice(8, "explicit")
        monkeypatch.setenv(policy.FFT_THREADS_ENV, "2")
        assert policy.resolve_cpu_fft_threads() == policy.FFTThreadChoice(2, "env")


def test_available_cpu_count_is_positive():
    assert policy.available_cpu_count() >= 1


def _iris_like(n=200, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=6.0, size=(4, 8))
    labels = rng.integers(0, 4, size=n)
    return (centers[labels] + rng.normal(size=(n, 8))).astype(np.float32)


def test_optimizer_records_the_fft_thread_source_and_runtime(fft_runtime):
    fft_runtime["passive"] = False
    X = _iris_like()
    model = IBUMAP(n_epochs=10, random_state=0, deterministic=True, fft=FFTConfig(threads=1))
    model.fit_transform(X)
    costs = model.get_time_costs()
    assert costs["optimizer_fft_threads"] == 1
    assert costs["optimizer_fft_threads_source"] == "explicit"
    assert costs["fftw_threading_type"] in {"OMP", "PTHREADS", "None"}
    assert costs["openmp_wait_action"] in {"set_passive", "respect_user", "not_openmp_build"}
    assert "omp_wait_policy" in costs

    with pytest.warns(RuntimeWarning, match="OpenMP build of FFTW"):
        IBUMAP(n_epochs=2, random_state=0, deterministic=True).fit_transform(X)


@pytest.mark.skipif(numba.get_num_threads() < 2, reason="needs at least two Numba threads")
def test_cpu_ibumap_embedding_does_not_depend_on_numba_threads():
    X = _iris_like(400)
    embeddings = []
    for threads in (1, min(numba.get_num_threads(), 8)):
        model = IBUMAP(
            n_epochs=50,
            random_state=42,
            deterministic=True,
            optimizer_threads=threads,
            fft=FFTConfig(threads=1),
        )
        embeddings.append(model.fit_transform(X))
        assert model.get_time_costs()["optimizer_numba_threads"] == threads
    assert embeddings[0].tobytes() == embeddings[1].tobytes()
