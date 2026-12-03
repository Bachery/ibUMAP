"""Choose the FFTW plan thread count for CPU ibFFT."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Optional
import warnings

from joblib import cpu_count

from .. import _openmp_wait


FFT_THREADS_ENV = "IBUMAP_FFT_THREADS"
DEFAULT_MAX_FFT_THREADS = 8
_fallback_warned = False


@dataclass(frozen=True, slots=True)
class FFTThreadChoice:
    threads: int
    # "explicit" (FFTConfig.threads), "env" (IBUMAP_FFT_THREADS), "default",
    # or "openmp_fallback" (OpenMP pyFFTW whose runtime is not passive).
    source: str


def available_cpu_count() -> int:
    """CPUs this process may use: affinity mask, cgroup quota and LOKY_MAX_CPU_COUNT."""
    try:
        allowed = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = os.cpu_count() or 1
    try:
        budget = int(cpu_count())
    except Exception:  # joblib cannot determine a budget on some platforms
        budget = allowed
    return max(1, min(allowed, budget))


def _env_fft_threads() -> Optional[int]:
    raw = os.environ.get(FFT_THREADS_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f"{FFT_THREADS_ENV} must be a positive integer, got {raw!r}")
    return value


def _warn_openmp_fallback() -> None:
    global _fallback_warned
    if _fallback_warned:
        return
    _fallback_warned = True
    status = _openmp_wait.get_openmp_wait_status()
    if status["action"] == "respect_user":
        reason = f"OMP_WAIT_POLICY is set to {status['omp_wait_policy']!r}"
    else:
        reason = (
            "its OpenMP runtime was loaded (by importing pyfftw, or a PyPI "
            "scikit-learn/umap-learn/pynndescent) before ibumap could set "
            "OMP_WAIT_POLICY=PASSIVE"
        )
    warnings.warn(
        "pyFFTW uses an OpenMP build of FFTW and "
        f"{reason}, so idle FFTW threads would spin and slow down the CPU "
        "optimizer. CPU ibFFT uses 1 FFTW thread instead. To use more threads, "
        "import ibumap before those packages, start Python with "
        "OMP_WAIT_POLICY=PASSIVE, or install pyFFTW from conda-forge "
        "(pthreads FFTW). FFTConfig(threads=...) or IBUMAP_FFT_THREADS sets the "
        "count explicitly.",
        RuntimeWarning,
        stacklevel=3,
    )


def resolve_cpu_fft_threads(requested: Optional[int] = None) -> FFTThreadChoice:
    """Resolve FFTW plan threads.

    An explicit ``FFTConfig.threads`` wins, then ``IBUMAP_FFT_THREADS``. Otherwise
    the default is ``min(8, available CPUs)``, except with an OpenMP pyFFTW
    wheel whose runtime is not expected to wait passively: then one thread, with
    a one-time warning. FFTW's thread count can change results on large grids,
    so bitwise-reproducible runs should set it explicitly.
    """
    if requested is not None:
        return FFTThreadChoice(int(requested), "explicit")
    env_threads = _env_fft_threads()
    if env_threads is not None:
        return FFTThreadChoice(env_threads, "env")
    if not _openmp_wait.bundled_openmp_fftw_passive():
        _warn_openmp_fallback()
        return FFTThreadChoice(1, "openmp_fallback")
    return FFTThreadChoice(min(DEFAULT_MAX_FFT_THREADS, available_cpu_count()), "default")


def _reset_warning_for_tests() -> None:
    global _fallback_warned
    _fallback_warned = False
