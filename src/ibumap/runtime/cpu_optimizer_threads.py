"""Choose the Numba thread mask for CPU ibUMAP's default ``optimizer_threads="auto"`` policy."""

from pathlib import Path
import os
import sys

from joblib import cpu_count
import numba
from pyfftw import pyfftw


_LARGE_LAYOUT_MIN_POINTS = 500_000
_CPU_SYSFS = Path("/sys/devices/system/cpu")


def resolve_auto_optimizer_threads(n_vertices: int, caller_threads: int) -> int:
    """Choose a layout mask after the caller has initialized Numba's thread pool."""
    if (
        sys.platform != "linux"
        or numba.threading_layer() != "tbb"
        or getattr(pyfftw, "_threading_type", None) != "PTHREADS"
    ):
        return caller_threads

    try:
        allowed_cpus = os.sched_getaffinity(0)
        if not allowed_cpus:
            return caller_threads
        budget = min(caller_threads, len(allowed_cpus), cpu_count())
        if n_vertices >= _LARGE_LAYOUT_MIN_POINTS:
            return min(budget, 16)

        # Each physical core has one sibling list shared by its logical CPUs.
        core_groups = {
            (_CPU_SYSFS / f"cpu{cpu}/topology/thread_siblings_list").read_text().strip()
            for cpu in allowed_cpus
        }
    except (AttributeError, OSError, ValueError):
        return caller_threads

    return caller_threads if "" in core_groups else min(budget, 8, len(core_groups))
