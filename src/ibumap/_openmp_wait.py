"""Ask for passive OpenMP waiting before an OpenMP build of pyFFTW loads its runtime.

PyPI wheels of pyFFTW bundle an OpenMP build of FFTW together with GNU
``libgomp`` (``pyfftw.libs/libgomp-<hash>.so*``). After every transform its idle
worker threads spin for a while (``GOMP_SPINCOUNT``), which starves the Numba
kernels that run between the FFTs of each CPU ibUMAP epoch. GNU libgomp reads
``OMP_WAIT_POLICY`` once, when the shared library is loaded, so the variable only
helps if it is set before that happens.

:func:`prefer_passive_openmp_wait` runs first in ``ibumap/__init__.py`` and only
uses the standard library. If the installed pyFFTW is an OpenMP wheel and the user
has not chosen a policy, it sets ``OMP_WAIT_POLICY=PASSIVE``. It also records which
OpenMP runtimes were already loaded, because those keep the policy they saw when
they were loaded: pyFFTW, or a PyPI scikit-learn wheel that bundles the same
``libgomp`` file, may have been imported first. The CPU FFT thread policy uses
:func:`bundled_openmp_fftw_passive` to fall back to one FFTW thread in that case.
"""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import sys
from typing import Any, Optional

_POLICY_VARIABLE = "OMP_WAIT_POLICY"
_PROC_MAPS = Path("/proc/self/maps")
_STATUS: Optional[dict[str, Any]] = None


def pyfftw_bundled_libgomp() -> list[str]:
    """Return the bundled OpenMP runtimes of an installed pyFFTW wheel without importing it."""
    try:
        spec = importlib.util.find_spec("pyfftw")
    except (ImportError, ValueError):
        return []
    if spec is None or not spec.submodule_search_locations:
        return []
    package = Path(next(iter(spec.submodule_search_locations)))
    libs = package.parent / "pyfftw.libs"
    if not libs.is_dir():
        return []
    return sorted(path.name for path in libs.glob("libgomp*"))


def loaded_libgomp() -> Optional[list[str]]:
    """Return basenames of the libgomp copies mapped into this process, or None if unknown."""
    try:
        maps = _PROC_MAPS.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    names = set()
    for line in maps.splitlines():
        fields = line.split()
        if len(fields) < 6 or not fields[-1].startswith("/"):
            continue
        name = Path(fields[-1]).name
        if name.startswith("libgomp"):
            names.add(name)
    return sorted(names)


def _is_passive(value: Optional[str]) -> bool:
    return value is not None and value.strip().upper() == "PASSIVE"


def prefer_passive_openmp_wait() -> dict[str, Any]:
    """Set ``OMP_WAIT_POLICY=PASSIVE`` for an OpenMP pyFFTW wheel unless the user chose a value.

    The first call does the work and stores the result; later calls return a copy
    of it. Keys:

    ``action``
        ``"set_passive"``, ``"respect_user"`` (the variable was already set), or
        ``"not_openmp_build"`` (no bundled libgomp; nothing changed).
    ``expected_bundled_passive``
        Whether the bundled runtime used by FFTW is expected to wait passively
        (None when pyFFTW is not an OpenMP wheel).
    ``expected_env_libgomp_passive``
        The same for other libgomp copies, e.g. Numba's OpenMP threading layer.
    """
    global _STATUS
    if _STATUS is not None:
        return deepcopy(_STATUS)

    bundled = pyfftw_bundled_libgomp()
    already = loaded_libgomp()
    user_value = os.environ.get(_POLICY_VARIABLE)
    status: dict[str, Any] = {
        "pyfftw_openmp_build": bool(bundled),
        "bundled_libgomp": bundled,
        "user_value": user_value,
        "pyfftw_imported_before": "pyfftw" in sys.modules,
        "libgomp_loaded_before": already,
        "unknown_loaded_state": already is None,
    }
    if not bundled:
        status["action"] = "not_openmp_build"
    elif user_value is not None:
        status["action"] = "respect_user"
    else:
        os.environ[_POLICY_VARIABLE] = "PASSIVE"
        status["action"] = "set_passive"

    value_now = os.environ.get(_POLICY_VARIABLE)
    if status["action"] == "respect_user":
        # A value the user chose is trusted for every runtime: it was normally
        # set before start-up, or in-process before the relevant imports.
        bundled_passive = env_passive = _is_passive(value_now)
    else:
        # Runtimes loaded from now on read the current value; runtimes that are
        # already loaded keep the default policy they saw then.
        loaded = set(already or [])
        bundled_loaded = status["pyfftw_imported_before"] or bool(loaded & set(bundled))
        env_loaded = bool(loaded - set(bundled))
        bundled_passive = _is_passive(value_now) and not bundled_loaded
        env_passive = _is_passive(value_now) and not env_loaded

    status["omp_wait_policy"] = value_now
    status["expected_bundled_passive"] = bundled_passive if bundled else None
    status["expected_env_libgomp_passive"] = env_passive
    _STATUS = status
    return deepcopy(status)


def get_openmp_wait_status() -> dict[str, Any]:
    """Return what ``import ibumap`` did about ``OMP_WAIT_POLICY`` (see :func:`prefer_passive_openmp_wait`)."""
    return prefer_passive_openmp_wait()


def bundled_openmp_fftw_passive() -> bool:
    """False only for an OpenMP pyFFTW wheel whose runtime is expected to spin."""
    status = prefer_passive_openmp_wait()
    return not status["pyfftw_openmp_build"] or bool(status["expected_bundled_passive"])


def _reset_for_tests() -> None:
    global _STATUS
    _STATUS = None
