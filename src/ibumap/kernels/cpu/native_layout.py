"""Optional oneTBB kernels for the CPU ibUMAP layout.

``optimizer_kernels`` selects who runs the per-epoch layout kernels of CPU
ibUMAP (sampled attraction, range scan, p=1 binning and the fused M2P update):

``"numba"``
    The Numba kernels (default).
``"native"``
    The C++ kernels of the optional ``_tbb_layout`` extension, in a persistent
    oneTBB arena sized to the optimizer's Numba mask. They reproduce the Numba
    kernels statement for statement, so the embedding is bitwise identical.
    Requires the extension, Numba's TBB threading layer, a single oneTBB runtime
    in the process and a float32 layout; raises otherwise.
``"auto"``
    ``"native"`` when those requirements hold, else ``"numba"``.

``optimizer_tbb_leave_policy`` sets how oneTBB worker threads leave idle arenas
while the layout runs: ``"default"`` keeps oneTBB's behaviour (workers spin for
a while), ``"fast"`` makes them leave at once (oneTBB 2023.1 preview API),
``"auto"`` uses ``"fast"`` when available. The policy is held only for the
duration of the layout; Numba creates an arena for each parallel region and
oneTBB reads the policy when an arena is initialized.

Kernels and calls the extension does not cover (float64 layouts, soft
constraints, p > 1 interpolation, calendar attraction schedules, CUDA, Metal)
keep the Numba path.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
import sys
from typing import Iterator, Optional

import numpy as np

try:
    from . import _tbb_layout as _extension
except ImportError as exc:  # optional build; see setup.py
    _extension = None
    _IMPORT_ERROR: Optional[str] = f"{type(exc).__name__}: {exc}"
else:
    _IMPORT_ERROR = None


OPTIMIZER_KERNELS = ("numba", "native", "auto")
TBB_LEAVE_POLICIES = ("default", "fast", "auto")

_F32 = np.dtype(np.float32)
_F64 = np.dtype(np.float64)
_I32 = np.dtype(np.int32)
_INDEX_DTYPES = (np.dtype(np.int32), np.dtype(np.int64))


def validate_optimizer_kernels(value) -> str:
    if value not in OPTIMIZER_KERNELS:
        raise ValueError("optimizer_kernels must be one of: numba, native, auto")
    return str(value)


def validate_tbb_leave_policy(value) -> str:
    if value not in TBB_LEAVE_POLICIES:
        raise ValueError("optimizer_tbb_leave_policy must be one of: default, fast, auto")
    return str(value)


def extension_available() -> bool:
    return _extension is not None


def extension_import_error() -> Optional[str]:
    return _IMPORT_ERROR


def runtime_info() -> Optional[dict]:
    """oneTBB version, interface levels, fast-leave support and library path."""
    return None if _extension is None else dict(_extension.runtime_info())


def _is_tbb_runtime(name: str) -> bool:
    return name.startswith(("libtbb.", "libtbb_debug.", "tbb12"))


def loaded_tbb_runtimes() -> Optional[list[str]]:
    """Distinct oneTBB runtime libraries mapped into this process.

    Returns ``None`` where the platform offers no inexpensive way to list them.
    """
    paths = set()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/maps", encoding="utf-8") as maps:
                lines = maps.read().splitlines()
        except OSError:
            return None
        for line in lines:
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and fields[5].startswith("/"):
                path = fields[5].strip()
                if _is_tbb_runtime(os.path.basename(path)):
                    paths.add(os.path.realpath(path))
        return sorted(paths)
    if sys.platform == "darwin":
        import ctypes

        try:
            dyld = ctypes.CDLL(None)
            dyld._dyld_image_count.restype = ctypes.c_uint32
            dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
            dyld._dyld_get_image_name.restype = ctypes.c_char_p
            names = (
                dyld._dyld_get_image_name(index)
                for index in range(dyld._dyld_image_count())
            )
            for name in names:
                if name and _is_tbb_runtime(os.path.basename(name.decode())):
                    paths.add(os.path.realpath(name.decode()))
        except (AttributeError, OSError):
            return None
        return sorted(paths)
    return None


def tbb_runtime_problem() -> Optional[str]:
    """Why the extension cannot share Numba's oneTBB runtime, or ``None``."""
    if _extension is None:
        return "extension_unavailable"
    import numba

    numba.get_num_threads()  # loads Numba's threading layer
    try:
        layer = numba.threading_layer()
    except ValueError:
        return "numba_threading_layer_uninitialized"
    if layer != "tbb":
        return f"numba_threading_layer_{layer}"
    runtimes = loaded_tbb_runtimes()
    if runtimes is not None and len(runtimes) != 1:
        return "multiple_tbb_runtimes" if runtimes else "tbb_runtime_not_found"
    return None


class NativeLayout:
    """Kernel dispatch for one CPU ibUMAP layout.

    The ``can_*`` methods check dtypes and layouts; callers fall back to Numba
    when they return ``False``. The extension validates shapes again.
    """

    __slots__ = ("threads", "fast_leave", "calls")

    def __init__(self, threads: int, fast_leave: bool = False) -> None:
        self.threads = int(threads)
        self.fast_leave = bool(fast_leave)
        self.calls = {"attraction": 0, "bounds": 0, "box": 0, "fused_update": 0}

    @staticmethod
    def _f32_pairs(array) -> bool:
        return (
            isinstance(array, np.ndarray)
            and array.dtype == _F32
            and array.ndim == 2
            and array.shape[1] == 2
            and array.flags.c_contiguous
        )

    def can_attract(self, attr_force, embedding, edgesrc, edgetgt,
                    epochs_per_sample, epoch_of_next_sample,
                    counts=None, weights=None) -> bool:
        return (
            self._f32_pairs(attr_force)
            and self._f32_pairs(embedding)
            and isinstance(edgesrc, np.ndarray)
            and isinstance(edgetgt, np.ndarray)
            and edgesrc.dtype in _INDEX_DTYPES
            and edgetgt.dtype == edgesrc.dtype
            and edgesrc.flags.c_contiguous
            and edgetgt.flags.c_contiguous
            and isinstance(epochs_per_sample, np.ndarray)
            and isinstance(epoch_of_next_sample, np.ndarray)
            and epochs_per_sample.dtype == _F64
            and epoch_of_next_sample.dtype == _F64
            and epochs_per_sample.flags.c_contiguous
            and epoch_of_next_sample.flags.c_contiguous
            and (counts is None or (isinstance(counts, np.ndarray) and counts.dtype == _I32))
            and (weights is None or (isinstance(weights, np.ndarray) and weights.dtype == _F32))
        )

    def attraction(self, attr_force, embedding, edgesrc, edgetgt, a, b, alpha,
                   epoch_itr, epochs_per_sample, epoch_of_next_sample,
                   counts=None, weights=None, unit=0.0) -> int:
        """UMAP_AttrForce_sampling; with ``counts`` UMAP_AttrForce_sampling_counted.

        ``weights`` (with ``counts``) receives ``counts * unit``. Returns the
        number of active edges when counting, else 0.
        """
        self.calls["attraction"] += 1
        return _extension.attraction(
            attr_force, embedding, edgesrc, edgetgt, epochs_per_sample,
            epoch_of_next_sample, float(a), float(b), float(alpha), int(epoch_itr),
            self.threads, self.fast_leave, counts, weights, float(unit),
        )

    def can_bound(self, values, partial_min, partial_max, partial_bad) -> bool:
        return (
            isinstance(values, np.ndarray)
            and values.dtype == _F32
            and values.flags.c_contiguous
            and partial_min.dtype == _F32
            and partial_max.dtype == _F32
            and partial_bad.dtype == np.dtype(np.int64)
        )

    def bounds(self, values, chunk_size, partial_min, partial_max, partial_bad) -> None:
        self.calls["bounds"] += 1
        _extension.bounds(
            values, int(chunk_size), partial_min, partial_max, partial_bad,
            self.threads, self.fast_leave,
        )

    def can_box(self, box_idx, points, box_width, min_coord) -> bool:
        return (
            isinstance(box_idx, np.ndarray)
            and box_idx.dtype == _I32
            and box_idx.flags.c_contiguous
            and self._f32_pairs(points)
            and isinstance(box_width, np.float32)
            and isinstance(min_coord, np.float32)
        )

    def box(self, box_idx, points, box_width, min_coord, n_boxes_per_dim, n) -> None:
        self.calls["box"] += 1
        _extension.box(
            box_idx, points, int(n), float(box_width), float(min_coord),
            int(n_boxes_per_dim), self.threads, self.fast_leave,
        )

    def can_update(self, embedding, attr_force, box_idx, mesh, neg_effects) -> bool:
        return (
            self._f32_pairs(embedding)
            and self._f32_pairs(attr_force)
            and isinstance(box_idx, np.ndarray)
            and box_idx.dtype == _I32
            and box_idx.flags.c_contiguous
            and isinstance(mesh, np.ndarray)
            and mesh.dtype == _F32
            and mesh.flags.c_contiguous
            and isinstance(neg_effects, np.ndarray)
            and neg_effects.dtype == _F32
            and neg_effects.flags.c_contiguous
        )

    def fused_update(self, embedding, attr_force, box_idx, mesh, n_boxes_per_dim,
                     n, alpha, neg_effects, clip_enabled, clip_norm) -> None:
        """NegF_p1_fused_update; ``embedding`` is also the field's ``Y``."""
        self.calls["fused_update"] += 1
        _extension.fused_update(
            embedding, attr_force, box_idx, mesh, int(n), int(n_boxes_per_dim),
            float(alpha), neg_effects, bool(clip_enabled), float(clip_norm),
            self.threads, self.fast_leave,
        )


@dataclass(frozen=True)
class NativeLayoutResolution:
    """Resolved kernel backend and leave policy for one CPU ibUMAP layout."""

    kernels_requested: str
    kernels: str
    kernels_reason: str
    leave_policy_requested: str
    leave_policy: str
    leave_policy_reason: str
    threads: int

    def make_layout(self) -> Optional[NativeLayout]:
        if self.kernels != "native":
            return None
        return NativeLayout(self.threads, fast_leave=self.leave_policy == "fast")

    def summary(self, layout: Optional[NativeLayout] = None) -> dict:
        info = runtime_info() if self.kernels == "native" or self.leave_policy == "fast" else None
        calls = layout.calls if layout is not None else {}
        return {
            "optimizer_kernels_requested": self.kernels_requested,
            "optimizer_kernels": self.kernels,
            "optimizer_kernels_reason": self.kernels_reason,
            "optimizer_tbb_leave_policy_requested": self.leave_policy_requested,
            "optimizer_tbb_leave_policy": self.leave_policy,
            "optimizer_tbb_leave_policy_reason": self.leave_policy_reason,
            "optimizer_tbb_runtime_version": (
                "" if info is None else str(info["tbb_runtime_version"])
            ),
            "native_attraction_calls": int(calls.get("attraction", 0)),
            "native_bounds_calls": int(calls.get("bounds", 0)),
            "native_box_calls": int(calls.get("box", 0)),
            "native_fused_update_calls": int(calls.get("fused_update", 0)),
        }


def resolve_native_layout(kernels: str, leave_policy: str, *, numeric_dtype,
                          threads: int) -> NativeLayoutResolution:
    """Resolve the CPU layout kernels and the oneTBB leave policy.

    Explicit ``"native"`` and ``"fast"`` raise ``RuntimeError`` when their
    requirements are not met; ``"auto"`` falls back and records the reason.
    """
    kernels = validate_optimizer_kernels(kernels)
    leave_policy = validate_tbb_leave_policy(leave_policy)
    if kernels == "numba" and leave_policy == "default":
        return NativeLayoutResolution(
            kernels, "numba", "requested", leave_policy, "default", "requested", int(threads)
        )
    problem = tbb_runtime_problem()

    if kernels == "numba":
        resolved_kernels, kernels_reason = "numba", "requested"
    else:
        kernels_problem = problem
        if kernels_problem is None and np.dtype(numeric_dtype) != _F32:
            kernels_problem = f"{np.dtype(numeric_dtype).name}_layout"
        if kernels_problem is None:
            resolved_kernels = "native"
            kernels_reason = "requested" if kernels == "native" else "available"
        elif kernels == "native":
            raise RuntimeError(
                f"optimizer_kernels='native' is unavailable ({kernels_problem}). "
                "It needs the optional _tbb_layout extension (built when oneTBB "
                "headers and libtbb are found at install time), Numba's TBB "
                "threading layer, one oneTBB runtime in the process and a float32 "
                f"layout. Extension import: {_IMPORT_ERROR or 'ok'}"
            )
        else:
            resolved_kernels, kernels_reason = "numba", kernels_problem

    if leave_policy == "default":
        resolved_leave, leave_reason = "default", "requested"
    else:
        leave_problem = problem
        if leave_problem is None and not runtime_info()["fast_leave_supported"]:
            leave_problem = "tbb_fast_leave_unsupported"
        if leave_problem is None:
            resolved_leave = "fast"
            leave_reason = "requested" if leave_policy == "fast" else "available"
        elif leave_policy == "fast":
            raise RuntimeError(
                f"optimizer_tbb_leave_policy='fast' is unavailable ({leave_problem}). "
                "It needs the optional _tbb_layout extension built against oneTBB "
                "2023.1 or newer, the same oneTBB runtime and Numba's TBB "
                f"threading layer. Extension import: {_IMPORT_ERROR or 'ok'}"
            )
        else:
            resolved_leave, leave_reason = "default", leave_problem

    return NativeLayoutResolution(
        kernels, resolved_kernels, kernels_reason,
        leave_policy, resolved_leave, leave_reason, int(threads),
    )


@contextmanager
def tbb_leave_policy(policy: str) -> Iterator[None]:
    """Hold the oneTBB fast leave policy while the block runs."""
    if policy != "fast":
        yield
        return
    _extension.acquire_fast_leave()
    try:
        yield
    finally:
        _extension.release_fast_leave()
