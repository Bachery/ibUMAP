# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, the ibUMAP authors.
#
# Parts of this file are adapted from umap-learn (BSD-3-Clause,
# Copyright (c) 2017, Leland McInnes). See THIRD_PARTY_NOTICES.md.

"""Names and post-processing of the spectral initialization scale policies.

``spectral_scale_policy`` decides what happens to the spectral layout after the
eigensolver:

``umap``
    umap-learn 0.5's post-processing: scale uniformly to ``max|x| = 10``, add
    ``N(0, 1e-4)`` noise, then min-max each axis to ``[0, 10]``. Given the same
    eigenvectors and the same ``numpy.random.RandomState``, the CPU result is
    bitwise identical to ``umap.umap_.noisy_scale_coords`` followed by the
    normalization in ``umap.umap_.simplicial_set_embedding``.
``umap_centered``
    ``umap`` translated by ``-5`` to ``[-5, 5]``. Translation is an exact
    symmetry of the optimizers, so it differs from ``umap`` only by rounding.
``raw``
    The eigensolver output cast to the working dtype, without scaling or noise.
``v010_compact``
    ibumap/ibUMAP v0.1.0's ``fft_compact``: translate to the bounding-box
    center, reflect each axis deterministically, shrink uniformly only when the
    global span exceeds ``spectral_max_span``, and add relative noise. It keeps
    the eigenvectors' aspect ratio and a span of at most ``spectral_max_span``.
``v010_box10``
    v0.1.0's ``legacy_box10``: the ``umap`` scaling and per-axis ``[0, 10]``
    normalization, followed by the deterministic axis reflection and then the
    ``N(0, 1e-4)`` noise.
``v010_box10_unoriented``
    ``v010_box10`` without the reflection (v0.1.0's
    ``legacy_box10_unoriented``).

``auto`` resolves to ``umap`` for every algorithm. The v0.1.0 names
(``fft_compact``, ``legacy_box10``, ``legacy_box10_unoriented``) remain
accepted as deprecated aliases and keep their v0.1.0 behavior bit for bit.
"""

from __future__ import annotations

from typing import Any
import warnings


SPECTRAL_SCALE_POLICIES = (
    "umap",
    "umap_centered",
    "raw",
    "v010_compact",
    "v010_box10",
    "v010_box10_unoriented",
)
DEPRECATED_SPECTRAL_SCALE_POLICY_ALIASES = {
    "fft_compact": "v010_compact",
    "legacy_box10": "v010_box10",
    "legacy_box10_unoriented": "v010_box10_unoriented",
}
ACCEPTED_SPECTRAL_SCALE_POLICIES = (
    ("auto",)
    + SPECTRAL_SCALE_POLICIES
    + tuple(DEPRECATED_SPECTRAL_SCALE_POLICY_ALIASES)
)
AUTO_SPECTRAL_SCALE_POLICY = "umap"

# umap-learn's noisy_scale_coords(max_coord=10, noise=0.0001).
UMAP_MAX_COORD = 10.0
UMAP_NOISE_SCALE = 1e-4
UMAP_CENTERED_SHIFT = 5.0


def validate_spectral_scale_policy(policy: Any) -> str:
    """Return ``policy`` as a string, raising if it is not an accepted name."""

    policy = str(policy)
    if policy not in ACCEPTED_SPECTRAL_SCALE_POLICIES:
        raise ValueError(
            "spectral_scale_policy must be one of: "
            + ", ".join(ACCEPTED_SPECTRAL_SCALE_POLICIES)
        )
    return policy


def warn_deprecated_spectral_scale_policy(policy: str, *, stacklevel: int = 3) -> None:
    replacement = DEPRECATED_SPECTRAL_SCALE_POLICY_ALIASES.get(policy)
    if replacement is not None:
        warnings.warn(
            f"spectral_scale_policy={policy!r} is deprecated; use "
            f"{replacement!r}, which behaves identically. The default "
            f"('auto') now resolves to {AUTO_SPECTRAL_SCALE_POLICY!r}.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )


def canonical_spectral_scale_policy(
    policy: Any,
    *,
    warn: bool = True,
    stacklevel: int = 3,
) -> str:
    """Map an accepted policy name, alias, or ``auto`` to its canonical name."""

    policy = validate_spectral_scale_policy(policy)
    if policy == "auto":
        return AUTO_SPECTRAL_SCALE_POLICY
    if policy in DEPRECATED_SPECTRAL_SCALE_POLICY_ALIASES:
        if warn:
            warn_deprecated_spectral_scale_policy(policy, stacklevel=stacklevel + 1)
        return DEPRECATED_SPECTRAL_SCALE_POLICY_ALIASES[policy]
    return policy


def umap_noisy_scale(array_module: Any, coords: Any, random_state: Any, dtype: Any) -> Any:
    """``umap.umap_.noisy_scale_coords(coords, random_state, 10, 0.0001)``.

    The expression order matches umap-learn so that the float32 CPU result is
    bitwise identical for the same input and ``RandomState``.
    """

    scale_denominator = array_module.abs(coords).max()
    denominator_value = float(scale_denominator)
    if not (denominator_value > 0.0 and denominator_value < float("inf")):
        raise FloatingPointError(
            "spectral initialization has an invalid global scaling denominator"
        )
    # umap-learn passes max_coord=10 (an int) and keeps the array scalar.
    expansion = 10 / scale_denominator
    scaled = (coords * expansion).astype(dtype)
    noise = random_state.normal(scale=UMAP_NOISE_SCALE, size=scaled.shape)
    return scaled + noise.astype(dtype)


def umap_minmax_normalize(array_module: Any, embedding: Any, dtype: Any) -> Any:
    """umap-learn's final per-axis normalization to ``[0, 10]``.

    Unlike the v0.1.0 policies, no epsilon is added to the denominator; a
    constant axis is reported instead of being silently mapped to zero.
    """

    low = array_module.min(embedding, 0)
    high = array_module.max(embedding, 0)
    span = high - low
    if bool(array_module.any(~(span > 0))):
        raise FloatingPointError(
            "spectral initialization has a constant axis; per-axis [0, 10] "
            "normalization is undefined"
        )
    normalized = UMAP_MAX_COORD * (embedding - low) / span
    return array_module.ascontiguousarray(normalized.astype(dtype))


# Precision of the spectral graph Laplacian ----------------------------------------------------
#
# ``spectral_laplacian_precision`` decides how the CPU eigensolver input is
# built:
#
# ``umap``
#     As in umap-learn: degrees and ``D^-1/2 G D^-1/2`` are computed in the
#     graph's own dtype (float32 for UMAP graphs); subtracting from the float64
#     identity makes the solver run in float64.
# ``float64``
#     ibumap/ibUMAP v0.1.0 on the CPU: the graph is cast to float64 first.
# ``auto``
#     ``float64`` for the ``v010_*`` scale policies (so that they reproduce
#     v0.1.0 bit for bit) and ``umap`` otherwise.
#
# The CUDA spectral layout always builds and solves in float32; it accepts
# ``auto`` and ``umap`` and rejects ``float64``.

SPECTRAL_LAPLACIAN_PRECISIONS = ("auto", "umap", "float64")


def validate_spectral_laplacian_precision(precision: Any) -> str:
    precision = str(precision)
    if precision not in SPECTRAL_LAPLACIAN_PRECISIONS:
        raise ValueError(
            "spectral_laplacian_precision must be one of: "
            + ", ".join(SPECTRAL_LAPLACIAN_PRECISIONS)
        )
    return precision


def resolve_spectral_laplacian_precision(precision: Any, scale_policy: str) -> str:
    """Resolve ``auto`` for the CPU, given a canonical scale policy name."""

    precision = validate_spectral_laplacian_precision(precision)
    if precision != "auto":
        return precision
    return "float64" if str(scale_policy).startswith("v010_") else "umap"
