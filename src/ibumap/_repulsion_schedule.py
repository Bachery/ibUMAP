"""Names and per-epoch weights of the ibUMAP repulsion schedules.

ibUMAP evaluates the dense repulsive field ``R_i`` every epoch and scales it by
a per-point weight. ``repulsion_schedule`` decides how that weight changes over
epochs. Attraction always follows UMAP's sampling calendar: an entry ``(i, j)``
with sampling interval ``tau_ij = w_max / w_ij >= 1`` is first active at
epoch ``tau_ij``, so no entry is active at epoch ``0``.

Let ``m`` be ``negative_sample_rate``, ``n`` the number of points, ``d_i`` the
weighted degree (row sum of the optimizer graph), ``a_i(t)`` the number of
entries with head ``i`` that are active at epoch ``t``, ``A(t) = sum_i a_i(t)``,
and ``r_i = sum_j 1 / tau_ij`` (``= d_i / w_max``) the long-run activation
rate of head ``i``.

``constant``
    ``E_i = m d_i / (2 n)`` at every epoch, including ``t = 0``, where no
    attraction is active yet. This is the v0.1.0 behavior (paper, Eq. 3) and
    stays bitwise identical to it.
``skip0``
    ``0`` at ``t = 0`` and ``constant`` afterwards. Epoch ``0`` becomes a no-op,
    as in umap-learn, but the later epochs keep the constant weight.
``event``
    ``E_i(t) = m a_i(t) / (2 n)``. Each head receives repulsion in proportion
    to its active entries of the same epoch, so the per-point ratio of
    repulsive weight to head-wise attractive events is ``m / (2 n)`` at every
    epoch. ``E_i(0) = 0``. Its time average is ``m r_i / (2 n)``, which equals
    ``constant`` when ``w_max = 1``; for other graphs it uses the normalized
    rate instead of the raw degree.
``ramp_global``
    ``E_i(t) = m r_i / (2 n) * A(t) / sum_i r_i``: the per-point weight keeps
    the normalized degree profile and only the global amount follows the
    calendar. Its epoch total equals that of ``event``; only the split across
    points differs. ``E_i(0) = 0``.

``event`` and ``ramp_global`` count the active entries in the attraction
kernels themselves, with the comparison that advances the calendar, so the
counts are exact. The schedules require ``attraction_mode='sampling'`` (the
calendar) and ``repulsion_mode='true_loss'`` (the dense field).

``auto`` (the default since v0.2.0) resolves to ``event`` for
``algorithm='ibumap'``/``'hybrid'`` on CPU and CUDA with
``attraction_mode='sampling'`` and ``repulsion_mode='true_loss'``, and to
``constant`` otherwise (other algorithms, ``device='metal'``, the true-loss
attraction or sampled repulsion). v0.1.0 results are reproduced with an
explicit ``repulsion_schedule='constant'``.
"""

from __future__ import annotations


REPULSION_SCHEDULES = ("constant", "skip0", "event", "ramp_global")
ACCEPTED_REPULSION_SCHEDULES = ("auto",) + REPULSION_SCHEDULES
DEFAULT_REPULSION_SCHEDULE = "auto"
AUTO_REPULSION_SCHEDULE = "event"
COUNTING_REPULSION_SCHEDULES = ("event", "ramp_global")


def validate_repulsion_schedule(value) -> str:
    if not isinstance(value, str) or value not in ACCEPTED_REPULSION_SCHEDULES:
        raise ValueError(
            "repulsion_schedule must be one of: "
            + ", ".join(ACCEPTED_REPULSION_SCHEDULES)
        )
    return value


def resolve_repulsion_schedule(
    schedule,
    *,
    attraction_mode: str = "sampling",
    repulsion_mode: str = "true_loss",
    algorithm: str = "ibumap",
    device: str = "cpu",
) -> str:
    """The schedule the optimizer runs; ``auto`` becomes ``event`` or ``constant``."""

    validate_repulsion_schedule(schedule)
    if schedule != "auto":
        return schedule
    supported = (
        algorithm in ("ibumap", "hybrid")
        and device in ("cpu", "cuda")
        and attraction_mode == "sampling"
        and repulsion_mode == "true_loss"
    )
    return AUTO_REPULSION_SCHEDULE if supported else "constant"


def validate_repulsion_schedule_modes(
    schedule: str, attraction_mode: str, repulsion_mode: str
) -> None:
    """Reject schedules that the selected force formulation cannot express."""

    validate_repulsion_schedule(schedule)
    if schedule in ("constant", "auto"):
        return
    if attraction_mode != "sampling":
        raise ValueError(
            f"repulsion_schedule={schedule!r} follows the attraction sampling "
            "calendar and requires attraction_mode='sampling'"
        )
    if repulsion_mode != "true_loss":
        raise ValueError(
            f"repulsion_schedule={schedule!r} scales the dense repulsive field "
            "and requires repulsion_mode='true_loss'"
        )
