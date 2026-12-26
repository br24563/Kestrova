"""
What tolerancing measures: any merit target, at one field or over all.

:class:`ToleranceMetric` is a :class:`~optics.lens_data.Target` with, for a
property measured at one field, its average or its worst value over the field
table, and with the limits a build must keep to pass. Without a metric
tolerancing measures the RMS wavefront error over the whole field
(:data:`RMS_WAVEFRONT`).

The statistical estimate needs the metric's value for thousands of random
builds, from a few traced ones. A property that is a smooth function of the
errors is fitted itself, but an MTF and an RMS value are not: near a good
focus they bend within the tolerances, and errors that cancel or add up in
the wavefront do not add up in them. So each :class:`Response` turns a traced
lens into a row of numbers that do follow the errors smoothly, which
tolerancing interpolates, and the value of the metric from such a row:

- MTF: the phase differences between pupil points whose sum it is
  (:class:`~optics.mtf_analysis.OverlapSampling`);
- RMS spot, RMS wavefront: the ray and wavefront errors they are the root
  mean square of;
- anything else: the value itself.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Sequence

import numpy as np
from pydantic import Field, model_validator

from .fields import pupil_samples, resolve_fields, wavelength_weights
from .lens_data import FIELD_PROPERTIES, MTF_PROPERTIES, Target
from .merit import spot_residuals, wavefront_field_residuals
from .models import OpticalSystem
from .mtf_analysis import OverlapSampling, PupilBlocked
from .targets import LensState

#: Properties that are a root mean square, and average as one.
RMS_PROPERTIES = ("spot_rms", "wavefront_rms")

_LENGTHS = (
    "efl bfl total_track center_thickness edge_thickness image_height spot_rms "
    "lateral_color axial_color seidel_S1 seidel_S2 seidel_S3 seidel_S4 seidel_S5 "
    "ray_x ray_y ray_z"
).split()
_ANGLES = ("chief_ray_angle", "ray_incidence", "ray_refraction")


class ToleranceMetric(Target):
    """
    The performance that tolerances degrade: a target (see
    :class:`~optics.lens_data.Target`), at one field (``field``, default the
    last) or, with ``over_fields``, the average of the field table (by its
    weights; of RMS values their root mean square) or its worst field.

    A build passes when the value is at least ``minimum`` and at most
    ``maximum`` (each optional; SI units).

    A larger MTF is better, a smaller RMS spot or wavefront. For any other
    property a single limit says which: at least a minimum, larger is better;
    at most a maximum, smaller. Without one, every departure from the value
    of the nominal lens is a loss (``better`` is "nominal").
    """

    over_fields: Optional[Literal["average", "worst"]] = Field(
        default=None,
        description="Average or worst field of the field table (None = one field)",
    )
    minimum: Optional[float] = Field(
        default=None, description="A build passes from this value on"
    )
    maximum: Optional[float] = Field(
        default=None, description="A build passes up to this value"
    )

    @model_validator(mode="after")
    def _check_metric(self):
        if self.kind not in FIELD_PROPERTIES and (
            self.field is not None or self.over_fields is not None
        ):
            raise ValueError(f"{self.kind} is not measured at a field")
        if self.over_fields is not None and self.field is not None:
            raise ValueError("Give one field, or the average or worst of all")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("The minimum exceeds the maximum")
        if self.over_fields == "worst" and self.better == "nominal":
            raise ValueError(
                f"Which field has the worst {self.kind} depends on whether more or "
                "less is better: give a minimum or a maximum"
            )
        return self

    @property
    def better(self) -> Literal["larger", "smaller", "nominal"]:
        """Which way the metric is better."""
        if self.kind in MTF_PROPERTIES:
            return "larger"
        if self.kind in RMS_PROPERTIES:
            return "smaller"
        if (self.minimum is None) == (self.maximum is None):
            return "nominal"
        return "larger" if self.maximum is None else "smaller"

    @property
    def is_rms_wavefront(self) -> bool:
        """Whether this is the RMS wavefront error over the whole field."""
        return self.kind == "wavefront_rms" and self.over_fields == "average"

    @property
    def has_limits(self) -> bool:
        return self.minimum is not None or self.maximum is not None

    @property
    def units(self) -> str:
        """The SI unit of the value ("" for a number)."""
        if self.kind in ("wavefront_rms", "zernike"):
            return "waves"
        if self.kind in _LENGTHS:
            return "m"
        return "rad" if self.kind in _ANGLES else ""

    def passes(self, values) -> np.ndarray:
        """Which values are within the limits."""
        v = np.asarray(values, dtype=float)
        good = np.isfinite(v)
        if self.minimum is not None:
            good &= v >= self.minimum
        if self.maximum is not None:
            good &= v <= self.maximum
        return good

    def loss(self, values, nominal: float):
        """How much worse than ``nominal`` values are (negative: better)."""
        change = values - nominal
        if self.better == "nominal":
            return np.abs(change)
        return -change if self.better == "larger" else change

    def percentile(self, values: np.ndarray, p: float, nominal: float) -> float:
        """What p percent of the builds reach: the value they do at least as
        well as; for "nominal", how far at most they are from ``nominal``."""
        if self.better == "larger":
            return float(np.percentile(values, 100.0 - p))
        if self.better == "nominal":
            values = np.abs(values - nominal)
        return float(np.percentile(values, p))

    def fields_of(self, state: LensState) -> list[Optional[int]]:
        """The entries of the field table that are measured (None: not a
        property of a field)."""
        if self.kind not in FIELD_PROPERTIES:
            return [None]
        if self.over_fields is None:
            last = state.num_fields - 1
            return [last if self.field is None else self.field]
        weights = [f.weight for f in state.fields]
        used: list[Optional[int]] = [k for k, w in enumerate(weights) if w > 0]
        return used or list(range(len(weights)))

    def combine(self, values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """The metric from its values at each field (..., fields)."""
        if self.over_fields is None:
            return values[..., 0]
        if self.over_fields == "worst":
            return (np.min if self.better == "larger" else np.max)(values, axis=-1)
        w = weights / weights.sum()
        if self.kind in RMS_PROPERTIES:
            return np.sqrt(values**2 @ w)
        return values @ w

    def at_field(self, field: Optional[int]) -> Target:
        """The target at one field."""
        settings = {name: getattr(self, name) for name in Target.model_fields}
        return Target(**{**settings, "field": field})


#: The metric of tolerancing when none is given.
RMS_WAVEFRONT = ToleranceMetric(kind="wavefront_rms", over_fields="average")


@dataclass
class WaveChanges:
    """
    Changes of one field's wavefronts, one of each kind along the first axis:
    ``waves`` (kinds, wavelengths, coefficients) in waves, ``chiefs`` (kinds,
    wavelengths, x and y) of the chief ray's image point and, for a spot,
    ``landings`` (kinds, wavelengths, coefficients, x and y) of all rays'.
    ``polynomials(px, py)`` are what the coefficients are of, at points of the
    pupil, one column each.
    """

    wavelengths: Sequence[float]
    polynomials: Callable[[np.ndarray, np.ndarray], np.ndarray]
    waves: np.ndarray
    chiefs: np.ndarray
    landings: Optional[np.ndarray]

    def columns(self, system: OpticalSystem) -> list[int]:
        """Which of the wavelengths are those of ``system``."""
        ours = np.array(self.wavelengths)
        return [int(np.argmin(np.abs(ours - wl))) for wl in system.wavelengths]


class Response:
    """A target as a function of numbers that follow small errors of the lens
    smoothly: here, the value itself."""

    def __init__(self, target: Target):
        self.target = target

    def sample(self, state: LensState) -> np.ndarray:
        """The numbers of one lens. ValueError when the target has no value."""
        return np.array([state.value(self.target)])

    def value(self, rows: np.ndarray) -> np.ndarray:
        """The target's value for each row of numbers."""
        return rows[:, 0]

    def changes(self, state: LensState, by: WaveChanges) -> Optional[np.ndarray]:
        """What changes of the wavefront change in the numbers of ``state``,
        one row each. None: these are not a matter of the wavefront alone."""
        return None


class _RootSumSquare(Response):
    """An RMS value: the errors it is the root of the sum of squares of."""

    def __init__(self, target: Target, state: LensState):
        super().__init__(target)
        self._errors = (
            spot_residuals if target.kind == "spot_rms" else wavefront_field_residuals
        )
        self._size = self._errors(state.system, target.field).size

    def sample(self, state: LensState) -> np.ndarray:
        out = self._errors(state.system, self.target.field)
        if out.size != self._size:
            raise PupilBlocked("Rays that pass the nominal lens fail")
        return out

    def value(self, rows: np.ndarray) -> np.ndarray:
        return np.linalg.norm(rows, axis=1)

    def changes(self, state: LensState, by: WaveChanges) -> Optional[np.ndarray]:
        system, spot = state.system, self.target.kind == "spot_rms"
        number = self.target.field if self.target.field is not None else -1
        field = resolve_fields(system)[1][number]
        px, py, w = (a[1:] for a in pupil_samples(6, field.vignetting))
        at, blocks = by.polynomials(px, py), []
        w = w / w.sum()
        for i, ww in zip(by.columns(system), wavelength_weights(system)):
            if spot:
                assert by.landings is not None
                moved = np.einsum("ncx,rc->nrx", by.landings[:, i], at)
            else:
                moved = np.einsum("nc,rc->nr", by.waves[:, i], at)
                plane = np.stack([np.ones_like(px), px, py], axis=1)
                fit = np.linalg.pinv(plane * np.sqrt(w)[:, None]) * np.sqrt(w)
                moved = (moved - moved @ fit.T @ plane.T)[:, :, None]
            blocks.append((ww * w, moved))
        weights = np.concatenate([w for w, _ in blocks])
        changes = np.concatenate([moved for _, moved in blocks], axis=1)
        if spot:
            changes -= np.einsum("r,nrx->nx", weights, changes)[:, None]
        changes = (np.sqrt(weights)[:, None] * changes).reshape(len(changes), -1)
        return changes if changes.shape[1] == self._size else None


class _Overlap(Response):
    """An MTF: the phases of its overlap integral."""

    def __init__(self, target: Target, state: LensState, pv_waves: float):
        super().__init__(target)
        assert target.frequency is not None
        system, tracing, field = state.mtf_pupil(target)
        self._weights = wavelength_weights(system)
        orientations = {"mtf_tangential": (0,), "mtf_sagittal": (1,)}.get(
            target.kind, (0, 1)
        )
        self._sampling = OverlapSampling.of(
            tracing, field, target.frequency * 1e3, pv_waves, orientations
        )
        (value,), exact = self.value(self.sample(state)[None]), state.value(target)
        # the exact value is by FFT where the wavefront is hard to fit, and
        # then itself only good to 1 or 2 in 1000
        if abs(value - exact) > 3e-3:
            raise PupilBlocked("The wavefront is too large or not smooth enough")

    def sample(self, state: LensState) -> np.ndarray:
        _, tracing, field = state.mtf_pupil(self.target)
        return self._sampling.sample(tracing, field)

    def value(self, rows: np.ndarray) -> np.ndarray:
        return self._sampling.mtf(rows, self._weights).mean(axis=1)

    def changes(self, state: LensState, by: WaveChanges) -> Optional[np.ndarray]:
        system, tracing, field = state.mtf_pupil(self.target)
        columns = by.columns(system)
        return self._sampling.changes(
            tracing,
            field,
            by.polynomials,
            by.waves[:, columns],
            by.chiefs[:, columns],
        )


def responses(
    metric: ToleranceMetric,
    state: LensState,
    pv_waves: Optional[Sequence[float]] = None,
) -> list[Response]:
    """
    One :class:`Response` for each field the metric is measured at.
    ``pv_waves`` is how large the wavefronts of each entry of the field table
    get; None fits the values themselves. May raise PupilBlocked, where only
    that is possible.
    """
    out = []
    for k in metric.fields_of(state):
        target = metric.at_field(k)
        make = Response
        if pv_waves is not None and metric.kind in RMS_PROPERTIES:
            make = functools.partial(_RootSumSquare, state=state)  # type: ignore
        elif pv_waves is not None and metric.kind in MTF_PROPERTIES:
            assert k is not None
            make = functools.partial(  # type: ignore
                _Overlap, state=state, pv_waves=pv_waves[k]
            )
        out.append(make(target))
    return out
