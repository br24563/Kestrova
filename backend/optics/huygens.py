"""
Huygens PSF and MTF: the wavelets of the traced rays added up on the image
surface itself.

Every ray of a field starts a spherical wavelet where it leaves the exit
pupil: at the point E on the ray, the distance 1/k before the image. At a point
r of the image the (scalar) field is

    U(r) = sum over the rays of w / (k |r - E|)
           exp(2 pi i [L(E) + n |r - E|] / lambda),

L the optical path of the ray and n the index of the image space: the Kirchhoff
integral over the exit pupil. 1/k is measured from the chief rays of
neighbouring fields, which cross where the stop's centre is imaged, tilted
elements included. For a telecentric lens k is 0 and the wavelets are plane
waves along the rays: Debye's integral (P. Debye, Ann. Phys. 335, 755, 1909; B.
Richards and E. Wolf, Proc. R. Soc. A 253, 358, 1959, for one component of the
field). That is also the limit for any lens whose pupil is far off compared
with the blur, so the place of the exit pupil hardly ever matters. The formula
used holds for every k (:mod:`optics._fastwaves`).

The methods that work from the pupil (:mod:`optics.pupil`,
:mod:`optics.mtf_analysis`) make two approximations that are not made here:
that directions depend linearly on the place in the stop, and that every equal
part of the stop is equally bright in the image.

**Weights.** The light E of a small part dp of the stop goes on into the solid
angle dO, seen from the image. The amplitude per solid angle is sqrt(dE/dO),
and a ray stands for dO of it, so

    w = sqrt(dE/dp dO/dp) dp.

dE is what a uniform object sends into dp: the area of the incoming wave for an
object at infinity, the projected solid angle (cos(theta) dO, a Lambertian
object) for a near one. Both derivatives are measured from neighbouring traced
rays. For a lens that obeys the sine condition w is dp / sqrt(cos(theta)), the
aplanatic factor of Richards and Wolf. Rays that a surface blocks weigh 0;
coatings and absorption are not included. There is no other obliquity factor:
the intensity is |U|^2, the energy density of the scalar field.

**Pupil sampling** is Gaussian quadrature over the (vignetted) stop. Where
surfaces block rays, the ends of the open part are found along each spoke and
the quadrature runs between them. The number of rays follows from how fast the
phase turns across the pupil at the edge of the image area, and is checked.

**Grid.** The points lie on the image surface, in the plane that touches it at
the reference wavelength's chief-ray point, which is the origin. Its axes are
the image surface's own x and y (for a curved image surface, turned with the
surface). Every distance and frequency is measured in that plane.

**MTF.** The Fourier transform of the PSF on a grid that is fine enough for
every frequency the light can hold, which the ray directions give exactly. The
total light is known from the rays (Parseval), so what falls outside the grid is
known too. It is put back as light that falls off as the cube of the distance,
as behind any sharp-edged pupil, in the directions of the outermost light on the
grid.

Lengths are in meters, frequencies in cycles per meter, except where the names
say otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

from . import pupil as pp
from . import raytrace as rt
from ._fastwaves import wavelets as sum_wavelets
from .diffraction import AIRY_RADIUS
from .fields import ResolvedField, gaussian_pupil, resolve_fields, wavelength_weights
from .models import Object, OpticalSystem
from .mtf_analysis import (
    Values,
    _basis,
    _check_points,
    _fit_coefficients,
    _fit_design,
    _product,
    diffraction_limited_mtf,
    polychromatic_otf,
)

#: Step in the pupil (stop radii) over which the weights' derivatives are taken,
#: and in the field (fractions of the largest) for the exit pupil's distance.
_STEP = 1e-3
#: Orders of the polynomials fitted to them, and the largest misfit allowed, as
#: a share of the largest value.
_WEIGHT_ORDERS = (12, 20, 30)
_WEIGHT_MISFIT = 1e-5
#: Rays around the pupil's edge that tell whether a surface blocks any;
#: steps along a spoke in which its open stretches are looked for; halvings
#: to find their ends.
_EDGE_RAYS = 180
_SCAN = 48
_BISECTIONS = 30
#: Rays traced together, which bounds the memory.
_RAY_BLOCK = 16384
#: Most rays times image points of one wavelength, and most image points along
#: an axis: a few seconds, and some tens of megabytes.
_MOST_WORK = 1.5e10
_MOST_POINTS = 1025
#: Error of the sum over the rays below which no more are tried, and the total
#: estimated error up to which a result counts as resolved: shares of the peak
#: for a PSF, and of 1 for an MTF.
_CONVERGED = 1e-4
_ACCEPTED = 5e-3
#: Times the pupil sampling is refined, by _FINER, before it is given up.
#: Rings of the first try: a few and so many per turn of the phase.
_RINGS = (8, 0.65)
_REFINEMENTS = 5
_FINER = 1.25
#: Points along each axis at which the sampling is checked.
_CHECK_POINTS = 33
#: Airy radii from the outermost ray to where the grid's taper begins, and
#: from there to its end.
_MARGIN = (10.0, 14.0)
#: Turns of the phase, between the two distances at which a lens images its stop,
#: from which their effect is worked out.
_PUPIL_PHASE = 0.01
#: Blur over the distance of the exit pupil from which there is a warning.
_IN_PUPIL = 0.1

_TOO_WIDE = (
    "The image is too wide for a Huygens sum: aberrations spread it over "
    "a hundred diffraction rings or more. The spot diagram and the MTF calculated "
    "from the pupil describe it"
)


# ---------------------------------------------------------------------------
# The image surface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImagePatch:
    """The image surface around the point the PSF is centred on."""

    origin: np.ndarray  # the centre (global)
    axes: np.ndarray  # columns: x, y in the touching plane, and its normal
    curvature: float  # 1/m along the normal, 0 for a plane

    def meets(self, point, direction) -> np.ndarray:
        """(x, y) where a ray (global) meets the image surface."""
        p, d = (point - self.origin) @ self.axes, direction @ self.axes
        t = _sphere_root(self.curvature, p, d)
        return (p + t * d)[:2]


def _sphere_root(c: float, p, d) -> float:
    """Distance along the ray p + t d to the surface c |x|^2 = 2 z, a sphere or
    plane that touches z = 0, on the side of the origin."""
    b = d[2] - c * float(p @ d)
    q = c * float(p @ p) - 2.0 * p[2]
    disc = b * b - c * q
    if disc < 0 or b == 0:
        raise ValueError("The chief ray misses the image surface")
    return q / (b + math.copysign(math.sqrt(disc), b))


def _patch(seq, point, direction, image_radius: Optional[float]) -> ImagePatch:
    """The image surface where a ray through ``point`` of the image plane, with
    the direction ``direction``, meets it."""
    R = seq.image_rotation
    if not image_radius:
        return ImagePatch(np.array(point), R, 0.0)
    c = 1.0 / image_radius
    p, d = (point - seq.image_origin) @ R, direction @ R
    p = p + _sphere_root(c, p, d) * d
    nx, ny, nz = -c * p[0], -c * p[1], 1.0 - c * p[2]
    k = 1.0 / (1.0 + nz)  # the least turn that takes z to the normal
    turn = np.array(
        [
            [1.0 - k * nx * nx, -k * nx * ny, nx],
            [-k * nx * ny, 1.0 - k * ny * ny, ny],
            [-nx, -ny, nz],
        ]
    )
    return ImagePatch(seq.image_origin + R @ p, R @ turn, c)


# ---------------------------------------------------------------------------
# The rays
# ---------------------------------------------------------------------------


@dataclass
class Wavelets:
    """The rays of one field and wavelength that reach the image, in the axes
    of an :class:`ImagePatch`."""

    wavelength: float
    n: float  # index of the image space
    direction: np.ndarray  # (3, N) unit vectors
    landing: np.ndarray  # (3, N) where they meet the touching plane, z = 0
    path: np.ndarray  # there, in waves
    weight: np.ndarray
    light: np.ndarray  # dE of each ray
    curvature: float  # k, 1 / the distance of the exit pupil (1/m)
    passed: float  # share of the pupil whose rays arrive
    folded: float  # share whose directions run against the others'
    rings: int

    @property
    def _light_here(self) -> np.ndarray:
        """Each ray's part of the integral of |U|^2 over the touching plane."""
        spot = (self.wavelength / self.n) ** 2
        return spot * self.light / np.abs(self.direction[2])

    @property
    def total(self) -> float:
        """The integral of |U|^2 over the whole touching plane."""
        return float(np.sum(self._light_here))

    @property
    def ideal_peak(self) -> float:
        """|U|^2 where every wavelet arrives in step."""
        return float(np.sum(self.weight)) ** 2

    @property
    def centroid(self) -> np.ndarray:
        """Of |U|^2 over the touching plane: that of the rays' own light."""
        light = self._light_here
        return np.sum(self.landing[:2] * light, axis=1) / np.sum(light)

    @property
    def span(self) -> np.ndarray:
        """Highest frequency of |U|^2 along x and y."""
        return np.ptp(self.direction[:2], axis=1) * self.n / self.wavelength

    def intensity(self, patch: ImagePatch, x, y) -> np.ndarray:
        """|U|^2 at the points (y by row, x by column, each evenly spaced) of
        the image surface."""
        U = sum_wavelets(
            self.landing,
            self.direction,
            self.path,
            self.weight,
            self.curvature,
            self.wavelength / self.n,
            x,
            y,
            patch.curvature,
        )
        return U.real**2 + U.imag**2


@dataclass
class _Traced:
    """What the wavelets need of a traced bundle."""

    valid: np.ndarray
    points: np.ndarray  # (N, 2, 3): the start and the first surface
    directions: np.ndarray
    image: np.ndarray
    opl: np.ndarray


class Beam:
    """One field at one wavelength: traces its wavelets."""

    def __init__(self, system: OpticalSystem, field: ResolvedField, wavelength: float):
        self.system, self.field, self.wavelength = system, field, wavelength
        self.seq = rt.build_sequence(system, wavelength)
        self.fo = rt.first_order(system, seq=self.seq)
        self.na = pp.image_space_na(system, seq=self.seq, fo=self.fo)
        self._ellipse = pp.vignetted_pupil(field.vignetting)
        self._clear: Optional[bool] = None
        self._curvature: Optional[float] = None
        self.other_curvature = 0.0
        self._smooth: Any = None  # not looked for yet

    def _pupil(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Stop coordinates of points of the unit circle."""
        cx, cy, ax, ay = self._ellipse
        return cx + ax * x, cy + ay * y

    def _trace(self, px, py, clip: bool) -> "_Traced":
        """Rays at stop points, by blocks: a bundle holds every ray's points on
        every surface, of which only the first two are kept."""
        f, parts = self.field, []
        for k in range(0, len(px), _RAY_BLOCK):
            part = slice(k, k + _RAY_BLOCK)
            b = rt.trace_field_rays(
                self.system,
                f.hx,
                f.hy,
                px[part],
                py[part],
                clip=clip,
                seq=self.seq,
                fo=self.fo,
            )[0]
            parts.append(
                (b.valid, b.points[:, :2].copy(), b.directions, b.image, b.opl)
            )
        return _Traced(*(np.concatenate(v) for v in zip(*parts)))

    def chief(self) -> Optional[tuple]:
        """(point, direction) of the chief ray, or None."""
        f = self.field
        try:
            return rt.chief_reference(self.system, f.hx, f.hy, self.seq, self.fo)[:2]
        except ValueError:
            return None

    def middle(self) -> Optional[tuple]:
        """(point, direction) of the middle of the rays that reach the image."""
        x, y, w = gaussian_pupil(12)
        b = self._trace(*self._pupil(x, y), clip=True)
        ok = b.valid
        if not ok.any():
            return None
        w = w[ok] / w[ok].sum()
        d = w @ b.directions[ok]
        return w @ b.image[ok], d / np.linalg.norm(d)

    # -- the exit pupil ------------------------------------------------------

    @property
    def curvature(self) -> float:
        """
        1 / the distance from the exit pupil to the image along the rays,
        positive where the pupil comes first; 0 for a telecentric lens. The
        chief rays of neighbouring fields run through the centre of the exit
        pupil, so a ray that lands dP further on has turned by dP times this.
        """
        if self._curvature is None:
            self._curvature, self.other_curvature = self._measured_curvature()
        return self._curvature

    def _measured_curvature(self) -> tuple:
        """(the curvature, that of the direction in which it differs most): off
        the axis a lens images its stop at two distances, as it does an object."""
        system, seq, fo, f = self.system, self.seq, self.fo, self.field
        if not seq.object_height:  # on the axis only: any height will do
            height = 1e-3 * abs(seq.surfaces[0].z - seq.object_z)
            place = Object(position=system.object.position, height=height)
            system = system.model_copy(update={"object": place})
            seq = rt.build_sequence(system, self.wavelength)
            fo = rt.first_order(system, seq=seq)
        try:
            pairs = [
                [
                    rt.chief_reference(system, f.hx + dx, f.hy + dy, seq, fo)[:2]
                    for dx, dy in ((side * x, side * y) for side in (1.0, -1.0))
                ]
                for x, y in ((_STEP, 0.0), (0.0, _STEP))
            ]
        except ValueError:
            away = (self.seq.image_z - self.fo.exit_pupil_z) * self.seq.image_direction
            k = 1.0 / away if math.isfinite(away) and away else 0.0
            return k, k
        along = np.sum([d for pair in pairs for _, d in pair], axis=0)
        # two unit vectors across the chief ray
        across = np.linalg.svd(along[None, :])[2][1:]
        moved, turned = (
            np.array([across @ (hi[i] - lo[i]) for hi, lo in pairs]).T for i in (0, 1)
        )
        k = float(np.sum(moved * turned) / np.sum(moved**2))
        each = turned @ np.linalg.inv(moved)
        ends = np.linalg.eigvalsh(0.5 * (each + each.T))
        return k, float(max(ends, key=lambda e: abs(e - k)))

    # -- the pupil's quadrature ----------------------------------------------

    def _passes(self, x, y) -> np.ndarray:
        """Which rays at points of the unit circle reach the image."""
        return self._trace(*self._pupil(x, y), clip=True).valid

    @property
    def clear(self) -> bool:
        """Whether every ray of the pupil gets through, as far as its edge and
        the points of a coarse sampling tell."""
        if self._clear is None:
            turn = (np.arange(_EDGE_RAYS) + 0.5) * (2.0 * math.pi / _EDGE_RAYS)
            x, y, _ = gaussian_pupil(12)
            edge = 1.0 - 1e-9
            x = np.r_[0.0, x, edge * np.cos(turn)]
            y = np.r_[0.0, y, edge * np.sin(turn)]
            self._clear = bool(self._passes(x, y).all())
        return self._clear

    def _open_nodes(self, rings: int, arms: int) -> tuple:
        """
        Quadrature nodes (x, y, weight) over the part of the unit circle whose
        rays reach the image. Along each of ``arms`` spokes the ends of the
        open stretches are found by bisection, and every stretch gets ``rings``
        Gauss-Legendre nodes in r^2: no node lies across an edge.
        """
        turn = (np.arange(arms) + 0.5) * (2.0 * math.pi / arms)
        c, s = np.cos(turn), np.sin(turn)
        r = np.linspace(0.0, 1.0 - 1e-9, _SCAN + 1)
        ok = self._passes(np.outer(c, r).ravel(), np.outer(s, r).ravel())
        ok = ok.reshape(arms, -1)
        arm, k = np.nonzero(ok[:, 1:] != ok[:, :-1])
        opens = ok[arm, k + 1]  # the outer point passes
        low, high = r[k], r[k + 1]
        for _ in range(_BISECTIONS if arm.size else 0):
            middle = 0.5 * (low + high)
            inner = self._passes(c[arm] * middle, s[arm] * middle) != opens
            low, high = np.where(inner, middle, low), np.where(inner, high, middle)
        at = np.where(opens, high, low)  # on the open side
        first, last = ok[:, 0], ok[:, -1]
        # where a stretch begins and where it ends, by spoke
        start_arm = np.r_[np.flatnonzero(first), arm[opens]]
        start = np.r_[np.zeros(first.sum()), at[opens]]
        end_arm = np.r_[arm[~opens], np.flatnonzero(last)]
        end = np.r_[at[~opens], np.ones(last.sum())]
        i, j = np.lexsort((start, start_arm)), np.lexsort((end, end_arm))
        arm, x0, x1 = start_arm[i], start[i] ** 2, end[j] ** 2
        node, weight = np.polynomial.legendre.leggauss(rings)
        radius = np.sqrt(0.5 * (x0 + x1) + 0.5 * np.outer(node, x1 - x0))
        light = 0.5 * np.outer(weight, x1 - x0) / arms
        return (radius * c[arm]).ravel(), (radius * s[arm]).ravel(), light.ravel()

    def nodes(self, rings: int) -> tuple:
        """Quadrature nodes (x, y) in the unit circle and their shares of it."""
        if self.clear:
            return gaussian_pupil(rings)
        return self._open_nodes(rings, 4 * rings)

    # -- the wavelets --------------------------------------------------------

    def _start(self, points) -> np.ndarray:
        """What the light of a ray is measured by where it starts: its place on
        the incoming wave or, from a near object, its direction."""
        if self.seq.object_infinite:
            return points[:, 0]
        d = points[:, 1] - points[:, 0]
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def _derivatives(self, px, py) -> Optional[tuple]:
        """(dE/dp, dO/dp signed along the ray) at points of the stop, whatever
        the clear apertures block; None if a ray cannot be traced there."""
        found = []
        for dx, dy in ((_STEP, 0.0), (0.0, _STEP)):
            ends = []
            for side in (1.0, -1.0):
                b = self._trace(px + side * dx, py + side * dy, clip=False)
                if not b.valid.all():
                    return None
                seen = b.image * self.curvature - b.directions
                ends.append((self._start(b.points), seen, b.directions))
            found.append([(hi - lo) / (2.0 * _STEP) for hi, lo in zip(*ends)])
            along = ends[0][2] + ends[1][2]
        (start_x, seen_x, _), (start_y, seen_y, _) = found
        area = np.cross(start_x, start_y)
        if self.seq.object_infinite:
            light = np.linalg.norm(area, axis=1)
        else:  # projected on the object plane
            light = np.abs(area[:, 2])
        solid = np.sum(np.cross(seen_x, seen_y) * along, axis=1)
        return light, solid / np.linalg.norm(along, axis=1)

    def _smooth_weights(self) -> Optional[tuple]:
        """(order, coefficients) of polynomials over the unit circle for the two
        derivatives, which are smooth and small in number next to the rays; None
        where they do not fit or a ray of the whole pupil fails."""
        x, y = _check_points()
        truth = self._derivatives(*self._pupil(x, y))
        if truth is None:
            return None
        for order in _WEIGHT_ORDERS:
            u, v, _, _ = _fit_design(order)
            values = self._derivatives(*self._pupil(u, v))
            if values is None:
                return None
            fits = [_fit_coefficients(order, value) for value in values]
            misfit = max(
                float(np.abs(_basis(x, y, order) @ c - t).max() / np.abs(t).max())
                for c, t in zip(fits, truth)
            )
            if misfit < _WEIGHT_MISFIT:
                return order, fits
        return None

    def _weights(self, x, y) -> tuple:
        """The derivatives at points of the unit circle, 0 where unknown."""
        if self._smooth is None:
            self._smooth = self._smooth_weights() or False
        if self._smooth:
            order, fits = self._smooth
            out = np.empty((2, len(x)))
            for k in range(0, len(x), 8192):
                part = slice(k, k + 8192)
                terms = _basis(x[part], y[part], order)
                out[:, part] = [np.einsum("ij,j->i", terms, c) for c in fits]
            return out[0], out[1]
        whole = self._derivatives(*self._pupil(x, y))
        if whole is not None:
            return whole
        return self._one_sided(x, y)

    def _one_sided(self, x, y) -> tuple:
        """The same next to rays that fail: from the neighbours there are."""
        px, py = self._pupil(x, y)
        here = self._trace(px, py, clip=False)
        k = self.curvature
        centre = (self._start(here.points), here.image * k - here.directions)
        found, known = [], here.valid.copy()
        for dx, dy in ((_STEP, 0.0), (0.0, _STEP)):
            ends, spans = [], np.zeros(len(px))
            for side in (1.0, -1.0):
                b = self._trace(px + side * dx, py + side * dy, clip=False)
                beside = (self._start(b.points), b.image * k - b.directions)
                ok = b.valid[:, None]
                ends.append([np.where(ok, v, c) for v, c in zip(beside, centre)])
                spans += b.valid
            known &= spans > 0
            scale = np.maximum(spans, 1.0)[:, None] * _STEP
            found.append([(hi - lo) / scale for hi, lo in zip(*ends)])
        (start_x, seen_x), (start_y, seen_y) = found
        area = np.cross(start_x, start_y)
        infinite = self.seq.object_infinite
        light = np.linalg.norm(area, axis=1) if infinite else np.abs(area[:, 2])
        solid = np.sum(np.cross(seen_x, seen_y) * here.directions, axis=1)
        return np.where(known, light, 0.0), np.where(known, solid, 0.0)

    def wavelets(self, patch: ImagePatch, rings: int) -> Optional[Wavelets]:
        """The rays of ``rings`` rings that reach the image, or None."""
        x, y, w = self.nodes(rings)
        if not len(x):  # no part of the pupil is open
            return None
        n = self.seq.n_image
        px, py = self._pupil(x, y)
        b = self._trace(px, py, clip=True)
        s = b.directions @ patch.axes
        # a ray along the image surface, or through it from behind, is lost
        way = np.sign(np.sum(np.where(b.valid, w * s[:, 2], 0.0)))
        ok = b.valid & (s[:, 2] * way > 1e-6)
        if not ok.any():
            return None
        x, y, w, s = x[ok], y[ok], w[ok], s[ok]
        light, solid = self._weights(x, y)
        P = (b.image[ok] - patch.origin) @ patch.axes
        on = -P[:, 2] / s[:, 2]  # to the touching plane
        path = b.opl[ok] + n * on
        landing = P + on[:, None] * s
        turned = np.sign(np.sum(w * np.sign(solid)))
        _, _, ax, ay = self._ellipse
        area = math.pi * ax * ay * w  # of the stop, in its radii squared
        return Wavelets(
            wavelength=self.wavelength,
            n=n,
            direction=s.T,
            landing=landing.T,
            path=(path - path[0]) / self.wavelength,
            weight=area * np.sqrt(light * np.abs(solid)),
            light=area * light,
            curvature=self.curvature,
            passed=float(w.sum()),
            folded=float(np.sum(w[solid * turned < 0])),
            rings=rings,
        )


# ---------------------------------------------------------------------------
# One field, all wavelengths
# ---------------------------------------------------------------------------


@dataclass
class _Image:
    """The beams of a field at every wavelength, and where they land."""

    patch: ImagePatch
    reference: Beam
    beams: list  # of Beam
    shares: list  # of the wavelengths
    centre: np.ndarray  # centroid of the light
    reach: float  # farthest any ray lands from it
    airy: float  # radius of the first dark ring, along the pupil's short side
    finest: float  # highest frequency of the PSF along x or y
    warnings: list

    @classmethod
    def of(cls, system, index: int, image_radius_mm: Optional[float]) -> "_Image":
        radius = None if image_radius_mm is None else image_radius_mm * 1e-3
        if radius is not None and not math.isfinite(radius):
            raise ValueError("The image surface's radius must be finite (0: flat)")
        tracing, fields = resolve_fields(system)
        if not 0 <= index < len(fields):
            raise ValueError(f"Field {index} does not exist ({len(fields)} fields)")
        field = fields[index]
        reference = Beam(tracing, field, system.analysis_settings.wavelength)
        if not reference.na > 0:
            raise ValueError(
                "Image space is afocal (no image-space NA): there is no image "
                "for a Huygens PSF or MTF"
            )
        warnings = []
        chief = reference.chief()
        if chief is None:
            chief = reference.middle()
            warnings.append(
                "The chief ray cannot be traced: positions are from the middle "
                "of the light instead"
            )
        if chief is None:
            raise ValueError("No rays reach the image for this field")
        patch = _patch(reference.seq, chief[0], chief[1], radius)
        beams = [Beam(tracing, field, wl) for wl in system.wavelengths]
        waves = []
        for beam in beams:
            sample = beam.wavelets(patch, 12)
            if sample is None:
                raise ValueError(
                    "No rays reach the image for this field at "
                    f"{beam.wavelength * 1e9:.1f} nm"
                )
            waves.append(sample)
        shares = wavelength_weights(system)
        centre = np.sum([s * w.centroid for s, w in zip(shares, waves)], axis=0)
        reach = max(
            float(np.hypot(*(w.landing[:2] - centre[:, None])).max()) for w in waves
        )
        spans = np.array([w.span for w in waves])
        if not spans.min() > 0:
            raise ValueError("The light of this field does not converge on the image")
        airy = 2.0 * AIRY_RADIUS / float(spans.min())
        if max(w.folded for w in waves) > 1e-3:
            warnings.append(
                "Rays from different parts of the pupil run in the same direction: "
                "the light is close to collimated or its aberrations are very "
                "large, and the sum is only approximate"
            )
        if max(abs(w.curvature) for w in waves) * (reach + airy) > _IN_PUPIL:
            warnings.append(
                "The exit pupil lies close to the image for a blur of this size, "
                "and the sum is only approximate"
            )
        finest = float(spans.max())
        return cls(
            patch, reference, beams, shares, centre, reach, airy, finest, warnings
        )

    def grid(self, samples: float) -> tuple:
        """(x, y) with ``samples`` points per meter, the grid's half-width and
        the radius up to which it is not tapered."""
        inner = self.reach + _MARGIN[0] * self.airy
        outer = inner + _MARGIN[1] * self.airy
        half = math.ceil(outer * samples)
        if 2 * half + 1 > _MOST_POINTS:
            raise ValueError(_TOO_WIDE)
        steps = np.arange(-half, half + 1) / samples
        return self.centre[0] + steps, self.centre[1] + steps, inner, outer

    def affordable(self, samples: float) -> bool:
        """Whether a grid with ``samples`` points per meter can be calculated."""
        outer = self.reach + sum(_MARGIN) * self.airy
        points = 2 * math.ceil(outer * samples) + 1
        work = 4.0 * self.first_rings(outer) ** 2 * points**2
        return points <= _MOST_POINTS and work <= _MOST_WORK

    def first_rings(self, far: float) -> int:
        """Pupil rings to try first for points up to ``far`` from the centre."""
        turns = self.finest * (far + self.reach)
        return _RINGS[0] + math.ceil(_RINGS[1] * turns)

    def waves(self, far: float, points: int) -> tuple:
        """
        (wavelets by wavelength, rings, largest and mean change of the PSF with
        more of them): enough rays for the points up to ``far`` from the centre,
        ``points`` along an axis.

        Gaussian quadrature follows a phase that turns ``turns`` times across
        the pupil from about 0.6 rings per turn on, and then converges
        exponentially. Where rays are blocked the spokes of the quadrature
        still cross corners of the open part, and it converges as the square
        of their number.
        """
        x, y = (c + np.linspace(-far, far, _CHECK_POINTS) for c in self.centre)

        def sample(rings: int) -> tuple:
            waves = [beam.wavelets(self.patch, rings) for beam in self.beams]
            if any(w is None for w in waves):
                raise ValueError("No rays reach the image for this field")
            return waves, self.psf(waves, x, y)

        rings = self.first_rings(far)
        if 4.0 * rings**2 * points**2 > _MOST_WORK:
            raise ValueError(_TOO_WIDE)
        waves, before = sample(rings)
        size = math.pi * far * far
        for attempt in range(_REFINEMENTS + 1):
            finer = math.ceil(_FINER * rings)
            more, after = sample(finer)
            change = np.abs(after - before)
            largest, mean = float(change.max()), float(change.mean()) * size
            # for the peak: that of light spread as evenly as over the check
            good = largest * _airy_area(self) < _CONVERGED and mean < _CONVERGED
            costly = 4.0 * finer**2 * points**2 > _MOST_WORK
            if good or costly or attempt == _REFINEMENTS:
                break
            waves, before, rings = more, after, finer
        return waves, rings, largest, mean

    def psf(self, waves: list, x, y) -> np.ndarray:
        """The PSF at grid points (1/m^2; all of the light is 1)."""
        if max(w.path.size for w in waves) * len(x) * len(y) > _MOST_WORK:
            raise ValueError(_TOO_WIDE)
        total = np.zeros((len(y), len(x)))
        for w, share in zip(waves, self.shares):
            total += share / w.total * w.intensity(self.patch, x, y)
        return total

    def other_pupil(self, waves: list, x, y) -> Optional[np.ndarray]:
        """The PSF with the exit pupil at the other distance at which the lens
        images its stop, or None if that cannot matter."""
        reach = self.reach + self.airy
        phase = max(
            reach**2 * w.n / w.wavelength * abs(b.other_curvature - b.curvature) / 2.0
            for w, b in zip(waves, self.beams)
        )
        if phase < _PUPIL_PHASE:
            return None
        moved = []
        for w, beam in zip(waves, self.beams):
            other = Beam(beam.system, beam.field, beam.wavelength)
            other._curvature, other._clear = beam.other_curvature, beam.clear
            moved.append(other.wavelets(self.patch, w.rings))
        return self.psf(moved, x, y)

    def ideal_peak(self, waves: list) -> float:
        """The PSF where every wavelet arrives in step."""
        return sum(s * w.ideal_peak / w.total for s, w in zip(self.shares, waves))

    def sampling(self, waves: list, rings: int, x) -> dict:
        """What a result says about how it was calculated."""
        k = self.reference.curvature
        chief = self.reference.chief() or self.reference.middle()
        slant = abs(float(chief[1] @ self.patch.axes[:, 2])) if chief else 1.0
        return {
            "rays": max(w.path.size for w in waves),
            "rings": rings,
            "grid_points": len(x),
            "grid_pitch_mm": float(x[1] - x[0]) * 1e3,
            "pupil_passed": min(w.passed for w in waves),
            "exit_pupil_distance_mm": None if abs(k) < 1e-9 else 1e3 / k,
            "incidence_deg": math.degrees(math.acos(min(slant, 1.0))),
            "warnings": self.warnings,
        }


def _airy_area(image: _Image) -> float:
    """Area over which a perfect image would spread its light (the inverse of
    its peak), which turns a PSF into a share of that peak."""
    return math.pi * image.airy**2 / 3.67


# ---------------------------------------------------------------------------
# MTF
# ---------------------------------------------------------------------------


def _taper(x, inner: float) -> np.ndarray:
    """1 up to ``inner``, 0 from 1 on, and smooth between."""
    t = np.clip((np.asarray(x) - inner) / (1.0 - inner), 0.0, 1.0)
    return np.cos(0.5 * math.pi * t) ** 2


def _beyond_taper(q, inner: float) -> np.ndarray:
    """
    Transform along a line of light that falls off as x^-2 (r^-3 in the plane,
    seen in one direction) beyond a taper (half-width 1, flat up to ``inner``)
    at the radian frequencies q, 1 at q = 0:

        integral of (1 - taper) cos(q x) / x^2 dx over the same without cos.

    The integral of (1 - cos(q x)) / x^2 over all x > 0 is pi q / 2, which leaves
    only the inside of the taper to integrate.
    """
    q = np.asarray(q, dtype=float)
    node, weight = np.polynomial.legendre.leggauss(
        32 + math.ceil(0.6 * float(q.max(initial=0.0)))
    )

    def over(a: float, b: float) -> tuple:
        return 0.5 * (a + b) + 0.5 * (b - a) * node, 0.5 * (b - a) * weight

    x, w = over(inner, 1.0)
    whole = 1.0 + float(np.sum(w * (1.0 - _taper(x, inner)) / x**2))
    within = np.zeros(q.size)
    for x, w in (over(0.0, inner), over(inner, 1.0)):
        ring = w * _taper(x, inner) / x**2
        within += np.einsum("i,ij->j", ring, 1.0 - np.cos(np.outer(x, q)))
    return (whole - 0.5 * math.pi * q + within) / whole


def _transform(x, y, psf, centre, f, angle: float, inner: float, outer: float):
    """
    (OTF at the frequencies f along the direction ``angle`` from +y toward +x,
    share of the light beyond the taper from ``inner`` to ``outer``, how much
    its directions matter to the OTF) of a PSF on a grid: the integral of
    PSF(r) exp(+2 pi i nu . r).

    The light beyond is given the directions of what lies between ``inner`` and
    ``outer``: a straight edge of the pupil sends it off in one line. Had it
    gone evenly in every direction the OTF would differ by up to the last value
    returned, which bounds what is not known about it.
    """
    e = np.array([math.sin(angle), math.cos(angle)])
    u, v = x - centre[0], y - centre[1]
    r = np.hypot(u, v[:, None])
    cell = (x[1] - x[0]) * (y[1] - y[0])
    held = psf * _taper(r / outer, inner / outer) * cell
    along = np.exp(2j * math.pi * np.outer(u, f * e[0]))
    up = np.exp(2j * math.pi * np.outer(v, f * e[1]))
    beyond = 1.0 - float(held.sum())
    value = np.sum(up * _product(held, along), axis=0)

    ring = (r > inner) & (r < outer)
    light = psf[ring]
    towards = np.abs((u * e[0] + v[:, None] * e[1])[ring] / r[ring])
    q = 2.0 * math.pi * outer * f
    # the share of the light by direction, in bins, is enough
    share, edges = np.histogram(towards, 200, (0.0, 1.0), weights=light)
    middle = 0.5 * (edges[1:] + edges[:-1])
    even = np.diff(np.arcsin(edges)) * 2.0 / math.pi
    share = share / share.sum() if share.sum() > 0 else even
    table = np.linspace(0.0, max(float(q.max(initial=0.0)), 1e-9), 2001)
    fall = CubicSpline(table, _beyond_taper(table, inner / outer))
    lines = fall(np.outer(middle, q))
    value = value + beyond * np.einsum("i,ij->j", share, lines)
    doubt = np.abs(beyond * np.einsum("i,ij->j", share - even, lines))
    value = value * np.exp(2j * math.pi * f * float(centre @ e))
    return value, beyond, float(doubt.max(initial=0.0))


def huygens_mtf(
    system: OpticalSystem,
    index: int = 0,
    frequencies_mm: Optional[Values] = None,
    image_radius_mm: Optional[float] = None,
    compare: bool = True,
) -> dict:
    """
    Polychromatic Huygens MTF of one field-table entry, tangential and sagittal
    (cycles/mm in the image surface; default: 41 up to the cutoff on axis, as
    for the methods that work from the pupil).

    ``image_radius_mm`` gives the image surface a radius of curvature (positive
    with its centre on the +z side; None or 0: flat). ``compare`` adds the
    largest difference from :func:`optics.mtf_analysis.polychromatic_otf`,
    which works from the pupil, at the same frequencies.

    ``error`` is an estimate of the largest error of the curves: how much more
    rays, a smaller image area, the directions of the light outside it and, where
    the lens images its stop at two distances, the other one change them.
    ``resolved`` is false, with a warning, where it is over 0.005. An image too
    wide to be calculated raises ValueError.
    """
    image = _Image.of(system, index, image_radius_mm)
    field = image.reference.field
    cutoff = max(2.0 * beam.na / beam.wavelength for beam in image.beams)
    if frequencies_mm is None:
        frequencies_mm = np.linspace(0.0, cutoff * 1e-3, 41)
    fm = np.asarray(frequencies_mm, dtype=float)
    if fm.ndim != 1 or not np.all(np.isfinite(fm)) or np.any(fm < 0):
        raise ValueError("The frequencies must be a list of numbers from 0 up")
    f = np.minimum(fm * 1e3, 1.5 * image.finest)  # no light can hold more
    # so fine that what the grid folds back lands beyond the last frequency
    samples = 1.1 * (image.finest + float(f.max(initial=0.0)))
    x, y, inner, outer = image.grid(samples)
    waves, rings, _, error = image.waves(outer, len(x))
    psf = image.psf(waves, x, y)
    angles = (field.azimuth, field.azimuth + 0.5 * math.pi)
    other = image.other_pupil(waves, x, y)
    curves = []
    for angle in angles:
        value, beyond, doubt = _transform(
            x, y, psf, image.centre, f, angle, inner, outer
        )
        less, _, _ = _transform(
            x, y, psf, image.centre, f, angle, 0.75 * inner, 0.75 * outer
        )
        error = max(error, doubt, float(np.abs(value - less).max(initial=0.0)))
        if other is not None:
            moved, _, _ = _transform(x, y, other, image.centre, f, angle, inner, outer)
            error = max(error, float(np.abs(value - moved).max(initial=0.0)))
        curves.append(np.minimum(np.abs(value), 1.0))
    if error > _ACCEPTED:
        image.warnings.append(
            f"The MTF is only good to about {error:.2g}: that much it changes with "
            "the number of rays, the size of the image area or the place taken for "
            "the exit pupil"
        )
    limit = np.zeros(f.size)
    for beam, share in zip(image.beams, image.shares):
        limit += share * diffraction_limited_mtf(
            fm * 1e3 * beam.wavelength / (2.0 * beam.na)
        )
    out = {
        "field": index,
        "method": "huygens",
        "frequency_cyc_per_mm": fm.tolist(),
        "tangential": curves[0].tolist(),
        "sagittal": curves[1].tolist(),
        "diffraction_limit": limit.tolist(),
        "cutoff_cyc_per_mm": cutoff * 1e-3,
        "resolved": error <= _ACCEPTED,
        "error": error,
        "light_beyond_grid": beyond,
        **image.sampling(waves, rings, x),
    }
    if compare:
        out["pupil_method"] = _difference(image.reference, fm * 1e3, curves)
    return out


def _difference(beam: Beam, f, curves) -> Optional[dict]:
    """How far the MTF calculated from the pupil lies from the curves."""
    field = beam.field
    try:
        r = polychromatic_otf(
            beam.system, f, field.hx, field.hy, field.azimuth, field.vignetting
        )
    except ValueError:
        return None
    return {
        "method": r["method"],
        "resolved": r["resolved"],
        "largest_difference": max(
            float(np.abs(np.abs(r[name]) - curve).max(initial=0.0))
            for name, curve in zip(("tangential", "sagittal"), curves)
        ),
    }


# ---------------------------------------------------------------------------
# PSF
# ---------------------------------------------------------------------------

#: Samples per period of the finest detail where the PSF is interpolated for the
#: energies: fewer for wide images, which hold their light in many periods.
_FINE = (3.2, 2.4)


def huygens_psf(
    system: OpticalSystem,
    index: int = 0,
    image_size: int = 65,
    half_width_mm: Optional[float] = None,
    image_radius_mm: Optional[float] = None,
    energy_points: int = 60,
) -> dict:
    """
    Polychromatic Huygens PSF of one field-table entry at image_size^2 points
    of the image surface about the reference wavelength's chief ray, with the
    encircled and ensquared energy about the centroid.

    The view spans ``half_width_mm`` to each side: by default 1.3 times the
    radius of 95 % of the light, at least 8 Airy radii. ``image_radius_mm`` is
    as for :func:`huygens_mtf`.

    ``strehl`` is, by wavelength, the intensity at that wavelength's own
    chief-ray point against that of the same rays all in step (as for the
    other PSF); ``peak_strehl`` the highest value of the polychromatic PSF in
    the view against the same. ``error`` is the largest change of the PSF with
    more rays or, where the lens images its stop at two distances, with the other
    one, as a share of its peak; over 0.005 ``resolved`` is false and
    there is a warning. An image too wide to be calculated raises ValueError.
    """
    if half_width_mm is not None and not half_width_mm > 0:
        raise ValueError("The half width must be positive")
    if image_size < 2:
        raise ValueError("The PSF needs two points or more along an axis")
    image = _Image.of(system, index, image_radius_mm)
    centre = image.centre
    samples = next((n for n in _FINE if image.affordable(n * image.finest)), _FINE[-1])
    x, y, _, outer = image.grid(samples * image.finest)
    half = None if half_width_mm is None else half_width_mm * 1e-3
    far = outer
    if half is not None:  # the corners of the view, from the centroid
        far = max(far, math.sqrt(2.0) * half + float(np.hypot(*centre)))
    waves, rings, change, _ = image.waves(far, len(x))
    psf = image.psf(waves, x, y)
    energies = _Energies(x, y, psf, centre)
    airy = AIRY_RADIUS * image.reference.wavelength / image.reference.na
    if half is None:
        radii = np.linspace(0.0, energies.largest, 241)
        held = np.maximum.accumulate(energies.encircled(radii))
        half = max(8.0 * airy, 1.3 * float(np.interp(0.95, held, radii)))
        half = min(half, outer)
    axis = np.linspace(-half, half, int(image_size))
    shown = image.psf(waves, axis, axis)
    peak = float(shown.max())
    other = image.other_pupil(waves, axis, axis)
    if other is not None:
        change = max(change, float(np.abs(shown - other).max()))
    error = change / peak if peak > 0 else 0.0
    if error > _ACCEPTED:
        image.warnings.append(
            f"The PSF is only good to about {error:.2g} of its peak: that much it "
            "changes with the number of rays or the place taken for the exit pupil"
        )
    r = np.linspace(0.0, half, int(energy_points))
    encircled = energies.encircled(r)
    limit = np.zeros(r.size)
    for beam, share in zip(image.beams, image.shares):
        limit += share * _perfect_energy(r, beam)
    r80 = None
    if encircled[-1] >= 0.8:
        r80 = float(np.interp(0.8, np.maximum.accumulate(encircled), r)) * 1e3
    return {
        "field": index,
        "method": "huygens",
        "axis_mm": (axis * 1e3).tolist(),
        "psf": (shown / peak if peak > 0 else shown).tolist(),
        "centroid_mm": (centre * 1e3).tolist(),
        "radius_mm": (r * 1e3).tolist(),
        "encircled": encircled.tolist(),
        "ensquared": energies.ensquared(r).tolist(),
        "diffraction_limited_encircled": limit.tolist(),
        "radius_80_mm": r80,
        "airy_radius_mm": airy * 1e3,
        "strehl": _strehls(image, waves),
        "peak_strehl": peak / image.ideal_peak(waves),
        "resolved": error <= _ACCEPTED,
        "error": error,
        "window_mm": outer * 1e3,
        **image.sampling(waves, rings, x),
    }


def _perfect_energy(radius, beam: Beam) -> np.ndarray:
    from .image_quality import diffraction_limited_ee

    return diffraction_limited_ee(radius, beam.na, beam.wavelength)


def _strehls(image: _Image, waves: list) -> list:
    out = []
    for beam, w in zip(image.beams, waves):
        chief, value = beam.chief(), None
        if chief is not None:
            x, y = image.patch.meets(*chief)
            there = w.intensity(image.patch, np.array([x]), np.array([y]))
            value = float(there[0, 0]) / w.ideal_peak
        out.append({"wavelength": beam.wavelength, "strehl": value})
    return out


class _Energies:
    """Light of a PSF on a grid within circles and squares about a point."""

    def __init__(self, x, y, psf, centre):
        self._fit = RectBivariateSpline(y, x, psf, kx=5, ky=5)
        self._centre = float(centre[0]), float(centre[1])
        self._pitch = float(x[1] - x[0])
        self.largest = 0.5 * float(x[-1] - x[0])

    def encircled(self, radii) -> np.ndarray:
        """Within circles, by Gaussian quadrature over the interpolated PSF."""
        cx, cy = self._centre
        reach = min(float(np.max(radii)), self.largest)
        count = max(64, math.ceil(2.0 * reach / self._pitch))
        edges = np.linspace(0.0, reach, count + 1)
        node, weight = np.polynomial.legendre.leggauss(3)
        r = (edges[:-1, None] + 0.5 * edges[1] * (1.0 + node)).ravel()
        arms = 4 * max(16, math.ceil(0.5 * math.pi * reach / self._pitch))
        turn = 2.0 * math.pi * np.arange(arms) / arms
        ring = np.zeros(r.size)
        for k in range(0, arms, 64):  # a block of spokes at a time
            c, s = np.cos(turn[k : k + 64]), np.sin(turn[k : k + 64])
            ring += self._fit.ev(cy + np.outer(r, s), cx + np.outer(r, c)).sum(axis=1)
        light = (ring * r * 2.0 * math.pi / arms).reshape(count, 3)
        within = np.r_[0.0, np.cumsum(light @ (0.5 * edges[1] * weight))]
        return CubicSpline(edges, within)(np.minimum(radii, reach))

    def ensquared(self, radii) -> np.ndarray:
        """Within squares of these half-widths."""
        cx, cy = self._centre
        halves = np.minimum(radii, self.largest)
        return np.array(
            [self._fit.integral(cy - h, cy + h, cx - h, cx + h) for h in halves]
        )
