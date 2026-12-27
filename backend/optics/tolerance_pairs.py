"""
Cross terms: how two manufacturing errors act together, without tracing pairs.

The wavefront of a lens with the errors d_1 .. d_K is, to second order,

    W = W0 + sum_k (a_k d_k + b_k d_k^2) + sum_{j<k} c_jk d_j d_k.

:mod:`optics.tolerancing` traces the lens with each error alone, which gives
the a_k and b_k. The c_jk are as many as there are pairs, thousands on a zoom
lens. They need no trace of a pair, because c_jk is the change by the error j
of the derivative of W by d_k, and that derivative follows from the rays of
one traced lens:

- **The path.** By Fermat's principle a small change of a surface changes the
  optical path of a ray only by what happens where the ray meets it. A surface
  moved by m there adds (n u - n' u') . m, for the ray's directions u and u'
  before and after it; a gap of length l whose index changes by dn adds l dn;
  a change of the sag is a movement along the surface's axis. What an error
  adds is therefore a sum over the surfaces it moves of local products.
- **The ends.** The path is measured to the reference sphere about the chief
  ray's image point, and rays are named by their point in the stop. An error
  moves both. How the ray itself is displaced follows from the same sum g: as
  the generating function of the perturbation it displaces the ray, seen from
  object space, by dq = -dg/dp and dp = dg/dq (q its position, p its direction
  times the index). The derivatives are differences between the ray and four
  neighbours, traced through the same lens. What precedes the stop also moves
  the point there, and the ray of the bundle is taken that goes through the
  point wanted.

So 2 (K + n) lenses, each error at +limit and at -limit and each of the n
compensators a little either way, give all pairs at once: of errors, of an
error and a compensator, and of compensators. The result is exact to second
order: pairs traced directly agree to the terms of fourth order in the errors.
The reference sphere is centred on the chief ray's image point and passes
through the paraxial exit pupil, whose motion counts as well.

The derivatives are held as polynomials over the pupil. Their order is the
lowest that follows those of the nominal lens (:data:`_DESIGNS`).

Two groups that overlap in part, neither within the other, are no lens that
can be built; their one pair is only roughly right.

The slopes of the lens without errors are compared with the traced a_k. Where
an error does not follow the principle (behind an ideal lens, whose rays are
not those of any wavefront, off axis) its pairs are left out and it is named
in :attr:`PairTerms.without`.

A value that is no matter of one field's wavefront, such as a focal length,
has no such theory: :func:`value_terms` finds the pairs that matter to it by
tracing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

from . import raytrace as rt
from . import tolerancing as tl
from .fields import gaussian_pupil
from .lens_data import LensData, _build_rows, _unclipped
from .materials import parse_perturbed_glass, perturbed_glass_name, refractive_index
from .mtf_analysis import _basis
from .pupil import vignetted_pupil
from .tolerance_metric import WaveChanges

#: Orders of the polynomials over the pupil, and points on the rings through
#: which they are fitted: hardly more than there are coefficients.
_DESIGNS = {10: (5, 9, 13, 17, 21, 23), 16: (5, 9, 13, 17, 21, 25, 29, 33, 35)}
#: The outermost ring: where the outermost rays are that a run always traces.
_RIM = 0.983
#: The higher order is taken where the lower one misses more than this share
#: of what the errors do to the wavefronts.
_COARSE = 0.01
#: Largest difference between the slope by the formula and the traced one, as
#: a share of it, for an error to have cross terms.
_MISFIT = 0.1
#: What is no more than this share of the largest effect of any error is none.
_NOTHING = 1e-5
#: How far aside the neighbours of a ray start, over the entrance pupil's radius.
_ASIDE = 3e-7
#: How far the compensators are moved for the change of the slopes by them, m.
_STEP = 3e-5
#: Share of the cross terms' mean square that may be lost when they are
#: summed up in fewer wavefronts.
_LOST = 1e-8


class Unsupported(ValueError):
    """The rays of this lens do not give the cross terms."""


@lru_cache(maxsize=4)
def _pupil_fit(order: int) -> tuple:
    """(u, v, fit, R): points in the unit circle, the matrix from values at
    them to the coefficients of polynomials orthonormal over the circle, and
    these in terms of :func:`~optics.mtf_analysis._basis` (its columns times
    the inverse of R)."""
    a, b, w = gaussian_pupil(order // 2 + 1)  # integrates their products
    R = np.linalg.qr(_basis(a, b, order) * np.sqrt(w / w.sum())[:, None])[1]
    u, v = [], []
    rings = _DESIGNS[order]
    for i, arms in enumerate(rings):
        r = _RIM * math.sin(math.pi / 2 * (i + 1) / len(rings))
        t = (np.arange(arms) + (i % 2) / 2) * 2 * np.pi / arms
        u.append(r * np.cos(t))
        v.append(r * np.sin(t))
    x, y = np.concatenate(u), np.concatenate(v)
    return x, y, R @ np.linalg.pinv(_basis(x, y, order)), R


def polynomials(u: np.ndarray, v: np.ndarray, count: int) -> np.ndarray:
    """The values at points (u, v) of the ``count`` polynomials whose
    coefficients :class:`PairTerms` holds, one column each."""
    order = next(n for n in _DESIGNS if (n + 1) * (n + 2) // 2 == count)
    return np.linalg.solve(_pupil_fit(order)[3].T, _basis(u, v, order).T).T


@dataclass
class _Change:
    """One error or compensator, as what it does to the surfaces."""

    tolerance: tl.Tolerance
    #: numbers of the surfaces it moves (also of the stop)
    first: int
    last: int
    #: whether it turns the image plane, about x (TRX) or y, and no surface
    image: bool = False

    @property
    def moves(self) -> bool:
        return self.tolerance.kind in tl._MISALIGN and not self.image

    def around(self, other: "_Change") -> bool:
        """Whether the errors of ``other`` are made within the group that
        this one moves."""
        return self.first <= other.first and self.last >= other.last


class _Lens:
    """The lens of one position with one error or compensator, or neither."""

    def __init__(self, pairs: "_Slopes", j: Optional[int], amount: float):
        run = pairs.run
        d = np.zeros(len(run.tolerances) + len(run.compensators))
        if j is not None:
            d[j] = amount
        d, z = d[: pairs.K], pairs.start + d[pairs.K :]
        moved = [(c, float(v)) for c, v in zip(run.compensators, z)]
        lens, self.numbered, rows = tl._applied(
            run.nominal, run.errors(d), moved, apertures=run.apertures
        )
        self.j, self.amount = j, amount
        # as the merit system, but dummy surfaces are traced too, which bend
        # nothing: errors are made at them
        system, _, labels = _build_rows(*_unclipped(lens), True, keep_dummies=True)
        self.system = system.model_copy(update={"object": run.probe.tracing_object})
        seq = self.sequence(run.probe.wavelengths[0][0])
        names = [s.label for s in seq.surfaces]
        if any(labels.get(r) not in names for r in rows):
            raise Unsupported("Surfaces of the lens are not traced one by one")
        #: of each surface of the prescription in the sequence
        self.index = [names.index(labels[r]) for r in rows]

    def sequence(self, wavelength: float) -> rt.Sequence:
        return rt.build_sequence(self.system, wavelength)


class _Slopes:
    """The derivatives of a lens's wavefronts by every error."""

    def __init__(self, run: "tl._Run", start: np.ndarray, landings: bool):
        self.run, self.start, self.landings = run, start, landings
        self.order = max(_DESIGNS)
        # taken along to other processes: on other threads BLAS and LAPACK give
        # them other last digits
        self.fits = {order: _pupil_fit(order) for order in _DESIGNS}
        self.K = len(run.tolerances)
        self.changes = [
            _Change(t, t.surface, t.last_surface if t.last_surface else t.surface)
            for t in run.tolerances
        ]
        for c in run.compensators:
            if c.kind == "image_tilt":
                i = len(run.nominal.surfaces) - 1
                step = tl.Tolerance(
                    kind="TRX" if c.axis == "x" else "TRY",
                    surface=i,
                    limit=c.step(_STEP),
                )
                self.changes.append(_Change(step, i, i, image=True))
            elif c.surface is not None and c.last is not None and c.centres:
                step = c.as_tolerance(c.step(_STEP))
                self.changes.append(_Change(step, c.surface, c.last))
            else:
                i = tl._compensator_surface(run.nominal, c)
                step = tl.Tolerance(kind="DLT", surface=i, limit=_STEP)
                self.changes.append(_Change(step, i, i))
        self.signs = [
            tl._direction(run.nominal.surfaces[c.first].thickness) for c in self.changes
        ]
        self.nominal = _Lens(self, None, 0.0)
        seq = self.nominal.sequence(run.probe.wavelengths[0][0])
        self.origins = [s.origin for s in seq.surfaces]
        self.frames = [s.rotation for s in seq.surfaces]
        self.image_frame = seq.image_rotation
        #: the axes along which the spaces behind the surfaces are measured
        self.axes = [
            s.rotation if s.axis_after is None else s.axis_after for s in seq.surfaces
        ]
        self.stop = seq.stop_index
        self.indices: dict = {}
        # the size of the stop follows the errors in front of it where the
        # entrance pupil keeps its own
        self.stop_growth = np.zeros(len(self.changes))
        semi = seq.surfaces[self.stop].semi_aperture
        for k, change in enumerate(self.changes):
            limit = change.tolerance.limit
            if semi and math.isfinite(semi) and self._in_front(k):
                ends = [
                    _Lens(self, k, v)
                    .sequence(run.probe.wavelengths[0][0])
                    .surfaces[self.stop]
                    .semi_aperture
                    for v in (limit, -limit)
                ]
                self.stop_growth[k] = (ends[0] - ends[1]) / (2 * limit)

    def choose_order(self) -> np.ndarray:
        """The least order of the polynomials that follows the wavefronts;
        returns the nominal lens's derivatives in it."""
        limits = np.array([t.limit for t in self.run.tolerances])
        found = {}
        for self.order in _DESIGNS:
            found[self.order] = self.of(self.nominal)[0]
        most = found[self.order]

        def rows(W: np.ndarray) -> np.ndarray:
            return limits[:, None] * residual_rows(self.run.probe, W[: self.K])

        fine = rows(most)
        for self.order, W in found.items():
            if np.linalg.norm(rows(W) - fine) <= _COARSE * np.linalg.norm(fine):
                break
        return found[self.order]

    def _in_front(self, k: int) -> bool:
        """Whether the error acts before rays reach the stop."""
        if self.changes[k].image:
            return False
        first = self.nominal.index[self.changes[k].first]
        return first < self.stop or (first == self.stop and self.changes[k].moves)

    def _motions(self, lens: _Lens, seq: rt.Sequence) -> tuple[np.ndarray, np.ndarray]:
        """How a unit of each error moves the surfaces of the ``lens``: a
        translation t and a rotation w (rows t, w by surface), which move a
        point P by t + w x P; and how it moves the image plane and turns it
        about the image's vertex (t, w)."""
        out = np.zeros((len(self.changes), len(seq.surfaces), 6))
        image = np.zeros((len(self.changes), 6))
        made = None if lens.j is None else self.changes[lens.j]
        turned = np.eye(3)
        if made is not None and (made.moves or made.image):
            kind = tl._MISALIGN[made.tolerance.kind]
            if kind.startswith("tilt"):
                angles = {"tilt_x": 0.0, "tilt_y": 0.0, kind: lens.amount}
                turned = rt._rotation(angles["tilt_x"], angles["tilt_y"], 0.0)
        # surfaces that are tilted by themselves have frames of their own
        placed = any(s.axis_after is not None for s in seq.surfaces)
        world = np.eye(3)
        if placed and made is not None and made.moves:
            own = self.frames[self.nominal.index[made.first]]
            world = own @ turned @ own.T
        for k, change in enumerate(self.changes):
            kind = change.tolerance.kind
            if change.image:
                axis = np.eye(3)[0 if kind == "TRX" else 1]
                if made is not None and made.image and kind == "TRX":
                    axis = turned @ axis
                image[k, 3:] = self.image_frame @ axis
                continue
            first, last = lens.index[change.first], lens.index[change.last]
            frame = self.frames[first]
            around = made is not None and made.moves and made.around(change)
            same = around and made is not None and change.around(made)
            if kind == "DLT":
                axis = self.signs[k] * self.axes[first][:, 2]
                out[k, first + 1 :, :3] = axis
                image[k, :3] = axis
                if around and made is not None and made.last > change.last:
                    inner = slice(first + 1, lens.index[made.last] + 1)
                    out[k, inner, :3] = (
                        world @ axis
                        if placed
                        else self.signs[k] * (frame @ turned)[:, 2]
                    )
                continue
            if not change.moves:
                continue
            motion = tl._MISALIGN[kind]
            axis = np.eye(3)[0 if motion.endswith("x") else 1]
            # the group's own tilt about y comes after that about x
            within = around and (not same or motion == "tilt_x")
            if within and not placed:
                axis = turned @ axis
            axis = frame @ axis
            if within and placed:
                axis = world @ axis
            if motion.startswith("decenter"):
                out[k, first : last + 1, :3] = axis
                continue
            inside = made is not None and made.moves and not around
            pivot = self.origins[first] if inside else seq.surfaces[first].origin
            out[k, first : last + 1, :3] = -np.cross(axis, pivot)
            out[k, first : last + 1, 3:] = axis
        return out, image

    @staticmethod
    def _gaps(lens: _Lens, seq: rt.Sequence, m: int) -> Iterator[int]:
        """The gaps behind the surfaces ``m`` and after that the glass behind
        surface m is in: it goes on behind a mirror and an aperture that is no
        surface of the prescription, which else has a material of its own."""
        yield m
        for q in range(m + 1, len(seq.surfaces)):
            if seq.surfaces[q].kind != "reflect" and q in lens.index:
                return
            yield q

    def _index_slope(self, k: int, material: Any, wavelength: float) -> float:
        """The change of a glass's index by a unit of its error k."""
        t = self.changes[k].tolerance
        key = (k, material, wavelength)
        if key not in self.indices:
            base, dn, dv = parse_perturbed_glass(material) or (material, 0.0, 0.0)
            by = (t.limit, 0.0) if t.kind == "DLN" else (0.0, t.limit)
            ends = [
                refractive_index(
                    perturbed_glass_name(str(base), dn + s * by[0], dv + s * by[1]),
                    wavelength,
                )
                for s in (1, -1)
            ]
            self.indices[key] = (ends[0] - ends[1]) / (2 * t.limit)
        return self.indices[key]

    def _curvature_slope(self, k: int, lens: LensData) -> tuple[float, float, float]:
        """(curvature, conic constant, change of the curvature by a unit of
        the radius error k) of the surface as it is in the ``lens``."""
        t = self.changes[k].tolerance
        s = lens.surfaces[t.surface]
        c = 1.0 / s.radius if s.radius else 0.0
        if t.kind == "DLR":
            return c, s.conic, -c * c
        semi = tl._test_semi(t, self.run.apertures, s)
        # fringes count from the nominal radius, to which errors of the radius
        # itself are added
        nominal = self.run.nominal.surfaces[t.surface].radius
        first = 1.0 / nominal if nominal else 0.0
        by_sag = _sag_by_curvature(first, s.conic, np.array(semi) ** 2)
        bend = t.test_wavelength / 2 / float(by_sag)
        return c, s.conic, bend * (c / first) ** 2 if first else bend

    def of(self, lens: _Lens) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        For each error and compensator, by wavelength and field: the
        derivative of the wavefront (coefficients, waves), of the chief ray's
        image point (x, y), and with ``landings`` of all rays' (coefficients).
        """
        probe = self.run.probe
        W, chief, landing = [], [], []
        motions = self._motions(lens, lens.sequence(probe.wavelengths[0][0]))
        for wavelength, _ in probe.wavelengths:
            w, c, x = self._at(lens, wavelength, *motions)
            W.append(w)
            chief.append(c)
            landing.append(x)
        return (
            np.stack(W, axis=1),
            np.stack(chief, axis=1),
            np.stack(landing, axis=1) if self.landings else None,
        )

    def _at(
        self, lens: _Lens, wavelength: float, motions: np.ndarray, image: np.ndarray
    ) -> tuple:
        probe = self.run.probe
        seq = lens.sequence(wavelength)
        fo = rt.first_order(lens.system, seq=seq)
        u, v, fit, _ = self.fits[self.order]
        px, py = [], []
        for vignetting in probe.pupils:
            cx, cy, ax, ay = vignetted_pupil(vignetting)
            px.append(np.append(0.0, cx + ax * u))
            py.append(np.append(0.0, cy + ay * v))
        fields = [(hx, hy) for hx, hy, _ in probe.points]
        p0, d0, aimed = rt.aim_fields(seq, fo, fields, px, py)
        rays = len(p0)
        n0 = seq.surfaces[0].n_before
        step_q = _ASIDE * abs(fo.entrance_pupil_semi_diameter)
        reach = max(abs(s.z - seq.surfaces[0].z) for s in seq.surfaces) + abs(
            seq.image_z - seq.surfaces[0].z
        )
        # of the ray's direction cosines: smaller at a grazing angle, where a
        # little of them is much of an angle
        step_p = step_q / max(reach, 1e-3) * d0[:, 2] ** 2
        steps = np.stack([np.full(rays, step_q)] * 2 + [step_p] * 2)
        starts, directions = [p0], [d0]
        for axis in (0, 1):
            starts.append(p0 + step_q * np.eye(3)[axis])
            directions.append(d0)
        for axis in (0, 1):
            turned = d0.copy()
            turned[:, axis] += step_p / n0
            across = 1.0 - turned[:, 0] ** 2 - turned[:, 1] ** 2
            turned[:, 2] = np.sqrt(np.maximum(across, 0.0))
            starts.append(p0)
            directions.append(turned)
        b = rt.trace_bundle(
            seq, np.concatenate(starts), np.concatenate(directions), clip=False
        )
        if not (aimed.all() and b.valid.all()):
            raise Unsupported("Rays fail beside the pupil")
        U = _directions(seq, b)
        P = b.points[:, 1:-1]
        M, stop, at_stop = len(seq.surfaces), self.stop, seq.surfaces[self.stop]
        flat = np.zeros((M, 6, 5 * rays))
        for m, s in enumerate(seq.surfaces):
            if s.kind not in ("stop", "dummy"):
                F = s.n_before * U[m] - s.n_after * U[m + 1]
                flat[m, :3] = F.T
                flat[m, 3:] = _cross(P[:, m], F).T
        kick = flat.reshape(M, 6, 5, rays)
        single = list(self._singles(lens, seq, wavelength, b, U, kick))

        def slopes(values: np.ndarray) -> np.ndarray:
            """By the start of the ray (position, then direction), last."""
            parts = np.stack(np.split(values, 5, axis=0))
            return np.moveaxis(parts[1:] - parts[0], 0, -1) / (
                steps.T.reshape(rays, *[1] * (values.ndim - 1), 4)
            )

        def as_weights(c: np.ndarray, which) -> np.ndarray:
            """(5, rays): c . start, for the start (dq, dp) that displaces the
            ray as an error does, as a sum over the ray and its neighbours of
            what the error adds to their paths."""
            w = np.stack([c[:, 2], c[:, 3], -c[:, 0], -c[:, 1]]) / steps[:, which]
            return np.concatenate([-w.sum(axis=0)[None], w])

        # the point in the stop: by the ray's start, and by the stop's motion
        crossing = ((P[:, stop] - at_stop.origin) @ at_stop.rotation)[:, :2]
        by_start = slopes(crossing)
        free = [0, 1] if seq.object_infinite else [2, 3]  # of the field's rays
        to_free = np.linalg.inv(by_start[:, :, free])
        normal = np.broadcast_to(at_stop.rotation[:, 2], (rays, 3))
        if at_stop.kind not in ("stop", "dummy"):
            local = (P[:rays, stop] - at_stop.origin) @ at_stop.rotation
            normal = rt._normals(at_stop.shape, local) @ at_stop.rotation.T
        along = U[stop][:rays]
        by_motion = np.einsum(
            "rx,ry->rxy", along / np.einsum("rx,rx->r", along, normal)[:, None], normal
        )
        by_motion = np.einsum(
            "xi,rxy->riy", at_stop.rotation[:, :2], by_motion - np.eye(3)
        )
        points = np.stack([np.concatenate(px), np.concatenate(py)], axis=1)

        def of_errors(c, which=slice(None), path=0.0, to=None) -> np.ndarray:
            """(errors, rays ``which``; or, times the matrix ``to``): c . start
            of the rays as displaced by a unit of each error, plus ``path``
            times what it adds to theirs."""
            w = as_weights(c, which)
            w[0] += path
            e = np.einsum("ra,rab->rb", c[:, free], to_free[which])
            ahead = as_weights(-np.einsum("rb,rba->ra", e, by_start[which]), which)
            f = -np.einsum("rb,rby->ry", e, by_motion[which])

            def reduced(values):
                if to is None:
                    return values
                # by einsum: BLAS gives other last digits on other threads
                return np.concatenate(
                    [
                        np.einsum("...r,rt->...t", values[..., rows], part)
                        for rows, part in to
                    ],
                    axis=-1,
                )

            some = kick[..., which]
            by_kick = np.einsum("mcnr,nr->mcr", some, w)
            if stop:
                by_kick[:stop] += np.einsum("mcnr,nr->mcr", some[:stop], ahead)
            by_kick[stop, :3] += f.T
            by_kick[stop, 3:] += _cross(P[:rays, stop][which], f).T
            out = np.einsum("kmc,mct->kt", motions, reduced(by_kick))
            out += self.stop_growth[:, None] * reduced(
                np.einsum("rb,rb->r", e, points[which])
            )
            for k, m, values, sag in single:
                values = values[:, which]
                add = np.einsum("nr,nr->r", values, w)
                if m < stop:
                    add += np.einsum("nr,nr->r", values, ahead)
                if m == stop and sag is not None:
                    add += sag[which] * (f @ at_stop.rotation[:, 2])
                out[k] += reduced(add)
            return out

        D, at = b.directions[:rays], b.image[:rays]
        plane = seq.image_rotation[:, 2]
        moved, turned = slopes(b.image), slopes(b.directions)
        count, size, terms = len(fields), len(u) + 1, len(fit)
        chief = np.arange(count) * size
        # where the chief rays go, and how they turn: (errors, fields, 3)
        landed = np.stack(
            [of_errors(moved[chief, x], chief) for x in range(3)], axis=-1
        )
        tilted = np.stack(
            [of_errors(turned[chief, x], chief) for x in range(3)], axis=-1
        )
        onward = D / (D @ plane)[:, None]
        # how each error moves the image plane where a ray meets it
        shift, turning = image[:, :3], image[:, 3:]
        off = at - seq.image_origin
        carried = shift[:, None] + _turned(turning, off)  # (errors, rays, 3)
        landed += (carried[:, chief] @ plane)[:, :, None] * onward[chief]
        # coefficients from values at the rays, and with the chief ray's
        # value less the others'
        alone = np.concatenate([np.zeros((1, terms)), fit.T])
        relative = np.concatenate([fit.sum(axis=1)[None], -fit.T])
        ones = [slice(f * size, (f + 1) * size) for f in range(count)]
        fits, less = ([(one, a) for one in ones] for a in (alone, relative))
        n = seq.n_image / wavelength
        c, to = np.zeros((rays, 4)), np.zeros((rays, 3))
        turn = np.zeros((len(motions), count, terms))
        pupil = self._pupil_motions(lens, seq, wavelength)
        for f, one in enumerate(ones):
            s, across, ends, back = _reference(seq, fo, at[one], D[one])
            to[one] = across / np.einsum("rx,rx->r", D[one], across)[:, None]
            c[one] = np.einsum("rx,rxa->ra", D[one] - to[one], moved[one])
            c[one] -= s[:, None] * np.einsum("rx,rxa->ra", to[one], turned[one])
            if math.isfinite(back):
                # to where the exit pupil goes the chief ray goes further
                slope = D[chief[f]] @ plane
                facing = tilted[:, f] @ plane
                facing += _turned(turning, plane[None])[:, 0] @ D[chief[f]]
                further = (pupil - back * facing) / slope
                turn[:, f] = n * np.outer(further, np.einsum("r,rt->t", ends, relative))
            else:
                by_turn = np.einsum("rx,rt->xt", ends, relative)
                turn[:, f] = -n * np.einsum("kx,xt->kt", tilted[:, f], by_turn)
        W = of_errors(n * c, path=1 / wavelength, to=less)
        W = W.reshape(-1, count, terms) + turn
        for f, one in enumerate(ones):
            by_chief = np.einsum("rx,rt->xt", to[one], relative)
            W[:, f] += n * np.einsum("kx,xt->kt", landed[:, f], by_chief)
        landing: Optional[np.ndarray] = None
        if self.landings:
            xy: list[np.ndarray] = []
            for axis in seq.image_rotation[:, :2].T:
                flat_way = of_errors(np.einsum("x,rxa->ra", axis, moved), to=fits)
                way = flat_way.reshape(-1, count, terms)
                for f, one in enumerate(ones):
                    beyond = np.einsum("r,rt->t", onward[one] @ axis, alone)
                    way[:, f] += np.multiply.outer(shift @ plane, beyond)
                    if turning.any():
                        swing = _turned(turning, off[one])
                        also = (swing @ plane) * (onward[one] @ axis) - swing @ axis
                        way[:, f] += np.einsum("kr,rt->kt", also, alone)
                way -= np.multiply.outer(shift @ axis, alone.sum(axis=0))[:, None]
                xy.append(way)
            landing = np.stack(xy, axis=-1)
        chiefs = (landed - carried[:, chief]) @ seq.image_rotation[:, :2]
        return W, chiefs, landing

    def _pupil_motions(
        self, lens: _Lens, seq: rt.Sequence, wavelength: float
    ) -> np.ndarray:
        """How far a unit of each error moves the paraxial exit pupil, where
        the reference sphere is, against the image plane. (An irregularity has
        no power and moves none.)"""
        out = np.zeros(len(self.changes))
        signed, last = np.array(rt.signed_indices(seq)), len(seq.surfaces) - 1
        z = np.array([s.z for s in seq.surfaces])
        curvature = np.array([s.curvature for s in seq.surfaces])
        power = [rt._surface_power(s, *n) for s, n in zip(seq.surfaces, signed)]
        # a paraxial ray from the centre of the stop: heights at the surfaces,
        # and angles times index behind them
        y, nu = np.zeros((2, last + 1))
        nu[self.stop] = 1.0
        for m in range(self.stop + 1, last + 1):
            y[m] = y[m - 1] + (z[m] - z[m - 1]) * nu[m - 1] / signed[m - 1, 1]
            nu[m] = nu[m - 1] - y[m] * power[m]
        if nu[last] == 0.0:
            return out
        for k, change in enumerate(self.changes):
            t, m = change.tolerance, lens.index[change.first]
            by_power, by_gap = 0.0, 0.0
            if t.kind == "DLT":
                if m == last:
                    out[k] = -self.signs[k]
                    continue
                by_gap = nu[m] ** 2 * self.signs[k] / signed[m, 1]
            elif t.kind in ("DLF", "DLR"):
                bend = self._curvature_slope(k, lens.numbered)[2]
                by_power = y[m] ** 2 * bend * (signed[m, 1] - signed[m, 0])
            elif t.kind in ("DLN", "DLV"):
                material = lens.numbered.surfaces[t.surface].material
                by = self._index_slope(k, material, wavelength)
                by_power = y[m] ** 2 * curvature[m] * by * np.sign(signed[m, 1])
                for q in self._gaps(lens, seq, m):
                    if q == last:
                        break
                    way = (z[q + 1] - z[q]) * np.sign(signed[q, 1])
                    by_gap -= nu[q] ** 2 * way * by / signed[q, 1] ** 2
                    front = by * np.sign(signed[q + 1, 0])
                    bend = curvature[q + 1] * y[q + 1] ** 2
                    by_power -= bend * front
                    if seq.surfaces[q + 1].kind != "reflect":
                        continue
                    by_power += bend * by * np.sign(signed[q + 1, 1])
            out[k] = -signed[last, 1] / nu[last] ** 2 * (by_power + by_gap)
        return out

    def _singles(self, lens, seq, wavelength, b, U, kick):
        """(error, surface or gap, what it adds to the path of each ray and
        its neighbours, change of the sag at the rays), of the errors that
        do not move a surface: a longer gap in the glass, a changed sag."""
        shape = kick.shape[2:]
        for k, change in enumerate(self.changes):
            t, m = change.tolerance, lens.index[change.first]
            if t.kind in ("DLN", "DLV"):
                material = lens.numbered.surfaces[t.surface].material
                by = self._index_slope(k, material, wavelength)
                for q in self._gaps(lens, seq, m):
                    way = b.points[:, q + 2] - b.points[:, q + 1]
                    length = np.einsum("ij,ij->i", way, U[q + 1])
                    yield k, q, by * length.reshape(shape), None
            elif t.kind in ("DLF", "DLR"):
                s = seq.surfaces[m]
                x, y = ((b.points[:, m + 1] - s.origin) @ s.rotation[:, :2]).T
                c, conic, bend = self._curvature_slope(k, lens.numbered)
                sag = bend * _sag_by_curvature(c, conic, x * x + y * y).reshape(shape)
                push = np.einsum("c,cnr->nr", s.rotation[:, 2], kick[m, :3])
                yield k, m, sag * push, sag[0]
            elif t.kind in tl.FIGURE_KINDS:
                s = seq.surfaces[m]
                x, y = ((b.points[:, m + 1] - s.origin) @ s.rotation[:, :2]).T
                semi = tl._test_semi(
                    t, self.run.apertures, lens.numbered.surfaces[t.surface]
                )
                fringe = tl._figure_of(t, semi)
                sag = rt.FiguredShape.added(fringe, x, y).reshape(shape)
                push = np.einsum("c,cnr->nr", s.rotation[:, 2], kick[m, :3])
                yield k, m, sag * push, sag[0]


def _sag_by_curvature(c: float, conic: float, r2: np.ndarray) -> np.ndarray:
    """The derivative of a conic's sag at the squared height r2 by its
    curvature: from c r^2 - 2 z + (1 + k) c z^2 = 0."""
    root = np.sqrt(np.maximum(1.0 - (1.0 + conic) * c * c * r2, 1e-12))
    z = c * r2 / (1.0 + root)
    return (r2 + (1.0 + conic) * z * z) / (2.0 * root)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """np.cross of rows, faster."""
    return np.stack(
        [
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ],
        axis=1,
    )


def _turned(turning: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(turns, points, 3): each of ``turning`` x each of ``points``."""
    out = np.zeros((len(turning), len(points), 3))
    for k in np.flatnonzero(turning.any(axis=1)):
        out[k] = np.cross(turning[k], points)
    return out


def _directions(seq: rt.Sequence, b: rt.RayBundle) -> list[np.ndarray]:
    """The rays' unit directions before each surface, and in image space."""
    M = len(seq.surfaces)
    opl = np.concatenate([np.zeros((len(b.opl), 1)), b.surface_opl], axis=1)
    out, short = [], []
    for m in range(M):
        way = b.points[:, m + 1] - b.points[:, m]
        length = np.sqrt(np.einsum("ij,ij->i", way, way))
        length = np.where(opl[:, m + 1] < opl[:, m], -length, length)
        short.append(np.abs(length) < 1e-7)
        out.append(way / np.where(short[-1], 1.0, length)[:, None])
    out.append(b.directions)
    # where two surfaces touch or cross, two points give no direction
    for m in range(M):
        if not short[m].any():
            continue
        if m == 0:
            raise Unsupported("Rays start on the first surface")
        rows = np.flatnonzero(short[m])
        out[m][rows] = _behind(seq.surfaces[m - 1], out[m - 1][rows], b.points[rows, m])
    return out


def _behind(s: rt.Surface, d: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The directions of rays behind a surface they meet at ``points``."""
    if s.kind in ("stop", "dummy"):
        return d
    if s.kind == "ideal" or s.phase is not None:
        raise Unsupported("An ideal lens or a grating touches a surface")
    normal = rt._normals(s.shape, (points - s.origin) @ s.rotation) @ s.rotation.T
    into = np.einsum("ij,ij->i", d, normal)
    if s.kind == "reflect":
        return d - 2.0 * into[:, None] * normal
    ratio = s.n_before / s.n_after
    after = np.sqrt(1.0 - ratio * ratio * (1.0 - into * into))
    after = np.where(into < 0, -after, after)
    return ratio * d + (after - ratio * into)[:, None] * normal


def _reference(seq, fo, at, D) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    For rays at the image plane, the chief one first, to the reference sphere
    of :func:`~optics.raytrace.opd` about the chief ray's image point: how far
    they go, the normal of the sphere where they end, how much further they go
    when the chief ray does, and how far that goes. Where the image is at
    infinity the reference is the plane across the chief ray, infinitely far,
    and third come the points in it relative to that ray, which turns it (over
    the cosine to it).
    """
    Q, chief = at[0], D[0]
    ql, dl = rt._to_local(
        seq.image_origin, seq.image_rotation, Q[None, :], chief[None, :]
    )
    offset = at - Q
    if math.isfinite(fo.exit_pupil_z) and math.isfinite(fo.image_z):
        back = ((fo.exit_pupil_z - seq.image_z) - ql[0, 2]) / dl[0, 2]
        b = np.einsum("rx,rx->r", offset, D)
        root = np.sqrt(b * b - np.einsum("rx,rx->r", offset, offset) + back * back)
        s = -b - root if back < 0 else -b + root
        return s, (offset + s[:, None] * D) / back, abs(back) / root, float(back)
    s = -(offset @ chief) / (D @ chief)
    ends = offset + s[:, None] * D
    across = np.broadcast_to(chief, D.shape)
    return s, across, ends / (D @ chief)[:, None], math.inf


@dataclass
class Waves:
    """Changes of the wavefronts of one position."""

    waves: np.ndarray  # (..., wavelengths, fields, coefficients), waves
    chiefs: np.ndarray  # (..., wavelengths, fields, 2): chief image point, m
    landings: Optional[np.ndarray]  # (..., wavelengths, fields, coefficients, 2)

    def each(self, change: Callable[[np.ndarray], np.ndarray]) -> "Waves":
        """With all arrays changed."""
        X = self.landings
        return Waves(
            change(self.waves), change(self.chiefs), None if X is None else change(X)
        )

    @staticmethod
    def together(some: Sequence["Waves"]) -> "Waves":
        """Those of all, along the first axis."""
        X = [one.landings for one in some if one.landings is not None]
        return Waves(
            np.concatenate([one.waves for one in some]),
            np.concatenate([one.chiefs for one in some]),
            np.concatenate(X) if X else None,
        )


def _amounts(forms: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(builds, forms): half of x'Fx for each row x and form F."""
    out = np.zeros((len(x), len(forms)))
    for r, form in enumerate(forms):
        out[:, r] = 0.5 * np.einsum("nk,nk->n", x @ form, x)
    return out


@dataclass
class PairTerms:
    """
    The cross terms of the wavefronts of one position, as sums of a few
    wavefronts: that of a build with the errors d gets q_r(d) times the r-th
    of ``pairs``, where q_r is a quadratic form without squares.
    """

    limits: np.ndarray
    #: (r, K, K), symmetric with a zero diagonal, for errors in units of their
    #: limits
    forms: np.ndarray
    pairs: Waves  # (r, ...)
    #: (K, n, ...): what an error at its limit adds to the derivative by a
    #: compensator
    focus: Waves
    bend: Waves  # (n, n, ...): the second derivatives by the compensators
    #: numbers of the errors that no cross terms are known of
    without: list[int]

    def amounts(self, D: np.ndarray) -> np.ndarray:
        """(builds, r): the q_r of rows of errors."""
        return _amounts(self.forms, D / self.limits)

    def moves(self, D: np.ndarray, away: np.ndarray, single: np.ndarray) -> np.ndarray:
        """
        How much of each of :meth:`changes` builds have, in rows: with errors
        ``D`` and the compensators ``away`` (builds, n) from where the terms
        are taken about, but less what the lenses with one error alone have,
        whose compensators are ``single`` (builds, errors, n) away.
        """
        x, n = D / self.limits, away.shape[1]
        out = [self.amounts(D)]
        out += [x * (away[:, None, c] - single[:, :, c]) for c in range(n)]
        for b in range(n):
            of_singles = np.einsum("nk,nkc->nc", single[:, :, b], single)
            out.append(0.5 * (away[:, b : b + 1] * away - of_singles))
        return np.concatenate(out, axis=1)

    def changes(self) -> Waves:
        """The wavefronts of ``pairs``, those of ``focus`` for one compensator
        after the other, and those of ``bend``, in rows."""

        def by_compensator(a: np.ndarray) -> np.ndarray:
            return np.swapaxes(a, 0, 1).reshape(-1, *a.shape[2:])

        return Waves.together(
            [
                self.pairs,
                self.focus.each(by_compensator),
                self.bend.each(by_compensator),
            ]
        )

    def at_field(self, probe: "tl._Probe", k: int) -> WaveChanges:
        """:meth:`changes` of the field k."""
        cx, cy, ax, ay = vignetted_pupil(probe.pupils[k])
        rows = self.changes().each(lambda a: a[:, :, k])
        count = rows.waves.shape[-1]
        return WaveChanges(
            [wl for wl, _ in probe.wavelengths],
            lambda px, py: polynomials((px - cx) / ax, (py - cy) / ay, count),
            rows.waves,
            rows.chiefs,
            rows.landings,
        )


def _of_error(positions: list["_Slopes"], item: tuple[int, int]) -> Optional[tuple]:
    """For error or compensator j at position p: half the difference of all
    derivatives at its two limits, and its own derivative averaged between
    them; None where the rays do not give them."""
    p, j = item
    by = positions[p]
    limit = by.changes[j].tolerance.limit
    try:
        up, down = (by.of(_Lens(by, j, v)) for v in (limit, -limit))
    except (Unsupported, ValueError, np.linalg.LinAlgError):
        return None
    half = [None if a is None else (a - b) / 2 for a, b in zip(up, down)]
    return half, (up[0][j] + down[0][j]) / 6.0


def pair_terms(
    runs: Sequence["tl._Run"],
    starts: Sequence[np.ndarray],
    traced: Sequence[np.ndarray],
    landings: bool = False,
    workers: Optional[int] = 1,
) -> list[Optional[PairTerms]]:
    """
    The cross terms of the errors at each position (a run each) about the
    compensators' ``starts``, or None where the lens does not give any.
    ``traced`` are the derivatives of :func:`~optics.tolerancing.residuals` by
    each error, in rows, from its limits; with ``landings`` the rays' image
    points get cross terms too. ``workers`` as for
    :func:`~optics.tolerancing.analyze`.
    """
    K = len(runs[0].tolerances)
    if K < 1:
        return [None] * len(runs)
    positions: list[Any] = []
    alone: list[Any] = []
    for run, start in zip(runs, starts):
        try:
            positions.append(_Slopes(run, start, landings))
            alone.append(positions[-1].choose_order())
        except (Unsupported, ValueError, np.linalg.LinAlgError):
            positions[len(alone) :] = [None]
            alone.append(None)
    each = K + len(runs[0].compensators)
    items = [(p, j) for p, by in enumerate(positions) if by for j in range(each)]
    found = tl._for_each(_of_error, positions, items, workers)
    out: list[Optional[PairTerms]] = []
    for p, by in enumerate(positions):
        half = [next(found) for _ in range(each)] if by else []
        known = np.array([h is not None for h in half[:K]])
        if not known.any() or any(h is None for h in half[K:]):
            out.append(None)
            continue
        limits = np.array([t.limit for t in runs[p].tolerances])
        # over the range of an error its derivative varies: by Simpson's rule
        slopes = alone[p][:K] * (2.0 / 3.0)
        for j, h in enumerate(half[:K]):
            if h is not None:
                slopes[j] += h[1]
        known &= _agree(residual_rows(runs[p].probe, slopes), traced[p], limits)
        nothing = Waves(*half[known.argmax()][0]).each(np.zeros_like)
        by_error = [
            Waves(*h[0]) if j >= K or known[j] else nothing for j, h in enumerate(half)
        ]
        steps = np.array([c.tolerance.limit for c in by.changes[K:]])
        out.append(_summed(by_error, limits, known, steps))
    return out


def _summed(
    half: list[Waves], limits: np.ndarray, known: np.ndarray, steps: np.ndarray
) -> PairTerms:
    """The terms from half the difference of all derivatives between the
    limits of each error, and the ``steps`` of each compensator."""
    K = len(limits)
    all_of = Waves.together([h.each(lambda a: a[None]) for h in half])

    def of_pairs(a: np.ndarray) -> np.ndarray:
        """(pairs, ...), where each error is at its limit."""
        a = a[:K, :K] * limits.reshape(1, K, *[1] * (a.ndim - 2))
        a[:, ~known] = 0.0
        return (0.5 * (a + np.swapaxes(a, 0, 1)))[j, k]

    j, k = np.triu_indices(K, 1)
    pairs = all_of.each(of_pairs)
    rows = np.zeros((len(j), 0))
    for a in (pairs.waves, pairs.chiefs, pairs.landings):
        if a is not None:
            size = math.sqrt(np.einsum("i,i->", a.ravel(), a.ravel())) or 1.0
            part = a.reshape(len(j), math.prod(a.shape[1:])) / size
            rows = np.concatenate([rows, part], axis=1)
    # the few changes that those of all pairs are sums of
    values, V = np.linalg.eigh(rows.T @ rows)
    values = np.maximum(values[::-1], 0.0)
    whole = values.sum()
    r = int(np.argmax(whole - np.cumsum(values) <= _LOST * whole)) + 1 if whole else 0
    share = rows @ V[:, ::-1][:, :r]
    forms = np.zeros((r, K, K))
    forms[:, j, k] = forms[:, k, j] = share.T
    inverse = share / values[:r]

    def along(a: np.ndarray) -> np.ndarray:
        """These changes themselves, by least squares over the pairs."""
        flat = a.reshape(len(j), math.prod(a.shape[1:]))
        return (inverse.T @ flat).reshape(r, *a.shape[1:])

    def bend(a: np.ndarray) -> np.ndarray:
        a = a[K:, K:] / steps.reshape(-1, *[1] * (a.ndim - 1))
        return 0.5 * (a + np.swapaxes(a, 0, 1))

    return PairTerms(
        limits,
        forms,
        pairs.each(along),
        all_of.each(lambda a: a[:K, K:]),
        all_of.each(bend),
        np.flatnonzero(~known).tolist(),
    )


def _agree(formula: np.ndarray, traced: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Which errors have the traced slope by the formula too, as far as they
    do anything."""

    def size(a) -> np.ndarray:
        return np.sqrt(np.einsum("ki,ki->k", a, a)) * limits

    whole = size(traced)
    return size(formula - traced) <= _MISFIT * whole + _NOTHING * whole.max(initial=0.0)


def residual_rows(probe: "tl._Probe", waves: np.ndarray) -> np.ndarray:
    """Rows of :func:`~optics.tolerancing.residuals` from coefficients
    (rows, wavelengths, fields, coefficients) of the wavefronts."""
    blocks = []
    fields = probe.fields
    for i, (_, ww) in enumerate(probe.wavelengths):
        for f, (_, _, wf, px, py, w) in enumerate(fields):
            cx, cy, ax, ay = vignetted_pupil(probe.pupils[f])
            at = polynomials((px - cx) / ax, (py - cy) / ay, waves.shape[-1])
            sw = np.sqrt(w)[:, None]
            plane = np.stack([np.ones_like(px), px, py], axis=1) * sw
            at = at * sw
            at = at - plane @ np.linalg.lstsq(plane, at, rcond=None)[0]
            blocks.append(math.sqrt(wf * ww) * (waves[:, i, f] @ at.T))
    return np.concatenate(blocks, axis=1)


# =============================================================================
# Of a value that is no matter of the wavefront
# =============================================================================

#: Random builds that show whether the cross terms of a value matter.
_TRIED = 8
#: They do when they are more than this share of the value's spread: less adds
#: a thousandth to the spread, being independent of the rest.
_MATTER = 0.05
#: Share of the spread that pairs which are not traced may have together.
_LEFT_OUT = 0.02
#: Random builds in which each error in turn changes its sign.
_FLIPPED = 4


@dataclass
class ValueTerms:
    """The cross terms of a few values: ``forms`` (values, K, K) as those of
    :class:`PairTerms`."""

    limits: np.ndarray
    forms: np.ndarray

    def moves(self, D: np.ndarray, away: np.ndarray, single: np.ndarray) -> np.ndarray:
        """(builds, values): what pairs of errors add to each."""
        return _amounts(self.forms, D / self.limits)


def value_terms(
    missing: Callable[[np.ndarray], np.ndarray],
    limits: np.ndarray,
    drawn: np.ndarray,
    spread: np.ndarray,
    floor: np.ndarray,
) -> tuple[Optional[ValueTerms], bool]:
    """
    The cross terms of values that have to be traced, for the pairs that
    matter. ``missing(D)`` (builds, values) is what a model without them lacks
    in builds with the errors D: the mean over these and the opposite errors,
    in which nothing but products of two and four of them is left. ``drawn``
    are some random builds, ``spread`` the standard deviations of the values by
    that model; a value that spreads less than ``floor`` is a constant. Returns
    the terms, None without any, and whether the model is then complete.

    First ``drawn`` tell whether what is missing matters. Then each error in
    turn changes its sign in a few builds: the change is twice what it has in
    all its products, whose mean square is what all its pairs have. The errors
    with the least of it, together no more than :data:`_LEFT_OUT` of the
    spread, are left out, and all pairs of the others are traced. They are
    kept when they explain most of what ``drawn`` lack.
    """
    K = len(limits)
    lacks = missing(drawn)
    size = np.sqrt(spread**2 + np.mean(lacks**2, axis=0))
    size[size <= floor] = np.inf
    lacks /= size

    def most(share: np.ndarray) -> float:
        return float(np.sqrt(np.mean(share**2, axis=0)).max())

    if most(lacks) <= _MATTER:
        return None, True
    signs = np.random.default_rng(1).choice([-1.0, 1.0], (_FLIPPED, K))
    flips = np.repeat(signs[:, None], K + 1, axis=1)
    flips[:, range(K), range(K)] = -signs
    # with the mean square of errors spread evenly within the limits
    builds = flips.reshape(-1, K) * limits / math.sqrt(3.0)
    e = missing(builds).reshape(_FLIPPED, K + 1, -1) / size
    has = np.mean(((e[:, K:] - e[:, :K]) / 2.0) ** 2, axis=0).max(axis=1)
    order = np.argsort(has)
    used = np.sort(order[np.cumsum(has[order]) > _LEFT_OUT**2])
    forms = np.zeros((len(spread), K, K))
    pairs = [(j, k) for j in used for k in used if j < k]
    if pairs:
        j, k = np.array(pairs).T
        rows = np.zeros((len(pairs), K))
        rows[np.arange(len(pairs)), j] = limits[j]
        rows[np.arange(len(pairs)), k] = limits[k]
        forms[:, j, k] = forms[:, k, j] = missing(rows).T
    terms = ValueTerms(limits, forms)
    left = lacks - _amounts(forms, drawn / limits) / size
    if most(left) > 0.5 * most(lacks):
        return None, False
    return terms, True
