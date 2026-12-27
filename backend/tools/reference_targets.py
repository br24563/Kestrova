"""
Compute what the merit targets measure with Optiland (ROADMAP.md, B2): rays
at every surface, Zernike terms and the polychromatic MTF.

Runs in the reference programs' environment (tools/reference_programs.py
says how to make it), after python -m tools.reference_inputs:

    .venv-references/Scripts/python tools/reference_targets.py [lens ids]

It reads the lenses as tools/reference_wavefront.py does (see there how the
two programs' definitions are matched) and writes to
tests/references/targets/<id>.json what Optiland (MIT) computes, with rays
it aims at the real stop itself:

- rays: at every surface and at the image, one row per ray of x, y, z (mm,
  from the surface's vertex), the direction cosines after the surface, and
  the angles (rad) between the ray before and after it and the normal
  Optiland gives there;
- zernike: the coefficients Z1 to Z37 (waves) of Optiland's Noll polynomials
  fitted to its wavefront on Kestrova's reference sphere, weighted by pupil
  area at Gauss points (Optiland's own fit has no weights, and on an
  equal-area grid of 24 rings it is still 0.02 waves off where the wavefront
  is 200 waves);
- otf: the complex OTF of each wavelength about one image point, the chief
  ray's at the primary wavelength, tangential and sagittal. It is the
  integral over the overlap of the two shifted pupils (Hopkins) of the phase
  between two rays Optiland traces, by Gauss quadrature: no FFT, and no fit
  or interpolation of the wavefront. As in Kestrova, a spatial frequency nu
  shifts the pupil by lambda nu in direction cosine, measured across the
  whole pupil. The polychromatic MTF is the modulus of the weighted sum.

A "case" of rays or Zernike terms is [field, wavelength], the wavelength an
entry of the design's or null for the primary one.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# run as a script, so tools/ is on the path
from compact_json import dumps, input_digest
from reference_wavefront import (
    INPUTS,
    exit_pupil_distance,
    load,
    number,
    on_reference_sphere,
    set_aiming,
    trace,
)

OUT = Path(__file__).resolve().parents[1] / "tests" / "references" / "targets"

RAY_POINTS = [(0.0, 0.0), (0.0, 0.7), (0.0, -0.7), (0.5, 0.5)]
TERMS = 37
RINGS, SPOKES = 20, 48
#: Points per axis of the quadrature: the first that changes no value by more
#: than GAUSS_TOL from the one before.
GAUSS = [16, 24, 36, 54, 80, 120, 180, 270]
GAUSS_TOL = 1e-4
#: Frequencies of the MTF, as fractions of the primary wavelength's cutoff.
MTF_FRACTIONS = [0.02, 0.1]


def aimed(lens, hy, px, py, w, hx=0.0):
    """The rays of `trace` with the chief ray first, by Optiland's robust aimer,
    and by its iterative one those the first cannot aim."""
    px, py = np.append(0.0, px), np.append(0.0, py)
    set_aiming(lens, "robust")
    rays = trace(lens, hy, px, py, w, hx)
    lost = ~np.isfinite(rays[0])
    if lost.any():
        set_aiming(lens, "iterative")
        rays[:, lost] = trace(lens, hy, px[lost], py[lost], w, hx)
    if not np.all(np.isfinite(rays[:, 0])):
        raise ValueError("the chief ray cannot be aimed")
    return rays


def at_surfaces(lens, hy, w) -> list:
    """rows[ray][surface] for RAY_POINTS; None for a ray it cannot trace."""
    out = []
    for px, py in RAY_POINTS:
        for mode in ("robust", "iterative"):
            set_aiming(lens, mode)
            if np.all(np.isfinite(trace(lens, hy, np.array([px]), np.array([py]), w))):
                break
        else:
            out.append(None)
            continue
        lens.trace_generic(0.0, hy, np.array([px]), np.array([py]), w)
        g = lens.surfaces
        P = np.stack([np.array(v)[:, 0] for v in (g.x, g.y, g.z)], axis=1)
        D = np.stack([np.array(v)[:, 0] for v in (g.L, g.M, g.N)], axis=1)
        rows = []
        for i in range(1, len(P)):
            geometry = lens.surfaces[i].geometry
            p = P[i] - [0.0, 0.0, float(np.ravel(geometry.cs.z)[0])]
            at = SimpleNamespace(**{k: np.array([v]) for k, v in zip("xyz", p)})
            n = np.array([float(np.ravel(v)[0]) for v in geometry.surface_normal(at)])
            angles = [
                math.atan2(np.linalg.norm(np.cross(d, n)), abs(d @ n))
                for d in (D[i - 1], D[i])
            ]
            rows.append([number(v) for v in (*p, *D[i], *angles)])
        out.append(rows)
    return out


def overlap_integral(n, wavefront, aim, name, nu, w, about, skew=False):
    """The OTF at ``nu`` (cycles/mm) of wavelength ``w`` as [real, imaginary],
    about the image point ``about``: Hopkins' integral with n x n points.
    ``wavefront(px, py, w)`` and ``aim(px, py, w)`` give (W in waves, rays)
    and rays of one field. ``skew``: the lens is not symmetric about the plane
    of the field, so a pupil point's two coordinates each move the ray's
    direction both ways."""
    node, weight = np.polynomial.legendre.leggauss(n)
    u = np.array((0.0, 1.0) if name == "tangential" else (1.0, 0.0))
    v, axis = u[::-1], int(u[1])
    edge = aim([u[0], -u[0]], [u[1], -u[1]], w)
    span = (edge[3 + axis, 1] - edge[3 + axis, 2]) / 2
    if not np.isfinite(span):
        raise ValueError("the pupil's edge rays cannot be traced")
    # half the pupil shift; converging rays run against it
    half = w * 1e-3 * nu / span / 2
    if skew:
        edge = aim([1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0], w)[3:5]
        turns = np.stack([edge[:, 1] - edge[:, 2], edge[:, 3] - edge[:, 4]], axis=1)
        shift = np.linalg.solve(turns, u) * w * 1e-3 * nu
        half = math.copysign(np.hypot(*shift), half)
        u = shift / half
        v = np.array([-u[1], u[0]])
    c = abs(half)
    if c >= 1:
        return [0.0, 0.0]
    # across the shift by the sine of an angle, along it by chords
    top = math.asin(math.sqrt(1 - c * c))
    across, chord = np.sin(top * node), np.cos(top * node) - c
    t = np.outer(chord, node)
    s = np.repeat(across[:, None], n, axis=1)
    area = np.outer(weight * top * np.cos(top * node) * chord, weight)
    p = [
        ((t + e)[..., None] * u + s[..., None] * v).reshape(-1, 2).T
        for e in (half, -half)
    ]
    (W1, rays), (W2, _) = (wavefront(*q, w) for q in p)
    phase = (W1 - W2).reshape(t.shape)
    if not np.all(np.isfinite(phase)):
        raise ValueError("rays of the pupil cannot be traced")
    value = np.sum(area * np.exp(2j * np.pi * phase)) / np.pi
    # W is about this colour's own chief ray. An image moved by e adds
    # (direction cosine) x e to W = path(chief) - path(ray), so nu e
    # waves between two rays lambda nu apart: the sign is the phase's.
    value *= np.exp(2j * np.pi * nu * (rays[axis, 0] - about[axis]))
    return [float(value.real), float(value.imag)]


def results(lens_id: str, design: dict) -> dict:
    from optiland.zernike import ZernikeNoll

    lens = load(lens_id, design)
    infinite = bool(lens.object_surface.is_infinite)
    ys = [f.y for f in lens.fields.fields]
    y_max = max(abs(y) for y in ys)
    heights = [y / y_max if y_max else 0.0 for y in ys]
    waves = design["wavelengths_um"]
    image_z = float(np.ravel(lens.image_surface.geometry.cs.z)[0])
    last = len(ys) - 1

    def wavefront(k, px, py, w):
        """(W in waves, rays with the chief ray first)."""
        rays = aimed(lens, heights[k], px, py, w)
        n_image = abs(float(np.ravel(lens.image_surface.material_pre.n(w))[0]))
        n_object = float(np.ravel(lens.object_surface.material_post.n(w))[0])
        pupil_z = image_z + exit_pupil_distance(lens, w)
        W = on_reference_sphere(rays, pupil_z, n_image, infinite, n_object)
        return W / (w * 1e-3), rays

    def um(j):
        return design["primary_um"] if j is None else waves[j]

    def attempt(call):
        try:
            return call()
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}".strip()[:200]}

    # -- Zernike terms
    node, weight = np.polynomial.legendre.leggauss(RINGS)
    r = np.repeat(np.sqrt((node + 1) / 2), SPOKES)
    root = np.sqrt(np.repeat(weight, SPOKES))
    a = np.tile(2 * np.pi * (np.arange(SPOKES) + 0.5) / SPOKES, RINGS)
    terms = np.stack([np.array(z) for z in ZernikeNoll([1.0] * TERMS).terms(r, a)], 1)

    def zernike(k, j):
        W, _ = wavefront(k, r * np.cos(a), r * np.sin(a), um(j))
        if not np.all(np.isfinite(W)):
            raise ValueError(f"{int(np.sum(~np.isfinite(W)))} rays cannot be traced")
        fit = np.linalg.lstsq(terms * root[:, None], W * root, rcond=None)[0]
        return [number(c) for c in fit]

    # -- OTF
    primary = um(None)
    na = float(np.hypot(*aimed(lens, 0.0, [0.0], [1.0], primary)[3:5, 1]))
    cutoff = 2.0 * na / (primary * 1e-3)
    frequencies = [float(f"{f * cutoff:.3g}") for f in MTF_FRACTIONS]

    def otf(k):
        """Per direction and frequency, the OTF of each wavelength; None where
        the integral has not converged (many waves across the pupil)."""
        about = aimed(lens, heights[k], [], [], primary)[0:2, 0]
        return {
            name: [converged(k, name, nu, about) for nu in frequencies]
            for name in ("tangential", "sagittal")
        }

    def converged(k, name, nu, about):
        before = None
        for n in GAUSS:
            now = np.array([integral(n, k, name, nu, w, about) for w in waves])
            if before is not None and np.max(np.abs(now - before)) < GAUSS_TOL:
                return now.tolist()
            before = now
        return None

    def integral(n, k, name, nu, w, about):
        def at(px, py, w):
            return wavefront(k, px, py, w)

        def aim(px, py, w):
            return aimed(lens, heights[k], px, py, w)

        return overlap_integral(n, at, aim, name, nu, w, about)

    cases = [[last, None], [0, 0]]
    return {
        "ray_cases": cases,
        "rays": [
            attempt(lambda: at_surfaces(lens, heights[k], um(j))) for k, j in cases
        ],
        "zernike_cases": [[0, None], [last, None], [last, 0]],
        "zernike": [
            attempt(lambda: zernike(k, j))
            for k, j in ((0, None), (last, None), (last, 0))
        ],
        "frequencies": frequencies,
        "otf_fields": [0, last],
        "otf": [attempt(lambda: otf(k)) for k in (0, last)],
    }


def main() -> None:
    warnings.simplefilter("ignore")
    designs = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for lens_id in sys.argv[1:] or designs:
        data = {
            "lens": lens_id,
            "program": "optiland",
            "version": version("optiland"),
            "input_sha256": input_digest(
                (INPUTS / "design" / f"{lens_id}.zmx").read_text(encoding="utf-8"),
                designs[lens_id],
            ),
            "ray_points": RAY_POINTS,
            **results(lens_id, designs[lens_id]),
        }
        (OUT / f"{lens_id}.json").write_text(
            dumps(data, 1) + "\n", encoding="utf-8", newline="\n"
        )
        errors = [
            v["error"]
            for name in ("rays", "zernike", "otf")
            for v in data[name]
            if isinstance(v, dict) and "error" in v
        ]
        print(lens_id, errors or "ok", flush=True)


if __name__ == "__main__":
    main()
