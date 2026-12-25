"""
Compute footprints, line spread functions and distortion grids with Optiland
(COMPETITIVE_GAP_PLAN.md, step 2b).

Runs in the reference programs' environment (tools/reference_programs.py
says how to make it), after python -m tools.reference_inputs:

    .venv-references/Scripts/python tools/reference_plots.py [lens ids]

For every corpus lens and reference sample it writes to
tests/references/plots/<id>.json what Optiland (MIT) computes at the
reference wavelength, reading the lens as tools/reference_wavefront.py does
(Kestrova's indices; every ray aimed at the real stop by Optiland's aimer;
the stop's radius the paraxial one):

- footprint: from its FootprintDiagram class, where each pupil point's ray
  meets every surface and the image, in the surface's coordinates (mm), per
  field. A second run gives one surface, "clipped"'s, a circular aperture of
  0.9 times the farthest ray's height there, and records which rays it stops;
- grid: from its RotationalDistortionModel (what GridDistortion draws), the
  real and ideal image points and the distortion in percent at the field
  points of Kestrova's 5 x 5 grid. The image surface is a plane at
  Optiland's own paraxial focus, where Kestrova measures distortion;
  Optiland takes the plate scale from a real ray next to the axis. Where the
  corners are beyond what it traces, the points on the two axes only;
- lsf: the line_spread_function of its FFTPSF, tangential (y) and sagittal
  (x), about the chief ray, on a PSF_RAYS x PSF_RAYS pupil padded to
  PSF_GRID, at about SAMPLES of its own positions (um), as a fraction of all
  the light per mm. The wavefront is on Kestrova's reference sphere, as for
  the MTF of reference_wavefront.py. Only where it is sampled finely enough,
  under half a wave between neighbours.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from importlib.metadata import version

import numpy as np

# run as a script, so tools/ is on the path
from compact_json import dumps, input_digest
from reference_wavefront import (
    INPUTS,
    PUPIL_POINTS,
    ROOT,
    exit_pupil_distance,
    kestrovas_sphere,
    load,
    number,
    set_aiming,
)
from reference_wavefront import trace as trace_rays

OUT = ROOT / "plots"
PSF_RAYS = 256
PSF_GRID = 1024
SAMPLES = 41
#: Lines of the distortion grid, as fractions of the full field.
GRID = [k / 2 / math.sqrt(2) for k in (-2, -1, 0, 1, 2)]


def points_of(px, py):
    from optiland.distribution import BaseDistribution

    class Points(BaseDistribution):
        def generate_points(self, num_points=None):
            self.x, self.y = np.array(px), np.array(py)

    points = Points()
    points.generate_points()
    return points


def both_aimers(lens, work):
    """``work()`` with the first of Optiland's aimers that manages it."""
    for mode in ("iterative", "robust"):
        set_aiming(lens, mode)
        try:
            return work()
        except Exception as e:
            error = f"{type(e).__name__}: {e}".strip()[:200]
    return {"error": error}


def footprints(lens, fields) -> dict:
    from optiland.analysis import FootprintDiagram
    from optiland.physical_apertures import RadialAperture

    points = points_of(*np.array(PUPIL_POINTS).T)
    primary = [lens.primary_wavelength]
    last = len(lens.surfaces) - 1

    def trace(surface, field):
        d = FootprintDiagram(lens, surface, [(0.0, field)], primary, 0, points)
        return d.data[0][0]

    def positions(field):
        out = []
        for k in range(1, last + 1):
            p = trace(k, field)
            out.append([[number(x), number(y)] for x, y in zip(p.x, p.y)])
        return out

    rows = [both_aimers(lens, lambda f=f: positions(f)) for f in fields]
    whole = [r for r in rows if not isinstance(r, dict)]
    clipped = None
    if whole:
        k = 1 if lens.surfaces.stop_index != 1 else 2
        heights = [
            math.hypot(*p) for r in whole for p in r[k - 1] if None not in p
        ]
        if k < last and heights:
            radius = 0.9 * max(heights)
            lens.surfaces[k].aperture = RadialAperture(r_max=radius)
            stopped = [
                both_aimers(lens, lambda f=f: [bool(c) for c in trace(k, f).clipped])
                for f in fields
            ]
            lens.surfaces[k].aperture = None
            clipped = {"surface": k - 1, "semi_diameter": radius, "rays": stopped}
    return {"fields": rows, "clipped": clipped}


def grids(lens) -> dict:
    from optiland.analysis.distortion_strategies.model import RotationalDistortionModel

    infinite = bool(lens.object_surface.is_infinite)
    image, before = lens.image_surface, lens.surfaces[len(lens.surfaces) - 2]
    old = image.geometry.cs.z
    y, u = lens.paraxial.trace_generic(
        *((1e-3, 0.0) if infinite else (0.0, 1e-3)),
        lens.surfaces[1].geometry.cs.z if infinite else lens.object_surface.geometry.cs.z,
        lens.primary_wavelength,
    )
    y, u = np.ravel(y), np.ravel(u)
    # from the last surface: heights at the image surface do not depend on z
    image.geometry.cs.z = before.geometry.cs.z - y[-2] / u[-2]
    full = max(abs(f.y) for f in lens.fields.fields)
    gx, gy = (g.ravel() for g in np.meshgrid(GRID, GRID))
    out = {}
    for kind in ("f-tan", "f-theta") if infinite else ("f-tan",):
        if infinite:
            top = math.radians(full)
            if kind == "f-tan":  # equal steps of the tangent
                hx, hy = (np.arctan(g * math.tan(top)) / top for g in (gx, gy))
            else:  # equal steps of the angle, along the radius
                r = np.hypot(gx, gy)
                s = np.tan(top * r) / np.where(r > 0, r, 1)
                hx, hy = (np.arctan(g * s) / top for g in (gx, gy))
        else:
            hx, hy = gx, gy

        def work(points, kind=kind, hx=hx, hy=hy):
            model = RotationalDistortionModel(distortion_type=kind)
            r = model.compute(lens, hx[points], hy[points], lens.primary_wavelength)
            origin = [float(v) for v in model._origin]
            nothing = [None, None]
            real, ideal, percent = [nothing] * 25, [nothing] * 25, [None] * 25
            for i, x, y, x0, y0, p in zip(
                points, r.x_real, r.y_real, r.x_ideal, r.y_ideal, model.percent(r)
            ):
                real[i] = [number(x + origin[0]), number(y + origin[1])]
                ideal[i], percent[i] = [number(x0), number(y0)], number(p)
            return {"real": real, "ideal": ideal, "percent": percent}

        out[kind] = both_aimers(lens, lambda: work(np.arange(25)))
        if "WIDE_ANGLE_FIELD" in out[kind].get("error", ""):
            # it takes no x and y angles that together reach 90 degrees
            axes = np.flatnonzero((gx == 0) | (gy == 0))
            out[kind] = both_aimers(lens, lambda: work(axes))
            out[kind]["axes_only"] = True
    image.geometry.cs.z = old
    return out


def line_spreads(lens, fields) -> list:
    from optiland.psf import FFTPSF

    wavelength = lens.primary_wavelength
    image_z = float(np.ravel(lens.image_surface.geometry.cs.z)[0])
    pupil_z = image_z + exit_pupil_distance(lens, wavelength)

    def work(field):
        zero = np.zeros(1)
        chief = trace_rays(lens, field, zero, zero, wavelength)[:, 0]
        if not np.all(np.isfinite(chief)):
            raise ValueError("the chief ray cannot be aimed")
        with kestrovas_sphere(lens, chief, pupil_z):
            psf = FFTPSF(
                lens,
                (0.0, field),
                wavelength,
                num_rays=PSF_RAYS,
                grid_size=PSF_GRID,
            )
        pupil = psf.pupils[0]
        steps = []
        for near, far in ((pupil[:-1], pupil[1:]), (pupil[:, :-1], pupil[:, 1:])):
            both = (near != 0) & (far != 0)
            turned = np.angle(far[both] * np.conj(near[both]))
            steps.append(np.abs(turned).max() / (2 * math.pi))
        # near half a wave the phase is about to wrap round
        if not max(steps) < 0.4:
            return {"error": "the wavefront is too steep for the sampling"}
        out = {}
        for name, axis in (("tangential", "y"), ("sagittal", "x")):
            s, y = (np.asarray(v, dtype=float) for v in psf.line_spread_function(axis))
            y = y / (y.sum() * (s[1] - s[0]) * 1e-3)
            # the part that holds the light, about the chief ray
            inside = np.abs(s) <= np.abs(s[y > 0.01 * y.max()]).max()
            step = max(1, inside.sum() // SAMPLES)
            middle = len(s) // 2
            keep = [i for i in range(middle % step, len(s), step) if inside[i]]
            out[name] = [[float(s[i]), float(y[i])] for i in keep]
        return out

    return [both_aimers(lens, lambda f=f: work(f)) for f in fields]


def results(lens_id: str, design: dict) -> dict:
    lens = load(lens_id, design)
    fields = [f.y for f in lens.fields.fields]
    y_max = max(abs(y) for y in fields)
    fields = [y / y_max if y_max else 0.0 for y in fields]
    return {
        "footprint": footprints(lens, fields),
        "grid": grids(lens) if y_max else {},
        "lsf": line_spreads(lens, fields),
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
            "pupil_points": PUPIL_POINTS,
            "psf_rays": PSF_RAYS,
            "psf_grid": PSF_GRID,
        }
        try:
            data.update(results(lens_id, designs[lens_id]))
            status = "ok"
        except Exception as e:
            data["error"] = status = f"{type(e).__name__}: {e}".strip()
        (OUT / f"{lens_id}.json").write_text(
            dumps(data, 1) + "\n", encoding="utf-8", newline="\n"
        )
        print(lens_id, status, flush=True)


if __name__ == "__main__":
    main()
