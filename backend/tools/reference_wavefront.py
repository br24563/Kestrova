"""
Compute wavefronts, MTF and colour with Optiland (ROADMAP.md, Phase A,
Finishing Phase A, steps 6 and 8).

Runs in the reference programs' environment (tools/reference_programs.py
says how to make it), after python -m tools.reference_inputs:

    .venv-references/Scripts/python tools/reference_wavefront.py [lens ids]

For every corpus lens and reference sample, at every wavelength the design
uses, it writes to tests/references/wavefront/<id>.json what Optiland (MIT)
computes. Optiland reads the lens from inputs/design/<id>.zmx, takes
each medium's index at each wavelength from design.json (the two programs
model dispersion differently, and this compares the optics, not the glass
catalogs), aims every ray at the real stop with its own aimer and traces it
with its own tracer. Recorded, per wavelength and field:

- rays: where each pupil point's ray meets the image surface (mm);
- backwards: which of these rays travel backwards between two surfaces of
  the lens (the surfaces cross where the ray meets them). Travelling back
  to a virtual image is not counted;
- opd: its optical path difference (waves) on Kestrova's reference sphere,
  centred on the chief ray's image point and passing through the paraxial
  exit pupil of that wavelength on the chief ray. The path lengths are
  Optiland's; the sphere is applied here. Optiland's own sphere is measured
  to the exit pupil's centre on the axis at the primary wavelength, which
  is a different sphere off axis;
- opd_own: the same from Optiland's Wavefront class, on its own sphere. The
  two spheres are the same on axis at the primary wavelength;
- mtf: the modulus of Optiland's FFT MTF, tangential and sagittal, on an
  MTF_GRID x MTF_GRID pupil, at some of its own frequencies (cycles/mm),
  computed from the wavefront on Kestrova's reference sphere;
- mtf_backwards: how many rays of that pupil travel backwards.

No clear aperture but the stop clips a ray: every comparison is of the full
pupil. A field with a ray Optiland cannot trace has no MTF, since its
aimer then stops.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np

# run as a script, so tools/ is on the path
from compact_json import dumps, input_digest
from reference_programs import set_odd_aspheres

ROOT = Path(__file__).resolve().parents[1] / "tests" / "references"
INPUTS = ROOT / "programs" / "inputs"
OUT = ROOT / "wavefront"

#: Normalised stop coordinates of the compared rays: three rings, the half
#: of the pupil the other half mirrors (every field lies along y).
PUPIL_POINTS = [
    (round(r * math.cos(math.radians(a)), 12), round(r * math.sin(math.radians(a)), 12))
    for r in (0.35, 0.7, 0.98)
    for a in (-90, -45, 0, 45, 90)
]
MTF_GRID = 64
#: Which of Optiland's MTF samples are kept (0 is the zero frequency).
MTF_SAMPLES = [2, 5, 10, 16, 24, 32, 42, 52]


def number(v):
    v = float(v)
    return v if math.isfinite(v) else None


def load(lens_id: str, design: dict):
    """The lens in Optiland, with its own wavelengths and Kestrova's indices."""
    from optiland.fileio import load_zemax_file
    from optiland.materials.base import BaseMaterial
    from optiland.wavelength import WavelengthGroup

    class Table(BaseMaterial):
        """A medium given by its index at each wavelength used, no others."""

        def __init__(self, table):
            super().__init__()
            self.table = table

        def _calculate_n(self, wavelength, **kwargs):
            w = np.atleast_1d(np.asarray(wavelength, dtype=float))
            out = np.empty(w.shape)
            for value in np.unique(w):
                (key,) = [k for k in self.table if abs(k - value) < 1e-9]
                out[w == value] = self.table[key]
            return out if np.ndim(wavelength) else out[0]

        def _calculate_k(self, wavelength, **kwargs):
            return np.zeros_like(np.asarray(wavelength, dtype=float))

    lens = load_zemax_file(str(INPUTS / "design" / f"{lens_id}.zmx"))
    waves = [design["primary_um"], *design["wavelengths_um"]]
    before = None  # the glass a mirror lies in, None for air
    for i, media in enumerate(zip(*design["indices"])):
        if isinstance(media[0], float):
            before = Table(dict(zip(waves, media)))
        elif media[0] is None:
            before = None
        if before is not None:  # a mirror's far side is what lies before it
            if media[0] == "MIRROR":
                lens.surfaces[i + 1].material_post = before
            else:
                lens.updater.set_material(before, i + 1)
    set_odd_aspheres(lens, design["odd_terms"])
    for surface in lens.surfaces:
        if hasattr(surface.geometry, "tol"):
            surface.geometry.tol = 1e-14
    lens.wavelengths = WavelengthGroup()
    for w in dict.fromkeys(waves):
        lens.wavelengths.add(w, is_primary=w == design["primary_um"])
    # The stop's radius is the paraxial marginal ray's height at the primary
    # wavelength, as in Kestrova; from an entrance pupil diameter Optiland's
    # aimer would take a real marginal ray's height instead.
    for surface in lens.surfaces:
        surface.aperture = None
    stop = lens.surfaces.stop_index
    y, _ = lens.paraxial.marginal_ray()
    lens.set_aperture("float_by_stop_size", 2.0 * abs(float(np.ravel(y)[stop])))
    return lens


def set_aiming(lens, mode: str) -> None:
    lens.ray_tracer.set_aiming(mode, max_iter=60, tol=1e-11)


def trace(lens, hy: float, px, py, wavelength: float, hx: float = 0.0):
    """Optiland's rays aimed at the real stop: one call, or ray by ray where
    a ray that cannot be aimed fails the call. NaN for such a ray. Rows: x,
    y, z, L, M, N, path at the image; x, y, z, L, M, N at the start; the
    shortest signed distance travelled between two surfaces of the lens."""

    def call(x, y):
        return lens.trace_generic(hx, hy, x, y, wavelength, retain_launch=True)

    def unpack(r):
        s, g = r._launch_state, lens.surfaces
        P = np.stack([np.array(v) for v in (g.x, g.y, g.z)])
        D = np.stack([np.array(v) for v in (g.L, g.M, g.N)])
        # the object is surface 0 and the image the last
        travelled = np.sum((P[:, 2:-1] - P[:, 1:-2]) * D[:, 1:-2], axis=0)
        return np.stack(
            [np.ravel(v) for v in (r.x, r.y, r.z, r.L, r.M, r.N, r.opd)]
            + [np.ravel(v) for v in (s.x, s.y, s.z, s.L, s.M, s.N)]
            + [travelled.min(axis=0)]
        )

    try:
        return unpack(call(px, py))
    except Exception:
        out = np.full((14, len(px)), np.nan)
        for i in range(len(px)):
            try:
                out[:, i] = unpack(call(px[i : i + 1], py[i : i + 1]))[:, 0]
            except Exception:
                pass
        return out


def pupil_grid(n: int):
    """The points of an n x n grid inside the pupil, as Optiland's FFT."""
    x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    inside = x**2 + y**2 <= 1
    return x[inside], y[inside]


def exit_pupil_distance(lens, wavelength: float) -> float:
    """From the image surface to the paraxial exit pupil at a wavelength
    (Optiland's own XPL is at the primary wavelength)."""
    path = lens.surfaces.build_paraxial_path()
    stop = lens.surfaces.stop_index
    z = path.axial_positions.reshape(-1, 1)[stop]
    y, u = lens.paraxial.trace_generic(0.0, 0.1, z, wavelength, skip=stop + 1, path=path)
    y, u = float(np.ravel(y[-1])[0]), float(np.ravel(u[-1])[0])
    return -y / u if u else math.inf


def on_reference_sphere(rays, pupil_z: float, n_image: float, infinite: bool, n_object):
    """W = path(chief) - path(ray) in mm for the rays after the first, which
    is the chief ray, on the sphere centred on its image point Q through its
    crossing of the plane z = pupil_z."""
    P, D, path = rays[0:3].T, rays[3:6].T, rays[6].copy()
    if infinite:
        # the rays start in one plane; bring them to one incident wavefront
        path += n_object * np.sum((rays[7:10].T - rays[7:10, 0]) * rays[10:13].T, axis=1)
    Q = P[0]
    along = (pupil_z - Q[2]) / D[0, 2]  # signed distance along the chief ray
    b = np.sum((P - Q) * D, axis=1)
    if math.isfinite(along):
        # distance along each ray to the sphere, less the chief ray's, without
        # subtracting two nearly equal radii
        q = np.sum((P - Q) ** 2, axis=1) - b * b
        R = abs(along)
        s = -b + math.copysign(1.0, along) * -q / (R + np.sqrt(R * R - q))
    else:
        s = -b
    total = path + n_image * s
    return (total[0] - total)[1:]


def own_wavefront(lens, hy: float, wavelength: float, px, py):
    """Optiland's Wavefront at the pupil points (waves); None if it fails."""
    from optiland.distribution import BaseDistribution
    from optiland.wavefront import Wavefront

    class Points(BaseDistribution):
        def generate_points(self, num_points=None):
            self.x, self.y = np.array(px), np.array(py)

    points = Points()
    points.generate_points()
    try:
        w = Wavefront(lens, [(0.0, hy)], [wavelength], distribution=points)
        d = w.get_data((0.0, hy), wavelength)
        opd, intensity = np.ravel(d.opd), np.ravel(d.intensity)
        return [number(v) if i > 0 else None for v, i in zip(opd, intensity)]
    except Exception:
        return None


@contextmanager
def kestrovas_sphere(lens, chief, pupil_z: float):
    """Optiland's wavefronts on the reference sphere through the point where
    the chief ray (x, y, z, L, M, N at the image) crosses z = pupil_z.

    Optiland measures to the side of the sphere the light comes from even
    where the exit pupil lies beyond the image; Kestrova to the pupil's."""
    from optiland.wavefront import strategy
    from optiland.wavefront.reference_geometry import SphericalReference

    class PupilBeyondImage(SphericalReference):
        def _relative_path_length(self, rays, n_medium):
            # h - sqrt(R^2 - q) + R, without subtracting nearly equal numbers
            v = np.stack([p - c for p, c in zip((rays.x, rays.y, rays.z), self.center)])
            h = np.sum(np.stack([rays.L, rays.M, rays.N]) * v, axis=0)
            q, R = np.sum(v * v, axis=0) - h * h, abs(self.radius)
            return n_medium * (h + q / (R + np.sqrt(R * R - q)))

    own_sphere = strategy.chief_reference_sphere

    Q, D = np.array(chief[:3]), np.array(chief[3:6])
    along = (pupil_z - Q[2]) / D[2]
    # an exit pupil at infinity: Optiland then takes an infinite radius
    point = Q + along * D if math.isfinite(along) else np.array([0.0, 0.0, math.inf])
    paraxial = lens.paraxial
    paraxial.exit_pupil_point_gcs = lambda: tuple(point)
    if math.isfinite(along) and along > 0:
        strategy.chief_reference_sphere = lambda center, *args: PupilBeyondImage(
            center, own_sphere(center, *args).radius
        )
    try:
        yield
    finally:
        del paraxial.exit_pupil_point_gcs
        strategy.chief_reference_sphere = own_sphere


def mtf(lens, hy: float, wavelength: float, chief, pupil_z: float) -> dict:
    """Optiland's FFT MTF on :func:`kestrovas_sphere`."""
    from optiland.mtf import FFTMTF

    try:
        with kestrovas_sphere(lens, chief, pupil_z):
            m = FFTMTF(
                lens, [(0.0, hy)], wavelength, num_rays=MTF_GRID, grid_size=2 * MTF_GRID
            )
        tan, sag = m.mtf[0]
        ft, fs = m.freq_tang[0], m.freq_sag[0]
        out = {
            "tangential": [[number(ft[k]), number(tan[k])] for k in MTF_SAMPLES],
            "sagittal": [[number(fs[k]), number(sag[k])] for k in MTF_SAMPLES],
        }
        if any(None in pair for rows in out.values() for pair in rows):
            return {"error": "not a number"}
        return out
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}".strip()[:200]}


def results(lens_id: str, design: dict) -> dict:
    lens = load(lens_id, design)
    infinite = bool(lens.object_surface.is_infinite)
    fields = [f.y for f in lens.fields.fields]
    y_max = max(abs(y) for y in fields)
    px = np.array([0.0] + [p[0] for p in PUPIL_POINTS])
    py = np.array([0.0] + [p[1] for p in PUPIL_POINTS])
    out = []
    for w in design["wavelengths_um"]:
        n_image = abs(float(np.ravel(lens.image_surface.material_pre.n(w))[0]))
        n_object = float(np.ravel(lens.object_surface.material_post.n(w))[0])
        image_z = float(np.ravel(lens.image_surface.geometry.cs.z)[0])
        # signed along the axis: Optiland's paraxial distances run along +z
        pupil_z = image_z + exit_pupil_distance(lens, w)
        rows = []
        for y in fields:
            hy = y / y_max if y_max else 0.0
            row = {}
            for mode in ("iterative", "robust"):
                set_aiming(lens, mode)
                rays = trace(lens, hy, px, py, w)
                if np.all(np.isfinite(rays[:, 0])):
                    break
            else:
                rows.append({"error": "the chief ray cannot be aimed"})
                continue
            row["aiming"] = mode
            W = on_reference_sphere(rays, pupil_z, n_image, infinite, n_object)
            row["chief"] = [number(rays[0, 0]), number(rays[1, 0])]
            row["rays"] = [
                [float(x), float(v)] if math.isfinite(x + v) else None
                for x, v in rays[0:2, 1:].T
            ]
            row["backwards"] = [bool(v < 0) for v in rays[13, 1:]]
            row["opd"] = [number(v) for v in W / (w * 1e-3)]
            row["opd_own"] = own_wavefront(lens, hy, w, px[1:], py[1:])
            row["mtf"] = mtf(lens, hy, w, rays[:, 0], pupil_z)
            if "error" not in row["mtf"]:
                grid = trace(lens, hy, *pupil_grid(MTF_GRID), w)
                row["mtf_backwards"] = int(np.sum(grid[13] < 0))
            rows.append(row)
        out.append({"wavelength_um": w, "fields": rows})
    return out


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
            "mtf_grid": MTF_GRID,
        }
        try:
            data["results"] = results(lens_id, designs[lens_id])
            status = "ok"
        except Exception as e:
            data["error"] = status = f"{type(e).__name__}: {e}".strip()
        (OUT / f"{lens_id}.json").write_text(
            dumps(data, 1) + "\n", encoding="utf-8", newline="\n"
        )
        print(lens_id, status, flush=True)


if __name__ == "__main__":
    main()
