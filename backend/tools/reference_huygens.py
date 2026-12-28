"""
Compute Huygens PSFs and MTFs with Optiland.

Runs in the reference programs' environment (tools/reference_programs.py
says how to make it), after python -m tools.reference_inputs:

    .venv-references/Scripts/python tools/reference_huygens.py [case names]

For each of CASES it writes to tests/references/huygens/<name>.json what
Optiland (MIT) computes. The corpus lenses are read as in
tools/reference_wavefront.py (Kestrova's indices; every ray aimed at the real
stop by Optiland's aimer; no clear aperture but the stop). By wavelength:

- chief: where the chief ray of that wavelength meets the image surface (mm);
- own: the PSF of its HuygensPSF class, as a fraction (its percent / 100) of
  the peak of the perfect PSF on the axis, which is how it normalises. It adds
  up spherical wavelets from the reference sphere through the paraxial exit
  pupil, one per point of a square grid over the pupil, all equally strong but
  for a factor (1 + cos) / 2 and 1 / distance;
- weighted: the same sum by its own summation kernel, over its own rays and the
  same sphere, with the strength OPTICS.md gives each wavelet: the square root
  of the light it carries times the solid angle it stands for. Both come from
  Optiland's rays beside each ray. As a fraction of the same rays in step.

The grid is POINTS x POINTS points of the image surface, in its own axes, about
the chief ray of the primary wavelength.

A paraboloid mirror (a perfect point image at any aperture) and a lens with its
image surface tilted or curved are made with Optiland's own API. Optiland has no
Huygens PSF for the three-mirror anastigmat US 4,265,510 (no paraxial data for
tilted curved surfaces): "weighted" is calculated all the same, from the rays it
traces, on a sphere through the exit pupil that the chief rays of neighbouring
fields show.

mtf: its HuygensMTF, on MTF_SIZES image points, at some of its own frequencies.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np

# The tests import CASES from here. Run as a script it finds the other tools
# beside it, which each function imports for itself.
ROOT = Path(__file__).resolve().parents[1] / "tests" / "references"
OUT = ROOT / "huygens"
RAYS = 301
POINTS = 25
MTF_RAYS = 192
#: Image points along an axis: its default and more.
MTF_SIZES = (128, 256, 512)

#: field: a fraction of the largest. half: of the grid, in units of
#: wavelength / (2 NA'). tilt (degrees, about x) and radius (mm) are those of
#: the image surface.
CASES: dict[str, dict] = {
    "paraboloid-slow": {"paraboloid": 0.05, "half": 6.0, "mtf": True},
    "paraboloid-fast": {"paraboloid": 1.2, "half": 6.0, "mtf": True},
    "refractor-axis": {"lens": "us4190324-ex1", "field": 0.0, "half": 6.0, "mtf": True},
    "refractor-edge": {"lens": "us4190324-ex1", "field": 1.0, "half": 6.0},
    "projection-edge": {
        "lens": "us6212016-ex1b", "field": 1.0, "half": 12.0, "mtf": True,
    },
    "projection-tilted": {
        "lens": "us6212016-ex1b", "field": 0.0, "half": 12.0, "tilt": 35.0,
    },
    "projection-curved": {
        "lens": "us6212016-ex1b", "field": 1.0, "half": 12.0, "radius": -45.0,
    },
    "zoom-middle-edge": {"lens": "us8154801-ex1-middle", "field": 1.0, "half": 12.0},
    "microscope-edge": {"lens": "us4213674-ex1", "field": 1.0, "half": 12.0},
    "fast-axis": {"lens": "us10330892-ex1", "field": 0.0, "half": 10.0},
    "fast-tilted": {
        "lens": "us10330892-ex1", "field": 0.0, "half": 10.0, "tilt": 40.0,
    },
    "fisheye-axis": {"lens": "us7046458-ex1", "field": 0.0, "half": 8.0},
    "phone-axis": {"lens": "us7280289-ex1", "field": 0.0, "half": 8.0},
    "anastigmat": {"tilts": "us4265510-sys10", "field": 1, "half": 14.0},
}  # fmt: skip


def grid_offsets(half: float) -> np.ndarray:
    return np.linspace(-half, half, POINTS)


def kernel(points, E, path, strength, wavelength, radius, centre) -> np.ndarray:
    """Optiland's own sum. ``path`` is OPD in mm, less where the light is ahead."""
    from optiland.psf.huygens_fresnel_strategies import NumbaSummation

    return NumbaSummation().compute(
        *points, *E, strength, path, wavelength, radius, tuple(centre)
    )


def to_sphere(P, D, path, centre, radius: float):
    """Points and optical paths (index 1) where rays cross the sphere before
    the image (radius > 0) or beyond it."""
    v = P - centre[:, None]
    b = np.sum(v * D, axis=0)
    root = np.sqrt(b * b - np.sum(v * v, axis=0) + radius**2)
    s = -b - math.copysign(1.0, radius) * root
    return P + s * D, path + s


def weighted_sum(rays_at, surface, half_mm, wavelength, radius, extra=None) -> dict:
    """The sum with OPTICS.md's strengths. ``rays_at(px, py)`` gives rows P, D,
    path and start (what dE is an area of) of the rays at pupil points."""
    x, y = np.meshgrid(*2 * [np.linspace(-1, 1, RAYS)])
    inside = x**2 + y**2 <= 1
    px, py = x[inside], y[inside]
    at, own, c = surface
    chief = rays_at(np.zeros(1), np.zeros(1))
    middle = own.T @ (chief["P"][:, 0] - at)
    u, v = np.meshgrid(*2 * [grid_offsets(half_mm)])
    if extra is None:
        extra = middle
    u, v = u + extra[0], v + extra[1]
    w = c * (u**2 + v**2) / (1 + np.sqrt(1 - c * c * (u**2 + v**2)))
    points = [at[i] + own[i, 0] * u + own[i, 1] * v + own[i, 2] * w for i in range(3)]
    centre = chief["P"][:, 0]

    def crossing(px, py):
        r = rays_at(px, py)
        E, path = to_sphere(r["P"], r["D"], r["path"], centre, radius)
        return E, path, r["start"]

    E, path, start = crossing(px, py)
    # its aimer takes no point beyond +-1, so the derivatives look inward
    h, sides = 1e-3, []
    for axis in (0, 1):
        step = h * np.where((px, py)[axis] >= 0, 1.0, -1.0)
        moved = [
            crossing(px - k * step * (axis == 0), py - k * step * (axis == 1))
            for k in (1, 2)
        ]
        sides.append(
            [
                (3 * here - 4 * moved[0][i] + moved[1][i]) / (2 * step)
                for i, here in ((0, E), (2, start))
            ]
        )
    area = np.linalg.norm(np.cross(sides[0][0].T, sides[1][0].T), axis=1)
    light = np.cross(sides[0][1].T, sides[1][1].T)
    light = np.abs(light[:, 2]) if chief["near"] else np.linalg.norm(light, axis=1)
    strength = np.sqrt(area * light)
    # its kernel turns the phase by -k path
    sign = math.copysign(1.0, radius)
    psf = kernel(points, E, -sign * (path - path[0]), strength, wavelength, abs(radius), centre)
    ideal = (strength.sum() / abs(radius)) ** 2
    return {"chief": middle[:2].tolist(), "psf": (psf / ideal).tolist()}


def paraboloid(angle: float):
    """A parabolic mirror, f = 100, with a marginal ray at ``angle`` (radians)
    to the axis in the image space and the stop 150 mm in front of it."""
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic

    lens = Optic()
    lens.surfaces.add(index=0, z=-math.inf)
    lens.surfaces.add(index=1, z=0.0, is_stop=True, material=IdealMaterial(1.0))
    lens.surfaces.add(index=2, z=150.0, radius=-200.0, conic=-1.0, material="mirror")
    lens.surfaces.add(index=3, z=50.0)
    lens.set_aperture("EPD", 400.0 * math.tan(angle / 2))
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.5, is_primary=True)
    return lens, [0.5]


def surface_of(lens) -> tuple:
    s = lens.image_surface.geometry
    at = np.array([float(np.ravel(v)[0]) for v in s.cs.position_in_gcs])
    r = float(np.ravel(s.radius)[0])
    return at, np.array(s.cs.get_rotation_matrix(), dtype=float), 0.0 if math.isinf(r) else 1 / r


def of_optic(case: dict) -> dict:
    from optiland.geometries import StandardGeometry
    from optiland.psf.huygens_fresnel import ScalarHuygensPSF
    from reference_wavefront import INPUTS, load, set_aiming, trace

    if "paraboloid" in case:
        lens, waves = paraboloid(case["paraboloid"])
        na = math.sin(case["paraboloid"])
    else:
        designs = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
        design = designs[case["lens"]]
        lens, waves = load(case["lens"], design), design["wavelengths_um"]
        set_aiming(lens, "iterative")
        edge = trace(lens, 0.0, np.zeros(1), np.ones(1), design["primary_um"])
        na = math.hypot(edge[3, 0], edge[4, 0])
        if case.get("radius"):
            old = lens.image_surface.geometry
            lens.image_surface.geometry = StandardGeometry(old.cs, case["radius"], 0.0)
        if case.get("tilt"):
            lens.image_surface.geometry.cs.rx = math.radians(case["tilt"])
    primary = lens.primary_wavelength
    half = case["half"] * primary * 1e-3 / (2 * na)
    hy = case.get("field", 0.0)
    surface = surface_of(lens)
    near = not lens.object_surface.is_infinite

    class Centred(ScalarHuygensPSF):
        """Its PSF on a grid about a point of our choice."""

        def _chief_ray_intercept(self, rx, ry):
            return centre[0], centre[1]

    def rays_at(wavelength):
        def at(px, py):
            r = trace(lens, hy, px, py, wavelength)
            path = r[6].copy()
            start = r[10:13] if near else r[7:10]
            if not near:  # to one incident wavefront
                path += np.sum((r[7:10] - first[:3, None]) * r[10:13], axis=0)
            return {"P": r[0:3], "D": r[3:6], "path": path, "start": start, "near": near}

        first = trace(lens, hy, np.zeros(1), np.zeros(1), wavelength)[7:10, 0]
        return at

    chief = rays_at(primary)(np.zeros(1), np.zeros(1))
    centre = surface[1].T @ (chief["P"][:, 0] - surface[0])
    out = []
    for w in waves:
        psf = Centred(
            lens, (0.0, hy), w, num_rays=RAYS, image_size=POINTS,
            pixel_pitch=2 * half / (POINTS - 1),
        )  # fmt: skip
        data = psf.get_data((0.0, hy), w)
        radius = float(np.ravel(data.radius)[0])
        # where the pupil lies: before the image or beyond it
        d = rays_at(w)(np.zeros(1), np.zeros(1))
        to_pupil = np.array([0, 0, float(np.ravel(lens.paraxial.XPL())[0])])
        beyond = float(to_pupil @ d["D"][:, 0]) > 0
        radius = -abs(radius) if beyond else abs(radius)
        r = weighted_sum(rays_at(w), surface, half, w * 1e-3, radius, centre)
        out.append(
            {
                "wavelength_um": w,
                "chief": r["chief"],
                "exit_pupil_mm": radius,
                "own": (np.asarray(psf.psf, dtype=float) / 100).tolist(),
                "weighted": r["psf"],
            }
        )
    result = {"half_mm": half, "centre": centre[:2].tolist(), "waves": out}
    if case.get("mtf"):
        result["mtf"] = [mtf(lens, hy, primary, n) for n in MTF_SIZES]
    return result


def mtf(lens, hy: float, wavelength: float, size: int) -> dict:
    from optiland.mtf.huygens_fresnel import ScalarHuygensMTF

    m = ScalarHuygensMTF(
        lens, [(0.0, hy)], wavelength, num_rays=MTF_RAYS, image_size=size
    )
    f = np.asarray(m.freq_tang[0], dtype=float)
    inside = np.flatnonzero(f <= m.max_freq)
    keep = inside[:: max(1, len(inside) // 16)]
    tan, sag = (np.asarray(v, dtype=float)[keep].tolist() for v in m.mtf[0])
    return {
        "image_size": size,
        "frequency": f[keep].tolist(),
        "tangential": tan,
        "sagittal": sag,
    }


def of_tilts(case: dict) -> dict:
    """The anastigmat, from Optiland's trace of a grid of parallel rays."""
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic
    from optiland.rays import RealRays
    from reference_tilts import D_LINE_NM, START, frames, systems

    system = systems()[case["tilts"]]
    placed = frames(system)
    lens = Optic()
    lens.surfaces.add(index=0, z=-math.inf)
    for i, (row, (at, own)) in enumerate(zip([*system["rows"], {}], placed), start=1):
        lens.surfaces.add(
            index=i,
            radius=row.get("r", 0.0) or math.inf,
            conic=row.get("k", 0.0),
            material="mirror" if row.get("n") == "mirror" else IdealMaterial(1.0),
            is_stop=i == 1,
            x=at[0],
            y=at[1],
            z=at[2],
            rx=math.atan2(own[2, 1], own[2, 2]),
            ry=-math.asin(own[2, 0]),
            rz=math.atan2(own[1, 0], own[0, 0]),
        )
    for s in lens.surfaces:
        if hasattr(s.geometry, "tol"):
            s.geometry.tol = 1e-14
    wavelength = D_LINE_NM * 1e-6
    entry = json.loads(
        (ROOT.parent / "corpus" / "lenses" / f"{case['tilts']}.json").read_text("utf-8")
    )
    # the stop, which every field's beam fills, is that far before the mirrors
    before = entry["surfaces"][0]["t"] * entry["unit_mm"]

    def rays_of(fx, fy):
        d = np.array([math.tan(math.radians(fx)), math.tan(math.radians(fy)), 1.0])

        def at(px, py):
            unit = d / np.linalg.norm(d)
            p = np.stack([px, py * system.get("squash", 1.0), 0 * px]) * system["semi"]
            p[1] += system.get("centre", 0.0)
            p[2] -= before
            # back to the wave through the axis
            p = p - unit[:, None] * (unit @ p)
            p = p - 2 * START * unit[:, None]
            one = np.ones(p.shape[1])
            r = RealRays(*p, *(unit[:, None] * one), one, one * D_LINE_NM * 1e-3)
            lens.surfaces.trace(r, skip=1)
            return {
                "P": np.stack([r.x, r.y, r.z]),
                "D": np.stack([r.L, r.M, r.N]),
                "path": np.array(r.opd),
                "start": p,
                "near": False,
            }

        return at

    fx, fy = entry["fields_deg"][case["field"]]
    zero = np.zeros(1)
    # the exit pupil: neighbouring chief rays turn by 1 / its distance
    turn = moved = 0.0
    for dx, dy in ((1e-3, 0), (0, 1e-3)):
        a, b = (rays_of(fx + s * dx, fy + s * dy)(zero, zero) for s in (1, -1))
        along = (a["D"] + b["D"])[:, 0]
        along /= np.linalg.norm(along)
        dP, dD = (a["P"] - b["P"])[:, 0], (a["D"] - b["D"])[:, 0]
        dP, dD = dP - along * (along @ dP), dD - along * (along @ dD)
        turn, moved = turn + dP @ dD, moved + dP @ dP
    radius = float(moved / turn)
    edge = [rays_of(fx, fy)(np.array([s * 1.0]), zero)["D"][:, 0] for s in (1, -1)]
    half = case["half"] * wavelength / np.linalg.norm(edge[0] - edge[1])
    at, own = placed[-1]
    r = weighted_sum(rays_of(fx, fy), (at, own, 0.0), half, wavelength, radius)
    return {
        "half_mm": half,
        "centre": r["chief"],
        "waves": [
            {
                "wavelength_um": D_LINE_NM * 1e-3,
                "chief": r["chief"],
                "exit_pupil_mm": radius,
                "own": None,
                "weighted": r["psf"],
            }
        ],
    }


def main() -> None:
    from compact_json import dumps, input_digest
    from reference_wavefront import INPUTS

    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    designs = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    for name in sys.argv[1:] or CASES:
        case = CASES[name]
        data = {
            "program": "optiland",
            "version": version("optiland"),
            "case": case,
            "rays": RAYS,
            "points": POINTS,
        }
        if "lens" in case:
            text = (INPUTS / "design" / f"{case['lens']}.zmx").read_text(encoding="utf-8")
            data["input_sha256"] = input_digest(text, designs[case["lens"]])
        data.update(of_tilts(case) if "tilts" in case else of_optic(case))
        (OUT / f"{name}.json").write_text(
            dumps(data, 1) + "\n", encoding="utf-8", newline="\n"
        )
        first = data["waves"][0]
        print(name, "own", first["own"] and np.max(first["own"]), "weighted", np.max(first["weighted"]), "pupil", first["exit_pupil_mm"], flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
