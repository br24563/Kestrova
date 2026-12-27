"""
Trace light from 90 degrees off axis and more with ray-optics and Optiland.

Runs in the reference programs' environment (tools/reference_programs.py
says how to make it):

    .venv-references/Scripts/python tools/reference_wide.py [names]

Neither program takes such a field: ray-optics states one by its tangent or
by a point of an object plane, Optiland by the tangent of its angle. Their
tracers do take the rays, so they are given rays: for every field a beam
around RAYS' aim, a point on the first surface near where the chief ray
passes, started START mm before it. No program's fields, aiming, stop or
paraxial data matter. The surfaces are given by the programs' Python API.

The fisheye is the corpus's (US 7,046,458, 185 degrees); "aspheric-front" has
conics with higher terms in front, met by light from up to 105 degrees.

For every system it writes, in millimetres, to tests/references/wide/<name>
.json where each ray meets every surface and the image plane, its direction
there, and its optical path from its start. A ray for which a program finds no
point, or one the ray does not pass in the sense the light travels, has null
and is listed in ``not_traced`` (``checked``). That happens to ray-optics on the
aspheres from 89 degrees: its search starts at the ray's nearest point to the
vertex, where such a ray runs along the surface.
"""

from __future__ import annotations

import json
import math
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "tests"
OUT = ROOT / "references" / "wide"
D_LINE_NM = 587.5618
#: How far before the aim the rays start (mm).
START = 25.0

#: Rows are r (radius, 0 flat), k (conic), a (r^4, r^6 terms), t (thickness),
#: n (index after); mm. Fields are (degrees off axis, azimuth from y towards x,
#: aim: how far below the axis and behind the first vertex), ``semi`` the
#: beam's radius.
SYSTEMS: dict[str, dict] = {
    "aspheric-front": {
        "about": "a strong negative meniscus of two aspheres",
        "rows": [
            {"r": 22.0, "k": -0.5, "a": [6e-6, -8e-9], "t": 1.8, "n": 1.62},
            {"r": 9.0, "k": -0.6, "a": [2e-5, 1e-8], "t": 14.0},
        ],
        "semi": 0.6,
        "fields": [
            (60.0, 0.0, 7.0, 1.1),
            (89.0, 0.0, 9.0, 1.9),
            (90.0, 0.0, 9.0, 1.9),
            (92.5, 35.0, 9.5, 2.1),
            (105.0, 0.0, 11.0, 2.9),
        ],
    },
}


def fisheye() -> dict:
    path = ROOT / "corpus" / "lenses" / "us7046458-ex1.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        {
            "r": row["r"] or 0.0,
            # the last spacing is not printed: a round one near the focus
            "t": 7.4 if row["t"] is None else row["t"],
            **({"n": row["nd"]} if "nd" in row else {}),
        }
        for row in entry["surfaces"]
    ]
    rows[-1]["t"] = 5.62
    return {
        "about": "US 7,046,458, Embodiment 1: a fisheye for 185 degrees",
        "rows": rows,
        "semi": 0.2,
        "fields": [
            (60.0, 0.0, 9.006, 1.446),
            (80.0, 0.0, 11.910, 2.581),
            (89.0, 0.0, 13.128, 3.170),
            (90.0, 0.0, 13.258, 3.237),
            (92.5, 0.0, 13.577, 3.405),
            (92.5, 35.0, 13.577, 3.405),
        ],
    }


def systems() -> dict[str, dict]:
    return {**SYSTEMS, "us7046458-ex1": fisheye()}


def rays(system: dict) -> tuple[np.ndarray, np.ndarray]:
    """(start points, unit directions): for every field the middle of the
    beam and eight rays on each of two rings."""
    turn = np.radians(np.arange(8) * 45.0 + 10.0)
    u = np.concatenate([[0.0], 0.5 * np.cos(turn), np.cos(turn)]) * system["semi"]
    v = np.concatenate([[0.0], 0.5 * np.sin(turn), np.sin(turn)]) * system["semi"]
    points, directions = [], []
    for angle, azimuth, below, behind in system["fields"]:
        a, b = math.radians(angle), math.radians(azimuth)
        out = np.array([math.sin(b), math.cos(b), 0.0])  # away from the axis
        z = np.array([0.0, 0.0, 1.0])
        d = math.sin(a) * out + math.cos(a) * z
        across = np.cross(out, z)
        up = math.cos(a) * out - math.sin(a) * z
        aim = -below * out + behind * z
        p = aim + u[:, None] * across + v[:, None] * up - START * d
        points.append(p)
        directions.append(np.tile(d, (len(u), 1)))
    return np.concatenate(points), np.concatenate(directions)


def sag_and_slope(row: dict, x, y):
    c = 1 / row["r"] if row.get("r") else 0.0
    r2 = x * x + y * y
    root = np.sqrt(1 - (1 + row.get("k", 0.0)) * c * c * r2)
    a4, a6 = row.get("a", (0.0, 0.0))
    sag = c * r2 / (1 + root) + a4 * r2**2 + a6 * r2**3
    slope = c / root + 4 * a4 * r2 + 6 * a6 * r2**2  # over r
    return sag, slope


def checked(system: dict, program: str, points, directions, paths) -> dict:
    """``points`` (surfaces + image, rays, 3) in each surface's own frame and
    ``directions`` after each: null where a point is not on its surface, is
    not ahead or is passed from behind."""
    count = points.shape[1]
    good = np.isfinite(points).all(axis=(0, 2)) & np.isfinite(paths)
    _, d_in = rays(system)
    for row, p, d in zip(system["rows"], points, directions):
        with np.errstate(invalid="ignore"):
            sag, slope = sag_and_slope(row, p[:, 0], p[:, 1])
            good &= np.abs(p[:, 2] - sag) < 1e-9
            passed = d_in[:, 2] - slope * (p[:, 0] * d_in[:, 0] + p[:, 1] * d_in[:, 1])
            good &= passed > 0
        d_in = d
    out: dict = {"version": version(program), "rays": int(count)}
    if not good.all():
        out["not_traced"] = np.flatnonzero(~good).tolist()

    def listed(a):
        return [a[i].tolist() if good[i] else None for i in range(count)]

    out["points"] = listed(np.moveaxis(points, 0, 1))
    out["directions"] = listed(directions[-1])
    out["paths"] = listed(paths)
    return out


def rayoptics_results(system: dict, p0, d0) -> dict:
    import rayoptics.raytr.raytrace as rrt
    from opticalglass import opticalmedium as om
    from rayoptics.elem.profiles import Conic, EvenPolynomial
    from rayoptics.optical.opticalmodel import OpticalModel
    from rayoptics.raytr.traceerror import TraceError

    model = OpticalModel()
    sm = model["seq_model"]
    model.radius_mode = False
    sm.do_apertures = False
    sm.gaps[0].thi = START
    index = [1.0]
    for row in system["rows"]:
        c = 1 / row["r"] if row["r"] else 0.0
        sm.add_surface([c, row["t"]])
        k = row.get("k", 0.0)
        sm.ifcs[sm.cur_surface].profile = (
            EvenPolynomial(c=c, cc=k, coefs=[0.0, *row["a"]])
            if row.get("a")
            else Conic(c=c, cc=k)
        )
        index.append(row.get("n", 1.0))
        if row.get("n"):
            n = row["n"]
            sm.gaps[sm.cur_surface].medium = om.ConstantIndex(n, f"n={n}")
    model.update_model()
    M = len(system["rows"]) + 1
    points = np.full((M, len(p0), 3), np.nan)
    directions = np.full((M, len(p0), 3), np.nan)
    paths = np.full(len(p0), np.nan)
    for i, (p, d) in enumerate(zip(p0, d0)):
        try:
            # the start is no point of an object plane, which light at 90
            # degrees does not meet
            ray = rrt.trace(sm, p + [0, 0, START], d, D_LINE_NM, intersect_obj=False)[0]
        except TraceError:
            continue
        points[:, i] = [segment[0] for segment in ray[1:]]
        directions[:, i] = [segment[1] for segment in ray[1:]]
        paths[i] = sum(n * segment[2] for n, segment in zip(index, ray))
    return checked(system, "rayoptics", points, directions, paths)


def optiland_results(system: dict, p0, d0) -> dict:
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic
    from optiland.rays import RealRays

    lens = Optic()
    lens.surfaces.add(index=0, z=-math.inf)
    z, vertices = 0.0, []
    for i, row in enumerate([*system["rows"], {"r": 0.0, "t": 0.0}], start=1):
        n = row.get("n")
        extra = (
            {
                "surface_type": "even_asphere",
                "coefficients": [0.0, *row["a"]],
                # its own 1e-10 leaves steep rays 4e-8 mm off the surface
                "tol": 1e-15,
            }
            if row.get("a")
            else {}
        )
        lens.surfaces.add(
            index=i,
            radius=row["r"] or math.inf,
            conic=row.get("k", 0.0),
            material=IdealMaterial(n or 1.0),
            is_stop=i == 1,
            z=z,
            **extra,
        )
        vertices.append(z)
        z += row["t"]
    one = np.ones(len(p0))
    traced = RealRays(*p0.T, *d0.T, one, one * D_LINE_NM * 1e-3)
    points, directions = [], []
    for i, at in enumerate(vertices, start=1):
        lens.surfaces[i].trace(traced)
        points.append(np.stack([traced.x, traced.y, traced.z - at], axis=1))
        directions.append(np.stack([traced.L, traced.M, traced.N], axis=1))
    paths = np.array(traced.opd, dtype=float)
    return checked(system, "optiland", np.array(points), np.array(directions), paths)


def main() -> None:
    from compact_json import dumps  # run as a script, so tools/ is on the path

    OUT.mkdir(parents=True, exist_ok=True)
    for name, system in systems().items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        p0, d0 = rays(system)
        out = {
            "units": "mm",
            # what the results were computed from (see the comparison test)
            "system": json.loads(json.dumps(system)),
            "programs": {
                "rayoptics": rayoptics_results(system, p0, d0),
                "optiland": optiland_results(system, p0, d0),
            },
        }
        (OUT / f"{name}.json").write_text(
            dumps(out, 3) + "\n", encoding="utf-8", newline="\n"
        )
        for program, result in out["programs"].items():
            print(name, program, result["rays"], "not traced", result.get("not_traced"))


if __name__ == "__main__":
    main()
