"""
Trace folded and off-axis systems with ray-optics and Optiland.

Runs in the reference programs' environment (tools/reference_programs.py
says how to make it):

    .venv-references/Scripts/python tools/reference_tilts.py [names]

Each of SYSTEMS has surfaces that are tilted and decentered by themselves,
and mirrors that bend the axis. The programs are given them in their own
ways, by their own Python API, without a lens file that Kestrova wrote:

- ray-optics (BSD-3-Clause) has both as features: a surface's decenter of
  the type 'dec and return', and of the type 'bend';
- Optiland (MIT) gives every surface a place and angles of its own in one
  frame of the whole system. ``frames`` works them out from the definitions
  in OPTICS.md with the mirror's reflection matrix (Kestrova applies the
  tilt a second time instead).

The rays are the same in every program: they start at RAYS' points and
directions, 20 mm or more before the first surface, so no program's ray
aiming, stop or paraxial data matters. For every system it writes, in
millimetres, to tests/references/tilts/<name>.json where each ray meets the
image surface and its direction there, both in the image surface's own axes,
and its optical path from its start. ray-optics is not given the system whose
mirrors are tilted about two axes: its 'bend' applies the same two tilts
again, which is not where the reflected axis goes.
"""

from __future__ import annotations

import json
import math
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "tests"
OUT = ROOT / "references" / "tilts"
D_LINE_NM = 587.5618

#: Rows are r (radius, 0 flat), k (conic), t (thickness), n (index after, or
#: "mirror"), d (decenter x, y, z), a (tilt about x, y, z in degrees), first
#: ("tilt": before the decenter), bend; mm. ``image`` moves the image surface
#: as a coordinate break in front of it does. Rays: ``semi`` is the radius of
#: the beam where it crosses z = 0, about ``centre``; ``fields`` (x, y) degrees.
SYSTEMS: dict[str, dict] = {
    "fold": {
        "about": "a lens, a fold mirror at 40 degrees that bends the axis, a lens",
        "rows": [
            {"r": 90.0, "t": 6.0, "n": 1.5168},
            {"r": -150.0, "k": -0.8, "t": 45.0},
            {"t": -30.0, "n": "mirror", "a": (40.0, 0, 0), "bend": True},
            {"r": 70.0, "t": -3.0, "n": 1.7},
            {"r": -400.0, "t": -40.0},
        ],
        "semi": 9.0,
        "fields": [(0, 0), (0, 2.0), (1.5, -2.0)],
    },
    "moved-lens": {
        "about": "both surfaces of a lens, and a mirror, moved; the axis returns",
        "rows": [
            {"r": 90.0, "t": 6.0, "n": 1.5168, "d": (0.8, -1.2, 0), "a": (3.0, 0, 0)},
            {"r": -150.0, "k": -0.8, "t": 45.0, "d": (0, 0.5, 0), "a": (0, -2.0, 0)},
            {
                "r": -900.0,
                "t": -60.0,
                "n": "mirror",
                "d": (0, 1.0, 0),
                "a": (5.0, 0, 0),
            },
        ],
        "semi": 9.0,
        "fields": [(0, 0), (0, 2.0), (1.5, -2.0)],
    },
    "off-axis-paraboloid": {
        "about": "a fold mirror and an off-axis part of a paraboloid, f = 100",
        "rows": [
            {"t": -40.0, "n": "mirror", "a": (0, 30.0, 0), "bend": True},
            {"r": 200.0, "k": -1.0, "t": 100.0, "n": "mirror", "d": (0, 35.0, 0)},
        ],
        "semi": 12.0,
        "fields": [(0, 0), (0, 0.5), (-0.5, 0.2)],
    },
    "two-tilts": {
        "about": "mirrors tilted about all three axes, in either order, a z decenter",
        "rows": [
            {"r": 90.0, "t": 6.0, "n": 1.5168},
            {"r": -150.0, "t": 40.0},
            {
                "t": -50.0,
                "n": "mirror",
                "d": (1.0, -2.0, 0.7),
                "a": (30.0, -20.0, 15.0),
                "bend": True,
            },
            {
                "r": 400.0,
                "k": -0.5,
                "t": 30.0,
                "n": "mirror",
                "d": (-0.5, 1.5, 0.3),
                "a": (-12.0, 8.0, 40.0),
                "first": "tilt",
                "bend": True,
            },
            {"r": 60.0, "t": 4.0, "n": 1.6, "d": (0.4, 0.2, 0.1), "a": (2.0, 1.0, 5.0)},
            {"r": 0.0, "t": 20.0},
        ],
        "semi": 7.0,
        "fields": [(0, 0), (0, 1.5), (1.0, -1.5)],
    },
}


def patent_system() -> dict:
    """The three mirrors and the image of US 4,265,510, System 10, from the
    corpus's lens file, with rays that fill its elliptical aperture."""
    path = ROOT / "corpus" / "lenses" / "us4265510-sys10.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    unit = entry["unit_mm"]
    pupil, *mirrors, image = entry["surfaces"]

    def moved(row):
        return {
            "d": (0, row.get("decenter_y", 0) * unit, 0),
            "a": (row.get("tilt_x_deg", 0), 0, 0),
        }

    return {
        "about": "US 4,265,510, System 10: three conics off axis, a tilted image",
        "rows": [
            {
                "r": m["r"] * unit,
                "k": m["k"],
                "t": m["t"] * unit,
                "n": "mirror",
                **moved(m),
            }
            for m in mirrors
        ],
        "image": moved(image),
        "semi": entry["epd_mm"] / 2,
        "squash": entry["pupil_xy"][1],
        "centre": pupil["decenter_y"] * unit,
        "fields": entry["fields_deg"],
    }


def systems() -> dict[str, dict]:
    return {**SYSTEMS, "us4265510-sys10": patent_system()}


#: How far along z before the first vertex the rays start (mm).
START = 60.0


def rays(system: dict) -> tuple[np.ndarray, np.ndarray]:
    """(start points, unit directions): for every field the middle of the
    beam and eight rays on each of two rings."""
    angles = np.radians(np.arange(8) * 45.0 + 10.0)
    x = np.concatenate([[0.0], 0.5 * np.cos(angles), 0.98 * np.cos(angles)])
    y = np.concatenate([[0.0], 0.5 * np.sin(angles), 0.98 * np.sin(angles)])
    at = np.stack([x, y * system.get("squash", 1.0), 0 * x], axis=1) * system["semi"]
    at[:, 1] += system.get("centre", 0.0)
    points, directions = [], []
    for fx, fy in system["fields"]:
        d = np.array([math.tan(math.radians(fx)), math.tan(math.radians(fy)), 1.0])
        points.append(at - START * d)
        directions.append(np.tile(d / np.linalg.norm(d), (len(at), 1)))
    return np.concatenate(points), np.concatenate(directions)


def turn(angles) -> np.ndarray:
    """A tilt about x, then y, then z (degrees), each by the right hand."""
    a, b, c = np.radians(np.array(angles, dtype=float))
    x = np.array(
        [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    )
    y = np.array(
        [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]
    )
    z = np.array(
        [[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]]
    )
    return z @ y @ x


def frames(system: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    """(vertex, rotation) of every surface and of the image, last."""
    origin, axes = np.zeros(3), np.eye(3)
    out = []
    for row in [*system["rows"], {**system.get("image", {}), "t": 0.0}]:
        move = np.array(row.get("d", (0, 0, 0)), dtype=float)
        tilt = turn(row.get("a", (0, 0, 0)))
        if row.get("first") == "tilt":
            move = tilt @ move
        vertex, own = origin + axes @ move, axes @ tilt
        out.append((vertex, own))
        if row.get("bend"):
            # what the mirror makes of the axes; z runs against the light
            normal = own[:, 2]
            mirror = np.eye(3) - 2 * np.outer(normal, normal)
            axes = mirror @ axes @ np.diag([1.0, 1.0, -1.0])
            origin = vertex
        origin = origin + axes[:, 2] * row["t"]
    return out


def rayoptics_results(system: dict, p0, d0) -> dict:
    import rayoptics.raytr.raytrace as rrt
    from opticalglass import opticalmedium as om
    from rayoptics.elem.profiles import Conic
    from rayoptics.elem.surface import DecenterData
    from rayoptics.optical.opticalmodel import OpticalModel

    if any(sum(a != 0 for a in r.get("a", ())) > 1 for r in system["rows"]):
        return {"error": "tilts about two axes: another order, and another 'bend'"}
    model = OpticalModel()
    sm = model["seq_model"]
    model.radius_mode = False
    sm.do_apertures = False
    sm.gaps[0].thi = START

    def decenter(row, kind):
        d, a = row.get("d", (0, 0, 0)), row.get("a", (0, 0, 0))
        # its first two angles turn the other way
        data = DecenterData(kind, d[0], d[1], -a[0], -a[1], a[2])
        data.dec[2] = d[2]
        data.update()
        made = np.eye(3) if data.rot_mat is None else data.rot_mat
        assert np.allclose(made, turn(a), atol=1e-15)
        return data

    for row in system["rows"]:
        mirror = row.get("n") == "mirror"
        r = row.get("r", 0.0)
        sm.add_surface([1 / r if r else 0.0, row["t"], *(["REFL"] if mirror else [])])
        surface = sm.ifcs[sm.cur_surface]
        surface.profile = Conic(c=1 / r if r else 0.0, cc=row.get("k", 0.0))
        if not mirror and row.get("n"):
            n = row["n"]
            sm.gaps[sm.cur_surface].medium = om.ConstantIndex(n, f"n={n}")
        if row.get("d") or row.get("a"):
            surface.decenter = decenter(
                row, "bend" if row.get("bend") else "dec and return"
            )
    if system.get("image"):
        sm.ifcs[-1].decenter = decenter(system["image"], "decenter")
    model.update_model()
    index = [1.0]
    for row in system["rows"]:
        index.append(index[-1] if row.get("n") == "mirror" else row.get("n", 1.0))
    points, directions, paths = [], [], []
    for p, d in zip(p0, d0):
        ray = rrt.trace(sm, p + [0, 0, START], d, D_LINE_NM)[0]
        points.append(ray[-1][0][:2])
        directions.append(ray[-1][1])
        paths.append(sum(n * segment[2] for n, segment in zip(index, ray)))
    return results("rayoptics", points, directions, paths)


def optiland_results(system: dict, p0, d0) -> dict:
    from optiland.materials import IdealMaterial
    from optiland.optic import Optic
    from optiland.rays import RealRays

    lens = Optic()
    lens.surfaces.add(index=0, z=-math.inf)
    placed = frames(system)
    air = IdealMaterial(1.0)
    for i, (row, (at, own)) in enumerate(zip([*system["rows"], {}], placed), start=1):
        r = row.get("r", 0.0)
        n = row.get("n")
        ry = -math.asin(max(-1.0, min(1.0, own[2, 0])))
        lens.surfaces.add(
            index=i,
            radius=r or math.inf,
            conic=row.get("k", 0.0),
            material=n if n == "mirror" else IdealMaterial(n) if n else air,
            is_stop=i == 1,
            x=at[0],
            y=at[1],
            z=at[2],
            rx=math.atan2(own[2, 1], own[2, 2]),
            ry=ry,
            rz=math.atan2(own[1, 0], own[0, 0]),
        )
        made = lens.surfaces[i].geometry.cs.get_rotation_matrix()
        assert np.allclose(np.asarray(made, dtype=float), own, atol=1e-14)
    one = np.ones(len(p0))
    traced = RealRays(*p0.T, *d0.T, one, one * D_LINE_NM * 1e-3)
    lens.surfaces.trace(traced, skip=1)
    at, own = placed[-1]
    where = np.stack([traced.x, traced.y, traced.z], axis=1)
    points = (where - at) @ own
    assert np.abs(points[:, 2]).max() < 1e-9
    directions = np.stack([traced.L, traced.M, traced.N], axis=1) @ own
    return results("optiland", points[:, :2], directions, traced.opd)


def results(program: str, points, directions, paths) -> dict:
    def listed(a) -> list:
        a = np.asarray(a, dtype=float)
        assert np.isfinite(a).all()
        return a.tolist()

    return {
        "version": version(program),
        "points": listed(points),
        "directions": listed(directions),
        "paths": listed(paths),
    }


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
        a, b = out["programs"].values()
        print(
            name, a.get("error") or np.abs(np.subtract(a["points"], b["points"])).max()
        )


if __name__ == "__main__":
    main()
