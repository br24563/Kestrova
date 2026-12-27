"""
Compute with Optiland the MTF of lenses with manufacturing errors (ROADMAP.md,
B3), the check of the metric tolerancing traces at its limits.

Runs in the reference programs' environment (tools/reference_programs.py
says how to make it), after python -m tools.reference_inputs:

    .venv-references/Scripts/python tools/reference_tolerances.py [lens ids]

With --figures or --centring only the part of that name is worked out and put
in the file.

The lenses and the MTF are those of tools/reference_targets.py: Hopkins'
integral over rays Optiland (MIT) traces, no FFT. The errors are applied here
to Optiland's own surfaces, from the definitions in optics/tolerancing.py and
without any of its code: a radius, a distance and an index are changed, a
surface is moved and turned in its own coordinate system, and an element as a
rigid body about its first vertex. Everything after stays where it was, except
that a thickness moves it along.

Written to tests/references/tolerances/<id>.json: per case its errors (kind,
surfaces from 0, value in m or rad) and the polychromatic MTF, tangential and
sagittal, at some fields. The last case has all errors at once, and its image
is then moved to where the mean square of the wavefront, piston and tilt
removed, is least over fields and wavelengths, by a search in Optiland.

Of a zoom lens every position gets the same errors, those of a space that
zooms added to its own length there. <id>.json then has the cases of each
position, and the last case twice: with the image moved at each position by
itself, and by one shift, the best for all of them together. Under "large"
are errors, one at a time, that take most of the MTF. Under "pairs" the lens
has two of the errors at once, which add up or cancel: the check of the cross
terms of the estimate.

Under "figures" are irregularities, as (kind, surface, surface, fringes, half
the diameter they count over in mm, direction in degrees): each alone, then
all, refocused; for a zoom lens by one shift for all positions. The surface
then is Optiland's XY polynomial, with the terms of its asphere if it is one
and those of the error: N fringes of 546.07 nm are N / 2 waves of sag between
its highest and its lowest point, astigmatic (DFA) or in the fourth and second
power of the height (DFS), with no change of the best-fitting sphere.

Under "centring" the lens has all its errors, and is then centred: its image is
moved and tilted, one element moved sideways and another tilted, each both
ways, to where the mean square of the wavefront is least over the fields listed
and as many at 90, 180 and 270 degrees from them, by a search in Optiland (its
seven settings, in mm and rad). "rms" is the root of that mean square (waves),
and "rms_before" the same before any of it. The MTFs are at the last field there and on
the opposite side.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np

# run as a script, so tools/ is on the path
from compact_json import dumps, input_digest
from reference_targets import GAUSS, GAUSS_TOL, OUT, aimed, overlap_integral
from reference_wavefront import (
    INPUTS,
    exit_pupil_distance,
    load,
    on_reference_sphere,
)
from scipy.optimize import least_squares, minimize_scalar

OUT = OUT.parent / "tolerances"

#: Per lens the spatial frequency (cycles/mm), the d-line index of the glass
#: with an index error, and the errors.
LENSES = {
    "geiser-triplet": {
        "frequency": 40.0,
        "weights": [0.5, 1.0, 0.5],  # of the wavelengths
        "nd": 1.67271,  # N-SF5
        "errors": [
            ("DLR", 0, 0, 5e-5),
            ("DLT", 1, 1, 6e-5),
            ("DLN", 2, 2, 1e-3),
            ("DSY", 3, 3, 5e-5),
            ("TRX", 4, 4, 1e-3),
            ("DLX", 2, 3, 4e-5),
            ("DLY", 4, 5, 6e-5),
            ("BTX", 2, 3, 1.5e-3),
            ("BTY", 0, 1, 2e-3),
        ],
        # numbers of errors: two of focus, two of coma, and one of each
        "pairs": [(0, 1), (3, 7), (6, 7), (2, 6)],
        "figures": [
            ("DFA", 0, 0, 2.0, 10.0, 30.0),
            ("DFA", 3, 3, -1.0, 4.8, 100.0),
            ("DFS", 1, 1, 1.0, 9.0, 0.0),
            ("DFS", 5, 5, -1.5, 8.3, 0.0),
        ],
        # what is moved sideways, and what is tilted, besides the image
        "centring": [("DLX", 2, 3), ("DLY", 2, 3), ("BTX", 4, 5), ("BTY", 4, 5)],
    },
    "hubble-ota": {  # two hyperbolic mirrors
        "frequency": 20.0,
        "weights": [1.0],
        "reach": 20.0,  # f/24: the best focus is a few mm away
        "figures": [
            ("DFA", 0, 0, 0.3, 1200.0, 20.0),
            ("DFA", 1, 1, 0.4, 190.0, 75.0),
            ("DFS", 0, 0, -0.3, 1200.0, 0.0),
            ("DFS", 1, 1, 0.2, 190.0, 0.0),
        ],
    },
    "petzval-kidger": {
        "frequency": 40.0,
        "weights": [1.0, 1.0, 1.0],
        "nd": 1.60738,  # N-SK2
        "errors": [
            ("DLR", 1, 1, -4e-4),
            ("DLT", 2, 2, 2e-4),
            ("DLN", 4, 4, -1e-3),
            ("DSX", 5, 5, 6e-5),
            ("TRY", 1, 1, 8e-4),
            ("DLY", 4, 6, 8e-5),
            ("BTX", 0, 2, 1.5e-3),
        ],
        "pairs": [(0, 2), (5, 6), (3, 4)],
    },
    "us8154801-ex1": {
        "positions": ["wide", "middle", "tele"],
        "frequency": 60.0,
        "weights": [1.0, 1.0, 1.0],
        "nd": 1.883,  # surface 4 (from 0)
        "errors": [
            ("DLR", 3, 3, 1.5e-5),
            ("DLT", 4, 4, 2e-5),  # these two spaces zoom
            ("DLT", 12, 12, 1e-5),
            ("DLN", 5, 5, 1e-3),
            ("DSY", 11, 11, 3e-6),
            ("DLY", 13, 15, 5e-6),
            ("BTX", 18, 19, 3e-3),
        ],
        # leaves 0.07 of the MTF of 0.82 on axis at tele
        "large": [("DLR", 3, 3, 5e-5)],
        "pairs": [(0, 2), (4, 5)],
        # far in front of the stop, where a beam covers little of the surface;
        # and aspheres beside and behind it
        "figures": [
            ("DFA", 0, 0, 2.0, 1.6, 60.0),
            ("DFA", 11, 11, 0.5, 0.52, 15.0),
            ("DFS", 3, 3, 1.0, 1.4, 0.0),
            ("DFS", 18, 18, -1.0, 0.8, 0.0),
        ],
    },
}


FRINGE = 546.07e-6 / 2  # of sag, mm


def vertex(surface) -> np.ndarray:
    cs = surface.geometry.cs
    return np.array([float(np.ravel(v)[0]) for v in (cs.x, cs.y, cs.z)])


def move(surface, offset, rx=0.0, ry=0.0) -> None:
    """Shifts and turns it further (small angles add up)."""
    cs = surface.geometry.cs
    for name, v in zip(("x", "y", "z", "rx", "ry"), (*offset, rx, ry)):
        setattr(cs, name, np.array(float(np.ravel(getattr(cs, name))[0]) + v))


def turn(rx: float, ry: float) -> np.ndarray:
    """The rotation of the axes of a coordinate system of Optiland."""
    from optiland.coordinate_system import CoordinateSystem

    return np.array(CoordinateSystem(rx=rx, ry=ry).get_rotation_matrix(), dtype=float)


def add_figure(surface, kind: str, fringes: float, semi: float, along: float) -> None:
    """An irregularity, added to the sag of the surface."""
    from optiland.geometries import PolynomialGeometry

    before = surface.geometry
    powers: dict = {}
    if isinstance(before, PolynomialGeometry):  # with an error already
        rows = np.asarray(before.coefficients)
        powers = {at: float(c) for at, c in np.ndenumerate(rows)}

    def radial(n: int, c: float) -> None:
        """c r^2n"""
        for k in range(n + 1):
            at = (2 * k, 2 * (n - k))
            powers[at] = powers.get(at, 0.0) + c * math.comb(n, k)

    if type(before).__name__ == "EvenAsphere":
        for k, c in enumerate(np.ravel(before.coefficients)):
            radial(k + 1, float(c))
    elif not powers and type(before).__name__ not in ("StandardGeometry", "Plane"):
        raise ValueError(f"no irregularity on a {type(before).__name__}")
    size = fringes * FRINGE
    if kind == "DFS":  # 4 (rho^4 - rho^2) spans 1
        radial(2, 4 * size / semi**4)
        radial(1, -4 * size / semi**2)
    else:  # half of rho^2 cos 2 (theta - along) spans 1
        a = np.radians(2 * along)
        for at, c in (
            ((2, 0), np.cos(a)),
            ((0, 2), -np.cos(a)),
            ((1, 1), 2 * np.sin(a)),
        ):
            powers[at] = powers.get(at, 0.0) + size / 2 / semi**2 * c
    table = np.zeros([max(at) + 1 for at in zip(*powers)])
    for at, c in powers.items():
        table[at] = c
    surface.geometry = PolynomialGeometry(
        before.cs,
        float(before.radius),
        float(before.k),
        tol=1e-14,
        coefficients=table,
    )


def add_error(lens, nd: float, kind: str, first: int, last: int, v):
    """One error, on surfaces first..last of the prescription (Optiland counts
    the object as 0); lengths in mm, angles in rad."""
    surface = lens.surfaces[first + 1]
    if kind == "DLR":
        surface.geometry.radius = np.array(float(surface.geometry.radius) + v)
    elif kind == "DLT":
        for s in lens.surfaces[first + 2 :]:
            move(s, (0, 0, v))
    elif kind == "DLN":
        # nd moves by v, and the Abbe number and the shape of the dispersion
        # curve stay: n - nd grows like nd - 1
        table = surface.material_post.table
        for w, n in table.items():
            table[w] = nd + v + (n - nd) * (nd + v - 1) / (nd - 1)
    elif kind in ("DSX", "DLX", "DSY", "DLY"):
        offset = (v, 0, 0) if kind.endswith("X") else (0, v, 0)
        for s in lens.surfaces[first + 1 : last + 2]:
            move(s, offset)
    else:
        angles = (v, 0.0) if kind.endswith("X") else (0.0, v)
        R = turn(*angles)
        vertices = [vertex(s) for s in lens.surfaces[first + 1 : last + 2]]
        for s, at in zip(lens.surfaces[first + 1 :], vertices):
            arm = at - vertices[0]
            move(s, R @ arm - arm, *angles)


def position(lens_id: str, design: dict, todo: dict) -> SimpleNamespace:
    """A lens, or one position of a zoom: the lens with any errors
    (``build``), its MTFs (``measured``), and the mean square of its wavefront
    with the image moved (``mean_square``)."""
    waves, nu = design["wavelengths_um"], todo["frequency"]
    weights = np.array(todo["weights"]) / sum(todo["weights"])
    nominal = load(lens_id, design)
    ys = [f.y for f in nominal.fields.fields]
    heights = [y / max(ys) for y in ys]
    pupil = float(np.ravel(nominal.paraxial.EPD())[0])
    infinite = bool(nominal.object_surface.is_infinite)

    def wavefront(lens, k, px, py, w, hx=0.0, hy=None):
        rays = aimed(lens, heights[k] if hy is None else hy, px, py, w, hx)
        n_image = abs(float(np.ravel(lens.image_surface.material_pre.n(w))[0]))
        n_object = float(np.ravel(lens.object_surface.material_post.n(w))[0])
        pupil_z = vertex(lens.image_surface)[2] + exit_pupil_distance(lens, w)
        W = on_reference_sphere(rays, pupil_z, n_image, infinite, n_object)
        return W / (w * 1e-3), rays

    def mtf(lens, k, name, side=1.0) -> float:
        hy = side * heights[k]
        about = aimed(lens, hy, [], [], design["primary_um"])[0:2, 0]
        before = None
        for n in GAUSS:
            otf = [
                complex(
                    *overlap_integral(
                        n,
                        lambda *a: wavefront(lens, k, *a, hy=hy),
                        lambda *a: aimed(lens, hy, *a),
                        name,
                        nu,
                        w,
                        about,
                        skew=True,
                    )
                )
                for w in waves
            ]
            now = abs(weights @ np.array(otf))
            if before is not None and abs(now - before) < GAUSS_TOL:
                return float(now)
            before = now
        raise ValueError("not converged")

    def measured(lens) -> list:
        return [
            [k, *(mtf(lens, k, name) for name in ("tangential", "sagittal"))]
            for k in (0, len(ys) - 1)
        ]

    def build(errors):
        lens = load(lens_id, design)
        for kind, first, last, v, *figure in errors:
            if figure:
                add_figure(lens.surfaces[first + 1], kind, v, *figure)
                continue
            length = 1.0 if kind[:2] in ("TR", "BT") or kind == "DLN" else 1e3
            add_error(lens, todo["nd"], kind, first, last, v * length)
        # the entrance pupil keeps its diameter, as in Kestrova
        semi = float(np.ravel(lens.aperture.value)[0]) / 2
        semi *= pupil / float(np.ravel(lens.paraxial.EPD())[0])
        lens.set_aperture("float_by_stop_size", 2 * semi)
        return lens

    node, gauss = np.polynomial.legendre.leggauss(10)
    r = np.repeat(np.sqrt((node + 1) / 2), 20)
    a = np.tile(2 * np.pi * (np.arange(20) + 0.5) / 20, 10)
    x, y = r * np.cos(a), r * np.sin(a)
    root = np.sqrt(np.repeat(gauss, 20) / 40)
    plane = np.stack([np.ones_like(x), x, y], axis=1) * root[:, None]

    def mean_square(lens, at: float, z: float) -> float:
        """With the image moved to z (mm) from ``at``, where it stays."""
        lens.image_surface.geometry.cs.z = np.array(at + z)
        total = 0.0
        for k in range(len(ys)):
            for w, share in zip(waves, weights):
                W = wavefront(lens, k, x, y, w)[0] * root
                left = W - plane @ np.linalg.lstsq(plane, W, rcond=None)[0]
                total += share * float(left @ left)
        return total

    def all_round(lens) -> np.ndarray:
        """What the mean square wavefront is the sum of squares of: the average
        over the fields, each on all sides of the axis."""
        rows = []
        for h in heights:
            sides = [(0, h), (-h, 0), (0, -h), (h, 0)] if h else [(0.0, 0.0)]
            for hx, hy in sides:
                for w, share in zip(waves, weights):
                    W = wavefront(lens, None, x, y, w, hx, hy)[0] * root
                    left = W - plane @ np.linalg.lstsq(plane, W, rcond=None)[0]
                    rows.append(left * math.sqrt(share / len(sides) / len(heights)))
        return np.concatenate(rows)

    return SimpleNamespace(
        nominal=nominal,
        build=build,
        measured=measured,
        mean_square=mean_square,
        mtf=mtf,
        all_round=all_round,
        last=len(ys) - 1,
    )


def centring(p: SimpleNamespace, todo: dict) -> dict:
    """The lens with all errors, focused and centred."""
    scale = np.array([0.1] + [0.01] * 2 + [1e-3] * 4)  # mm, mm, rad

    def built(settings):
        moves = [
            (*what, v * (1e-3 if what[0].startswith("DL") else 1.0))
            for what, v in zip(todo["centring"], settings[1:5])
        ]
        lens = p.build([*todo["errors"], *moves])
        move(lens.image_surface, (0, 0, settings[0]), *settings[5:])
        return lens

    best = least_squares(
        lambda s: p.all_round(built(s * scale)),
        np.zeros(7),
        jac="3-point",
        diff_step=1e-2,
        xtol=1e-9,
        ftol=1e-13,
        gtol=1e-12,
    )
    lens = built(best.x * scale)
    return {
        "errors": todo["errors"],
        "moved": todo["centring"],
        "settings": (best.x * scale).tolist(),
        "rms_before": float(np.linalg.norm(p.all_round(built(np.zeros(7))))),
        "rms": float(np.linalg.norm(p.all_round(lens))),
        "mtf": [
            [p.last, side]
            + [p.mtf(lens, p.last, name, side) for name in ("tangential", "sagittal")]
            for side in (1, -1)
        ],
    }


def refocus(positions: list, lenses: list, reach: float = 0.5) -> float:
    """Moves the image of all lenses by one shift of up to reach; how far, in
    mm."""
    at = [vertex(lens.image_surface)[2] for lens in lenses]

    def merit(z):
        return sum(
            p.mean_square(lens, start, z)
            for p, lens, start in zip(positions, lenses, at)
        )

    best = minimize_scalar(
        merit, bounds=(-reach, reach), method="bounded", options={"xatol": 1e-6}
    )
    if abs(best.x) > 0.99 * reach:
        raise ValueError(f"the best focus is further than {reach} mm")
    merit(best.x)
    return float(best.x)


def cases_of(p: SimpleNamespace, errors: list) -> list[dict]:
    """The lens as designed, with each error, and with all, refocused."""
    cases = [{"errors": [], "mtf": p.measured(p.nominal)}]
    for error in errors:
        cases.append({"errors": [error], "mtf": p.measured(p.build([error]))})
    lens = p.build(errors)
    moved = refocus([p], [lens])
    cases.append({"errors": errors, "image_mm": moved, "mtf": p.measured(lens)})
    return cases


def pairs_of(p: SimpleNamespace, todo: dict) -> list[dict]:
    """The lens with two of its errors, the image where it was."""
    pairs = [[todo["errors"][k] for k in pair] for pair in todo["pairs"]]
    return [{"errors": two, "mtf": p.measured(p.build(two))} for two in pairs]


def positions_of(lens_id: str, designs: dict) -> list[SimpleNamespace]:
    todo = LENSES[lens_id]
    names = [f"-{name}" for name in todo["positions"]] if "positions" in todo else [""]
    return [position(lens_id + n, designs[lens_id + n], todo) for n in names]


def figures(lens_id: str, designs: dict) -> list[dict]:
    """For each position the lens with each irregularity and with all."""
    errors, positions = LENSES[lens_id]["figures"], positions_of(lens_id, designs)
    out = [
        [{"errors": [], "mtf": p.measured(p.nominal)}]
        + [{"errors": [e], "mtf": p.measured(p.build([e]))} for e in errors]
        for p in positions
    ]
    lenses = [p.build(errors) for p in positions]
    moved = refocus(positions, lenses, LENSES[lens_id].get("reach", 0.5))
    for cases, p, lens in zip(out, positions, lenses):
        together = {"errors": errors, "image_mm": moved, "mtf": p.measured(lens)}
        cases.append(together)
    return out


def results(lens_id: str, designs: dict) -> dict:
    todo = LENSES[lens_id]
    if "errors" not in todo:
        return {"frequency": todo["frequency"]}
    errors, frequency = todo["errors"], {"frequency": todo["frequency"]}
    if "positions" not in todo:
        p = position(lens_id, designs[lens_id], todo)
        return {**frequency, "cases": cases_of(p, errors), "pairs": pairs_of(p, todo)}
    positions = positions_of(lens_id, designs)
    out = [
        {
            "name": name,
            "cases": cases_of(p, errors),
            "large": [
                {"errors": [e], "mtf": p.measured(p.build([e]))}
                for e in todo.get("large", [])
            ],
            "pairs": pairs_of(p, todo),
        }
        for name, p in zip(todo["positions"], positions)
    ]
    lenses = [p.build(errors) for p in positions]
    moved = refocus(positions, lenses)
    for one, p, lens in zip(out, positions, lenses):
        one["cases"].append(
            {
                "errors": errors,
                "image_mm": moved,
                "mtf": p.measured(lens),
                "image": "one shift for all positions",
            }
        )
    return {**frequency, "positions": out}


def digest(lens_id: str, designs: dict) -> str:
    return input_digest(
        (INPUTS / "design" / f"{lens_id}.zmx").read_text(encoding="utf-8"),
        designs[lens_id],
    )


def main() -> None:
    warnings.simplefilter("ignore")
    designs = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    part = next((a for a in sys.argv[1:] if a.startswith("--")), "")
    for lens_id in [a for a in sys.argv[1:] if a != part] or LENSES:
        names = LENSES[lens_id].get("positions")
        path = OUT / f"{lens_id}.json"
        data = {
            "lens": lens_id,
            "program": "optiland",
            "version": version("optiland"),
            "input_sha256": (
                [digest(f"{lens_id}-{name}", designs) for name in names]
                if names
                else digest(lens_id, designs)
            ),
        }
        if part and path.exists():
            before = json.loads(path.read_text(encoding="utf-8"))
            if {k: before[k] for k in data} != data:
                raise SystemExit(f"{lens_id}: the rest of the file is out of date")
            data = before
        else:
            data |= results(lens_id, designs)
        if "figures" in LENSES[lens_id] and part != "--centring":
            data["figures"] = figures(lens_id, designs)
        if "centring" in LENSES[lens_id] and part != "--figures":
            p = position(lens_id, designs[lens_id], LENSES[lens_id])
            data["centring"] = centring(p, LENSES[lens_id])
        path.write_text(dumps(data, 1) + "\n", encoding="utf-8", newline="\n")
        print(lens_id, "ok", flush=True)


if __name__ == "__main__":
    main()
