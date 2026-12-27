"""
Compute reference results with ray-optics and Optiland (ROADMAP.md,
Phase A, A8).

Runs in its own environment, not Kestrova's (CI never installs these
programs; it compares Kestrova with the results this script commits):

    python -m venv .venv-references
    .venv-references/Scripts/python -m pip install rayoptics==0.9.12 optiland==0.7.0
    python -m tools.reference_inputs                      # Kestrova's env
    .venv-references/Scripts/python tools/reference_programs.py

It reads the lens files tools/reference_inputs.py wrote
(tests/references/programs/inputs): ray-optics (BSD-3-Clause) reads the
Code V file, Optiland (MIT) the Zemax file. A Zemax odd asphere ends at
r^8, so Optiland takes every odd asphere's coefficients from design.json
instead. For each lens and program it
writes, in millimetres, to tests/references/programs/<id>.json:

- first order: effective focal length, the distance from the last surface
  to the paraxial image, and the paraxial image height of the full field;
- real rays at the d line: for each field and each pupil point (px, py),
  where the ray crossing the real stop at (px, py) times the stop's
  paraxial semi-diameter meets the image surface. The rays are aimed here
  (aim_and_trace), the same way for both programs and the way Kestrova
  aims them, with each program's own tracer and paraxial data, so the
  rays are the same in all three programs by definition.

A program that cannot read or trace a lens records the error instead; the
comparison test skips what is missing and the validation report lists it.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import traceback
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np

from compact_json import dumps  # run as a script, so tools/ is on the path

HERE = Path(__file__).resolve().parents[1] / "tests" / "references" / "programs"
INPUTS = HERE / "inputs"
D_LINE_UM = 0.5875618


def text_sha256(path: Path) -> str:
    """SHA-256 of a text file with its line endings normalised to LF, so
    that it does not depend on how git checked the file out."""
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _num(v) -> float | None:
    v = float(v)
    return v if math.isfinite(v) else None


#: Distance before the first surface where an infinite object's rays start.
START = 20.0


def _newton(trace, target, start, p):
    """Damped Newton iteration (numerical Jacobian) on the two start
    parameters ``p`` until the ray crosses the stop at ``target``; returns
    (p, image point)."""
    p = np.array(p, dtype=float)
    for _ in range(60):
        at_stop, image = trace(*start(p))
        res = at_stop - target
        if np.max(np.abs(res)) < 1e-12:
            return p, image
        J = np.empty((2, 2))
        for k in range(2):
            h = 1e-7 * (1.0 + abs(p[k]))
            dp = np.zeros(2)
            dp[k] = h
            J[:, k] = (trace(*start(p + dp))[0] - at_stop) / h
        step = np.linalg.solve(J, res)
        lam = 1.0
        while lam > 1e-6:
            try:
                if np.linalg.norm(
                    trace(*start(p - lam * step))[0] - target
                ) < np.linalg.norm(res):
                    break
            except Exception:
                pass
            lam /= 2.0
        p = p - lam * step
    raise RuntimeError("ray aiming did not converge")


def aim_and_trace(trace, infinite, field, obj_z, ep, r_stop, pupil_points, steps=8):
    """Image points of the rays crossing the real stop at (px, py) times
    ``r_stop``, for one field: ``field`` is (x, y) in degrees for an object
    at infinity, else the object point's height; ``obj_z`` is the object's
    position (the first surface at z = 0), ``ep`` the paraxial entrance
    pupil (position, semi-diameter). ``trace(pt0, dir0)`` returns the
    ray's (x, y) at the stop and at the image. Each ray starts aimed at the
    paraxial entrance pupil on axis and is followed out to the field in
    ``steps`` steps, as Kestrova aims rays."""
    ep_z, ep_r = ep
    fx, fy = field

    def starter(t):
        if infinite:
            # the angles are those of the direction's projections on the x-z
            # and y-z planes, as in Kestrova, Optiland and the file formats
            tx, ty = (math.tan(math.radians(t * v)) for v in (fx, fy))
            d = np.array([tx, ty, 1.0]) / math.hypot(tx, ty, 1.0)
            return lambda p: (np.array([p[0], p[1], -START]), d)
        obj = np.array([t * fx, t * fy, obj_z])
        return lambda p: (
            obj,
            np.array([p[0], p[1], 1.0]) / math.hypot(p[0], p[1], 1.0),
        )

    def predict(p, t0, t1):
        """The start parameters at field fraction t1 that keep the ray on
        the same entrance-pupil point as at t0 (exact for a paraxial pupil),
        so each step starts close whatever the lens's scale."""
        if not infinite:
            # direction tangents from the moved object point to that point
            return p - (t1 - t0) * np.array([fx, fy]) / (ep_z - obj_z)
        tx0, ty0 = (math.tan(math.radians(t0 * v)) for v in (fx, fy))
        tx1, ty1 = (math.tan(math.radians(t1 * v)) for v in (fx, fy))
        return p - (START + ep_z) * np.array([tx1 - tx0, ty1 - ty0])

    row = []
    for px, py in pupil_points:
        target = np.array([px, py]) * r_stop
        if infinite:
            p = np.array([px, py]) * ep_r
        else:
            p = np.array([px, py]) * ep_r / (ep_z - obj_z)
        try:
            t_prev = 0.0
            for t in np.linspace(0.0, 1.0, steps + 1):
                p, image = _newton(trace, target, starter(t), predict(p, t_prev, t))
                t_prev = t
            row.append([_num(image[0]), _num(image[1])])
        except Exception:  # a ray the program cannot trace
            row.append(None)
    return row


def rayoptics_results(seq: Path, pupil_points, indices) -> dict:
    """ray-optics reads the file and traces every ray, aimed by
    aim_and_trace with its tracer: its own aiming starts each ray on the
    object plane, which for an object at infinity is 1E+20 away, beyond what
    double precision resolves. An infinite object's rays start 20 mm before
    the first surface instead, in the field's direction."""
    from opticalglass import opticalmedium as om
    from rayoptics.environment import open_model
    from rayoptics.raytr import raytrace as rrt

    opm = open_model(str(seq))
    sm, osp = opm["seq_model"], opm["optical_spec"]
    # every glass: Kestrova's d-line index, the same at every wavelength
    for i, n in enumerate(indices):
        if isinstance(n, float):
            sm.gaps[i + 1].medium = om.ConstantIndex(n, f"n={n!r}")
    opm.update_model()
    parax = opm["analysis_results"]["parax_data"]
    fod = parax.fod
    stop = sm.stop_surface
    r_stop = abs(parax.ax_ray[stop][0])
    wvl = sm.central_wavelength()
    infinite = osp.conjugate_type("object") == "infinite"
    if infinite:
        obj_z = -START
        sm.gaps[0].thi = START
        opm.update_model()  # the tracer uses cached surface transforms
    else:
        obj_z = -sm.gaps[0].thi

    def trace(pt0, dir0):
        # ray-optics starts rays in the object surface's coordinates
        ray = rrt.trace(sm, pt0 - np.array([0.0, 0.0, obj_z]), dir0, wvl)[0]
        return np.array(ray[stop][0][:2]), np.array(ray[-1][0][:2])

    ep = (fod.enp_dist, fod.enp_radius)
    rays = [
        aim_and_trace(trace, infinite, (f.x, f.y), obj_z, ep, r_stop, pupil_points)
        for f in osp.field_of_view.fields
    ]
    return {
        "version": version("rayoptics"),
        "first_order": {
            "efl": _num(fod.efl),
            "image_distance": _num(fod.img_dist),
            "paraxial_image_height": _num(abs(fod.img_ht)),
        },
        "stop_semi_diameter": _num(r_stop),
        "rays": rays,
    }


def set_odd_aspheres(lens, terms: dict) -> None:
    """Give an Optiland lens every coefficient (r^1, r^2, ...; mm) of its odd
    aspheres, {surface number: coefficients}, by its Python API."""
    from optiland.geometries import OddAsphere

    for i, coefficients in terms.items():
        surface = lens.surface_group.surfaces[int(i)]
        g = surface.geometry
        surface.geometry = OddAsphere(
            g.cs, g.radius, g.k, coefficients=list(coefficients)
        )


def optiland_first_order(lens, y, u, stop: int) -> tuple[dict, float]:
    """(first-order data, the stop's semi-diameter) from Optiland's paraxial
    marginal ray (heights, slopes) and chief ray."""
    r_stop = abs(float(np.ravel(y)[stop]))
    last = len(lens.surface_group.surfaces) - 2  # the last before the image
    y_last, u_last = float(np.ravel(y)[last]), float(np.ravel(u)[last])
    yc, uc = lens.paraxial.chief_ray()
    image_distance = -y_last / u_last if u_last else None
    # the chief ray at the paraxial image plane (the image surface may not
    # lie exactly there)
    yc_last, uc_last = float(np.ravel(yc)[last]), float(np.ravel(uc)[last])
    image_height = (
        abs(yc_last + uc_last * image_distance) if image_distance is not None else None
    )
    return {
        "efl": _num(lens.paraxial.f2()),
        "image_distance": None if image_distance is None else _num(image_distance),
        "paraxial_image_height": None if image_height is None else _num(image_height),
    }, r_stop


def optiland_results(zmx: Path, pupil_points, indices, odd_terms=None) -> dict:
    """Optiland reads the file and traces every ray (explicit real rays
    through its surface group), aimed by aim_and_trace."""
    from optiland.fileio import load_zemax_file
    from optiland.rays import RealRays

    lens = load_zemax_file(str(zmx))
    set_odd_aspheres(lens, odd_terms or {})
    for i, n in enumerate(indices):
        if isinstance(n, float):
            lens.updater.set_index(n, i + 1)
    sg = lens.surface_group
    stop = sg.stop_index
    try:
        y, u = lens.paraxial.marginal_ray()
    except Exception as e:
        # Optiland has no paraxial data for powered surfaces that are tilted
        # or decentered; with nothing before the stop, the stop is the pupil
        if type(e).__name__ != "UnsupportedParaxialGeometryError" or stop != 1:
            raise
        first_order = None
        r_stop = float(lens.aperture.value) / 2.0
        ep = (0.0, r_stop)
    else:
        first_order, r_stop = optiland_first_order(lens, y, u, stop)
        ep = (float(lens.paraxial.EPL()), float(lens.paraxial.EPD()) / 2.0)

    obj_z = float(np.ravel(sg.surfaces[0].geometry.cs.z)[0])
    infinite = not math.isfinite(obj_z)
    if infinite:
        obj_z = -START

    def on_surface(surface, k: int) -> np.ndarray:
        """The recorded point k, of the whole system, in the surface's axes."""
        cs = surface.geometry.cs
        at = [float(np.ravel(v[k])[0]) for v in (sg.x, sg.y, sg.z)]
        origin = [float(np.ravel(v)[0]) for v in (cs.x, cs.y, cs.z)]
        turn = np.array(cs.get_rotation_matrix(), dtype=float).reshape(3, 3)
        return (np.subtract(at, origin) @ turn)[:2]

    def trace(pt0, dir0):
        rays = RealRays(
            *([np.array([v]) for v in (*pt0, *dir0)]),
            np.array([1.0]),
            np.array([D_LINE_UM]),
        )
        skip = 1 if infinite else 0  # an infinite object surface is not traced
        sg.trace(rays, skip=skip)
        # the recorded arrays start at the first traced surface
        at_stop = on_surface(sg.surfaces[stop], stop - skip)
        image = on_surface(sg.surfaces[-1], -1)
        if not (np.all(np.isfinite(at_stop)) and np.all(np.isfinite(image))):
            raise RuntimeError("ray failed")
        return at_stop, image

    rays = [
        aim_and_trace(trace, infinite, (f.x, f.y), obj_z, ep, r_stop, pupil_points)
        for f in lens.fields.fields
    ]
    return {
        "version": version("optiland"),
        "first_order": first_order
        or dict.fromkeys(("efl", "image_distance", "paraxial_image_height")),
        "stop_semi_diameter": _num(r_stop),
        "rays": rays,
    }


def main() -> None:
    warnings.simplefilter("ignore")
    index = json.loads((INPUTS / "index.json").read_text(encoding="utf-8"))
    design = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    pupil_points = [tuple(p) for p in index["pupil_points"]]
    only = set(sys.argv[1:])
    for lens_id in index["lenses"]:
        if only and lens_id not in only:
            continue
        out = {
            "lens": lens_id,
            "units": "mm",
            "wavelength_um": D_LINE_UM,
            "pupil_points": pupil_points,
            # what the results were computed from (see the comparison test)
            "inputs_sha256": {
                ext: text_sha256(INPUTS / f"{lens_id}.{ext}") for ext in ("seq", "zmx")
            },
            "programs": {},
        }
        for name, run, path in (
            ("rayoptics", rayoptics_results, INPUTS / f"{lens_id}.seq"),
            ("optiland", optiland_results, INPUTS / f"{lens_id}.zmx"),
        ):
            extra = {}
            if name == "optiland":
                extra["odd_terms"] = design.get(lens_id, {}).get("odd_terms")
            try:
                out["programs"][name] = run(
                    path, pupil_points, index["lenses"][lens_id]["indices"], **extra
                )
            except Exception as e:
                out["programs"][name] = {
                    "version": version(name),
                    "error": f"{type(e).__name__}: {e}".strip(),
                    "detail": traceback.format_exc(limit=2).splitlines()[-1],
                }
        (HERE / f"{lens_id}.json").write_text(
            dumps(out, 1) + "\n", encoding="utf-8", newline="\n"
        )
        status = {
            k: ("error" if "error" in v else "ok") for k, v in out["programs"].items()
        }
        print(lens_id, status)


if __name__ == "__main__":
    main()
