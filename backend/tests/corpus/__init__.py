"""
The regression corpus: published lenses with two kinds of check.

1. **Published values (independent).** Each lens in ``lenses/*.json`` is a
   patent example, transcribed as printed, with the values the patent
   states (focal length, back focus, exit pupil, ...).
   ``tests/test_corpus_published.py`` checks the engine against them. A
   mistyped radius, thickness or index moves the focal length, so these
   checks also catch transcription errors.
2. **Frozen snapshots (regression only).** ``snapshots/<id>.json`` holds the
   engine's own results for every corpus lens and every sample in
   ``optics.reference_lenses``: first-order data, real-ray image
   intercepts, per-field spots and polychromatic MTF.
   ``tests/test_corpus_regression.py`` fails when any of them moves. They
   prove the engine is unchanged, not that it is right. After a change
   that is meant to move them, regenerate with

       python -m tools.corpus_snapshot

   (from ``backend/``) and review the diff.

Patents give glasses as nd and vd, not by name, so each glass is a model
glass (``MODEL:nd:vd``): its d-line index is exactly the printed nd.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from optics import lens_data as ld
from optics import raytrace as rt
from optics.field_angles import relative_angle
from optics.lens_data import LensData, LensSurface, Solve, ZoomRow
from optics.materials import model_glass_name
from optics.models import AnalysisSettings, FieldPoint

HERE = Path(__file__).resolve().parent
LENS_DIR = HERE / "lenses"
SNAPSHOT_DIR = HERE / "snapshots"
MM = 1e-3
D_LINE = 587.5618e-9

#: Normalised pupil points traced for the snapshot (x, y). The edge points
#: sit at 0.98, not 1: automatic clear apertures are sized by the pupil-edge
#: rays themselves, so a ray at exactly 1 passes or not by round-off.
PUPIL_POINTS = [
    (0.0, 0.0),
    (0.0, 0.98),
    (0.0, -0.98),
    (0.0, 0.5),
    (0.0, -0.5),
    (0.98, 0.0),
    (0.5, 0.0),
    (0.69, 0.69),
]
MTF_FREQUENCIES = [10.0, 20.0, 40.0]  # cycles/mm, scaled per lens by its cutoff


# ---------------------------------------------------------------------------
# Corpus lenses (JSON)
# ---------------------------------------------------------------------------


def corpus_entries() -> list[dict]:
    """Every corpus lens file, sorted by id."""
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in LENS_DIR.glob("*.json")]
    return sorted(entries, key=lambda e: e["id"])


def model_glass(n: float, vd: float, at: float = D_LINE) -> str:
    """A model glass with index ``n`` at wavelength ``at`` (m) and Abbe
    number ``vd``. Patents that print e-line indices give n_e: the glass's
    nd is solved so that its index at the e line is exactly n_e."""
    from optics.materials import refractive_index

    nd = n
    if abs(at - D_LINE) > 1e-12:
        for _ in range(20):
            err = refractive_index(model_glass_name(nd, vd), at) - n
            if abs(err) < 1e-13:
                break
            nd -= err  # dn(at)/dnd is 1 to within the dispersion term
    return model_glass_name(nd, vd)


def _surface(row: dict, index_at: float = D_LINE, unit: float = MM) -> LensSurface:
    """A row of a lens file, whose lengths are in ``unit``. ``decenter_y`` and
    ``tilt_x_deg`` (the sign of ``tilt_x``, see OPTICS.md) move the surface by
    itself; in a row with ``break`` they move the axis."""
    r = row.get("r")
    material = None
    if row.get("mirror"):
        # reflects; the medium is unchanged, so a back-surface (Mangin)
        # mirror inside glass keeps the glass
        material = "MIRROR"
    elif row.get("nd") is not None:
        material = model_glass(float(row["nd"]), float(row["vd"]), index_at)
    even = row.get("even", [])  # A4, A6, ... (mm units, as printed)
    odd = row.get("odd", [])  # A3, A5, ...
    kind = "odd_asphere" if odd else ("even_asphere" if even else "standard")
    if row.get("break"):
        kind = "coordinate_break"
    solves = {}
    if row.get("t") is None:  # image distance not printed: paraxial focus
        solves["thickness"] = Solve(kind="marginal_height", target=0.0)
    return LensSurface(
        label=str(row.get("label", "")),
        surface_type=kind,
        radius=0.0 if r is None else float(r) * unit,
        thickness=0.0 if row.get("t") is None else float(row["t"]) * unit,
        material=material,
        is_stop=bool(row.get("stop", False)),
        conic=float(row.get("k", 0.0)),
        aspheric_coefficients=[a * unit ** (1 - k) for k, a in zip(range(4, 22, 2), even)],
        odd_coefficients=[b * unit ** (1 - k) for k, b in zip(range(3, 21, 2), odd)],
        decenter_y=float(row.get("decenter_y", 0.0)) * unit,
        tilt_x=math.radians(row.get("tilt_x_deg", 0.0)),
        solves=solves,
    )


def build_lens(entry: dict) -> LensData:
    """The lens of a corpus entry: an object at infinity with angle fields
    (``field_deg``), or, with ``object_distance_mm``, a finite object with
    object-height fields (``object_height_mm``, the full field).
    ``fields_deg`` lists other angle fields, as (x, y), and ``pupil_xy`` is the
    size of an elliptical beam against its larger, circular stop. ``unit_mm``
    is the length that the numbers of a scaled design are in."""
    unit = entry.get("unit_mm", 1.0) * MM
    wavelengths = [w * 1e-9 for w in entry.get("wavelengths_nm", [486.1327, 587.5618, 656.2725])]
    # the line the printed indices (and so the stated first-order values)
    # refer to; "nd" in a lens file holds the index at this line
    index_at = entry.get("index_at_nm", 587.5618) * 1e-9
    zoom = entry.get("zoom")
    epd_mm = zoom["epd_mm"][0] if zoom else entry["epd_mm"]
    finite = entry.get("object_distance_mm") is not None
    if finite:
        height = entry["object_height_mm"] * MM
        half = 0.0
        fields = [FieldPoint(y=f * height) for f in (0.0, 0.7071, 1.0)]
    else:
        if "fields_deg" in entry:
            kx, ky = (1.0 - v for v in entry.get("pupil_xy", (1.0, 1.0)))
            fields = [
                FieldPoint(x=math.radians(x), y=math.radians(y), vux=kx, vlx=kx, vuy=ky, vly=ky)
                for x, y in entry["fields_deg"]
            ]
            half = max(math.hypot(f.x, f.y) for f in fields)
        else:
            half = math.radians(zoom["field_deg"][0] if zoom else entry["field_deg"])
            fields = [FieldPoint(y=relative_angle(half, f)) for f in (0.0, 0.7071, 1.0)]
    rows: list[ZoomRow] = []
    if zoom:
        for row_no, values in zoom["spacings"].items():
            rows.append(
                ZoomRow(surface=int(row_no) - 1, parameter="thickness", values=[v * MM for v in values])
            )
        rows.append(
            ZoomRow(parameter="entrance_pupil_diameter", values=[v * MM for v in zoom["epd_mm"]])
        )
        rows.append(
            ZoomRow(parameter="field_angle", values=[math.radians(v) for v in zoom["field_deg"]])
        )
    lens = ld.resolve(
        LensData(
            name=entry["name"],
            surfaces=[_surface(r, index_at, unit) for r in entry["surfaces"]],
            object_distance=entry["object_distance_mm"] * MM if finite else None,
            object_height=height if finite else 0.0,
            field_angle=half,
            fields=fields,
            field_type="object_height" if finite else "angle",
            entrance_pupil_diameter=epd_mm * MM,
            configuration_names=list(zoom["names"]) if zoom else [],
            zoom=rows,
            wavelengths=wavelengths,
            analysis_settings=AnalysisSettings(wavelength=index_at),
        )
    )
    # Patents rarely print clear apertures. Automatic ones are sized by the
    # full-field pupil-edge rays themselves, so at the edge field pupil
    # samples would sit exactly on an aperture and pass or not by round-off
    # (which differs between CPUs and NumPy builds). A fixed clear aperture
    # 2 % beyond the automatic one, as a mechanical design would give,
    # keeps every traced ray clear of the edges. The stop keeps its size:
    # it sets the aperture through the entrance pupil diameter.
    for s in lens.surfaces:
        if s.semi_diameter is not None and not s.is_stop:
            s.semi_diameter *= APERTURE_MARGIN
            s.semi_diameter_auto = False
    return lens


#: Clear aperture of corpus lenses relative to the automatic one.
APERTURE_MARGIN = 1.02


# ---------------------------------------------------------------------------
# Stated values and their tolerances
# ---------------------------------------------------------------------------


def stated_quantity(entry: dict, name: str, lens: Optional[LensData] = None) -> float:
    """A quantity a patent states, computed from the lens (in mm):

    - ``efl``: effective focal length;
    - ``exit_pupil_from_image``: on-axis distance from the image plane to the
      paraxial exit pupil (negative when the pupil is in front of it);
    - ``back_focus_air``: last lens vertex to the paraxial image, plates
      counted as thickness / nd;
    - ``lens_length``: first to last lens vertex;
    - ``total_track_air``: first surface to the image, plates counted as
      thickness / nd;
    - ``group_efl:A-B``: focal length of the rows A to B (counted from 1)
      on their own, in air;
    - ``group_power_ratio:A-B``: that group's power in units of the whole
      lens's (efl / group efl), as patents print a power phi as "1.55/f";
    - ``image_distance``: last surface to the paraxial image (the last
      spacing solved, when the patent prints the image distance as a check);
    - ``magnification``: the size of the transverse magnification;
    - ``petzval_sum``: sum over surfaces of c (1/n - 1/n') in 1/mm, which
      is S_IV / H^2 (Welford); it depends on neither stop nor field;
      ``petzval_sum_f``: the same times the focal length (as patents print
      it for a lens scaled to f = 100); ``petzval_radius_f``: the Petzval
      surface's radius in units of the focal length, |1 / (sum x efl)|;
    - ``group_efl_ratio:A-B/C-D``: the focal length of rows A to B over
      that of rows C to D;
    - ``max_field_height_ratio``: Y / (f theta), the chief ray's image height
      Y at the largest field theta (radians), and
      ``max_field_height_slope``: |dY / d theta| / f there.

    The last lens vertex is ``last_lens_row``: its position in the lens
    file's surface list, counted from 1 (a stop row the patent leaves
    unnumbered makes this differ from the patent's surface number).

    For a zoom lens, ``name@position`` is the quantity at that zoom
    position (one of ``zoom.names``).
    """
    lens = lens if lens is not None else build_lens(entry)
    if "@" in name:
        name, position = name.split("@")
        lens = ld.configured(lens, entry["zoom"]["names"].index(position))
    if name.startswith("group_efl_ratio:"):
        top, bottom = name.split(":")[1].split("/")
        return stated_quantity(entry, "group_efl:" + top, lens) / stated_quantity(
            entry, "group_efl:" + bottom, lens
        )
    if name == "petzval_radius_f":
        return abs(1.0 / stated_quantity(entry, "petzval_sum_f", lens))
    if name == "petzval_sum_f":
        return stated_quantity(entry, "petzval_sum", lens) * stated_quantity(entry, "efl", lens)
    if name.startswith("group_power_ratio:"):
        group = stated_quantity(entry, "group_efl:" + name.split(":")[1], lens)
        return stated_quantity(entry, "efl", lens) / group
    if name.startswith("group_efl:"):
        first, last = (int(x) for x in name.split(":")[1].split("-"))
        group = lens.model_copy(deep=True)
        group.surfaces = group.surfaces[first - 1 : last]
        group.zoom, group.configuration_names = [], []
        for sf in group.surfaces:
            sf.is_stop = False
        group.surfaces[0].is_stop = True
        group.surfaces[-1].solves = {}
        return rt.first_order(ld.to_system(group)).efl / MM
    if name == "total_track_air":
        rows = entry["surfaces"]
        total = 0.0
        for i, sf in enumerate(lens.surfaces):
            n_glass = rows[i].get("nd")
            plate = n_glass and not rows[i].get("r") and not rows[i + 1].get("r") if i + 1 < len(rows) else False
            total += sf.thickness / (float(n_glass) if plate else 1.0)
        return total / MM
    if name == "lens_length":
        n = entry["last_lens_row"]
        return sum(s.thickness for s in lens.surfaces[: n - 1]) / MM
    if name == "back_focus_air":
        n = entry["last_lens_row"]
        rows = entry["surfaces"]
        total = 0.0
        for i in range(n - 1, len(lens.surfaces)):
            n_glass = rows[i].get("nd")  # the index at the patent's line
            total += lens.surfaces[i].thickness / (float(n_glass) if n_glass else 1.0)
        return total / MM
    fo = rt.first_order(ld.to_system(lens))
    if name == "efl":
        return fo.efl / MM
    if name == "image_distance":
        last_z = lens.first_surface_position + sum(s.thickness for s in lens.surfaces[:-1])
        return (fo.image_z - last_z) / MM
    if name == "magnification":
        return abs(fo.magnification)
    if name.startswith("max_field_"):
        theta, step = lens.field_angle, 1e-4

        def height(angle: float) -> float:
            at = lens.model_copy(
                update={"field_angle": angle, "fields": None, "field_type": None}
            )
            b, *_ = rt.trace_field_rays(ld.to_system(at), 0.0, 1.0, [0.0], [0.0])
            return abs(float(b.image[0, 1]))

        if name == "max_field_height_ratio":
            return height(theta) / (fo.efl * theta)
        return (height(theta + step) - height(theta - step)) / (2 * step * fo.efl)
    if name == "petzval_sum":
        sums = rt.seidel_sums(ld.to_system(lens))
        return sums.S4 / fo.lagrange_invariant**2 * MM
    if name == "exit_pupil_from_image":
        return (fo.exit_pupil_z - fo.image_z) / MM
    raise KeyError(f"Unknown stated quantity '{name}'")


def _half_unit(printed: str) -> float:
    """Half a unit in the last printed digit ("291.95" -> 0.005)."""
    text = printed.strip().lstrip("+-−")
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** -decimals


#: Decimals patents print radii, spacings and indices with (a lens file can
#: override them with "printed_decimals"). JSON drops trailing zeros, so the
#: digits cannot be read back from the numbers themselves.
DEFAULT_DECIMALS = {"r": 3, "t": 2, "nd": 5}


def rounding_tolerance(entry: dict, name: str) -> float:
    """
    How far the patent's own rounding can move a stated quantity: the
    linear worst case, sum over every printed radius, spacing and index of
    |d quantity / d input| x half its last printed digit. The patent
    computed its stated values from the unrounded design, so they lie
    within this distance of ours (to first order).
    """
    import copy

    base = stated_quantity(entry, name)
    total = 0.0
    for i, row in enumerate(entry["surfaces"]):
        for key in ("r", "t", "nd"):
            value = row.get(key)
            if value is None or (key == "r" and value == 0):
                continue
            decimals = {**DEFAULT_DECIMALS, **entry.get("printed_decimals", {})}[key]
            half = 0.5 * 10.0**-decimals
            bumped = copy.deepcopy(entry)
            bumped["surfaces"][i][key] = value + half
            if key == "nd":
                bumped["surfaces"][i]["vd"] = row["vd"]
            total += abs(stated_quantity(bumped, name) - base)
    zoom = entry.get("zoom")
    if zoom:
        decimals = {**DEFAULT_DECIMALS, **entry.get("printed_decimals", {})}
        half = 0.5 * 10.0 ** -decimals.get("zoom_t", decimals["t"])
        for row_no, values in zoom["spacings"].items():
            for k in range(len(values)):
                bumped = copy.deepcopy(entry)
                bumped["zoom"]["spacings"][row_no][k] = values[k] + half
                total += abs(stated_quantity(bumped, name) - base)
    return total


def tolerance(entry: dict, name: str) -> float:
    """Half the stated value's last printed digit plus the rounding of the
    prescription it was computed from."""
    return _half_unit(entry["stated"][name]["printed"]) + rounding_tolerance(entry, name)


def printed_value(entry: dict, name: str) -> float:
    return float(entry["stated"][name]["printed"].replace("−", "-"))


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------


def all_lenses() -> list[tuple[str, LensData]]:
    """(id, lens) for every corpus lens and every reference sample."""
    from optics.reference_lenses import REFERENCE_LENSES

    out = []
    for e in corpus_entries():
        lens = build_lens(e)
        if e.get("zoom"):
            for k, position in enumerate(e["zoom"]["names"]):
                out.append((f"{e['id']}-{position}", ld.configured(lens, k)))
        else:
            out.append((e["id"], lens))
    out += [(r.id, ld.resolve(r.build())) for r in REFERENCE_LENSES]
    return out


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def snapshot(lens: LensData) -> dict:
    """The engine's results for a lens, as plain JSON numbers (SI units;
    None for an infinite value or a vignetted ray)."""
    from optics.fields import _image_local, field_mtf, field_summary, resolve_fields

    system = ld.to_system(lens)
    fo = rt.first_order(system)
    first_order = {
        name: _num(getattr(fo, name))
        for name in (
            "efl",
            "bfl",
            "ffl",
            "f_number",
            "working_f_number",
            "entrance_pupil_z",
            "entrance_pupil_semi_diameter",
            "exit_pupil_z",
            "exit_pupil_semi_diameter",
            "image_z",
            "image_height",
            "lagrange_invariant",
        )
    }

    tracing, fields = resolve_fields(system)
    px = np.array([p[0] for p in PUPIL_POINTS])
    py = np.array([p[1] for p in PUPIL_POINTS])
    rays = []
    for f in fields:
        per_wl = []
        for wl in system.wavelengths:
            seq = rt.build_sequence(tracing, wl)
            fw = rt.first_order(tracing, seq=seq)
            b, _, _ = rt.trace_field_rays(tracing, f.hx, f.hy, px, py, seq=seq, fo=fw)
            local = _image_local(seq, b)
            per_wl.append(
                [
                    [_num(local[i, 0]), _num(local[i, 1])] if b.valid[i] else None
                    for i in range(len(px))
                ]
            )
        rays.append(per_wl)

    summary = field_summary(system)
    spots = [
        {
            "chief": None if row["chief_ray"] is None else [_num(c) for c in row["chief_ray"]],
            "rms_spot": _num(row["rms_spot"]),
            "distortion": _num(row["distortion"]),
            "vignetted": _num(row["vignetted_fraction"]),
        }
        for row in summary["fields"]
    ]

    mtf: list[Optional[dict]] = []
    for f in fields:
        try:
            m = field_mtf(system, f.index, MTF_FREQUENCIES)
        except ValueError:  # no chief ray at this field: recorded as such
            mtf.append(None)
            continue
        mtf.append({"tangential": m["tangential"], "sagittal": m["sagittal"]})

    return {
        "first_order": first_order,
        "pupil_points": PUPIL_POINTS,
        "wavelengths": list(system.wavelengths),
        "rays": rays,
        "fields": spots,
        "mtf_frequencies_cyc_per_mm": MTF_FREQUENCIES,
        "mtf": mtf,
    }


def snapshot_path(lens_id: str) -> Path:
    return SNAPSHOT_DIR / f"{lens_id}.json"


def whole_lenses() -> list[tuple[str, LensData, list[str]]]:
    """(id, lens, snapshot ids) for every corpus lens and reference sample,
    a zoom lens whole: its snapshot ids are one per configuration."""
    from optics.reference_lenses import REFERENCE_LENSES

    out = []
    for e in corpus_entries():
        names = e["zoom"]["names"] if e.get("zoom") else []
        ids = [f"{e['id']}-{p}" for p in names] or [e["id"]]
        out.append((e["id"], build_lens(e), ids))
    out += [(r.id, r.build(), [r.id]) for r in REFERENCE_LENSES]
    return out


# ---------------------------------------------------------------------------
# Comparing results with a snapshot
#
# The tolerances absorb round-off differences between platforms and NumPy
# versions (and between the compiled and NumPy ray traces), nothing more;
# see tests/test_corpus_regression.py for how they were set.
# ---------------------------------------------------------------------------

REGENERATE = "regenerate with `python -m tools.corpus_snapshot` if the change was intended"


def _same(lens_id, what, frozen, now, rtol, atol):
    import numpy as np

    if frozen is None or now is None:
        assert frozen is None and now is None, f"{lens_id} {what}: {frozen} -> {now}; {REGENERATE}"
        return
    np.testing.assert_allclose(
        now, frozen, rtol=rtol, atol=atol, err_msg=f"{lens_id} {what} moved; {REGENERATE}"
    )


def check_first_order(lens_id: str, frozen: dict, now: dict) -> None:
    assert frozen["first_order"].keys() == now["first_order"].keys()
    for name, value in frozen["first_order"].items():
        _same(lens_id, name, value, now["first_order"][name], 1e-9, 1e-12)


def check_real_rays(lens_id: str, frozen: dict, now: dict) -> None:
    assert frozen["pupil_points"] == [list(p) for p in now["pupil_points"]]
    for fi, (fz, fn) in enumerate(zip(frozen["rays"], now["rays"])):
        for wi, (wz, wn) in enumerate(zip(fz, fn)):
            for pi, (a, b) in enumerate(zip(wz, wn)):
                # 1e-11 m on image coordinates: round-off, not optics
                _same(lens_id, f"ray field {fi} wl {wi} pupil {pi}", a, b, 1e-9, 1e-11)


def check_field_spots(lens_id: str, frozen: dict, now: dict) -> None:
    assert len(frozen["fields"]) == len(now["fields"])
    for fi, (a, b) in enumerate(zip(frozen["fields"], now["fields"])):
        _same(lens_id, f"chief ray field {fi}", a["chief"], b["chief"], 1e-9, 1e-11)
        _same(lens_id, f"RMS spot field {fi}", a["rms_spot"], b["rms_spot"], 5e-6, 1e-12)
        _same(lens_id, f"distortion field {fi}", a["distortion"], b["distortion"], 1e-7, 1e-10)
        _same(lens_id, f"vignetting field {fi}", a["vignetted"], b["vignetted"], 0, 1e-9)


def check_mtf(lens_id: str, frozen: dict, now: dict) -> None:
    for fi, (a, b) in enumerate(zip(frozen["mtf"], now["mtf"])):
        if a is None or b is None:
            assert a is None and b is None, f"{lens_id} MTF field {fi}; {REGENERATE}"
            continue
        _same(lens_id, f"tangential MTF field {fi}", a["tangential"], b["tangential"], 0, 1e-6)
        _same(lens_id, f"sagittal MTF field {fi}", a["sagittal"], b["sagittal"], 0, 1e-6)


def check_snapshot(lens_id: str, frozen: dict, now: dict) -> None:
    """Every snapshot comparison at once."""
    for check in (check_first_order, check_real_rays, check_field_spots, check_mtf):
        check(lens_id, frozen, now)
