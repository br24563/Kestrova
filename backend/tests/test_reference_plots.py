"""
Footprints, line spreads and distortion grids against Optiland.

tools/reference_plots.py computes them with Optiland's own FootprintDiagram,
FFTPSF.line_spread_function and RotationalDistortionModel for every corpus
lens and reference sample as designed, and commits the results
(tests/references/plots). How the two programs' definitions are matched is
written there; the differences that remain:

- the ideal grid's plate scale. Kestrova takes the paraxial focal length (or
  magnification), Optiland a real ray next to the axis. They agree but for
  the rounding of Optiland's ray, 1e-10 of the full field from the axis;
- the f-theta grid. Kestrova measures theta along the radius, Optiland each
  axis by itself, so they have the same ideal points on the two axes only;
- the line spread. Optiland sums an FFT over a square grid of rays, whose
  staircase edge stands for the circle. Kestrova integrates over the circle.
"""

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from optics import image_quality as IQ
from optics import lens_data as ld
from optics import raytrace as rt
from optics.fields import resolve_fields
from optics.footprint import _fates, _hits, _up_to
from optics.line_spread import line_spread
from tests.test_reference_programs import RAY_MM
from tools.compact_json import input_digest
from tools.reference_inputs import OUT as INPUTS
from tools.reference_inputs import design_lenses

HERE = Path(__file__).resolve().parent / "references" / "plots"
LENSES = dict(design_lenses())
RESULTS = {
    p.stem: json.loads(p.read_text(encoding="utf-8")) for p in HERE.glob("*.json")
}
#: Largest difference of a line spread, as a share of its peak.
LSF_SHARE = 0.01
#: Where some rays fail Kestrova has a square grid of rays too, another one.
LSF_SHARE_FFT = 0.02
#: Of an ideal grid point, as a share of the full field.
IDEAL_SHARE = 1e-9


def distance(mine, theirs) -> float:
    return math.dist(mine, theirs)


@lru_cache(maxsize=None)
def compare_footprints(lens_id: str) -> dict:
    """The largest difference (mm) between where the rays meet a surface,
    over all fields and surfaces, and the rays only one program traces."""
    data, lens = RESULTS[lens_id], LENSES[lens_id]
    system, fields = resolve_fields(ld.to_system(lens))
    seq = rt.build_sequence(system)
    fo = rt.first_order(system, seq=seq)
    assert len(seq.surfaces) == len(lens.surfaces)
    px, py = np.array(data["pupil_points"]).T
    out = {"points": 0, "worst": 0.0, "theirs_only": [], "mine_only": [], "missing": []}
    for f, theirs in zip(fields, data["footprint"]["fields"], strict=True):
        if isinstance(theirs, dict):
            out["missing"].append((f.index, theirs["error"]))
            continue
        p0, d0, aimed = rt.aim_rays(seq, fo, f.hx, f.hy, px, py)
        assert len(theirs) == len(seq.surfaces) + 1
        for k, points in enumerate(theirs):
            if k < len(seq.surfaces):
                b = rt.trace_bundle(_up_to(seq, k), p0, d0, clip=False)
                mine = _hits(seq.surfaces[k], b.points[:, k + 1]) * 1e3
            else:
                b = rt.trace_bundle(seq, p0, d0, clip=False)
                mine = (b.image - seq.image_origin) @ seq.image_rotation * 1e3
            for i, p in enumerate(points):
                got = bool(aimed[i] and b.valid[i])
                if None in p or not got:
                    if got:
                        out["mine_only"].append((f.index, k, i))
                    elif None not in p:
                        out["theirs_only"].append((f.index, k, i))
                    continue
                out["points"] += 1
                out["worst"] = max(out["worst"], distance(mine[i, :2], p))
    return out


@lru_cache(maxsize=None)
def compare_grid(lens_id: str, kind: str):
    """Largest differences of the real (mm) and ideal points (share of the
    field) and of the distortion (as a fraction), and both maxima."""
    theirs = RESULTS[lens_id]["grid"].get(kind)
    if theirs is None:
        return None
    mine = IQ.distortion_grid(
        ld.to_system(LENSES[lens_id]), 5, "paraxial" if kind == "f-tan" else "f_theta"
    )
    ideal = np.array(mine["ideal_mm"])
    size = np.hypot(*ideal.T).max()
    out = {
        "real": 0.0,
        "ideal": 0.0,
        "percent": 0.0,
        "points": 0,
        "mine_only": 0,
        "theirs_only": 0,
        "maximum": 0.0,
        "their_maximum": 0.0,
    }
    for i in range(25):
        if theirs.get("axes_only") and 2 not in divmod(i, 5):
            continue  # Optiland takes no such wide field in x and y at once
        a, b = mine["real_mm"][i], theirs["real"][i]
        if a is None or None in b:
            out["mine_only"] += a is not None
            out["theirs_only"] += None not in b
            continue
        out["points"] += 1
        out["real"] = max(out["real"], distance(a, b))
        row, column = divmod(i, 5)
        if kind == "f-theta" and row != 2 and column != 2:
            continue  # another definition: see above
        out["ideal"] = max(out["ideal"], distance(ideal[i], theirs["ideal"][i]) / size)
        if mine["distortion"][i] is not None:
            move = distance(a, ideal[i]) / float(np.hypot(*ideal[i]))
            out["percent"] = max(out["percent"], abs(move - theirs["percent"][i] / 100))
            out["maximum"] = max(out["maximum"], move)
            out["their_maximum"] = max(out["their_maximum"], theirs["percent"][i] / 100)
    return out


@lru_cache(maxsize=None)
def compare_lines(lens_id: str) -> list[dict]:
    """Per field, the largest difference of the line spreads as a share of
    the peak, and the method Kestrova used."""
    lens = LENSES[lens_id].model_copy(deep=True)
    lens.wavelengths = [lens.analysis_settings.wavelength]
    lens.wavelength_weights = None
    for s in lens.surfaces:  # the full pupil, as Optiland's
        if not s.is_stop and s.semi_diameter is not None:
            s.semi_diameter *= 2.0
            s.semi_diameter_auto = False
    rows = []
    for k, theirs in enumerate(RESULTS[lens_id]["lsf"]):
        if "error" in theirs:
            rows.append({"field": k, "missing": theirs["error"]})
            continue
        half = max(abs(s) for v in theirs.values() for s, _ in v) * 1.05e-3
        mine = line_spread(ld.to_system(lens), k, points=1001, half_width_mm=half)
        worst = 0.0
        for d, values in theirs.items():
            s, y = np.array(values).T
            at = np.interp(s * 1e-3, mine["position_mm"], mine[d])
            worst = max(worst, float(np.abs(at - y).max() / max(mine[d])))
        rows.append({"field": k, "worst": worst, "method": mine["method"]})
    return rows


def test_every_lens_has_results_of_the_current_input():
    assert set(LENSES) == set(RESULTS), "Run tools/reference_plots.py"
    designs = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))
    for lens_id, data in RESULTS.items():
        assert "error" not in data, data
        zmx = (INPUTS / "design" / f"{lens_id}.zmx").read_text(encoding="utf-8")
        assert data["input_sha256"] == input_digest(
            zmx, designs[lens_id]
        ), f"{lens_id}: rerun tools/reference_plots.py"


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_footprints(lens_id):
    out = compare_footprints(lens_id)
    assert out["worst"] < RAY_MM
    assert out["theirs_only"] == [] and out["mine_only"] == []


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_the_same_rays_are_blocked(lens_id):
    data = RESULTS[lens_id]
    clipped = data["footprint"]["clipped"]
    if clipped is None:
        pytest.skip("no surface to clip at")
    lens = LENSES[lens_id].model_copy(deep=True)
    k = clipped["surface"]
    lens.surfaces[k].semi_diameter = clipped["semi_diameter"] * 1e-3
    lens.surfaces[k].semi_diameter_auto = False
    system, fields = resolve_fields(ld.to_system(lens))
    seq = rt.build_sequence(system)
    fo = rt.first_order(system, seq=seq)
    # an aperture smaller than the stop's makes the stop a surface of its own
    own = len(seq.surfaces) - len(lens.surfaces)
    row = k + (own if lens.stop_index <= k else 0)
    px, py = np.array(data["pupil_points"]).T
    compared = 0
    for f, theirs in zip(fields, clipped["rays"], strict=True):
        if isinstance(theirs, dict):
            continue
        p0, d0, aimed = rt.aim_rays(seq, fo, f.hx, f.hy, px, py)
        _, stopped, by_aperture, _ = _fates(seq, p0, d0, np.asarray(aimed, dtype=bool))
        mine = by_aperture & (stopped == row)
        # Kestrova also gives the stop's own glass surface its rim: oblique rays
        # aimed at the rim's plane meet the curved surface just outside it.
        # Optiland, which has the one aperture only, takes them on to surface k
        rim = by_aperture & (stopped < row)
        assert set(stopped[rim]) <= {lens.stop_index + own}
        reach = ~np.array([None in p for p in data["footprint"]["fields"][f.index][k]])
        reach &= ~rim
        np.testing.assert_array_equal(mine[reach], np.array(theirs)[reach])
        compared += int(reach.sum())
    assert compared


@pytest.mark.parametrize("lens_id", sorted(LENSES))
@pytest.mark.parametrize("kind", ["f-tan", "f-theta"])
def test_distortion_grids(lens_id, kind):
    out = compare_grid(lens_id, kind)
    if out is None:
        pytest.skip("no field angle: the object is not at infinity")
    assert out["real"] < RAY_MM
    assert out["ideal"] < IDEAL_SHARE
    assert out["percent"] < 2 * IDEAL_SHARE * (1 + out["maximum"])
    assert out["theirs_only"] == 0 and out["mine_only"] == 0


@pytest.mark.parametrize("lens_id", sorted(LENSES))
def test_line_spreads(lens_id):
    rows = [r for r in compare_lines(lens_id) if "worst" in r]
    if not rows:
        pytest.skip("too steep a wavefront for Optiland's sampling")
    for r in rows:
        assert r["worst"] < (
            LSF_SHARE if r["method"] == "hopkins" else LSF_SHARE_FFT
        ), r


def test_enough_is_compared():
    """What Optiland gives no line spread for, and why; nothing else is left
    out."""
    assert set(RESULTS) == set(LENSES)
    on_axes = [i for i, d in RESULTS.items() if "axes_only" in d["grid"]["f-tan"]]
    assert sorted(on_axes) == ["us7046458-ex1", "us7684127-ex1"]
    unaimed, steep = [], 0
    for lens_id, data in RESULTS.items():
        for f in data["footprint"]["fields"]:
            assert not isinstance(f, dict)
        for k, row in enumerate(data["lsf"]):
            if "chief ray cannot be aimed" in row.get("error", ""):
                unaimed.append((lens_id, k))
            elif "error" in row:
                assert row["error"] == "the wavefront is too steep for the sampling"
                steep += 1
    assert steep <= 19
    # nor can Kestrova trace those chief rays
    assert unaimed == [("us4286844-tab1", 1), ("us4286844-tab1", 2)]
    for lens_id, k in unaimed:
        with pytest.raises(ValueError, match="chief ray"):
            line_spread(ld.to_system(LENSES[lens_id]), k)
