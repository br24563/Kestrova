"""
The MTF of lenses with manufacturing errors against Optiland (ROADMAP.md, B3).

tools/reference_tolerances.py changes, shifts and turns Optiland's own
surfaces and integrates the MTF over rays Optiland (MIT) traces. Here the
same errors are tolerances, and the MTF is what tolerancing reports at their
limits; with all errors at once and the focus free it is one build of the
exact Monte Carlo. A zoom lens is toleranced at all its positions in one run,
and that build focused in both ways: at each position, and once for all.

Irregularities are compared by themselves: Optiland traces a polynomial surface
with the terms of the error, on spheres, on the hyperbolic mirrors of a
telescope and on the aspheres of a zoom lens.

A lens with all errors is also centred: Optiland's own search finds how far to
move and tilt two elements and the image, over fields on all sides of the axis.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from optics import tolerancing as tl
from optics.tolerance_metric import ToleranceMetric
from tests.corpus import all_lenses, build_lens, corpus_entries
from tools.compact_json import input_digest
from tools.reference_inputs import OUT as INPUTS

HERE = Path(__file__).resolve().parent / "references" / "tolerances"
RESULTS = {
    p.stem: json.loads(p.read_text(encoding="utf-8")) for p in HERE.glob("*.json")
}
LENSES = {k: v for k, v in all_lenses() if k in RESULTS} | {
    e["id"]: build_lens(e) for e in corpus_entries() if e["id"] in RESULTS
}
KINDS = ("mtf_tangential", "mtf_sagittal")
#: Those with errors of every other kind, and those with irregularities.
OTHERS = sorted(k for k, v in RESULTS.items() if "pairs" in v or "positions" in v)
FIGURES = sorted(k for k, v in RESULTS.items() if "figures" in v)
CENTRED = sorted(k for k, v in RESULTS.items() if "centring" in v)

#: Of an MTF, and of its change by an error.
MTF_ABS = 1e-4
#: Of the estimate for a build with all errors, each at its limit: products of
#: three errors, which it leaves out, are what is missing.
ALL_ABS = {"geiser-triplet": 2e-4, "petzval-kidger": 2e-4, "us8154801-ex1": 2e-3}
#: The same for a build with irregularities only.
FIGURES_ABS = 2e-4
#: How much better than without cross terms the estimate is for two errors.
PAIR_WITHOUT = 10.0
#: Of where the image is refocused (mm).
FOCUS_MM = 1e-5
#: Of how far an element is moved (mm) and tilted, as the image is (rad), and of
#: the RMS wavefront that is left (waves), where a lens is centred.
MOVED_MM, TILTED_RAD, RMS_ABS = 1e-5, 1e-6, 1e-5


def tolerance(error) -> tl.Tolerance:
    kind, first, last, value, *figure = error
    if figure:
        semi, along = figure
        return tl.Tolerance(
            kind=kind,
            surface=first,
            limit=abs(value),
            test_diameter=2e-3 * semi,
            orientation=np.radians(along) if kind == "DFA" else None,
        )
    span = {"last_surface": last} if kind in tl.ELEMENT_KINDS else {}
    return tl.Tolerance(kind=kind, surface=first, limit=abs(value), **span)


def one_build(errors, lens, tolerances, metric, focus) -> list[dict]:
    """The build with these errors at each position, traced exactly."""
    values = {t.label: e[3] for t, e in zip(tolerances, errors, strict=True)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tl, "_draw", lambda t, rng, n: np.full(n, values[t.label]))
        build = tl.monte_carlo(
            lens, tolerances, focus, trials=1, metric=metric, configurations="all"
        )
    return build.get("positions", [build])


def estimate_of_build(errors, lens, metric, focus, **options) -> list[float]:
    """What the estimate gives for the build with these errors, by position."""
    tolerances = [tolerance(e) for e in errors]
    values = {t.label: e[3] for t, e in zip(tolerances, errors, strict=True)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tl, "_draw", lambda t, rng, n: np.full(n, values[t.label]))
        a = tl.analyze(
            lens,
            tolerances,
            focus,
            trials=100,
            metric=metric,
            check=0,
            configurations="all",
            **options,
        )
    return [p.predicted["mean"] for p in getattr(a, "positions", [a])]


@lru_cache(maxsize=None)
def compare(lens_id: str) -> dict:
    """The largest differences from Optiland, over the positions of a zoom
    lens: "mtf", the "change" of the MTF by one error, "all" errors with the
    focus free, and "focus" (mm); for a zoom lens also "all once" and "focus
    once", with one focus for all positions, and for an error that takes most of
    the MTF "large" (traced exactly) and "large estimate" (the sensitivity
    table); of the statistical estimate for a build with two errors "pair
    estimate", and with all, refocused, "all estimate" (with one focus for all
    positions), each also "without" cross terms; and the largest "effect" of one
    error, for scale."""
    data, lens = RESULTS[lens_id], LENSES[lens_id]
    # the cases of each position
    theirs = [p["cases"] for p in data.get("positions", [data])]
    zoom = "positions" in data
    errors = [c["errors"][0] for c in theirs[0] if len(c["errors"]) == 1]
    tolerances = [tolerance(e) for e in errors]
    ways = {"": tl.Compensator(per_position=True)}
    if zoom:
        ways[" once"] = tl.Compensator()
    out = dict.fromkeys(("mtf", "change", "effect"), 0.0)
    out |= {f"{name}{way}": 0.0 for way in ways for name in ("all", "focus")}
    large = [c["errors"][0] for c in data["positions"][0]["large"]] if zoom else []
    if large:
        out |= {"large": 0.0, "large estimate": 0.0}
    places = data.get("positions", [data])
    pairs = [c["errors"] for c in places[0]["pairs"]]
    # as (what it is called, its errors, the compensators, their values)
    builds = [
        ("pair estimate", two, [], [p["pairs"][n]["mtf"] for p in places])
        for n, two in enumerate(pairs)
    ]
    builds.append(
        ("all estimate", errors, [tl.Compensator()], [c[-1]["mtf"] for c in theirs])
    )
    for name, *_ in builds:
        out |= {name: 0.0, f"{name} without": 0.0}

    def worse(name, difference):
        out[name] = max(out[name], abs(float(difference)))

    for i, (field, *_) in enumerate(theirs[0][0]["mtf"]):
        for j, kind in enumerate(KINDS, start=1):
            metric = ToleranceMetric(
                kind=kind, field=field, frequency=data["frequency"]
            )
            a = tl.analyze(
                lens,
                tolerances,
                [],
                trials=100,
                metric=metric,
                check=0,
                configurations="all",
                cross_terms=False,  # the table is of one error at a time
            )
            ours = a.positions if zoom else [a]
            for one, cases in zip(ours, theirs, strict=True):
                nominal, *single = cases[: 1 + len(errors)]
                zero = nominal["mtf"][i][j]
                worse("mtf", one.nominal - zero)
                rows = one.sensitivities
                for error, row, case in zip(errors, rows, single, strict=True):
                    assert case["errors"] == [error]
                    side = "plus" if error[3] > 0 else "minus"
                    value = case["mtf"][i][j]
                    worse("mtf", row[side] - value)
                    worse("change", row[f"change_{side}"] - (value - zero))
                    worse("effect", value - zero)
            for n, (way, focus) in enumerate(ways.items(), start=1 + len(errors)):
                built = one_build(errors, lens, tolerances, metric, [focus])
                for one, cases in zip(built, theirs, strict=True):
                    together = cases[n]
                    worse(f"all{way}", one["values"][0] - together["mtf"][i][j])
                    moved = one["compensation"][0][0] * 1e3
                    worse(f"focus{way}", moved - together["image_mm"])
            for name, some, moving, exact in builds:
                for way, options in (("", {}), (" without", {"cross_terms": False})):
                    found = estimate_of_build(some, lens, metric, moving, **options)
                    for value, mtf in zip(found, exact, strict=True):
                        worse(f"{name}{way}", value - mtf[i][j])
            for n, error in enumerate(large):
                alone = [tolerance(error)]
                side = "plus" if error[3] > 0 else "minus"
                estimate = tl.analyze(
                    lens,
                    alone,
                    [],
                    trials=100,
                    metric=metric,
                    check=0,
                    configurations="all",
                )
                built = one_build([error], lens, alone, metric, [])
                for k, position in enumerate(data["positions"]):
                    assert position["large"][n]["errors"] == [error]
                    value = position["large"][n]["mtf"][i][j]
                    worse("large", built[k]["values"][0] - value)
                    row = estimate.positions[k].sensitivities[0]
                    worse("large estimate", row[side] - value)
    return out


def test_the_lenses_have_results():
    assert set(OTHERS) == {"geiser-triplet", "petzval-kidger", "us8154801-ex1"}
    assert set(FIGURES) == {"geiser-triplet", "hubble-ota", "us8154801-ex1"}
    assert CENTRED == ["geiser-triplet"]
    assert set(RESULTS) == set(OTHERS) | set(FIGURES)
    assert set(LENSES) == set(RESULTS)


@pytest.mark.parametrize("lens_id", sorted(RESULTS))
def test_results_were_computed_from_the_current_files(lens_id):
    design = json.loads((INPUTS / "design.json").read_text(encoding="utf-8"))

    def digest(name):
        zmx = (INPUTS / "design" / f"{name}.zmx").read_text(encoding="utf-8")
        return input_digest(zmx, design[name])

    names = LENSES[lens_id].configuration_names
    expected = [digest(f"{lens_id}-{name}") for name in names] or digest(lens_id)
    assert RESULTS[lens_id]["input_sha256"] == expected


@pytest.mark.parametrize("lens_id", OTHERS)
def test_perturbed_lenses_agree(lens_id):
    worst = compare(lens_id)
    print(lens_id, worst)
    assert worst["effect"] > 0.05  # the errors matter
    assert worst["mtf"] <= MTF_ABS and worst["change"] <= MTF_ABS
    # what the products of two errors give, and what is missing without
    assert worst["pair estimate"] <= MTF_ABS
    assert worst["all estimate"] <= ALL_ABS[lens_id]
    assert worst["pair estimate without"] > PAIR_WITHOUT * worst["pair estimate"]
    assert worst["all estimate without"] > 1e-3
    for name, difference in worst.items():
        if "estimate" in name:
            if name.startswith("large"):
                assert difference <= MTF_ABS
        elif name.startswith("all"):
            assert difference <= MTF_ABS, name
        elif name.startswith("focus"):
            assert difference <= FOCUS_MM, name
        elif name == "large":
            assert difference <= MTF_ABS


@lru_cache(maxsize=None)
def compare_figures(lens_id: str) -> dict:
    """The largest differences from Optiland with irregularities, over the
    positions: of the "mtf" and its "change" by one, traced exactly at its limit
    (the sensitivity table); of a build with "all", refocused, and of its "focus"
    (mm); of the "estimate" for that build; and the largest "effect" of one."""
    data, lens = RESULTS[lens_id], LENSES[lens_id]
    theirs = data["figures"]
    errors = theirs[0][-1]["errors"]
    tolerances = [tolerance(e) for e in errors]
    names = ("mtf", "change", "all", "focus", "estimate", "effect")
    out = dict.fromkeys(names, 0.0)

    def worse(name, difference):
        out[name] = max(out[name], abs(float(difference)))

    for i, (field, *_) in enumerate(theirs[0][0]["mtf"]):
        for j, kind in enumerate(KINDS, start=1):
            metric = ToleranceMetric(
                kind=kind, field=field, frequency=data["frequency"]
            )
            options = {"metric": metric, "configurations": "all"}
            a = tl.analyze(lens, tolerances, [], trials=100, check=0, **options)
            focus = [tl.Compensator()]
            built = one_build(errors, lens, tolerances, metric, focus)
            estimate = estimate_of_build(errors, lens, metric, focus)
            ours = getattr(a, "positions", None) or [a]
            assert len(ours) == len(built) == len(estimate) == len(theirs)
            for one, build, value, cases in zip(ours, built, estimate, theirs):
                nominal, *single, together = cases
                zero = nominal["mtf"][i][j]
                worse("mtf", one.nominal - zero)
                rows = one.sensitivities
                for error, row, case in zip(errors, rows, single, strict=True):
                    assert case["errors"] == [error]
                    side = "plus" if error[3] > 0 else "minus"
                    mtf = case["mtf"][i][j]
                    worse("mtf", row[side] - mtf)
                    worse("change", row[f"change_{side}"] - (mtf - zero))
                    worse("effect", mtf - zero)
                mtf = together["mtf"][i][j]
                worse("all", build["values"][0] - mtf)
                worse("estimate", value - mtf)
                moved = build["compensation"][0][0] * 1e3
                worse("focus", moved - together["image_mm"])
    return out


@pytest.mark.parametrize("lens_id", FIGURES)
def test_irregular_surfaces_agree(lens_id):
    worst = compare_figures(lens_id)
    print(lens_id, worst)
    assert worst["effect"] > 0.05
    assert worst["mtf"] <= MTF_ABS and worst["change"] <= MTF_ABS
    assert worst["all"] <= MTF_ABS and worst["focus"] <= FOCUS_MM
    assert worst["estimate"] <= FIGURES_ABS


@lru_cache(maxsize=None)
def compare_centring(lens_id: str) -> dict:
    """The largest differences from Optiland of the build with all errors,
    focused and centred: of the "focus" and how far an element is "moved" (mm), of
    how far one and the image are "tilted" (rad), of the whole-field "rms" (waves)
    and of the "mtf" on both sides of the axis, traced, and as the "estimate" has
    it; and how much of the RMS wavefront the centring takes away, "gain"."""
    data, lens = RESULTS[lens_id], LENSES[lens_id]
    theirs = data["centring"]
    errors = theirs["errors"]
    tolerances = [tolerance(e) for e in errors]
    (kind, first, last), _, (tilt, *turned), _ = theirs["moved"]
    assert (kind, tilt) == ("DLX", "BTX")
    some = [
        tl.Compensator(),
        tl.Compensator(kind="decenter", surface=first, last_surface=last),
        tl.Compensator(kind="tilt", surface=turned[0], last_surface=turned[1]),
        tl.Compensator(kind="image_tilt"),
    ]
    whole = ToleranceMetric(kind="wavefront_rms", over_fields="average")
    build = one_build(errors, lens, tolerances, whole, some)[0]
    added = build["added_fields"]
    settings = np.array(build["compensation"][0])
    ours = settings * np.array([1e3] * 3 + [1.0] * 4)
    difference = np.abs(ours - theirs["settings"])
    out = {
        "focus": difference[0],
        "moved": max(difference[1:3]),
        "tilted": max(difference[3:]),
        "rms": abs(build["values"][0] - theirs["rms"]),
        "gain": theirs["rms_before"] - theirs["rms"],
        "mtf": 0.0,
        "estimate": 0.0,
    }
    for field, side, *mtfs in theirs["mtf"]:
        if side < 0:
            y = lens.fields[field].y
            (field,) = [
                f["field"]
                for f in added
                if f["of"] == field and np.allclose([f["x"], f["y"]], [0.0, -y])
            ]
        for kind, value in zip(KINDS, mtfs, strict=True):
            metric = ToleranceMetric(
                kind=kind, field=field, frequency=data["frequency"]
            )
            built = one_build(errors, lens, tolerances, metric, some)[0]
            (estimate,) = estimate_of_build(errors, lens, metric, some)
            out["mtf"] = max(out["mtf"], abs(built["values"][0] - value))
            out["estimate"] = max(out["estimate"], abs(estimate - value))
    return {k: float(v) for k, v in out.items()}


@pytest.mark.parametrize("lens_id", CENTRED)
def test_a_centred_lens_agrees(lens_id):
    worst = compare_centring(lens_id)
    print(lens_id, worst)
    assert worst["gain"] > 0.05  # centring matters
    assert worst["focus"] <= FOCUS_MM and worst["moved"] <= MOVED_MM
    assert worst["tilted"] <= TILTED_RAD and worst["rms"] <= RMS_ABS
    assert worst["mtf"] <= MTF_ABS
    assert worst["estimate"] <= ALL_ABS[lens_id]
